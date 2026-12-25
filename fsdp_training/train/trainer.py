from typing import Callable, Optional
import logging
import os

os.environ["USE_TF"] = "FALSE"
from functools import partial
from datetime import timedelta
import torch

from fsdp_training import envs
from fsdp_training.utils.random import set_seed

from fsdp_training.utils.device import (
    get_dist_comm_backend,
    get_torch_device,
    get_device_type,
    set_accelerator_compatible,
    set_allow_hf32,
)
from fsdp_training.distributed.parallel_state import init_parallel_state, get_parallel_state
from fsdp_training.models.modelhub import ModelHub
from fsdp_training.distributed.torch_parallelize import ParallelApplier
from fsdp_training.features.apply_features import FeaturesApplier
from fsdp_training.utils.utils import to_empty_if_needed, init_model_weights
from fsdp_training.data import build_mm_dataloader, build_mm_dataset
from fsdp_training.data.dataloader.dataloader import PrefetchGradAccDataLoader
from fsdp_training.optimizer.optimizer import build_optimizer
from fsdp_training.optimizer.lr_scheduler import build_lr_scheduler
from fsdp_training.checkpoint.hf_checkpointer import HuggingFaceCheckpointer
from fsdp_training.checkpoint.dcp_checkpointer import DistributedCheckpointer
from fsdp_training.utils.register import import_plugin
from fsdp_training.params.argument import Arguments
from fsdp_training.params.parallel_args import ParallelArguments
from fsdp_training.train.train_engine import TrainEngine
from fsdp_training.callbacks.default_callbacks import (
    GarbageCollectionCallback,
    MemoryProfilerCallback,
    MemoryReportCallback,
    MetricsCallback,
    ProfilerCallback,
)
from fsdp_training.callbacks.trainer_callback import CallbackHandler
from fsdp_training.utils.lora_utils import (
    add_lora_to_model,
    match_target_modules,
    find_all_linear_target_modules,
    validate_lora_config,
    get_lora_trainable_params,
    initialize_lora_weights,
    print_lora_config,
)
from fsdp_training.utils.lora_weight_manager import LoraWeightManager
from fsdp_training.config.config_manager import ConfigManager
from fsdp_training.checkpoint.hf_utils import looks_like_hf_weight_dir
from fsdp_training.checkpoint.utils import retie_embeddings
from fsdp_training.utils.dtype import get_dtype
from fsdp_training.log import print_rank, init_logger


logger = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self, args: Arguments, model_provider: Optional[Callable] = None, dataloader_provider: Optional[Callable] = None
    ):
        """
        Initialize the trainer with configuration and optional custom providers.

        Args:
            args: Training configuration arguments
            model_provider: Optional custom function to provide the model
            dataloader_provider: Optional custom function to provide the dataloader
        """
        self.args = args

        self.initialize()

        # Initialize model parallelization and feature application
        self.model_parallel_applier = ParallelApplier(
            args.parallel,
            args.training,
            feature_config=args.features,
            max_seq_length=self._resolve_max_seq_length(args.data),
        )
        self.model_features_applier = FeaturesApplier(args.features)

        builtin_callbacks = [
            ProfilerCallback(),
            MemoryProfilerCallback(),
            MetricsCallback(),
            GarbageCollectionCallback(),
            MemoryReportCallback(),
        ]
        callback_handler = CallbackHandler(builtin_callbacks)
        # on_init_end marks the end of the initial setup phase, not Trainer.__init__.
        # Keep profiler and metrics setup here: distributed setup is complete,
        # and the model, optimizer, and dataloader have yet to be built.
        callback_handler.on_init_end(args)

        self.lora_weight_manager = None
        # Build core training components
        self.model = self.get_model(model_provider)
        self.optimizer = self.get_optimizer()
        dataloader_result = self.get_dataloader() if dataloader_provider is None else dataloader_provider(args)
        self.train_dataloader = dataloader_result[0] if isinstance(dataloader_result, tuple) else dataloader_result
        self.val_dataloader = dataloader_result[1] if isinstance(dataloader_result, tuple) else None
        self.load_checkpointer, self.save_checkpointer = self.get_checkpointers()

        # Validate and calculate training iterations
        self._validate_and_set_train_iters(args)

        # if set `train_epochs`,  `train_iters` will be updated after building dataset
        self.lr_scheduler = self.get_scheduler()

        # must behind lr_schedule builder
        if args.features.enable_quantization:
            self.model_features_applier.apply_optimizer_hook(self.model, self.optimizer)

        # Create the training engine with the fixed set of built-in lifecycle callbacks.
        self.trainer = TrainEngine(
            args,
            self.train_dataloader,
            self.model,
            self.optimizer,
            self.lr_scheduler,
            load_checkpointer=self.load_checkpointer,
            save_checkpointer=self.save_checkpointer,
            val_dataloader=self.val_dataloader,
            lora_weight_manager=self.lora_weight_manager,
            on_step_end=self.model_features_applier.on_step_end,
            callback_handler=callback_handler,
        )

    def _validate_and_set_train_iters(self, args: Arguments):
        # Calculate total training iterations based on epochs if specified

        if args.training.train_epochs is not None:
            if not hasattr(self.train_dataloader, "__len__"):
                raise ValueError(
                    f"Cannot calculate train_iters from epochs because the dataloader "
                    f"(type: {type(self.train_dataloader).__name__}) does not have __len__ attribute. "
                    f"This typically happens when using IterableDataset or streaming data. "
                    f"Please either:\n"
                    f"1. Specify train_iters directly instead of epochs, or\n"
                    f"2. Use a dataloader with a determinable length (regular Dataset), or\n"
                    f"3. Provide a custom dataloader_provider that returns a dataloader with __len__"
                )
            elif len(self.train_dataloader) == 0:
                raise ValueError(
                    f"Cannot calculate train_iters from epochs because the dataloader "
                    f"(type: {type(self.train_dataloader).__name__}) has zero length. "
                    f"This indicates an empty dataset or invalid dataloader configuration. "
                    f"Please check your dataset or dataloader setup."
                )
            else:
                drop_last = getattr(getattr(args.data, "dataloader_param", {}), "drop_last", True)
                iters_per_epoch = len(self.train_dataloader) // args.training.global_batch_size
                if drop_last:
                    args.training.train_iters = args.training.train_epochs * iters_per_epoch
                else:
                    total_micro_batch_num = len(self.train_dataloader) // args.training.micro_batch_size
                    total_samples = total_micro_batch_num * args.training.micro_batch_size
                    args.training.train_iters = total_samples * args.training.train_epochs // args.training.global_batch_size
                print_rank(logger.info, f"Total samples in training dataset: {len(self.train_dataloader)}")
                print_rank(logger.info, f"Training iterations per epoch: {iters_per_epoch}")
                print_rank(logger.info, f"Total training iterations: {args.training.train_iters}")

    def initialize(self):
        """Initialize training environment: logging, random seeds, distributed groups."""
        args: Arguments = self.args
        print_rank(logger.info, "Start initializing training environment!!!")

        # Set allow_hf32
        set_allow_hf32(args.training.allow_hf32)

        # Set accelerator compatibility and logging level
        set_accelerator_compatible(get_torch_device())

        init_logger()
        # set_log_level()
        # Enable before model execution so backward failures include the
        # corresponding forward traceback.
        detect_anomaly = envs.MM_DETECT_ANOMALY
        if detect_anomaly:
            from fsdp_training.utils.dtensor_compat import (
                register_dtensor_anomaly_detection_ops,
            )

            register_dtensor_anomaly_detection_ops()
        torch.autograd.set_detect_anomaly(detect_anomaly)
        if detect_anomaly:
            print_rank(
                logger.warning,
                "PyTorch autograd anomaly detection is enabled. "
                "Training performance will be significantly reduced.",
            )
        # Set device index for current process
        local_rank = envs.get("LOCAL_RANK", required=True)
        torch.accelerator.set_device_index(local_rank)
        # Set random seeds for reproducibility
        set_seed(args.training.seed, set_deterministic=args.training.use_deter_comp)

        # import plugin and trigger register
        import_plugin(getattr(args.training, "plugin", []))

        # Initialize process group for distributed training
        if not torch.distributed.is_initialized():
            def _requires_cpu_collectives(parallel: ParallelArguments) -> bool:
                """Select the CPU backend for offload or a configured host-sharded vocabulary."""
                return parallel.fsdp_plan.cpu_offload or (parallel.vp_plan is not None and parallel.vp_plan.host_by_cpu)

            torch.distributed.init_process_group(
                backend=get_dist_comm_backend(cpu=_requires_cpu_collectives(args.parallel)),
                device_id=torch.device(f"{get_device_type()}:{local_rank}"),
                timeout=timedelta(minutes=args.training.distributed_timeout_minutes),
            )

        # Initialize parallel communication groups and mesh
        init_parallel_state(**args.parallel.to_dict())

    def get_foundation_model(self):
        """Load the foundation model from the model hub."""
        args: Arguments = self.args
        model = ModelHub.build(args.model, args.features, args.training)
        return model

    def get_model(self, model_provider: Optional[Callable] = None):
        """
        Build and prepare the model for training.
        Args:
            model_provider: Optional custom function to provide the model

        Returns:
            Prepared model with parallelization and features applied
        """
        args = self.args
        model = self.get_foundation_model() if model_provider is None else model_provider()
        configure_accumulation = getattr(model, "configure_gradient_accumulation", None)
        if callable(configure_accumulation):
            configure_accumulation(args.training.gradient_accumulation_steps)

        # Apply LoRA adapters before FSDP2 sharding (if enabled)
        if args.training.lora.enable:
            model = self.enable_lora(model)

        # Apply parallelization strategy and model features
        self.model_features_applier.pre_fully_shard_apply(model)
        model = self.model_parallel_applier(model)

        # Initialize weights on meta device if specified (for memory efficiency)
        if args.training.init_model_with_meta_device:
            if args.parallel.fsdp_plan.cpu_offload:
                device = "cpu"
            else:
                device = get_device_type()

            if args.training.load is None and args.training.load_rank0_and_broadcast:
                raise ValueError(
                    "Must set `training.load` when `training.load_rank0_and_broadcast` is True, otherwise the model will be initialized with meta device but no weights will be loaded."
                )
            else:
                to_empty_if_needed(model, device=device)
                if args.training.load is None and not args.training.load_rank0_and_broadcast:
                    if not getattr(model, "_weights_loaded", False):
                        init_model_weights(model, seed=args.training.seed)

            if args.training.lora.enable:
                initialize_lora_weights(model, seed=args.training.seed)

        if args.training.lora.enable:
            self.lora_weight_manager = LoraWeightManager(model, lora_config=args.training.lora)
            self.lora_weight_manager.verify_lora_weights()

        # Re-tie embed_tokens and lm_head weights when tie_word_embeddings is true
        retie_embeddings(model)

        return model

    def enable_lora(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Enable LoRA fine-tuning by injecting LoRA adapters into model.

        This method should be called before FSDP2 sharding to ensure
        LoRA parameters are properly distributed across GPUs.

        Args:
            model: The PyTorch model to inject LoRA adapters into.

        Returns:
            The model with LoRA adapters injected.

        Raises:
            ImportError: If PEFT library is not installed.
            ValueError: If LoRA configuration is invalid.
        """
        lora_config = self.args.training.lora

        print_rank(logger.info, "Enabling LoRA fine-tuning...")

        # Validate LoRA configuration
        try:
            validate_lora_config(
                rank=lora_config.rank,
                alpha=lora_config.alpha,
                target_modules=lora_config.target_modules,
                dropout=lora_config.dropout,
            )
        except ValueError as e:
            raise ValueError(f"Invalid LoRA configuration: {e}") from e

        # Match target modules: support the `all-linear` keyword (auto-expand all
        # nn.Linear leaves) and the explicit wildcard patterns.
        target_modules_cfg = lora_config.target_modules
        if isinstance(target_modules_cfg, str):
            target_modules_cfg = [target_modules_cfg]
        if "all-linear" in target_modules_cfg:
            matched_modules = find_all_linear_target_modules(
                model, freeze_patterns=self.args.model.freeze
            )
        else:
            matched_modules = match_target_modules(model, lora_config.target_modules)

        if not matched_modules:
            raise ValueError(
                f"No modules matched target_modules: {lora_config.target_modules}. "
                f"Please check your model architecture and target_modules configuration."
            )

        print_rank(logger.info, f"Matched {len(matched_modules)} modules for LoRA:")
        for module_name in matched_modules[:5]:
            print_rank(logger.info, f"  - {module_name}")
        if len(matched_modules) > 5:
            print_rank(logger.info, f"  ... and {len(matched_modules) - 5} more")

        # Freeze base model parameters
        model.requires_grad_(False)

        # Inject LoRA adapters
        model = add_lora_to_model(
            model=model,
            lora_rank=lora_config.rank,
            lora_alpha=lora_config.alpha,
            lora_target_modules=matched_modules,
            lora_dropout=lora_config.dropout,
            disable_peft_moe_conversion=lora_config.disable_peft_moe_conversion,
        )

        # Get LoRA parameter statistics
        trainable_params, total_params, stats_dict = get_lora_trainable_params(model)

        # Print LoRA configuration summary
        print_lora_config(
            rank=lora_config.rank,
            alpha=lora_config.alpha,
            target_modules=matched_modules,
            dropout=lora_config.dropout,
            trainable_params=trainable_params,
            total_params=total_params,
        )

        # Store the frozen base weights in param_dtype (e.g. bf16) to halve the
        # memory of the base model. The LoRA adapters keep their fp32 native
        # master weights and are wrapped in their own bf16 FSDP groups (see
        # fully_shard_lora_modules), so the whole forward/backward pass runs in
        # bf16 while the fp32 master weights of the trainable adapters are
        # preserved for the optimizer.
        base_dtype = get_dtype(self.args.parallel.fsdp_plan.param_dtype) if self.args.parallel.fsdp_plan.param_dtype else None
        if base_dtype is not None:
            for name, param in model.named_parameters():
                if "lora" not in name:
                    param.data = param.data.to(dtype=base_dtype)

        print_rank(logger.info, "LoRA fine-tuning enabled successfully")

        return model

    def get_optimizer(self):
        """Build optimizer for the model."""
        args = self.args
        swap_options = None
        if args.training.optimizer == "adamw_swap":
            if args.parallel.fsdp_plan.cpu_offload:
                # CPU-offloaded parameters and gradients use AdamWSwap's step-time transfer path.
                print_rank(
                    logger.warning,
                    "optimizer=adamw_swap with cpu_offload=true currently skips backward state prefetch "
                    "(prefetch_states_at_backward) and ignores overrides for optimizer_state_keys, swap_chunk_numel, "
                    "resident_states_ratio, swap_prefetch_budget_ratio, and swap_prefetch_batches. "
                    "AdamWSwap still swaps optimizer states during step().",
                    once=True,
                )
            else:
                swap_options = {
                    "state_keys": args.training.optimizer_state_keys,
                    "chunk_numel": args.training.swap_chunk_numel,
                    "resident_states_ratio": args.training.resident_states_ratio,
                    "prefetch_budget_ratio": args.training.swap_prefetch_budget_ratio,
                    "prefetch_batches": args.training.swap_prefetch_batches,
                }
        optimizer = build_optimizer(
            model=self.model,
            lr=args.training.lr,
            betas=(args.training.adam_beta1, args.training.adam_beta2),
            eps=args.training.adam_eps,
            weight_decay=args.training.weight_decay,
            fused=args.training.adam_fused,
            optimizer_type=args.training.optimizer,
            matched_adamw_rms=args.training.matched_adamw_rms,
            muon_momentum=args.training.muon_momentum,
            ns_steps=args.training.ns_steps,
            muon_fallback_param_keywords=args.training.muon_fallback_param_keywords,
            lr_scaling_plan=args.training.lr_scaling_plan,
            mem_fraction_static=args.training.mem_fraction_static,
            swap_options=swap_options,
        )
        return optimizer

    def get_scheduler(self):
        """Build learning rate scheduler."""
        args = self.args
        lr_scheduler = build_lr_scheduler(
            self.optimizer,
            train_steps=args.training.train_iters,
            lr=args.training.lr,
            lr_min=args.training.lr_min,
            lr_decay_style=args.training.lr_decay_style,
            lr_decay_ratio=args.training.lr_decay_ratio,
            lr_warmup_ratio=args.training.lr_warmup_ratio,
            lr_start=args.training.lr_start,
        )
        return lr_scheduler

    def get_dataloader(self):
        """Build train/val dataloaders with parallel partitioning (val may be None)."""
        args = self.args
        print_rank(logger.info, "Prepare data")
        data_config = args.data
        ps = get_parallel_state()

        datasets = build_mm_dataset(data_config.dataset_param)

        # datasets can be (train_dataset, val_dataset) or just train_dataset
        if isinstance(datasets, tuple):
            train_dataset = datasets[0]
            val_dataset = datasets[1] if len(datasets) > 1 else None
        else:
            train_dataset, val_dataset = datasets, None

        val_enabled = args.training.val_interval > 0

        # Explicit validation dataset from config has higher priority.
        val_dataset_param = data_config.val_dataset_param if val_enabled else None
        if val_enabled and val_dataset_param is not None:
            val_dataset = build_mm_dataset(val_dataset_param)
            if isinstance(val_dataset, tuple):
                val_dataset = val_dataset[0]

        train_dataloader_param = data_config.dataloader_param.to_dict()
        train_dataloader_param.update(
            {
                "batch_size": args.training.micro_batch_size,
                "seed": args.training.seed,
            }
        )
        build_dataloader = partial(
            build_mm_dataloader,
            dataloader_param=train_dataloader_param,
            process_group=ps.get_dp_group(),
            dataset_param=data_config.dataset_param,
            model=self.model,
        )
        train_dataloader = build_dataloader(train_dataset)

        if args.features.loss_cfg.loss_type == "per_token_loss":
            train_dataloader = PrefetchGradAccDataLoader(
                train_dataloader, grad_acc_step=args.training.gradient_accumulation_steps
            )

        # Build validation dataloader if available.
        val_dataloader = None
        if val_enabled and val_dataset is not None:
            val_dataloader_param = data_config.dataloader_param.to_dict()
            val_dataloader_param.update(
                {
                    "batch_size": args.training.val_micro_batch_size or args.training.micro_batch_size,
                    "seed": args.training.seed,
                    "shuffle": False,
                    "drop_last": False,
                }
            )

            if val_dataloader_param.get("sampler_type") in (
                "BaseRandomBatchSampler", "ContiguousBatchSampler", "SeedRandomBatchSampler"
            ):
                raise ValueError(
                    "Validation requires a sampler that supports drop_last=False and keeps the tail batch. "
                    f"Current sampler_type: {val_dataloader_param.get('sampler_type')!r}."
                )

            val_build_dataloader = partial(
                build_mm_dataloader,
                dataloader_param=val_dataloader_param,
                process_group=ps.get_dp_group(),
                dataset_param=val_dataset_param or data_config.dataset_param,
                model=self.model,
            )
            val_dataloader = val_build_dataloader(val_dataset)
            if args.features.loss_cfg.loss_type == "per_token_loss":
                val_dataloader = PrefetchGradAccDataLoader(
                    val_dataloader,
                    grad_acc_step=args.training.gradient_accumulation_steps,
                    cyclic=False,
                )
        if args.training.val_interval > 0 and val_dataloader is None:
            raise ValueError(
                "`val_interval > 0` but no validation dataloader is found. "
                "Please set `data.val_dataset_param` or make build_mm_dataset return "
                "(train_dataset, val_dataset)."
            )
        return train_dataloader, val_dataloader

    def get_checkpointers(self):
        """Return checkpointing classes for load and save formats."""
        checkpointer_by_format = {
            "hf": HuggingFaceCheckpointer,
            "dcp": DistributedCheckpointer,
        }

        auto_format = "hf" if looks_like_hf_weight_dir(self.args.training.load) else "dcp"
        if self.args.training.load_format == "auto":
            self.args.training.load_format = auto_format
        if self.args.training.save_format == "auto":
            self.args.training.save_format = auto_format

        if not self.args.training.no_save_optim or not self.args.training.no_save_rng:
            if self.args.training.save_format != "dcp":
                print_rank(
                    logger.info,
                    "HF format does not support saving optimizer or RNG state; switching save_format to 'dcp'.",
                )
            self.args.training.save_format = "dcp"

        load_format = self.args.training.load_format
        save_format = self.args.training.save_format
        if load_format not in checkpointer_by_format:
            raise ValueError(f"Unsupported load_format: {load_format}")
        if save_format not in checkpointer_by_format:
            raise ValueError(f"Unsupported save_format: {save_format}")
        if load_format == "hf" and (not self.args.training.no_load_optim or not self.args.training.no_load_rng):
            raise ValueError(
                "HF checkpoint loading only restores model weights. Please set both "
                "no_load_optim=True and no_load_rng=True when load_format is 'hf'."
            )
        return checkpointer_by_format[load_format], checkpointer_by_format[save_format]

    def get_checkpointer(self):
        """Return the load-format checkpointer for backward-compatible callers."""
        load_checkpointer, _ = self.get_checkpointers()
        return load_checkpointer

    @staticmethod
    def _resolve_max_seq_length(data_config) -> Optional[int]:
        if data_config is None:
            return None
        dataset_param = getattr(data_config, "dataset_param", None)
        basic_params = getattr(dataset_param, "basic_parameters", None)
        for container in (basic_params, dataset_param, data_config):
            if container is None:
                continue
            for attr in ("cutoff_len", "max_seq_length", "seq_length"):
                val = getattr(container, attr, None)
                if val is not None and int(val) > 0:
                    return int(val)
        return None

    def _cleanup_runtime_resources(self):
        """Release registered runtime resources before process exit."""
        model = getattr(self, "model", None)
        if model is None:
            return
        hooks = getattr(model, "_cleanup_hooks", None)
        if not hooks:
            return
        pending = list(hooks)
        hooks.clear()
        first_exc = None
        for hook in pending:
            try:
                hook()
            except Exception as exc:  # pylint: disable=broad-except
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def train(self):
        """Start the training process."""
        try:
            self.trainer.train()
        finally:
            self._cleanup_runtime_resources()


if __name__ == "__main__":
    # Entry point for training script
    arguments = ConfigManager(config_class=Arguments).load_and_parse()
    trainer = Trainer(args=arguments)
    trainer.train()
