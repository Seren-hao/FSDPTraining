# Copyright 2025 Bytedance Ltd. and/or its affiliates
from dataclasses import field
from typing import List, Literal, Optional
import logging

from fsdp_training import envs
from fsdp_training.params.lora_args import LoraArguments
from fsdp_training.config.arguments.base_args import BaseArguments

logger = logging.getLogger(__name__)


class Profiler(BaseArguments):
    enable: bool = field(
        default=False,
        metadata={"help": "Enable profiling."},
    )
    start_step: int = field(
        default=1,
        metadata={"help": "Start step for profiling."},
    )
    end_step: int = field(
        default=2,
        metadata={"help": "End step for profiling."},
    )
    save_path: str = field(
        default="./profiling",
        metadata={"help": "Direction to export the profiling result."},
    )
    record_shapes: bool = field(
        default=True,
        metadata={"help": "Whether or not to record the shapes of the input tensors."},
    )
    with_memory: bool = field(
        default=True,
        metadata={"help": "Whether or not to profile the memory usage."},
    )
    with_stack: bool = field(
        default=True,
        metadata={"help": "Whether or not to record the stack traces."},
    )
    ranks: List[int] = field(
        default_factory=lambda: [0],
        metadata={
            "help": "List of ranks to profile (default is rank 0 only)"
        },
    )

    def model_post_init(self, __context):
        self._train_steps = -1
        self.local_rank = envs.get("LOCAL_RANK", required=True)
        self.global_rank = envs.get("RANK", required=True)
        self.world_size = envs.get("WORLD_SIZE", required=True)

        # determine whether to profile this rank
        if self.enable:
            if self.global_rank in self.ranks:
                self.profile_this_rank = True
            else:
                self.profile_this_rank = False
        else:
            self.profile_this_rank = False


class LearningRateScalingPlanArguments(BaseArguments):
    match: str = field(
        metadata={"help": "Regex pattern to match the layerwise learning rate."},
    )
    scale: float = field(
        default=1.0,
        metadata={"help": "Learning rate ratio for the matched layers."},
    )


class TrainingArguments(BaseArguments):
    profile: Profiler = field(default_factory=Profiler)
    lora: LoraArguments = field(default_factory=LoraArguments)
    lr: float = field(
        default=5e-5,
        metadata={"help": "Maximum learning rate or defult learning rate, or init learning rate for warmup."},
    )
    lr_min: float = field(
        default=0.0,
        metadata={"help": "Minimum learning rate."},
    )
    lr_start: float = field(
        default=0.0,
        metadata={"help": "Learning rate for warmup start. Default to 0.0."},
    )
    weight_decay: float = field(
        default=0.0,
        metadata={"help": "L2 regularization strength."},
    )
    no_decay_modules: List[str] = field(
        default_factory=list,
        metadata={"help": "Modules without weight decay, for example, RMSNorm."},
    )
    no_decay_params: List[str] = field(
        default_factory=list,
        metadata={"help": "Parameters without weight decay, for example, bias."},
    )
    optimizer: Literal["adamw", "adamw_swap", "muon"] = field(
        default="adamw",
        metadata={"help": "Optimizer. Supported: adamw, adamw_swap, muon. Default to adamw."},
    )
    mem_fraction_static: float = field(
        default=0.8,
        metadata={
            "help": (
                "Fraction of currently available device memory used to swap AdamWSwap states "
                "from host to device in each batch. Must be in (0, 1]."
            )
        },
    )
    optimizer_state_keys: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": (
                "State keys to swap with adamw_swap when cpu_offload is disabled. "
                "Must include both exp_avg and exp_avg_sq. "
                "None uses the AdamWSwap internal default (exp_avg, exp_avg_sq, max_exp_avg_sq)."
            )
        },
    )
    prefetch_states_at_backward: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "First module matching this pattern triggers adamw_swap prefetch during the final "
                "micro-batch's backward. None disables prefetch. Ignored with cpu_offload."
            )
        },
    )
    swap_chunk_numel: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Maximum elements per adamw_swap host-to-device batch when cpu_offload is disabled. "
                "None uses the AdamWSwap internal default (4M numel)."
            )
        },
    )
    resident_states_ratio: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Fraction of adamw_swap parameter elements whose states stay on device, smallest "
                "parameters first. None uses the disabled default. Ignored with cpu_offload."
            )
        },
    )
    swap_prefetch_budget_ratio: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Fraction of free device memory available for adamw_swap backward prefetch. "
                "None uses the optimizer default (0.7). Ignored with cpu_offload."
            )
        },
    )
    swap_prefetch_batches: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Number of ordered batches for adamw_swap backward prefetch. "
                "None uses the optimizer default (8). Ignored with cpu_offload."
            )
        },
    )
    matched_adamw_rms: float = field(
        default=0.2,
        metadata={
            "help": (
                "Matched AdamW RMS value for Muon optimizer. "
                "Controls how closely Muon matches AdamW update magnitude."
            )
        },
    )
    muon_momentum: float = field(
        default=0.95,
        metadata={"help": "Momentum coefficient for Muon internal SGD."},
    )
    ns_steps: int = field(
        default=5,
        metadata={"help": "Number of Newton-Schulz iterations for Muon orthogonalization."},
    )
    muon_fallback_param_keywords: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": (
                "Complete case-insensitive substring exclusions for Muon. "
                "An explicit list replaces defaults; [] disables keyword exclusions. "
                "Non-2D parameters and .bias always use AdamW. "
                "Example (YAML): muon_fallback_param_keywords: [\"router\", \"moe_gate\"] "
                "routes matching params to AdamW; use [] to disable all keyword exclusions."
            )
        },
    )
    adam_fused: bool = field(
        default=True,
        metadata={"help": "Whether to use fused AdamW optimizer for better performance."},
    )
    adam_beta1: float = field(
        default=0.9,
        metadata={"help": "The beta1 parameter for Adam optimizer."},
    )
    adam_beta2: float = field(
        default=0.999,
        metadata={"help": "The beta2 parameter for Adam optimizer."},
    )
    adam_eps: float = field(
        default=1e-8,
        metadata={"help": "The epsilon parameter for Adam optimizer for numerical stability."},
    )
    clip_grad: float = field(
        default=1.0,
        metadata={"help": "Clip value for gradient norm. Gradients with norm larger than this will be scaled down."},
    )
    clip_grad_foreach: bool = field(
        default=True,
        metadata={"help": "Whether to use foreach implementation for gradient clipping for better performance."},
    )
    micro_batch_size: int = field(
        default=1,
        metadata={"help": "Micro batch size. The number of samples per iteration on each device."},
    )
    gradient_accumulation_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Gradient accumulation steps. If None, use `global_batch_size` // (`micro_batch_size` * data_parallel_size)."},
    )
    lr_warmup_ratio: float = field(
        default=0.0,
        metadata={"help": "Ratio of learning rate warmup steps."},
    )
    lr_decay_style: str = field(
        default="constant",
        metadata={"help": "Name of the learning rate scheduler."},
    )
    lr_decay_ratio: float = field(
        default=1.0,
        metadata={"help": "Ratio of learning rate decay steps."},
    )
    enable_full_determinism: bool = field(
        default=False,
        metadata={"help": "Enable full determinism."},
    )
    ckpt_manager: str = field(
        default="dcp",
        metadata={"help": "Checkpoint manager."},
    )
    save_async: bool = field(
        default=False,
        metadata={"help": "Whether to save checkpoint asynchronously. Currently only supports DCP save format."},
    )
    save_ckpt_dtype: Optional[Literal["fp32", "fp16", "bf16"]] = field(
        default=None,
        metadata={"help": "Cast model weights to the corresponding dtype when saving checkpoint. "
                        "None (default) keeps the model's current dtype. "
                        "Warning: casting to fp16/bf16 is lossy and may cause "
                        "numerical divergence when resuming training."},
    )
    load_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to checkpoint to resume from."},
    )
    save_steps: int = field(
        default=0,
        metadata={"help": "Number of steps between two checkpoint saves."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed."},
    )
    max_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Max training steps per epoch. (for debug)"},
    )
    init_model_with_meta_device: bool = field(
        default=False,
        metadata={"help": "Whether to initialize model weights on meta device for memory efficiency."},
    )
    train_iters: int = field(
        default=10000,
        metadata={"help": "Total number of training iterations."},
    )
    train_epochs: Optional[int] = field(
        default=None,
        metadata={"help": "Number of training epochs."},
    )
    load: str = field(
        default=None,
        metadata={"help": "Path to load checkpoint from. Used for resuming training."},
    )
    load_format: Literal["auto", "hf", "dcp"] = field(
        default="auto",
        metadata={
            "help": (
                "Format of the load path. 'auto' detects HF safetensors vs DCP "
                "automatically (recommended); set explicitly to override."
            )
        },
    )
    save_format: Literal["auto", "hf", "dcp"] = field(
        default="auto",
        metadata={
            "help": (
                "Format used when saving checkpoints. 'auto' detects HF safetensors "
                "vs DCP automatically; 'dcp' saves full training state; "
                "'hf' exports HuggingFace safetensors weights only and does not "
                "support resume training."
            )
        },
    )
    load_strict: bool = field(
        default=False,
        metadata={"help": "Whether to load checkpoint strictly."},
    )
    load_rank0_and_broadcast: bool = field(
        default=False,
        metadata={"help": "Whether to load checkpoint on rank 0 and broadcast to other ranks."},
    )
    no_load_optim: bool = field(
        default=False,
        metadata={"help": "Do not load optimizer when loading checkpoint."},
    )
    no_load_rng: bool = field(
        default=False,
        metadata={"help": "Do not load rng state when loading checkpoint."},
    )
    save: str = field(
        default=None,
        metadata={"help": "Directory path to save checkpoints to."},
    )
    no_save_optim: bool = field(
        default=False,
        metadata={"help": "Do not save current optimizer."},
    )
    no_save_rng: bool = field(
        default=False,
        metadata={"help": "Do not save current rng state."},
    )
    log_interval: int = field(
        default=1,
        metadata={"help": "Number of steps between logging training metrics."},
    )
    save_interval: int = field(
        default=1,
        metadata={"help": "Number of steps between checkpoint saves."},
    )
    # Validation configuration
    val_interval: int = field(
        default=0,
        metadata={"help": "Number of steps between validations. If 0, validation is disabled."},
    )

    val_micro_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Micro batch size for validation. If None, use micro_batch_size."},
    )
    manual_gc_interval: int = field(
        default=0,
        metadata={"help": "Training step interval to trigger manual garbage collection. When the value is set to 0, garbage collection is not triggered between training steps. When the value is greater than 0, default python garbage collection is  disabled and triggered every `manual_gc_interval` steps."},
    )
    use_deter_comp: bool = field(
        default=False,
        metadata={"help": "Whether to use deterministic computation for reproducibility."},
    )
    distributed_timeout_minutes: int = field(
        default=20,
        metadata={"help": "Timeout minutes for torch.distributed."},
    )
    allow_hf32: bool = field(
        default=None,
        metadata={"help": "This switch controls the value of `allow_hf32`."},
    )
    plugin: List[str] = field(
        default_factory=list,
        metadata={"help": "Path to load custom dataset/model plugin."},
    )
    lr_scaling_plan: Optional[List[LearningRateScalingPlanArguments]] = field(
        default=None,
        metadata={"help": "Learning rate ratios for layers in the model. Each element is a regex pattern to match the layer name and a ratio to apply to the learning rate."},
    )

    def model_post_init(self, __context):
        self._train_steps = -1
        self.local_rank = envs.get("LOCAL_RANK", required=True)
        self.global_rank = envs.get("RANK", required=True)
        self.world_size = envs.get("WORLD_SIZE", required=True)

        if self.val_interval < 0:
            raise ValueError("val_interval must be >= 0.")

        if self.val_micro_batch_size is not None and self.val_micro_batch_size <= 0:
            raise ValueError("val_micro_batch_size must be > 0 when set.")

        if self.save_async and self.save_format != "dcp":
            logger.warning("Async checkpoint saving only supports DCP save format. Please set `save_format` to 'dcp'.")

        if self.optimizer == "adamw_swap":
            logger.warning(
                "The `adamw_swap` optimizer may result in training performance degradation. "
                "Carefully evaluate its performance impact before enabling it."
            )

        if self.lr < self.lr_start:
            raise ValueError(f"Learning rate {self.lr} < starting lr {self.lr_start}. Check scheduler configuration.")

        if self.lr < self.lr_min:
            raise ValueError(f"Learning rate {self.lr} < minimum lr {self.lr_min}. Check scheduler configuration.")

        if self.mem_fraction_static <= 0.0 or self.mem_fraction_static > 1.0:
            raise ValueError(f"mem_fraction_static must be in (0, 1], got {self.mem_fraction_static}.")

        # Swap-optimizer (adamw_swap) specific validations; None fields fall back
        # to the AdamWSwap internal defaults.
        state_keys = self.optimizer_state_keys
        if state_keys is not None and (
            not state_keys or any(not isinstance(key, str) or not key.strip() for key in state_keys)
        ):
            raise ValueError("optimizer_state_keys must be a non-empty list of non-empty strings when provided.")
        if state_keys is not None and not {"exp_avg", "exp_avg_sq"}.issubset(state_keys):
            raise ValueError("optimizer_state_keys must include both exp_avg and exp_avg_sq.")
        chunk_numel = self.swap_chunk_numel
        if chunk_numel is not None and (isinstance(chunk_numel, bool) or not isinstance(chunk_numel, int) or chunk_numel <= 0):
            raise ValueError("swap_chunk_numel must be a positive integer when provided.")
        pattern = self.prefetch_states_at_backward
        if pattern is not None and (not isinstance(pattern, str) or not pattern.strip()):
            raise ValueError("prefetch_states_at_backward must be a non-empty string when provided.")
        ratio = self.resident_states_ratio
        if ratio is not None and (
            isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.0 <= ratio <= 1.0
        ):
            raise ValueError("resident_states_ratio must be a number within [0.0, 1.0] when provided.")
        ratio = self.swap_prefetch_budget_ratio
        if ratio is not None and (
            isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.0 < ratio <= 1.0
        ):
            raise ValueError("swap_prefetch_budget_ratio must be a number within (0.0, 1.0] when provided.")
        batches = self.swap_prefetch_batches
        if batches is not None and (isinstance(batches, bool) or not isinstance(batches, int) or batches <= 0):
            raise ValueError("swap_prefetch_batches must be a positive integer when provided.")

        if self.manual_gc_interval < 0:
            raise ValueError(f"`manual_gc_interval` must be a non-negative integer, got {self.manual_gc_interval}.")

    def compute_distributed_training(
        self, parallel_args
    ) -> None:
        """
        Computes the training steps per epoch according to the data length.
        """
        data_parallel_size = getattr(parallel_args, "data_parallel_size", 1)

        if self.gradient_accumulation_steps is None:
            self.global_batch_size = self.micro_batch_size * data_parallel_size
            self.gradient_accumulation_steps = 1
            logger.info("`gradient_accumulation_steps` is None, disable gradient accumulation.")
        else:
            self.global_batch_size = self.micro_batch_size * data_parallel_size * self.gradient_accumulation_steps
