import torch
from torch.distributed.fsdp import FSDPModule

# TODO(FSDPTurbo): ParallelApplier remains the stable product-layer facade. Move
# TP/EP/FSDP/prefetch implementations behind FSDPTurbo APIs without changing
# Trainer.get_model() or the current application order.

from .fully_shard_parallel import fully_shard_parallel_modules, set_modules_to_prefetch
from .parallel_state import get_parallel_state
from ..params.parallel_args import ParallelArguments
from ..params.training_args import TrainingArguments
from ..params.feature_args import FeatureArguments


class ParallelApplier:
    def __init__(self, parallel_config: ParallelArguments, training_config: TrainingArguments, feature_config=None):
        self.config = parallel_config
        self.training_config = training_config
        self.feature_config = feature_config
        self.parallel_state = get_parallel_state()

    def apply_cp_modules(self, model):
        """Bind Training-owned CP groups before quantization and parallel wrapping."""
        config = self.config
        if config.ring_attention_size == config.ulysses_parallel_size == config.kvallgather_parallel_size == 1:
            return model
        if config.ring_attention_size > 1:
            raise NotImplementedError("Turbo CP does not implement Ring Attention.")
        if config.kvallgather_parallel_size > 1:
            raise NotImplementedError("KV AllGather CP is not supported yet; use Ulysses.")
        if config.tensor_parallel_size > 1:
            raise NotImplementedError("Turbo CP with TP is not adapted yet.")
        loss_config = getattr(self.feature_config, "loss_cfg", None)
        if (getattr(loss_config, "loss_type", "default") != "default"
                or getattr(loss_config, "router_aux_loss_coef", 0) > 0):
            raise NotImplementedError("Turbo CP requires default loss without router auxiliary loss.")
        if not callable(getattr(model, "configure_context_parallel", None)):
            raise NotImplementedError("The model must implement configure_context_parallel() in Turbo modeling.")
        model.configure_context_parallel(
            cp_group=self.parallel_state.get_cp_group(),
            ulysses_group=self.parallel_state.get_ulysses_group(),
        )
        return model

    def apply_fsdp_modules(self, model, training_config):
        model = fully_shard_parallel_modules(model, self.parallel_state.get_hsdp_device_mesh(), self.config.fsdp_plan,
                                             training_config)
        return model

    def apply_tp_modules(self, model):
        if self.config.tensor_parallel_size == 1:
            return model
        raise NotImplementedError("Tensor parallelization is not implemented yet.")

    def apply_ep_modules(self, model):
        if not self.config.ep_plan.apply_efsdp_modules:
            self.config.ep_plan.apply_efsdp_modules = self.config.ep_plan.apply_modules
        if self.config.ep_plan.gradient_divide_factor is None:
            self.config.ep_plan.gradient_divide_factor = torch.distributed.get_world_size()
            if not hasattr(FSDPModule, "set_gradient_divide_factor"):
                # The legacy setter scales only reduce-scatter; EDP still averages.
                self.config.ep_plan.gradient_divide_factor /= self.parallel_state.expert_data_parallel_size
        if self.config.expert_parallel_size > 1 and self.config.ep_plan.apply_modules:
            from fsdp_turbo.distributed.expert_parallel.expert_parallel import expert_parallelize_modules
            from fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel import expert_fully_shard_modules

            model = expert_parallelize_modules(model, self.parallel_state.get_ep_device_mesh(), self.config.ep_plan)
            model = expert_fully_shard_modules(model, self.parallel_state.get_ehsdp_device_mesh(), self.config.ep_plan, self.config.fsdp_plan)
            # Remove modules already handled by efsdp from the standard FSDP plan to prevent duplicate fully_shard errors
            self.config.fsdp_plan.apply_modules = [x for x in self.config.fsdp_plan.apply_modules if x not in self.config.ep_plan.apply_efsdp_modules]
        return model

    def prepare_host_engram_tables(self, model):
        """Materialize Turbo's Host tables outside ordinary FSDP ownership."""
        for name, module in model.named_modules():
            if not getattr(module, "uses_host_offload", False):
                continue
            if self.parallel_state.fully_shard_parallel_size == 1:
                raise ValueError(
                    "Host Engram requires fully_shard_parallel_size > 1; DDP moves the entire model to device."
                )
            # Reuse Turbo's storage methods with Training's meshes. Turbo's
            # pre_fsdp_hook expects an edp_efsdp accessor; Training exposes the
            # same replica domain through get_ehsdp_device_mesh instead.
            module.shard_(self.parallel_state.get_ep_device_mesh())
            module.wire_replica_mesh(self.parallel_state.get_ehsdp_device_mesh())
            # CPU owner-local weights must not be moved or sharded by their
            # parent block's FSDP wrapper. Engram projections remain managed.
            if name not in self.config.fsdp_plan.ignored_modules:
                self.config.fsdp_plan.ignored_modules.append(name)
        return model

    def set_modules_to_prefetch(self, model):
        if self.config.fsdp_plan.num_to_forward_prefetch > 0 or self.config.fsdp_plan.num_to_backward_prefetch > 0:
            ep_plan = self.config.ep_plan if self.config.expert_parallel_size > 1 and self.config.ep_plan.apply_modules else None
            set_modules_to_prefetch(model, fsdp_plan=self.config.fsdp_plan, ep_plan=ep_plan)
        return model

    def apply_quantization_modules(self, model):
        """Apply quantization based on quantization_format + quantization_recipe"""
        if not self.training_config.quantization_plan.quant_recipe:
            return
        try:
            quantization_plan = self.training_config.quantization_plan
            quantization_plan.fsdp_world_size = self.config.fully_shard_parallel_size
            quantization_plan._recompute_aware = (
                bool(self.feature_config)
                and self.feature_config.recompute
                and quantization_plan.enable_fsdp_low_precision_all_gather
                and quantization_plan.fsdp_low_precision_all_gather_mode == "on-demand"
            )

            # TODO(FSDPTurbo): This is already a direct Turbo dependency. Keep the
            # import lazy so non-quantized Qwen3.5 runs do not require quantization extras.
            from fsdp_turbo.quantization.converter.model_converter import build_model_converter

            model_converters = build_model_converter(self.training_config.quantization_plan)
            model_converters.convert(model)
        except Exception as e:
            raise RuntimeError("Failed to convert quantization plan") from e

    def __call__(self, model):
        # Apply configuration-based parallel strategies
        # Feature wrappers are already installed; bind CP before parallel wrapping.
        # Order matters: CP -> Quantization -> TP -> EP -> FSDP -> Prefetch

        model = self.apply_cp_modules(model=model)

        # must set before fully_shard, inplace operation
        self.apply_quantization_modules(model=model)

        model = self.apply_tp_modules(model=model)
        model = self.apply_ep_modules(model=model)
        model = self.prepare_host_engram_tables(model=model)
        model = self.apply_fsdp_modules(model=model, training_config=self.training_config)
        model = self.set_modules_to_prefetch(model=model)
        return model
