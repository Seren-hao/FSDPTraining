# pylint: skip-file
import logging

import torch

from fsdp_training.utils.import_utils import require_fsdp_turbo
from fsdp_training.utils.str_match import module_name_match
from fsdp_training.distributed.parallel_state import get_parallel_state
from ..params.feature_args import FeatureArguments
from ..params.parallel_args import ParallelArguments


logger = logging.getLogger(__name__)


class FeaturesApplier:
    def __init__(self, feature_config: FeatureArguments):
        self.config = feature_config
        # Created lazily when the first swap tenant is wired; the trainer
        # passes it to the TrainEngine for the per-step iteration boundary.
        self.swap_manager = None

    def _ensure_swap_manager(self):
        if self.swap_manager is None:
            from fsdp_turbo.memory.swap.swap_manager import SwapManager, SwapPlanConfig
            # Explicit field-by-field conversion: a training/turbo schema
            # drift raises here instead of silently degrading.
            plan = self.config.swap_plan
            self.swap_manager = SwapManager(SwapPlanConfig(
                capacity_mb=plan.capacity_mb,
                keep_rate=plan.keep_rate,
                enable_prefetch=plan.enable_prefetch,
                cpu_arena_slab_size_mb=plan.cpu_arena_slab_size_mb,
                cpu_arena_pool_policy=plan.cpu_arena_pool_policy,
                pin_memory=plan.pin_memory,
                eviction_policy=plan.eviction_policy,
            ))
        return self.swap_manager

    def on_step_end(self):
        # Per-step boundary hook passed to the TrainEngine as a plain callable
        # (fired exactly once per training step, after optimizer.zero_grad()).
        # Features needing the same point compose here, not in the engine.
        if self.swap_manager is not None:
            self.swap_manager.step_end()

    def get_needed_modules(self, modules, plan):
        matched_submodules = []
        for plan_name in plan:
            for name, module in modules.named_modules():
                if module_name_match(plan_name, name):
                    if (name, module) not in matched_submodules:
                        matched_submodules.append((name, module))
        return matched_submodules

    def apply_recompute_models(self, model):
        if not getattr(self.config, "recompute", False) or not getattr(self.config, "recompute_plan", None):
            return

        require_fsdp_turbo("recompute")
        from contextlib import nullcontext
        from fsdp_turbo.memory.recompute.recompute import (
            RecomputePlanConfig,
            compose_checkpoint_contexts,
            recompute_modules,
        )
        quant_plan = self.config.quantization_plan
        quant_recompute_aware = (
            self.config.enable_quantization
            and quant_plan is not None
            and quant_plan.enable_fsdp_low_precision_all_gather
            and quant_plan.fsdp_low_precision_all_gather_mode == "on-demand"
        )
        if quant_recompute_aware:
            from fsdp_turbo.quantization import (
                mark_module_for_recompute,
                mxfp8_recompute_context,
            )

        plan = self.config.recompute_plan
        op_replay_context_fn = None
        if getattr(plan, "op_replay_scopes", None):
            from fsdp_turbo.memory.op_replay.op_replay import (
                OpReplayScopeConfig,
                build_op_replay_context_fn,
            )
            op_cache = self._ensure_swap_manager().get_cache("op_replay")
            # Explicit field-by-field conversion: a training/turbo schema
            # drift raises here instead of silently degrading.
            scope_configs = [
                OpReplayScopeConfig(
                    name=scope.name,
                    apply_modules=list(scope.apply_modules),
                    save_rng=scope.save_rng,
                    cache_ops=scope.cache_ops,
                )
                for scope in plan.op_replay_scopes
            ]
            op_replay_context_fn = build_op_replay_context_fn(model, scope_configs, False, op_cache)

        def context_fn_factory(module):
            context_fns = []
            if op_replay_context_fn is not None:
                context_fns.append(op_replay_context_fn)
            if module is not None and quant_recompute_aware:
                mark_module_for_recompute(module)
                context_fns.append(
                    lambda: (nullcontext(), mxfp8_recompute_context(module))
                )
            if not context_fns:
                return None
            if len(context_fns) == 1:
                return context_fns[0]
            return compose_checkpoint_contexts(context_fns)

        turbo_plan = RecomputePlanConfig(
            apply_modules=list(plan.apply_modules),
            flatten_inputs=plan.flatten_inputs,
            early_stop=plan.early_stop,
        )
        model = recompute_modules(
            model,
            turbo_plan,
            context_fn_factory=context_fn_factory,
            reject_nested=op_replay_context_fn is not None,
        )

    def apply_activation_offload_modules(self, model):
        if (
            getattr(self.config, "activation_offload_plan", None) is None
            or not getattr(self.config, "enable_activation_offload", False)
            or getattr(self.config.activation_offload_plan, "apply_modules", None) is None
        ):
            return

        require_fsdp_turbo("activation_offload_plan.impl='stash'")
        from fsdp_turbo.memory.act_stash.act_stash import apply_act_stash_modules

        plan = self.config.activation_offload_plan
        cache = self._ensure_swap_manager().get_cache("actstash")
        apply_act_stash_modules(model, plan.apply_modules, cache)

    def apply_chunkloss(self, model):
        plan = self.config.chunkloss_plan
        if not self.config.enable_chunk_loss:
            return
        if plan.enable_weight_grad_tiling:
            if not getattr(model, "supports_weight_grad_tiling", False):
                raise ValueError(f"{type(model).__name__} does not support chunkloss_plan.enable_weight_grad_tiling.")
            if self.config.loss_cfg.loss_type == "raw":
                raise ValueError("chunkloss_plan.enable_weight_grad_tiling requires a Training-managed loss, not raw.")
        configure_chunk_loss = getattr(model, "configure_chunk_loss", None)
        if callable(configure_chunk_loss):
            configure_chunk_loss(plan)
            return
        setattr(model, "enable_chunk_loss", True)
        setattr(model, "chunk_size", plan.chunk_size)

        from fsdp_turbo.memory.chunk_loss.chunkloss_lm_head import apply_chunkloss_module, get_chunkloss_module

        chunkloss_module = get_chunkloss_module(model, plan)
        apply_chunkloss_module(chunkloss_module)

    def apply_chunk_mbs(self, model):
        if not getattr(self.config, "enable_chunk_mbs", False) or not getattr(self.config, "chunkmbs_plan", None):
            return

        plan = self.config.chunkmbs_plan
        from fsdp_turbo.memory.chunk_batch.chunk_batch import (
            apply_chunkmbs_module,
            get_chunkmbs_modules,
        )
        chunk_mbs_modules = get_chunkmbs_modules(model, plan.apply_modules)
        apply_chunkmbs_module(chunk_mbs_modules=chunk_mbs_modules, chunkmbs_cfg=plan)

    def apply_optimizer_hook(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer):
        from fsdp_turbo.quantization import hook_optimizer_step

        hook_optimizer_step(model, optimizer)

    def apply_quantization_modules(self, model):
        """Apply the configured quantization recipe to ``model`` in place."""
        if not self.config.enable_quantization:
            return

        quantization_plan = self.config.quantization_plan
        try:
            quantization_plan.fsdp_world_size = get_parallel_state().fully_shard_parallel_size
            quantization_plan._recompute_aware = (
                self.config.recompute
                and quantization_plan.enable_fsdp_low_precision_all_gather
                and quantization_plan.fsdp_low_precision_all_gather_mode == "on-demand"
            )

            from fsdp_turbo.quantization import build_model_converter

            model_converters = build_model_converter(quantization_plan)
            model_converters.convert(model)
        except Exception as exc:
            raise RuntimeError("Failed to convert quantization plan") from exc

    def pre_fully_shard_apply(self, model):
        # The order of these operations is critical and must not be changed.
        # 1. Recompute: Wraps the module forward to trade computation for activation memory.
        #    Op replay (recompute_plan.op_replay_scopes) remains a policy of this checkpoint
        #    boundary; its context_fn is built through the gated turbo module and injected.
        # 2. Activation Offload: Wraps the recomputed forward to move saved activations to CPU.
        # 3. Chunk MBS: Splits the input batch into micro-batches. This must be the outermost wrapper
        #    so micro-batch slicing runs before recomputation and activation offload.
        # 4. Chunk Loss: Replaces the loss path before the model is sharded.
        # 5. Quantization: Converts matched modules after feature wrappers and before parallel wrapping.
        self.apply_recompute_models(model=model)
        self.apply_activation_offload_modules(model=model)
        self.apply_chunk_mbs(model=model)
        self.apply_chunkloss(model=model)
        self.apply_quantization_modules(model=model)
