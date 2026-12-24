import dataclasses

import torch
from torch.distributed.fsdp import FSDPModule

from .fully_shard_parallel import fully_shard_parallel_modules, set_modules_to_prefetch
from .parallel_state import get_parallel_state
from ..params.parallel_args import ParallelArguments
from ..params.training_args import TrainingArguments
from ..utils.import_utils import require_fsdp_turbo


class ParallelApplier:
    def __init__(
        self,
        parallel_config: ParallelArguments,
        training_config: TrainingArguments,
        feature_config=None,
        max_seq_length=None,
    ):
        self.config = parallel_config
        self.training_config = training_config
        self.feature_config = feature_config
        self.max_seq_length = max_seq_length
        self.parallel_state = get_parallel_state()

    def apply_cp_modules(self, model):
        """Bind Training-owned CP groups before parallel wrapping."""
        config = self.config
        if config.ring_attention_size == config.ulysses_parallel_size == config.kvallgather_parallel_size == 1:
            return model
        if config.ring_attention_size > 1:
            raise NotImplementedError("Turbo CP does not implement Ring Attention.")
        if getattr(model, "tnd_context_parallel", None) is not None:
            # Packed TND installs its runtime while the model is built.
            return model
        if config.tensor_parallel_size > 1:
            raise NotImplementedError("Turbo CP with TP is not adapted yet.")
        loss_config = getattr(self.feature_config, "loss_cfg", None)
        if (getattr(loss_config, "loss_type", "default") not in ("default", "raw")
                or getattr(loss_config, "router_aux_loss_coef", 0) > 0):
            raise NotImplementedError(
                "Turbo CP requires default or raw loss without router auxiliary loss."
            )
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

    def _to_turbo_moonep_config(self, moonep_cfg):
        require_fsdp_turbo("moonep")
        from fsdp_turbo.fsdp_turbo_config import MoonEPConfig as TurboMoonEPConfig

        if moonep_cfg is None:
            return TurboMoonEPConfig()
        if isinstance(moonep_cfg, TurboMoonEPConfig):
            return moonep_cfg
        raw = moonep_cfg.model_dump() if hasattr(moonep_cfg, "model_dump") else dict(moonep_cfg)
        if dataclasses.is_dataclass(TurboMoonEPConfig):
            valid = {f.name for f in dataclasses.fields(TurboMoonEPConfig)}
            raw = {k: v for k, v in raw.items() if k in valid}
        return TurboMoonEPConfig(**raw)

    def _build_moonep_dispatch_plan(self, model, ep_plan):
        turbo_moon_cfg = self._to_turbo_moonep_config(ep_plan.moonep_config)
        from fsdp_turbo.distributed.expert_parallel.moonep.plan import fill_moonep_static_shape
        from fsdp_turbo.fsdp_turbo_config import EPPlanConfig as TurboEPPlanConfig

        raw = ep_plan.model_dump() if hasattr(ep_plan, "model_dump") else dict(ep_plan)
        raw["moonep_config"] = turbo_moon_cfg
        if dataclasses.is_dataclass(TurboEPPlanConfig):
            valid = {f.name for f in dataclasses.fields(TurboEPPlanConfig)}
            raw = {k: v for k, v in raw.items() if k in valid}
        dispatch_plan = TurboEPPlanConfig(**raw)

        cp_size = (
            max(1, int(getattr(self.config, "ulysses_parallel_size", 1)))
            * max(1, int(getattr(self.config, "ring_attention_size", 1)))
            * max(1, int(getattr(self.config, "kvallgather_parallel_size", 1)))
        )
        fill_moonep_static_shape(
            dispatch_plan,
            model,
            batch_size=getattr(self.training_config, "micro_batch_size", None),
            max_seq_length=self.max_seq_length,
            ulysses_size=cp_size,
        )
        if ep_plan.moonep_config is not None:
            ep_plan.moonep_config.tokens_per_rank = dispatch_plan.moonep_config.tokens_per_rank
            ep_plan.moonep_config.top_k = dispatch_plan.moonep_config.top_k
        return dispatch_plan

    @staticmethod
    def _register_moonep_lifecycle(model) -> None:
        runtime = getattr(model, "_moonep_runtime", None)
        if runtime is None:
            return
        hooks = getattr(model, "_cleanup_hooks", None)
        if hooks is None:
            hooks = []
            object.__setattr__(model, "_cleanup_hooks", hooks)

        def _close_runtime(rt=runtime):
            if not getattr(rt, "closed", False):
                rt.close()

        hooks.append(_close_runtime)

        if not getattr(runtime, "fsdp_owned_weights", False) and callable(getattr(runtime, "projections", None)):
            preserve = getattr(model, "_preserve_on_to_empty", None)
            if preserve is None:
                preserve = []
                object.__setattr__(model, "_preserve_on_to_empty", preserve)
            preserve.append(
                lambda rt=runtime: [p.parameter for p in rt.projections() if getattr(p, "parameter", None) is not None]
            )

    def apply_ep_modules(self, model):
        ep_plan = self.config.ep_plan
        is_moonep = ep_plan.dispatcher == "moonep"
        efsdp_size = self.parallel_state.expert_fully_shard_parallel_size
        moonep_efsdp = is_moonep and efsdp_size > 1

        if not ep_plan.apply_efsdp_modules and (not is_moonep or moonep_efsdp):
            ep_plan.apply_efsdp_modules = list(ep_plan.apply_modules)
        if ep_plan.gradient_divide_factor is None:
            ep_plan.gradient_divide_factor = float(torch.distributed.get_world_size())
            if not is_moonep and not hasattr(FSDPModule, "set_gradient_divide_factor"):
                # The legacy setter scales only reduce-scatter; EDP still averages.
                ep_plan.gradient_divide_factor /= self.parallel_state.expert_data_parallel_size

        if self.config.expert_parallel_size > 1 and ep_plan.apply_modules:
            if is_moonep:
                dispatch_plan = self._build_moonep_dispatch_plan(model, ep_plan)
                edp_mesh = self.parallel_state.get_device_mesh("edp")
            else:
                dispatch_plan = ep_plan
                edp_mesh = None

            from fsdp_turbo.distributed.expert_parallel.expert_parallel import expert_parallelize_modules
            from fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel import expert_fully_shard_modules

            model = expert_parallelize_modules(
                model,
                self.parallel_state.get_ep_device_mesh(),
                dispatch_plan,
                edp_mesh=edp_mesh,
            )
            if is_moonep:
                self._register_moonep_lifecycle(model)

            if not is_moonep or moonep_efsdp:
                model = expert_fully_shard_modules(
                    model,
                    self.parallel_state.get_ehsdp_device_mesh(),
                    ep_plan,
                    self.config.fsdp_plan,
                )
                # Remove modules already handled by efsdp from the standard FSDP plan to prevent duplicate fully_shard errors
                self.config.fsdp_plan.apply_modules = [
                    x for x in self.config.fsdp_plan.apply_modules if x not in ep_plan.apply_efsdp_modules
                ]
            else:
                # MoonEP with efsdp=1 owns symmetric VMM expert weights; keep ancestor FSDP units off them.
                self.config.fsdp_plan.apply_modules = [
                    x for x in self.config.fsdp_plan.apply_modules if x not in ep_plan.apply_modules
                ]
                for pattern in ep_plan.apply_modules:
                    if pattern not in self.config.fsdp_plan.ignored_modules:
                        self.config.fsdp_plan.ignored_modules.append(pattern)
        return model

    def apply_vp_modules(self, model):
        """Apply the vocabulary parallel plan before ordinary FSDP."""
        vp_plan = self.config.vp_plan
        if vp_plan is None:
            return model

        from fsdp_turbo.distributed.vocab_parallel import (
            host_vocab_row_grads, vocab_fully_shard_modules, vocab_parallelize_modules,
        )
        from fsdp_turbo.fsdp_turbo_config import VPPlanConfig
        from fsdp_turbo.training.clip_grads import clip_grad_norm

        divisor = float(self.config.world_size)
        if not vp_plan.host_by_cpu and not hasattr(FSDPModule, "set_gradient_divide_factor"):
            # The legacy setter scales only reduce-scatter; VDP still averages.
            divisor /= self.parallel_state.get_vdp_group_size()
        plan = VPPlanConfig(
            **vp_plan.model_dump(), gradient_divide_factor=divisor,
            apply_vfsdp_modules=vp_plan.apply_modules,
        )
        vp_mesh = self.parallel_state.get_vp_device_mesh()
        model = vocab_parallelize_modules(model, vp_mesh, plan)
        fsdp_plan = self.config.fsdp_plan
        vocab_fully_shard_modules(model, self.parallel_state.vocab_device_mesh["vdp", "vfsdp"], plan, fsdp_plan)
        for pattern in plan.apply_modules:
            if pattern not in fsdp_plan.ignored_modules:
                fsdp_plan.ignored_modules.append(pattern)

        model._distributed_clip_grad_norm = clip_grad_norm
        if plan.host_by_cpu:
            model._get_sparse_row_grads = host_vocab_row_grads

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
            mesh = self.parallel_state.get_or_create_vocab_mesh()
            module.shard_(mesh["vp"])
            # Training fixes V-FSDP at one, so VDP covers all replicas of this shard.
            module.wire_replica_mesh(mesh["vdp"])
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

    def __call__(self, model):
        # Apply configuration-based parallel strategies
        # Feature wrappers are already installed; bind CP before parallel wrapping.
        # Order matters: CP -> TP -> EP -> VP -> FSDP -> Prefetch

        model = self.apply_cp_modules(model=model)

        model = self.apply_tp_modules(model=model)
        model = self.apply_ep_modules(model=model)
        model = self.prepare_host_engram_tables(model=model)
        model = self.apply_vp_modules(model=model)
        model = self.apply_fsdp_modules(model=model, training_config=self.training_config)
        model = self.set_modules_to_prefetch(model=model)
        return model
