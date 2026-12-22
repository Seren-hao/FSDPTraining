# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.

"""Register the Turbo Qwen3.5 model and adapt Training's configuration."""

from copy import deepcopy
from dataclasses import replace

from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

from fsdp_turbo.models import Qwen3_5MoeForConditionalGeneration as TurboQwen3_5MoeForConditionalGeneration

from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.device import IS_NPU_AVAILABLE
from fsdp_training.utils.import_utils import require_fsdp_turbo
from fsdp_training.utils.register import model_register


def _configure_gdn_backend(implementation: str) -> None:
    """Apply the Training GDN choice without replacing unrelated Turbo operator settings."""
    require_fsdp_turbo("Qwen3.5-MoE GDN backend selection")
    try:
        from fsdp_turbo.ops.config import OpsConfig
        from fsdp_turbo.ops.registry import get_ops_backend_config, set_ops_backend_config
    except ImportError as error:
        raise ImportError(
            "Qwen3.5-MoE requires FSDPTurbo with get_ops_backend_config and OpsConfig.chunk_gated_delta_rule."
        ) from error

    ops = get_ops_backend_config() or OpsConfig()
    backend = None if implementation == "auto" else implementation
    set_ops_backend_config(replace(ops, chunk_gated_delta_rule=backend))


@model_register.register("qwen3_5_moe")
class Qwen3_5MoeForConditionalGeneration(TurboQwen3_5MoeForConditionalGeneration):
    """Keep the Training model ID while inheriting Turbo's complete computation."""

    supports_weight_grad_tiling = True

    def __init__(self, config: Qwen3_5MoeConfig) -> None:
        """Apply the Training GDN selection once, after successful model construction."""
        super().__init__(config)
        implementation = getattr(config.text_config, "gdn_implementation", None)
        if implementation is not None:
            _configure_gdn_backend(implementation)

    @staticmethod
    def overwrite_transformer_config(
        transformer_config: Qwen3_5MoeConfig,
        model_args: ModelArguments,
        feature_args: FeatureArguments,
    ) -> Qwen3_5MoeConfig:
        """Map Training compute choices to the Turbo model configuration."""
        config = deepcopy(transformer_config)
        text = config.text_config
        for name, fused_flag in (
            ("gdn_implementation", "use_fused_gdn"),
            ("causal_conv1d_implementation", "use_fused_causal_conv1d"),
        ):
            implementation = getattr(model_args, name, None)
            if implementation is None:
                implementation = "auto" if getattr(model_args, fused_flag, False) else "eager"
            if not isinstance(implementation, str) or implementation.strip().lower() not in ("auto", "eager", "ascendc"):
                raise ValueError(f"{name} must be one of: auto, eager, ascendc.")
            setattr(text, name, implementation.strip().lower())
        mode = getattr(model_args, "gdn_qk_l2norm_mode", "fused")
        if not isinstance(mode, str) or mode.strip().lower() not in ("fused", "external"):
            raise ValueError("gdn_qk_l2norm_mode must be one of: fused, external.")
        text.gdn_qk_l2norm_mode = mode.strip().lower()
        if text.gdn_qk_l2norm_mode == "external" and text.gdn_implementation != "ascendc":
            raise ValueError("gdn_qk_l2norm_mode=external requires gdn_implementation=ascendc.")
        text.use_grouped_expert_matmul = getattr(model_args, "use_grouped_expert_matmul", False)
        if not IS_NPU_AVAILABLE and "ascendc" in (text.gdn_implementation, text.causal_conv1d_implementation):
            raise ValueError("Qwen3.5 AscendC computation requires an NPU.")
        text.router_aux_loss_coef = feature_args.loss_cfg.router_aux_loss_coef
        return config


__all__ = ["Qwen3_5MoeForConditionalGeneration"]
