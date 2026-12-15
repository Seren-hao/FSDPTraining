# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.

"""Register the Turbo Qwen3.5 model and adapt Training's configuration."""

from copy import deepcopy

from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

from fsdp_turbo.models import Qwen3_5MoeForConditionalGeneration as TurboQwen3_5MoeForConditionalGeneration

from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.device import IS_NPU_AVAILABLE
from fsdp_training.utils.register import model_register


@model_register.register("qwen3_5_moe")
class Qwen3_5MoeForConditionalGeneration(TurboQwen3_5MoeForConditionalGeneration):
    """Keep the Training model ID while inheriting Turbo's complete computation."""

    supports_weight_grad_tiling = True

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
        text.use_grouped_expert_matmul = getattr(model_args, "use_grouped_expert_matmul", False)
        if not IS_NPU_AVAILABLE and "ascendc" in (text.gdn_implementation, text.causal_conv1d_implementation):
            raise ValueError("Qwen3.5 AscendC computation requires an NPU.")
        text.router_aux_loss_coef = feature_args.loss_cfg.router_aux_loss_coef
        return config


__all__ = ["Qwen3_5MoeForConditionalGeneration"]
