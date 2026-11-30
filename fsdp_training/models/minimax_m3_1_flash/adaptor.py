# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Register the Turbo MiniMax-M3.1-Flash model with FSDPTraining."""

from transformers import AutoConfig, AutoModelForImageTextToText

from fsdp_turbo.models.minimax.minimax_m3_1_flash import (
    MiniMaxM31FlashSparseForConditionalGeneration as TurboMiniMaxM31FlashSparseForConditionalGeneration,
    MiniMaxM31FlashTextConfig,
    MiniMaxM31FlashVisionConfig,
    register_minimax_m3_1_flash,
)
from fsdp_turbo.models.minimax.minimax_m3_1_flash.configuration_minimax_m3_1_flash import (
    LegacyMiniMaxM3VLConfig,
)

from fsdp_training.utils.register import model_register

# Registers the configs, modeling classes and the MSA attention with Transformers.
register_minimax_m3_1_flash()


class _LegacyMiniMaxTrainingConfig(LegacyMiniMaxM3VLConfig):
    """Build typed sub-configs before Transformers propagates attention settings."""

    def __init__(self, vision_config=None, text_config=None, **kwargs):
        if isinstance(vision_config, dict):
            vision_config = MiniMaxM31FlashVisionConfig(
                **{key: value for key, value in vision_config.items() if key != "model_type"}
            )
        if isinstance(text_config, dict):
            text_config = MiniMaxM31FlashTextConfig(
                **{key: value for key, value in text_config.items() if key != "model_type"}
            )
        super().__init__(vision_config=vision_config, text_config=text_config, **kwargs)


class _LegacyMiniMaxTrainingModel(TurboMiniMaxM31FlashSparseForConditionalGeneration):
    """Use the same Turbo model when Transformers loads the legacy alias."""

    config_class = _LegacyMiniMaxTrainingConfig


AutoConfig.register(_LegacyMiniMaxTrainingConfig.model_type, _LegacyMiniMaxTrainingConfig, exist_ok=True)
AutoModelForImageTextToText.register(_LegacyMiniMaxTrainingConfig, _LegacyMiniMaxTrainingModel, exist_ok=True)


@model_register.register("minimax_m3_1_flash")
class MiniMaxM31FlashSparseForConditionalGeneration(
    TurboMiniMaxM31FlashSparseForConditionalGeneration
):
    """Keep Training construction while inheriting all Turbo computation."""


__all__ = ["MiniMaxM31FlashSparseForConditionalGeneration"]
