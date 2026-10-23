from fsdp_training.utils.register import model_register
from fsdp_turbo.models.qwen import (
    Qwen3_5MoeForConditionalGeneration as TurboQwen3_5MoeForConditionalGeneration,
)


@model_register.register("qwen3_5_moe")
class Qwen3_5MoeForConditionalGeneration(TurboQwen3_5MoeForConditionalGeneration):
    pass


__all__ = ["Qwen3_5MoeForConditionalGeneration"]
