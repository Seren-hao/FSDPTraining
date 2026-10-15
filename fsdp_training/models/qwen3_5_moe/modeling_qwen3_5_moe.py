from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForConditionalGeneration as HFQwen3_5MoeForConditionalGeneration,
)
from fsdp_training.utils.register import model_register


@model_register.register("qwen3_5_moe")
class Qwen3_5MoeForConditionalGeneration(HFQwen3_5MoeForConditionalGeneration):
    pass


__all__ = ["Qwen3_5MoeForConditionalGeneration"]
