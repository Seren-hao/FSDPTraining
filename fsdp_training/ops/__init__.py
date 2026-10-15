import logging

import torch

from fsdp_training.log import print_rank
from .flash_attn.flash_attn import apply_transformers_attention_patch
from .fully_shard.fully_shard import apply_fully_shard_patch


logger = logging.getLogger(__name__)

# TODO(FSDPTurbo): The retained Qwen3.5 GDN/FlashAttention/FSDP patches are a
# bootstrap implementation only. Resolve equivalent operators from FSDPTurbo's
# op registry first, and keep local kernels solely as an explicit fallback.


def apply_ops_patch():
    apply_transformers_attention_patch()
    print_rank(logger.info, "✅ fsdp_training ops patch applied.")

    # apply modify fully_shard patch
    apply_fully_shard_patch()
    print_rank(logger.info, "✅ MindSpeed-MM fully_shard patch applied.")
