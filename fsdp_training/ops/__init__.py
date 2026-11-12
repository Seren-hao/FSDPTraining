import logging

import torch

from fsdp_training import envs
from fsdp_training.log import print_rank
from .flash_attn.flash_attn import apply_transformers_attention_patch
from .fully_shard.fully_shard import apply_fully_shard_patch


logger = logging.getLogger(__name__)


def apply_ops_patch():
    apply_transformers_attention_patch()
    print_rank(logger.info, "✅ fsdp_training ops patch applied.")

    if envs.get("MM_FSDP_BACKEND") == "pytorch":
        print_rank(logger.info, "Using PyTorch native FSDP2.")
        return

    apply_fully_shard_patch()
    print_rank(logger.info, "✅ MindSpeed-MM fully_shard patch applied.")
