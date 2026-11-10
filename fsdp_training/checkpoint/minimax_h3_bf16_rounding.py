"""Opt in to BF16 rounding of MiniMax-H3 checkpoint weights."""

import torch

from fsdp_training.checkpoint.convert import WeightTransformPipeline


class MiniMaxH3BF16WeightRounding(WeightTransformPipeline):
    """Round floating weights through BF16 and preserve checkpoint keys."""

    def __init__(self, hf_dir=None, mtp_num_layers=None):
        super().__init__()

    def hf_to_dcp(self, key, tensor):
        if tensor.is_floating_point():
            tensor = tensor.to(torch.bfloat16).to(torch.float32)
        return key, tensor

    def dcp_to_hf(self, key, tensor):
        return {key: tensor}
