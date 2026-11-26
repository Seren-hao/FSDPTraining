# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Dict, Optional, Tuple

import torch
from transformers import AutoConfig

from fsdp_training.checkpoint.convert import WeightTransformPipeline
from fsdp_training.checkpoint.convert import merge_moe_expert_weights, split_moe_expert_weights
from fsdp_training.utils.register import ckpt_register


@ckpt_register.register("qwen3_5_moe")
class Qwen35WeightTransformPipeline(WeightTransformPipeline):
    """Weight transform pipeline for Qwen3.5.
    """
    def __init__(
        self,
        hf_dir: str,
        mtp_num_layers: Optional[int] = None,
    ) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
        text_config = getattr(config, "text_config", config)
        self.expert_weight_patterns = [
            r"model\.language_model\.layers\.\d+\.mlp\.experts\.gate_up_proj",
            r"model\.language_model\.layers\.\d+\.mlp\.experts\.down_proj",
            r"mtp\.layers\.\d+\.mlp\.experts\.gate_up_proj",
            r"mtp\.layers\.\d+\.mlp\.experts\.down_proj",
        ]
        self._buffered_weights: Dict[str, torch.Tensor] = {}

        num_experts = getattr(text_config, "num_experts", 0)
        mtp_num_hidden_layers = getattr(text_config, "mtp_num_hidden_layers", 0)
        if mtp_num_layers is not None:
            mtp_num_hidden_layers = min(mtp_num_hidden_layers, mtp_num_layers)
        for layer in range(mtp_num_hidden_layers if num_experts > 0 else 0):
            weight_path = f"mtp.layers.{layer}.mlp.experts"
            gate_up_hf_keys = tuple(
                f"{weight_path}.{expert}.{projection}.weight"
                for expert in range(num_experts)
                for projection in ("gate_proj", "up_proj")
            )
            down_hf_keys = tuple(
                f"{weight_path}.{expert}.down_proj.weight"
                for expert in range(num_experts)
            )
            self.hf_to_dcp_mapping[gate_up_hf_keys] = f"{weight_path}.gate_up_proj"
            self.hf_to_dcp_mapping[down_hf_keys] = f"{weight_path}.down_proj"

        self.dcp_to_hf_mapping = {
            dcp_key: hf_keys
            for hf_keys, dcp_key in self.hf_to_dcp_mapping.items()
        }

    def hf_to_dcp(
        self, key: str, tensor: torch.Tensor
    ) -> Optional[Tuple[str, torch.Tensor]]:
        """Convert a Huggingface weight to DCP format.

        Shape symbols:
            e: Expert index.
            E: Number of experts.
            H: Hidden size.
            I: Intermediate size.
        """
        # Merge per-expert MTP weights:
        # experts.{e}.{gate,up}_proj.weight [I, H] -> experts.gate_up_proj [E, H, 2I]
        # experts.{e}.down_proj.weight [H, I] -> experts.down_proj [E, I, H]
        for hf_keys, dcp_key in self.hf_to_dcp_mapping.items():
            if key not in hf_keys:
                continue
            self._buffered_weights[key] = tensor
            return merge_moe_expert_weights(
                state_dict=self._buffered_weights,
                hf_keys=hf_keys,
                dcp_key=dcp_key,
            )

        # NOTE: Permute fused MoE weights:
        # Since `permute` is currently implemented on the operator side,
        # it will not be performed here; a better implementation approach will be introduced later.
        # experts.gate_up_proj [E, 2I, H] -> [E, H, 2I]
        # experts.down_proj [E, H, I] -> [E, I, H]
        # tensor = permute_moe_expert(key, tensor, self.expert_weight_patterns)
        return key, tensor

    @staticmethod
    def _to_full(tensor: torch.Tensor) -> torch.Tensor:
        from torch.distributed.tensor import DTensor
        return tensor.full_tensor().cpu() if isinstance(tensor, DTensor) else tensor

    def dcp_to_hf(
        self, key: str, tensor: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Convert a DCP weight to Huggingface format.

        Shape symbols:
            e: Expert index.
            E: Number of experts.
            H: Hidden size.
            I: Intermediate size.
        """
        # Split merged MTP weights:
        # experts.gate_up_proj [E, H, 2I] -> experts.{e}.{gate,up}_proj.weight [I, H]
        # experts.down_proj [E, I, H] -> experts.{e}.down_proj.weight [H, I]
        hf_keys = self.dcp_to_hf_mapping.get(key)
        if hf_keys is not None:
            # Gather before unbinding the sharded expert dimension.
            return split_moe_expert_weights(
                tensor=self._to_full(tensor),
                hf_keys=hf_keys,
                dcp_key=key,
            )

        # NOTE: Permute fused MoE weights:
        # Since `permute` is currently implemented on the operator side,
        # it will not be performed here; a better implementation approach will be introduced later.
        # experts.gate_up_proj [E, H, 2I] -> [E, 2I, H]
        # experts.down_proj [E, I, H] -> [E, H, I]
        # tensor = permute_moe_expert(key, tensor, self.expert_weight_patterns)
        return {key: tensor}
