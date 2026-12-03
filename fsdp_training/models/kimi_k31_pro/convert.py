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

"""Register the Kimi K3.1 Pro checkpoint weight transform."""

import torch
from torch.distributed.tensor import DTensor

from fsdp_training.checkpoint.convert import (
    WeightTransformPipeline,
    merge_moe_expert_weights,
    split_moe_expert_weights,
)
from fsdp_training.utils.register import ckpt_register


@ckpt_register.register("kimi_k31_pro")
class KimiK31ProWeightTransformPipeline(WeightTransformPipeline):
    """Buffer complete CPU expert groups before emitting packed parameters."""

    def __init__(self, hf_dir: str, mtp_num_layers: int | None = None) -> None:
        from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig

        super().__init__()
        config = KimiK31ProConfig.from_pretrained(hf_dir).text_config
        self._buffered_weights: dict[str, torch.Tensor] = {}
        self._source_groups: dict[str, tuple[tuple[str, ...], str]] = {}
        for layer in range(config.num_hidden_layers):
            if config.num_experts is None or layer < config.first_k_dense_replace or layer % config.moe_layer_freq:
                continue
            prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts"
            gate_keys = tuple(
                f"{prefix}.{expert}.{projection}.weight"
                for expert in range(config.num_experts)
                for projection in ("w1", "w3")
            )
            down_keys = tuple(f"{prefix}.{expert}.w2.weight" for expert in range(config.num_experts))
            for keys, target in ((gate_keys, f"{prefix}.gate_up_proj"), (down_keys, f"{prefix}.down_proj")):
                self.hf_to_dcp_mapping[keys] = target
                self.dcp_to_hf_mapping[target] = keys
                for key in keys:
                    self._source_groups[key] = keys, target

    def hf_to_dcp(self, key: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor] | None:
        """Pack complete w1/w3 or w2 groups; leave missing groups for strict loading."""
        group = self._source_groups.get(key)
        if group is None:
            return key, tensor
        keys, target = group
        self._buffered_weights[key] = tensor
        return merge_moe_expert_weights(
            self._buffered_weights, keys, target,
            hf_gate_proj_suffix="w1.weight", hf_up_proj_suffix="w3.weight",
        )

    def dcp_to_hf(self, key: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """Keep already external weights, or split internal packed expert weights."""
        keys = self.dcp_to_hf_mapping.get(key)
        if keys is None:
            return {key: tensor}
        if isinstance(tensor, DTensor):
            tensor = tensor.full_tensor().cpu()
        return split_moe_expert_weights(
            tensor, keys, key, hf_gate_proj_suffix="w1.weight", hf_up_proj_suffix="w3.weight",
        )
