# Copyright 2026 Huawei Technologies Co., Ltd.
#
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


"""Step5 weight transforms for the shared checkpoint pipeline."""

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from fsdp_training.checkpoint.convert import (
    WeightTransformPipeline,
    merge_stacked_moe_expert_weights,
    split_stacked_moe_expert_weights,
)
from fsdp_training.checkpoint.quant_utils import is_quantized_tensor
from fsdp_training.utils.import_utils import require_fsdp_turbo
from fsdp_training.utils.register import ckpt_register


_HF_EXPERT = re.compile(r"(model\.layers\.\d+\.moe)\.(gate_proj|up_proj|down_proj)\.weight")
_DCP_EXPERT = re.compile(r"(model\.layers\.\d+\.moe)\.experts\.(gate_up_proj|down_proj)")


@ckpt_register.register("step5")
class Step5WeightTransformPipeline(WeightTransformPipeline):
    """Map released Step5 expert banks to fused NK training storage."""

    def __init__(self, hf_dir: str, mtp_num_layers: Optional[int] = None) -> None:
        require_fsdp_turbo("Step5 checkpoint conversion")
        from fsdp_turbo.models.step.step5 import Step5VLConfig

        super().__init__()
        config = Step5VLConfig.from_pretrained(hf_dir)
        text = config.text_config
        self.experts = text.moe_num_experts
        self.intermediate = text.moe_intermediate_size
        self.hidden = text.hidden_size
        self._buffered_experts: Dict[str, torch.Tensor] = {}

    def prepare_hf_export(self, model_assets_dir: Path) -> None:
        """Register the Step5 configuration for the shared HF asset exporter."""
        require_fsdp_turbo("Step5 checkpoint export")
        from transformers import AutoConfig

        from fsdp_turbo.models.step.step5 import Step5VLConfig

        AutoConfig.register(Step5VLConfig.model_type, Step5VLConfig, exist_ok=True)

    def _expert_weight_layout(self, prefix: str, projection: str) -> Tuple[Tuple[str, ...], Tuple[int, int, int]]:
        if projection == "down_proj":
            return (f"{prefix}.down_proj.weight",), (self.experts, self.hidden, self.intermediate)
        return (
            (f"{prefix}.gate_proj.weight", f"{prefix}.up_proj.weight"),
            (self.experts, self.intermediate, self.hidden),
        )

    def hf_to_dcp(self, key: str, tensor: torch.Tensor) -> Optional[Tuple[str, torch.Tensor]]:
        """Map released HF expert banks to fused training weights."""
        if is_quantized_tensor(key, tensor):
            raise ValueError(f"Step5 checkpoint tensor {key} is quantized. Load a BF16 HF checkpoint instead.")
        match = _HF_EXPERT.fullmatch(key)
        if match is None:
            return key, tensor
        prefix, projection = match.groups()
        target = f"{prefix}.experts.{'down_proj' if projection == 'down_proj' else 'gate_up_proj'}"
        hf_keys, stacked_shape = self._expert_weight_layout(prefix, projection)
        return merge_stacked_moe_expert_weights(
            key, tensor, hf_keys=hf_keys, dcp_key=target, stacked_shape=stacked_shape,
            buffered_weights=self._buffered_experts,
        )

    def dcp_to_hf(self, key: str, tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Restore the released stacked expert bank names and layout."""
        match = _DCP_EXPERT.fullmatch(key)
        if match is None:
            return {key: tensor}
        prefix, projection = match.groups()
        hf_keys, stacked_shape = self._expert_weight_layout(prefix, projection)
        return split_stacked_moe_expert_weights(key, tensor, hf_keys=hf_keys, stacked_shape=stacked_shape)
