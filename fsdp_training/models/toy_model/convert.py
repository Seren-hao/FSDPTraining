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

from typing import Dict, Tuple

import torch

from fsdp_training.checkpoint.convert import WeightTransformPipeline
from fsdp_training.utils.register import ckpt_register


@ckpt_register.register("toy_model")
class ToyModelWeightTransformPipeline(WeightTransformPipeline):
    """Example converter with identical HF and DCP weight names and layouts.

    Both directions return the original tensor without renaming, reshaping,
    transposing, splitting, or merging weights. Shape, stride, dtype, and
    device are preserved by this pipeline.
    """

    def __init__(self, hf_dir: str, **kwargs) -> None:
        # Accept the common converter arguments; no model configuration is needed.
        super().__init__(**kwargs)

    def hf_to_dcp(
        self, key: str, tensor: torch.Tensor, **kwargs
    ) -> Tuple[str, torch.Tensor]:
        """Map one HF weight to the same DCP key and tensor."""
        return key, tensor

    def dcp_to_hf(
        self, key: str, tensor: torch.Tensor, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Map one DCP weight to the same HF key and tensor."""
        return {key: tensor}
