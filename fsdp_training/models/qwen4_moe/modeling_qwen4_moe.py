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

from copy import deepcopy

from fsdp_turbo.models.qwen.qwen4_moe import Qwen4MoeForConditionalGeneration as TurboQwen4Moe
from fsdp_training.utils.register import model_register


@model_register.register("qwen4_moe")
class Qwen4MoeForConditionalGeneration(TurboQwen4Moe):
    @staticmethod
    def overwrite_transformer_config(config, model_args, feature_args):
        config = deepcopy(config)
        for name, backend in (
            ("gdn_implementation", "ascendc"), ("causal_conv1d_implementation", "ascendc"),
            ("qsa_implementation", "flash_attention_2"),
        ):
            choice = getattr(model_args, name, "eager")
            if choice not in ("eager", backend):
                raise ValueError(f"{name} must be eager or {backend}")
            setattr(config.text_config, name, choice)
        if feature_args.enable_chunk_loss and feature_args.loss_cfg.loss_type == "raw":
            raise ValueError("Chunk loss requires the training loss callback; set loss_type=default")
        return config
