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

"""Register the Turbo FLUX.3 training model with FSDPTraining."""

import json
from pathlib import Path

import torch.distributed as dist

from fsdp_turbo.models.flux.flux3_image_klein import Flux3ForTraining as TurboFlux3ForTraining
from fsdp_training.distributed.parallel_state import get_parallel_state
from fsdp_training.models.base_model import BaseModel, WeightInitMixin
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.register import model_register


@model_register.register("flux3_image_klein")
class Flux3ForTraining(WeightInitMixin, TurboFlux3ForTraining, BaseModel):
    """Use Turbo's FLUX.3 computation with Training's checkpoint loader."""

    @classmethod
    def _from_config(cls, config: ModelArguments) -> "Flux3ForTraining":
        """Read the diffusers transformer config and build the module tree.

        Training-objective switches come from the ``model`` section of the training
        YAML: they are extra fields on ``ModelArguments``, so a missing key keeps the
        default of FSDPTurbo's ``Flux3ForTraining``.
        """
        model_config = json.loads((Path(config.model_name_or_path) / "config.json").read_text(encoding="utf-8"))
        model_config = {key: value for key, value in model_config.items() if not key.startswith("_")}
        state = get_parallel_state() if dist.is_initialized() else None
        return cls(
            **model_config,
            attn_implementation=config.attn_implementation,
            loss_replay_seed=getattr(config, "loss_replay_seed", None),
            loss_replay_data_parallel_rank=state.get_dp_rank() if state else 0,
            loss_replay_data_parallel_size=state.get_dp_group_size() if state else 1,
            num_sigma_steps=getattr(config, "num_sigma_steps", 16),
            enable_bsmntw_weight=getattr(config, "enable_bsmntw_weight", False),
            enable_deterministic_timestep=getattr(config, "enable_deterministic_timestep", False),
            enable_loss_replay_debug=getattr(config, "enable_loss_replay_debug", False),
        )

    @classmethod
    def from_pretrained(cls, config: ModelArguments) -> "Flux3ForTraining":
        """Construct the model; Training's HF checkpointer loads the weights."""
        return cls._from_config(config)
