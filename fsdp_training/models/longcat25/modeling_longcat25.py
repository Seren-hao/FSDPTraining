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


"""Register LongCat-2.5 with the native training model lifecycle."""

from copy import deepcopy
from os import PathLike

from fsdp_training.log import get_logger, print_rank
from fsdp_training.models.base_model import BaseModel
from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.import_utils import require_fsdp_turbo
from fsdp_training.utils.register import model_register

require_fsdp_turbo("LongCat 2.5 model (model.model_id=longcat25)")
from fsdp_turbo.models.longcat.longcat25 import (
    LongCatConfig,
    LongCatForCausalLM as TurboLongCatForCausalLM,
)


logger = get_logger(__name__)


@model_register.register("longcat25")
class LongCat25ForConditionalGeneration(TurboLongCatForCausalLM, BaseModel):
    """Construct the architecture before Training initializes or restores its weights."""

    @staticmethod
    def overwrite_transformer_config(
        transformer_config: LongCatConfig,
        model_args: ModelArguments,
        feature_args: FeatureArguments,
    ) -> LongCatConfig:
        """Preserve the model configuration and synchronize checkpoint metadata."""
        # MTP is currently not supported
        config = deepcopy(transformer_config)
        if config.mtp_num_layers:
            print_rank(
                logger.warning,
                "LongCat 2.5 training does not yet support MTP. "
                f"Setting mtp_num_layers from {config.mtp_num_layers} to 0.",
            )
            config.mtp_num_layers = 0
        model_args.mtp_num_layers = 0
        return config

    @classmethod
    def _from_config(cls, config: LongCatConfig | ModelArguments, **kwargs) -> "LongCat25ForConditionalGeneration":
        """Build the architecture before Training initializes or restores its parameters."""
        if isinstance(config, ModelArguments):
            model_args = config
            config = cls.config_class.from_pretrained(model_args.model_name_or_path)
            config = cls.overwrite_transformer_config(config, model_args, None)
        return cls(config)

    @classmethod
    def from_pretrained(cls, source, *, config=None, **kwargs) -> "LongCat25ForConditionalGeneration":
        """Build the native model for Training's training.load checkpoint lifecycle."""
        if config is None and isinstance(source, (str, PathLike)):
            config = cls.config_class.from_pretrained(source)
        return cls._from_config(source if config is None else config)


__all__ = ["LongCat25ForConditionalGeneration"]
