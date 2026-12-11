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

"""Bind Training's data registry to Turbo's shared multimodal collator."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

from fsdp_training.utils.import_utils import require_fsdp_turbo
from fsdp_training.utils.register import collator_register

if TYPE_CHECKING:
    import torch
    from fsdp_training.params.data_args import DataSetArguments


@collator_register.register("step5")
class DataCollatorForStep5:
    """Adapt raw conversations to the existing processor/collator contract."""

    def __init__(self, dataset_param: DataSetArguments, model: torch.nn.Module, **kwargs) -> None:
        require_fsdp_turbo("the Step5 data collator (collator_id=step5)")
        from fsdp_turbo.training.dataloader import _MultimodalCollator, _render_multimodal_record

        self.processor = model.processor
        self._render_record = _render_multimodal_record
        self.image_column = dataset_param.attr.images or "images"
        self.messages_column = dataset_param.attr.messages or "messages"
        self.collator = _MultimodalCollator(
            self.processor,
            self.image_column,
            max_seq_length=dataset_param.basic_parameters.cutoff_len,
        )

    def __call__(self, features: list[Mapping[str, object]]) -> dict[str, torch.Tensor]:
        """Render raw records and delegate image handling and loss masks."""
        records = []
        for feature in features:
            images = feature.get(self.image_column)
            if feature.get("text") is not None:
                if isinstance(images, str):
                    images = json.loads(images)
                records.append({"text": feature["text"], self.image_column: images or []})
            else:
                records.append(
                    self._render_record(feature[self.messages_column], images, self.processor, self.image_column)
                )
        return dict(self.collator(records))
