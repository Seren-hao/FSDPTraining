# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2024 the LlamaFactory team.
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

from bisect import bisect_right

from fsdp_training.data.datasets.lf.func_utils.log import get_logger
from fsdp_training.data.datasets.lf.func_utils.convert import Role
from fsdp_training.data.datasets.lf.func_utils.template import Template

logger = get_logger(__name__)


class LongCatTemplate(Template):
    def _encode(self, tokenizer, messages, system, tools):
        """Tokenize the complete conversation and split it at message end offsets."""
        if not tokenizer.is_fast:
            raise ValueError("LongCat SFT requires a fast tokenizer for token offsets.")
        if not messages:
            return []

        formatters = {
            Role.USER: self.format_user,
            Role.ASSISTANT: self.format_assistant,
            Role.TOOL_CALL: self.format_assistant,
            Role.OBSERVATION: self.format_observation,
            Role.TOOL_RESPONSE: self.format_observation,
        }
        texts = []
        for message in messages:
            role = message["role"]
            if role not in formatters:
                raise NotImplementedError(f"Unsupported LongCat role: {role}")
            texts.append("".join(formatters[role].apply(content=message["content"])))

        system = system or self.default_system
        if system:
            texts[0] = "".join(self.format_system.apply(content=system)) + texts[0]
        encoded = tokenizer("".join(texts), add_special_tokens=False, return_offsets_mapping=True)
        offsets = [end for _, end in encoded["offset_mapping"]]
        result = []
        previous_end = character_end = 0
        for text in texts:
            character_end += len(text)
            token_end = bisect_right(offsets, character_end)
            result.append(encoded["input_ids"][previous_end:token_end])
            previous_end = token_end

        return result
