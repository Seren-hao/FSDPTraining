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

from fsdp_training.data.datasets.lf.func_utils.formatters import EmptyFormatter, StringFormatter
from fsdp_training.data.datasets.lf.registery.plugins import get_mm_plugin
from fsdp_training.data.datasets.lf.func_utils.template import (
    tools_slot,
    ReasoningTemplate,
    RegisterParams,
    _register_template,
)
from fsdp_training.data.datasets.lf.registery.helpers import LongCatTemplate


_register_template(
    name="qwen2vl",
    params=RegisterParams(
        format_user=StringFormatter(
            slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(
            slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=["<|im_start|>tool\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        default_system="You are a helpful assistant.",
        stop_words=["<|im_end|>"],
        replace_eos=True),
    mm_plugin=get_mm_plugin(name="qwen2_vl", image_token="<|image_pad|>", video_token="<|video_pad|>")
)


# copied from qwen template
_register_template(
    name="qwen3_vl",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=["<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"]
        ),
        stop_words=["<|im_end|>"],
        replace_eos=True,
        tool_prompt=StringFormatter(slots=[tools_slot])
    ),
    mm_plugin=get_mm_plugin(name="qwen3_vl", image_token="<|image_pad|>", video_token="<|video_pad|>"),
    template_class=ReasoningTemplate,
)

# copied from qwen template
_register_template(
    name="qwen3_vl_nothink",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=["<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"]
        ),
        stop_words=["<|im_end|>"],
        replace_eos=True,
        tool_prompt=StringFormatter(slots=[tools_slot])
    ),
    mm_plugin=get_mm_plugin(name="qwen3_vl", image_token="<|image_pad|>", video_token="<|video_pad|>"),
)


# Qwen4 direct-answer SFT. Keep the inter-turn newline on the prompt side.
_register_template(
    name="qwen4_vl_nothink",
    params=RegisterParams(
        format_prefix=EmptyFormatter(slots=["<|im_start|>system\nReasoning effort is set to off.<|im_end|>"]),
        format_system=StringFormatter(slots=["\n<|im_start|>system\n{{content}}<|im_end|>"]),
        format_user=StringFormatter(slots=[
            "\n<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        ]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>"]),
        stop_words=["<|im_end|>"],
        replace_eos=True,
    ),
    mm_plugin=get_mm_plugin(name="qwen3_vl", image_token="<|image_pad|>", video_token="<|video_pad|>"),
)


# Qwen4 reasoning SFT. Reasoning tags are part of the assistant target.
_register_template(
    name="qwen4_vl_think",
    params=RegisterParams(
        format_prefix=EmptyFormatter(slots=["<|im_start|>system\nReasoning effort is set to high.<|im_end|>"]),
        format_system=StringFormatter(slots=["\n<|im_start|>system\n{{content}}<|im_end|>"]),
        format_user=StringFormatter(slots=[
            "\n<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"
        ]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>"]),
        stop_words=["<|im_end|>"],
        replace_eos=True,
    ),
    mm_plugin=get_mm_plugin(name="qwen3_vl", image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

# Qwen3.6 / Qwen3.5-MoE official tools system prompt (XML-style function call).
# Mirrors chat_template.jinja in the model repo so SFT formatting matches inference.
qwen3_6_tools_slot = (
    "# Tools\n\n"
    "You have access to the following functions:\n\n"
    "<tools>\n{{content}}\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)

_register_template(
    name="qwen3_6",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=["<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"]
        ),
        stop_words=["<|im_end|>"],
        replace_eos=True,
        tool_prompt=StringFormatter(slots=[qwen3_6_tools_slot]),
    ),
    mm_plugin=get_mm_plugin(name="qwen3_vl", image_token="<|image_pad|>", video_token="<|video_pad|>"),
    template_class=ReasoningTemplate,
)

# qwen3_6 non-thinking variant: assistant turns are rendered without any <think>
# block. Use this when training on agent trajectories whose assistant content is
# direct output (e.g. terminal traces using a JSON-as-text protocol). The tool
# prompt slot is reused so tool-calling data is also supported when the dataset
# carries a tools column; tools is silently ignored otherwise.
#
# mm_plugin is intentionally `base` here, not `qwen3_vl`. Qwen3VLPlugin always
# runs _validate_messages, which counts literal `<image>` substrings against the
# supplied images list. Pure-text terminal traces frequently contain literal
# `<image>` in command examples (e.g. `docker tag <image> ...`), which would
# raise under Qwen3VLPlugin even though no images are intended. BasePlugin skips
# that validation. To train Qwen3.6 on vision+text data, register a separate
# `qwen3_6_nothink_vl` variant with `name="qwen3_vl"`.
_register_template(
    name="qwen3_6_nothink",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=["<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"]
        ),
        stop_words=["<|im_end|>"],
        replace_eos=True,
        tool_prompt=StringFormatter(slots=[qwen3_6_tools_slot]),
    ),
    mm_plugin=get_mm_plugin(name="base"),
)


_register_template(
    name="step3_vl",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        stop_words=["<|im_end|>"],
        replace_eos=True,
    ),
    mm_plugin=get_mm_plugin(name="step3_vl", image_token="<im_patch>"),
)


# copied from qwen template
_register_template(
    name="qwen2_omni",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=[
                "<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"]
        ),

        default_system="You are a helpful assistant.",
        stop_words=["<|im_end|>"],
        replace_eos=True),
    mm_plugin=get_mm_plugin(
        name="qwen2_omni", audio_token="<|AUDIO|>", image_token="<|IMAGE|>", video_token="<|VIDEO|>")

)


_register_template(
    name="qwen3_omni",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=[
                "<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"]
        ),
        stop_words=["<|im_end|>"],
        replace_eos=True),
    mm_plugin=get_mm_plugin(
        name="qwen3_omni", audio_token="<|audio_pad|>", image_token="<|image_pad|>", video_token="<|video_pad|>"),
    template_class=ReasoningTemplate
)


_register_template(
    name="qwen3_omni_nothink",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_observation=StringFormatter(
            slots=[
                "<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"]
        ),
        stop_words=["<|im_end|>"],
        replace_eos=True,
        tool_prompt=StringFormatter(slots=[tools_slot])),
    mm_plugin=get_mm_plugin(
        name="qwen3_omni", audio_token="<|audio_pad|>", image_token="<|image_pad|>", video_token="<|video_pad|>"),
)


_register_template(
    name="kimi_k25",
    params=RegisterParams(
        format_user=StringFormatter(
            slots=["<|im_user|>user<|im_middle|>{{content}}<|im_end|><|im_assistant|>assistant<|im_middle|>"]
        ),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>"]),
        format_system=StringFormatter(slots=["<|im_system|>system<|im_middle|>{{content}}<|im_end|>"]),
        default_system="You are a helpful assistant",
        stop_words=["<|im_end|>"],
        thought_words=("◁think▷", "◁/think▷"),
        replace_eos=True,
    ),
    mm_plugin=get_mm_plugin("kimi_k25", image_token="<|media_pad|>"),
    template_class=ReasoningTemplate,
)


_register_template(
    name="minimax_m3_vl",
    params=RegisterParams(
        format_prefix=EmptyFormatter(slots=["]~!b["]),
        format_user=StringFormatter(slots=["]~b]user\n{{content}}[e~[\n]~b]ai\n"]),
        format_assistant=StringFormatter(slots=["</mm:think>{{content}}[e~[\n"]),
        format_system=StringFormatter(slots=["]~b]system\n{{content}}[e~[\n]~b]developer\nYou are a helpful assistant.[e~[\n"]),
        stop_words=["[e~["],
        replace_eos=True,
        thought_words=("<mm:think>", "</mm:think>"),
        enable_thinking=False,
    ),
    mm_plugin=get_mm_plugin(
        name="minimax_m3_vl",
        image_token="]<]image[>[",
        video_token="]<]video[>[",
    ),
)


_register_template(
    name="kimi_k3",
    params=RegisterParams(
        format_user=StringFormatter(
            slots=[
                '<|open|>message role="user"<|sep|>{{content}}<|close|>message<|sep|>'
                '<|end_of_msg|><|open|>message role="assistant"<|sep|>'
                '<|open|>response<|sep|>'
            ]
        ),
        format_assistant=StringFormatter(
            slots=[
                "{{content}}<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
            ]
        ),
        format_system=StringFormatter(
            slots=['<|open|>message role="system"<|sep|>{{content}}<|close|>message<|sep|><|end_of_msg|>']
        ),
        default_system="",
        stop_words=["<|end_of_msg|>"],
        replace_eos=True,
    ),
    mm_plugin=get_mm_plugin("kimi_k3", image_token="<|media_pad|>"),
)


_register_template(
    name="qwen3_asr",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        stop_words=["<|im_end|>"],
        replace_eos=True,
    ),
    mm_plugin=get_mm_plugin(name="qwen3_asr", audio_token="<|audio_pad|>"),
)


_register_template(
    name="glm4.1v",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|user|>\n{{content}}<|assistant|>"]),
        format_assistant=StringFormatter(slots=["\n{{content}}"]),
        format_system=StringFormatter(slots=["<|system|>\n{{content}}"]),
        format_observation=StringFormatter(slots=["<|observation|>\n{{content}}<|assistant|>"]),

        format_prefix=EmptyFormatter(slots=["[gMASK]<sop>"]),
        stop_words=["<|user|>", "<|observation|>", "</answer>"],
        efficient_eos=True
    ),
    mm_plugin=get_mm_plugin(name="glm4.1v", image_token="<|image|>", video_token="<|video|>"),
    template_class=ReasoningTemplate
)


_register_template(
    name="glm4v_moe",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|user|>\n{{content}}<|assistant|>"]),
        format_assistant=StringFormatter(slots=["\n{{content}}"]),
        format_system=StringFormatter(slots=["<|system|>\n{{content}}"]),
        format_observation=StringFormatter(slots=["<|observation|>\n{{content}}<|assistant|>"]),

        format_prefix=EmptyFormatter(slots=["[gMASK]<sop>"]),
        stop_words=["<|user|>", "<|observation|>", "</answer>"],
        efficient_eos=True
    ),
    mm_plugin=get_mm_plugin(name="glm4.1v", image_token="<|image|>", video_token="<|video|>"),
    template_class=ReasoningTemplate
)


_register_template(
    name="glm5_next",
    params=RegisterParams(
        format_user=StringFormatter(slots=["<|user|>\n{{content}}<|assistant|>"]),
        format_assistant=StringFormatter(slots=["\n{{content}}"]),
        format_system=StringFormatter(slots=["<|system|>\n{{content}}"]),
        format_observation=StringFormatter(slots=["<|observation|>\n{{content}}<|assistant|>"]),

        format_prefix=EmptyFormatter(slots=["[gMASK]<sop>"]),
        stop_words=["<|user|>", "<|observation|>", "</answer>"],
        efficient_eos=True,
        enable_thinking=False,
    ),
    mm_plugin=get_mm_plugin(name="glm4.1v", image_token="<|image|>", video_token="<|video|>"),
    template_class=ReasoningTemplate
)


_register_template(
    name="longcat25",
    params=RegisterParams(
        format_user=StringFormatter(slots=[
            "<longcat_user>{{content}} /think_off "
            "<longcat_assistant><longcat_think>\n\n</longcat_think>\n"
        ]),
        format_assistant=StringFormatter(slots=["{{content}}</longcat_s>"]),
        format_system=StringFormatter(slots=["<longcat_system>{{content}}"]),
        enable_thinking=False,
        thought_words=("<longcat_think>", "</longcat_think>"),
    ),
    mm_plugin=get_mm_plugin(name="longcat25", image_token="<longcat_img_pad>"),
    template_class=LongCatTemplate,
)


_register_template(
    name="default",
    params=RegisterParams(
        format_user=StringFormatter(slots=["Human: {{content}}", {"eos_token"}, "\nAssistant:"]),
        format_assistant=StringFormatter(slots=["{{content}}", {"eos_token"}, "\n"]),
        format_system=StringFormatter(slots=["System: {{content}}", {"eos_token"}, "\n"]),
    ),
)


_register_template(
    name="empty",
    params=RegisterParams(
        format_assistant=StringFormatter(slots=["{{content}}"])
    ),
)
