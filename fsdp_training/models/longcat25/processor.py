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


"""Load the LongCat tokenizer and image processor from Hugging Face assets."""

from pathlib import Path

from transformers import (
    AutoConfig, AutoProcessor, AutoTokenizer, CONFIG_MAPPING, PretrainedConfig,
    PreTrainedTokenizerBase, Qwen2VLImageProcessor,
)


def create_longcat_image_processor(config: dict) -> Qwen2VLImageProcessor:
    """Build image patch preprocessing from the checkpoint's visual configuration."""
    return Qwen2VLImageProcessor(
        size={
            "shortest_edge": config["min_pixels"],
            "longest_edge": config["max_pixels"],
        },
        image_mean=config["image_mean"],
        image_std=config["image_std"],
        patch_size=config["patch_size"],
        temporal_patch_size=config["temporal_patch_size"],
        merge_size=config["spatial_merge_size"],
    )


class LongCatProcessor:
    """Hold the tokenizer, image patch processor and LongCat media token metadata.

    Callers expand image placeholders and construct image-token indices after
    tokenization and padding. This class does not load training datasets.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, config: dict) -> None:
        visual_config = config.get("visual_config")
        if not visual_config:
            raise ValueError(
                "LongCat image preprocessing requires visual_config in the checkpoint."
            )
        self.tokenizer = tokenizer
        self.image_processor = create_longcat_image_processor(visual_config)
        self.merge_size = visual_config["spatial_merge_size"]
        self.image_pad_token_id = visual_config.get("image_pad_token_id", 221)
        self.image_token = tokenizer.convert_ids_to_tokens(self.image_pad_token_id)
        self.image_start_token = tokenizer.convert_ids_to_tokens(
            visual_config.get("image_start_token_id", 223)
        )
        self.image_end_token = tokenizer.convert_ids_to_tokens(
            visual_config.get("image_end_token_id", 222)
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        **kwargs: object,
    ) -> "LongCatProcessor":
        """Read LongCat config and tokenizer files without requiring AutoConfig registration.

        An existing tokenizer can be reused by an external framework. Keyword
        arguments such as local_files_only and trust_remote_code are forwarded
        to Hugging Face's configuration and tokenizer loaders.
        """
        source = str(pretrained_model_name_or_path)
        config, _ = PretrainedConfig.get_config_dict(source, **kwargs)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(source, config=PretrainedConfig.from_dict(config), **kwargs)
        processor = cls(tokenizer, config)
        if (Path(source) / "preprocessor_config.json").is_file():
            processor.image_processor = Qwen2VLImageProcessor.from_pretrained(source, **kwargs)
            processor.merge_size = processor.image_processor.merge_size
        return processor


class LongCatProcessorConfig(PretrainedConfig):
    """Read checkpoint metadata before the native training model is loaded."""

    model_type = "longcat25"


if "longcat25" not in CONFIG_MAPPING:
    AutoConfig.register("longcat25", LongCatProcessorConfig)
    for _model_type in ("pro_v", "longcat_25_mtp"):
        if _model_type not in CONFIG_MAPPING:
            CONFIG_MAPPING.register(_model_type, LongCatProcessorConfig)
AutoProcessor.register(CONFIG_MAPPING["longcat25"], LongCatProcessor, exist_ok=True)
