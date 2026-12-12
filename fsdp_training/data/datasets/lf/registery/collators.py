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

from dataclasses import dataclass, replace
from typing import Dict, Sequence, Any
import logging

import torch
from transformers import DataCollatorForLanguageModeling
from PIL import Image

from fsdp_training.data.datasets.lf.func_utils.collator import MultiModalDataCollatorForSeq2Seq
from fsdp_training.data.datasets.lf.func_utils.convert import load_tokenizer, update_tokenizer_with_chat_template, IGNORE_INDEX
from fsdp_training.data.datasets.lf.func_utils.model_args import ProcessorArguments
from fsdp_training.data.datasets.lf.func_utils.template import get_template_and_fix_tokenizer
from fsdp_training.distributed.parallel_state import get_parallel_state
from fsdp_training.utils.register import  collator_register

logger = logging.getLogger(__name__)


@collator_register.register("qwen3vl")
class DataCollatorForQwen3vl:
    def __init__(self, ignore_pad_token_for_loss: bool, dataset_param=None, **kwargs):
        process_args = ProcessorArguments(**dataset_param.preprocess_parameters.to_dict())
        tokenizer_module = load_tokenizer(process_args)
        tokenizer = tokenizer_module.get('tokenizer')

        # chat_template的优先级高于template。如果chat_template和template同时为None，使用模型自带的chat_template
        chat_template_path = dataset_param.basic_parameters.chat_template
        if chat_template_path is not None:
            tokenizer = update_tokenizer_with_chat_template(tokenizer, chat_template_path)
            template = get_template_and_fix_tokenizer(tokenizer, None)
        else:
            template = get_template_and_fix_tokenizer(tokenizer, dataset_param.basic_parameters.template)

        self.data_collator = MultiModalDataCollatorForSeq2Seq(
            template=template,
            model=kwargs.get("model", None),
            pad_to_multiple_of=kwargs.get("pad_to_multiple_of", 8),  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if ignore_pad_token_for_loss else tokenizer.pad_token_id,
            **tokenizer_module,
        )
        ps = get_parallel_state()
        cp_size = ps.get_cp_group_size()
        pad_to_multiple_of = self.data_collator.pad_to_multiple_of
        if pad_to_multiple_of % cp_size != 0:
            raise ValueError(f"pad_to_multiple_of {pad_to_multiple_of} must be divisible by context parallel size {cp_size}.")
        if ps.ring_attention_size > 1 and pad_to_multiple_of % (2 * cp_size) != 0:
            raise ValueError(f"pad_to_multiple_of {pad_to_multiple_of} must be divisible by context parallel size {cp_size} * 2 when using ring CP.")

    def __call__(self, *args, **kwargs):
        return self.data_collator(*args, **kwargs)


@dataclass
class OmniModalDataCollatorForSeq2Seq(MultiModalDataCollatorForSeq2Seq):
    r"""Omni data collator that adds audio feature before the __call__ method returns
    """

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, "torch.Tensor"]:
        features = super().__call__(features)
        features["use_audio_in_video"] = getattr(self.processor, "use_audio_in_video", False)
        return features


@collator_register.register("qwen3omni")
class DataCollatorForQwen3Omni:
    def __init__(self, ignore_pad_token_for_loss: bool, dataset_param=None, **kwargs):
        process_args = ProcessorArguments(**dataset_param.preprocess_parameters.to_dict())
        tokenizer_module = load_tokenizer(process_args)
        tokenizer = tokenizer_module.get('tokenizer')
        template = get_template_and_fix_tokenizer(tokenizer, dataset_param.basic_parameters.template)
        self.data_collator = OmniModalDataCollatorForSeq2Seq(
            template=template,
            pad_to_multiple_of=8,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if ignore_pad_token_for_loss else tokenizer.pad_token_id,
            **tokenizer_module,
        )

    def __call__(self, *args, **kwargs):
        return self.data_collator(*args, **kwargs)


@collator_register.register("step3_vl")
class DataCollatorForStep3VL:
    def __init__(self, ignore_pad_token_for_loss: bool, dataset_param=None, **kwargs):
        process_args = ProcessorArguments(**dataset_param.preprocess_parameters.to_dict())
        tokenizer_module = load_tokenizer(process_args)
        tokenizer = tokenizer_module.get('tokenizer')

        chat_template_path = dataset_param.basic_parameters.chat_template
        if chat_template_path is not None:
            tokenizer = update_tokenizer_with_chat_template(tokenizer, chat_template_path)
            template = get_template_and_fix_tokenizer(tokenizer, None)
        else:
            template = get_template_and_fix_tokenizer(tokenizer, dataset_param.basic_parameters.template)

        self.data_collator = MultiModalDataCollatorForSeq2Seq(
            template=template,
            model=kwargs.get("model", None),
            pad_to_multiple_of=kwargs.get("pad_to_multiple_of", 8),
            label_pad_token_id=IGNORE_INDEX if ignore_pad_token_for_loss else tokenizer.pad_token_id,
            **tokenizer_module,
        )

    def __call__(self, *args, **kwargs):
        return self.data_collator(*args, **kwargs)


@collator_register.register("text_only")
class DataCollatorForTextOnly:
    def __init__(self, ignore_pad_token_for_loss: bool, dataset_param=None, **kwargs):
        process_args = ProcessorArguments(**dataset_param.preprocess_parameters.to_dict())
        tokenizer_module = load_tokenizer(process_args)
        tokenizer = tokenizer_module.get('tokenizer')

        chat_template_path = dataset_param.basic_parameters.chat_template
        if chat_template_path is not None:
            tokenizer = update_tokenizer_with_chat_template(tokenizer, chat_template_path)
            template = get_template_and_fix_tokenizer(tokenizer, None)
        else:
            template = get_template_and_fix_tokenizer(tokenizer, dataset_param.basic_parameters.template)

        self.data_collator = MultiModalDataCollatorForSeq2Seq(
            template=template,
            model=kwargs.get("model", None),
            pad_to_multiple_of=kwargs.get("pad_to_multiple_of", 8),
            label_pad_token_id=IGNORE_INDEX if ignore_pad_token_for_loss else tokenizer.pad_token_id,
            text_only=True,
            **tokenizer_module,
        )
        ps = get_parallel_state()
        if ps.is_cp_enable():
            cp_size = ps.get_cp_group_size()
            pad_to_multiple_of = self.data_collator.pad_to_multiple_of
            if pad_to_multiple_of % cp_size != 0:
                raise ValueError(f"pad_to_multiple_of {pad_to_multiple_of} must be divisible by context parallel size {cp_size}.")
            if ps.ring_attention_size > 1 and pad_to_multiple_of % (2 * cp_size) != 0:
                raise ValueError(f"pad_to_multiple_of {pad_to_multiple_of} must be divisible by context parallel size {cp_size} * 2 when using ring CP.")

    def __call__(self, *args, **kwargs):
        return self.data_collator(*args, **kwargs)


@collator_register.register("qwen3asr")
class DataCollatorForQwen3ASR:
    def __init__(self, ignore_pad_token_for_loss: bool, dataset_param=None, **kwargs):
        process_args = ProcessorArguments(**dataset_param.preprocess_parameters.to_dict())
        tokenizer_module = load_tokenizer(process_args)
        self.processor = tokenizer_module["processor"]
        self.tokenizer = tokenizer_module["tokenizer"]
        self.ignore_pad_token_for_loss = ignore_pad_token_for_loss
        self.sampling_rate = getattr(dataset_param.preprocess_parameters, "audio_sampling_rate", 16000)

    def __call__(self, features):
        import librosa

        prefix_texts = [feature["prefix_text"] for feature in features]
        targets = [feature["target"] for feature in features]
        audios = [librosa.load(feature["audio"], sr=self.sampling_rate, mono=True)[0] for feature in features]

        eos = self.tokenizer.eos_token or ""
        full_texts = [prefix + target + eos for prefix, target in zip(prefix_texts, targets)]
        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )

        labels = full_inputs["input_ids"].clone()
        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        for idx, prefix_len in enumerate(prefix_lens):
            labels[idx, :prefix_len] = IGNORE_INDEX

        pad_id = self.tokenizer.pad_token_id
        if self.ignore_pad_token_for_loss and pad_id is not None:
            labels[labels == pad_id] = IGNORE_INDEX

        full_inputs["labels"] = labels
        return full_inputs


@collator_register.register("llm_pretrain")
class DataCollatorForLLMPretrain:
    def __init__(self, dataset_param=None, **kwargs):
        if dataset_param is None:
            raise ValueError("dataset_param is required for DataCollatorForLLM Pretrain")
        process_args = ProcessorArguments(**dataset_param.preprocess_parameters.to_dict())
        tokenizer_module = load_tokenizer(process_args)
        tokenizer = tokenizer_module.get('tokenizer')
        self.data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    def __call__(self, *args, **kwargs):
        return self.data_collator(*args, **kwargs)


@collator_register.register("longcat25")
class DataCollatorForLongCat25:
    """Pad LF samples and preserve document boundaries and image alignment for LongCat."""

    def __init__(self, dataset_param, ignore_pad_token_for_loss: bool = True, **kwargs) -> None:
        params = (
            dataset_param
            if isinstance(dataset_param, dict)
            else dataset_param.to_dict()
        )
        self.cutoff_len = params["basic_parameters"]["cutoff_len"]
        modules = load_tokenizer(ProcessorArguments(**params["preprocess_parameters"]))
        self.tokenizer, self.processor = modules["tokenizer"], modules["processor"]
        template_name = params["basic_parameters"].get("template", "longcat25")
        self.template = get_template_and_fix_tokenizer(self.tokenizer, template_name)
        self.data_collator = MultiModalDataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            template=self.template,
            processor=self.processor,
            model=kwargs.get("model", None),
            padding="max_length",
            max_length=self.cutoff_len,
            label_pad_token_id=IGNORE_INDEX if ignore_pad_token_for_loss else self.tokenizer.pad_token_id,
        )
        self.text_collator = replace(self.data_collator, text_only=True)

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        """Build fixed-length token batches, padding and independent packed documents."""
        model_features, boundaries = [], []
        for source in features:
            feature = dict(source)
            if feature.pop("videos", None) or feature.pop("audios", None):
                raise ValueError(
                    "LongCat LF supports original images and text, not raw video or audio."
                )
            length = len(feature["input_ids"])
            if length > self.cutoff_len:
                raise ValueError(
                    "LongCat LF sample exceeds cutoff_len; increase cutoff_len."
                )
            boundary = feature.pop("cu_seqlens", [0, length])
            if (
                boundary[0] != 0
                or boundary[-1] != length
                or any(end <= start for start, end in zip(boundary[:-1], boundary[1:]))
            ):
                raise ValueError(
                    "LongCat packed boundaries must cover complete, nonempty documents."
                )
            boundaries.append(boundary)
            feature.pop("position_ids", None)
            model_features.append(feature)
        if any(feature.get("images") for feature in model_features):
            batch = self.data_collator(model_features)
        else:
            # Keep dummy patches for the visual forward without extending any text row.
            plugin = self.template.mm_plugin
            rows = [feature["input_ids"] for feature in model_features]
            counts = [0] * len(rows)
            plugin.get_mm_inputs([], [], [], counts, counts, counts, rows, self.processor)
            batch = self.text_collator(model_features)
            batch.update(plugin._patches([Image.new("RGB", (64, 64), "white")], self.processor))
        image_mask = batch["input_ids"].eq(self.processor.image_pad_token_id) & batch["attention_mask"].bool()
        batch["image_token_indices"] = image_mask.flatten().nonzero(as_tuple=True)[0]
        batch["attention_mask"].zero_()
        batch["position_ids"] = torch.zeros_like(batch["input_ids"])
        for row, boundary in enumerate(boundaries):
            for segment, (start, end) in enumerate(
                zip(boundary[:-1], boundary[1:]), start=1
            ):
                batch["attention_mask"][row, start:end] = segment
                batch["position_ids"][row, start:end] = torch.arange(end - start)
                batch["labels"][row, start] = IGNORE_INDEX
        batch["labels"].masked_fill_(
            image_mask, IGNORE_INDEX
        )
        return batch
