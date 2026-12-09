"""Hugging Face dataset preparation for DeepSeek-V4.1."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from contextlib import nullcontext

from datasets import load_dataset
from filelock import FileLock
from transformers import AutoTokenizer

from fsdp_training.data.datasets.lf.func_utils.convert import IGNORE_INDEX, greedy_knapsack
from fsdp_training.data.datasets.lf.func_utils.formatters import EmptyFormatter, StringFormatter
from fsdp_training.data.datasets.lf.func_utils.model_args import ProcessorArguments
from fsdp_training.data.datasets.lf.func_utils.template import (
    RegisterParams,
    _register_template,
    get_template_and_fix_tokenizer,
)
from fsdp_training.utils.register import data_register

_BEGIN_OF_SENTENCE = "<｜begin▁of▁sentence｜>"
_END_OF_SENTENCE = "<｜end▁of▁sentence｜>"

_register_template(
    name="deepseek_v41",
    params=RegisterParams(
        format_prefix=EmptyFormatter(slots=[_BEGIN_OF_SENTENCE]),
        format_system=StringFormatter(slots=["<｜System｜>{{content}}"]),
        # An SFT user turn is always followed by the assistant answer.
        format_user=StringFormatter(slots=["<｜User｜>{{content}}<｜Assistant｜></think>"]),
        format_assistant=StringFormatter(slots=["{{content}}" + _END_OF_SENTENCE]),
        default_system="",
        stop_words=[_END_OF_SENTENCE],
        replace_eos=True,
    ),
)


def _pack_align(model_name_or_path):
    """LCM of the model's active compression ratios, read from its config.json."""
    config_path = os.path.join(str(model_name_or_path or ""), "config.json")
    ratios = None
    if model_name_or_path and os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)
        ratios = config.get("compress_ratios")
        if not ratios:
            ratios = (config.get("text_config") or {}).get("compress_ratios")

    values = [int(ratio) for ratio in ratios or () if int(ratio) > 1]
    if not values:
        raise ValueError(
            "packed TND needs the compression LCM, but "
            f"{config_path!r} carries no compress_ratios. Point "
            "preprocess_parameters.model_name_or_path at a model directory whose "
            "config.json includes it."
        )
    align = values[0]
    for value in values[1:]:
        align = math.lcm(align, value)
    return align


def _pack_documents(dataset, conversation_column, role_aliases, role_key, content_key, basic_param, preprocess_param):
    """Tokenize with the DeepSeek template and pack whole documents offline."""
    process_args = ProcessorArguments(**preprocess_param)
    # Text-only packing needs the tokenizer only; AutoConfig cannot resolve the
    # DeepSeek-V4.1 model_type, so do not go through lf's processor loader.
    tokenizer = AutoTokenizer.from_pretrained(
        process_args.model_name_or_path,
        use_fast=process_args.use_fast_tokenizer,
        split_special_tokens=process_args.split_special_tokens,
        padding_side="right",
        local_files_only=True,
        trust_remote_code=process_args.trust_remote_code,
    )
    template = get_template_and_fix_tokenizer(tokenizer, "deepseek_v41")
    align = _pack_align(process_args.model_name_or_path)
    cutoff_len = int(basic_param["cutoff_len"])
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def preprocess(batch):
        packed = {"input_ids": [], "labels": [], "attention_mask": [], "cu_seqlens": []}
        documents, lengths, length2indexes = [], [], defaultdict(list)
        for raw_messages in batch[conversation_column]:
            messages = json.loads(raw_messages) if isinstance(raw_messages, str) else raw_messages
            messages = [
                {
                    "role": role_aliases.get(message.get(role_key), message.get(role_key, "")),
                    "content": message.get(content_key, ""),
                }
                for message in messages
            ]
            system = None
            if messages and messages[0]["role"] == "system":
                system, messages = messages[0]["content"], messages[1:]

            prompt_ids, answer_ids = template.encode_oneturn(tokenizer, messages, system=system)
            input_ids = list(prompt_ids) + list(answer_ids)
            labels = [IGNORE_INDEX] * len(prompt_ids) + list(answer_ids)
            # A packed document never predicts the token that precedes it.
            labels[0] = IGNORE_INDEX
            padding = -len(input_ids) % align
            if padding:
                input_ids += [pad_token_id] * padding
                labels += [IGNORE_INDEX] * padding
            if len(input_ids) > cutoff_len:
                continue
            lengths.append(len(input_ids))
            length2indexes[len(input_ids)].append(len(documents))
            documents.append((input_ids, labels))

        for knapsack in greedy_knapsack(lengths, cutoff_len):
            input_ids, labels, cu_seqlens = [], [], [0]
            for length in knapsack:
                doc_ids, doc_labels = documents[length2indexes[length].pop()]
                input_ids += doc_ids
                labels += doc_labels
                cu_seqlens.append(cu_seqlens[-1] + length)
            packed["input_ids"].append(input_ids)
            packed["labels"].append(labels)
            packed["attention_mask"].append([1] * len(input_ids))
            packed["cu_seqlens"].append(cu_seqlens)
        return packed

    return dataset.map(
        preprocess,
        batched=True,
        batch_size=int(basic_param.get("preprocessing_batch_size") or 1000),
        remove_columns=dataset.column_names,
        load_from_cache_file=not basic_param.get("overwrite_cache", False),
    )


@data_register.register("deepseek_v41")
def load_deepseek_v41_dataset(basic_param, preprocess_param, dataset_param):
    """Load normalized messages for the Turbo-backed DeepSeek collator."""
    attr = dataset_param["attr"]
    image_column = attr.get("images") or "images"
    conversation_column = attr.get("messages") or "messages"

    dataset = load_dataset(
        "json",
        data_files=basic_param["dataset"],
        split="train",
        cache_dir=basic_param.get("cache_dir"),
    )
    max_samples = basic_param.get("max_samples")
    if max_samples is not None:
        if max_samples < 0:
            raise ValueError(f"max_samples must be non-negative, got {max_samples}.")
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    role_key = attr.get("role_tag") or "role"
    content_key = attr.get("content_tag") or "content"
    role_aliases = {
        alias: role
        for alias, role in (
            (attr.get("user_tag"), "user"),
            (attr.get("assistant_tag"), "assistant"),
            (attr.get("system_tag"), "system"),
        )
        if alias is not None
    }

    # Serialize cache creation across ranks sharing the same Arrow files.
    cache_lock = (
        FileLock(dataset.cache_files[0]["filename"] + ".map.lock")
        if dataset.cache_files else nullcontext()
    )
    with cache_lock:
        if basic_param.get("neat_packing"):
            if any(attr.get(name) for name in ("videos", "audios")):
                raise ValueError("packed TND does not support video/audio columns.")
            # Images must expand before document alignment, so the collator packs them.
            if not attr.get("images"):
                return _pack_documents(
                    dataset, conversation_column, role_aliases, role_key, content_key, basic_param, preprocess_param
                )

        def normalize_document(example):
            messages = example[conversation_column]
            if isinstance(messages, str):
                import json

                messages = json.loads(messages)
            normalized_messages = [
                {
                    "role": role_aliases.get(message.get(role_key), message.get(role_key, "")),
                    "content": message.get(content_key, ""),
                }
                for message in messages
            ]
            # Rendering uses the model's prepared tokenizer/processor in the
            # collator, so the dataset factory needs no model or Trainer callback.
            return {"messages": normalized_messages, image_column: example.get(image_column)}

        def normalize_record(example):
            if example.get("documents"):
                return {"documents": [normalize_document(doc) for doc in example["documents"]]}
            return normalize_document(example)

        return dataset.map(
            normalize_record,
            remove_columns=dataset.column_names,
            load_from_cache_file=not basic_param.get("overwrite_cache", False),
            # Long records can overflow Arrow's string offsets in the default 1000-row write batch.
            writer_batch_size=32,
        )
