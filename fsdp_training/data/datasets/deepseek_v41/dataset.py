"""Hugging Face dataset preparation for DeepSeek-V4.1."""

from __future__ import annotations

from contextlib import nullcontext

from datasets import load_dataset
from filelock import FileLock

from fsdp_training.utils.register import data_register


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

    def normalize_record(example):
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

    # Serialize cache creation across ranks sharing the same Arrow files.
    cache_lock = (
        FileLock(dataset.cache_files[0]["filename"] + ".map.lock")
        if dataset.cache_files else nullcontext()
    )
    with cache_lock:
        return dataset.map(
            normalize_record,
            remove_columns=dataset.column_names,
            load_from_cache_file=not basic_param.get("overwrite_cache", False),
        )
