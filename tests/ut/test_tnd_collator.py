"""Packed-TND collation and the DeepSeek chat template parity with Turbo."""

from fsdp_training.data.datasets.deepseek_v41 import dataset as _dataset  # noqa: F401  (registers the template)
from fsdp_training.data.datasets.deepseek_v41.data_collator import DataCollatorForDeepSeekV41
from fsdp_training.data.datasets.lf.func_utils.template import TEMPLATES


class _CharTokenizer:
    """One token per character, enough to compare rendered strings."""

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def convert_tokens_to_ids(self, token):
        return ord(token)


def test_packed_rows_become_one_unpadded_tnd_stream():
    feature = {
        "input_ids": list(range(10)),
        "labels": [1] * 10,
        "attention_mask": [1] * 10,
        "cu_seqlens": [0, 4, 10],
    }

    batch = DataCollatorForDeepSeekV41._collate_packed_tnd([feature])

    assert batch["sfa_layout"] == "TND"
    assert batch["input_ids"].shape == (1, 10)
    assert batch["actual_seq_len"].tolist() == [4, 10]


def test_template_matches_turbos_chat_rendering():
    turbo_processor = __import__(
        "fsdp_turbo.models.deepseek.deepseek_v41.processor", fromlist=["encode_chat_messages"]
    )
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    prompt_ids, answer_ids = TEMPLATES["deepseek_v41"].encode_oneturn(_CharTokenizer(), messages)
    rendered = "".join(chr(token) for token in prompt_ids + answer_ids)

    assert rendered == turbo_processor.encode_chat_messages(messages)
