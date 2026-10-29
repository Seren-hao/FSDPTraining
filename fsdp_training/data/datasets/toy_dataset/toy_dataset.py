"""Synthetic dataset for the toy model in ``fsdp_training/models/toy_model``.

Fixed-length random token ids; ``labels`` equal ``input_ids`` because the model
performs the causal shift inside its own loss function.
"""

import torch
from torch.utils.data import Dataset

from fsdp_training.utils.register import data_register


class ToyDataset(Dataset):
    def __init__(
        self,
        num_samples: int = 1024,
        seq_len: int = 128,
        vocab_size: int = 1024,
        seed: int = 42,
    ):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.seed = seed

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(self.seed + index)
        # 0 is the pad token id, so draw real tokens from [1, vocab_size).
        input_ids = torch.randint(1, self.vocab_size, (self.seq_len,), generator=generator)
        return {"input_ids": input_ids, "labels": input_ids.clone()}

    def collate_fn(self, batch):
        return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


@data_register.register("toy_dataset")
def get_toy_dataset(basic_param, **kwargs):
    basic_param = basic_param or {}
    return ToyDataset(
        num_samples=basic_param.get("num_samples", 1024),
        seq_len=basic_param.get("cutoff_len", 128),
        vocab_size=basic_param.get("vocab_size", 1024),
        seed=basic_param.get("seed", 42),
    )
