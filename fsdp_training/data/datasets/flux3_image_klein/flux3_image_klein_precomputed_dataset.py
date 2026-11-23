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

"""Precomputed-cache dataset for FLUX.3 Image Klein."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from fsdp_training.utils.register import data_register


def _param(config, name, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


@data_register.register("flux3_image_klein_precomputed")
class Flux3ImageKleinPrecomputedDataset(Dataset):
    """Load VAE latents and Qwen3-VL embeddings produced by precompute_cache.py."""

    def __init__(self, basic_param, **_):
        """Index cache files and optionally preload them into host memory."""
        root = Path(_param(basic_param, "dataset_dir")).expanduser()
        self.cache_files = sorted(root.rglob("*.pt"))
        if not self.cache_files:
            raise ValueError(f"No .pt cache files found under {root}.")
        self.dataset_repeat = int(_param(basic_param, "dataset_repeat", 1))
        self.preload = bool(_param(basic_param, "preload", True))
        self._cache = (
            [
                torch.load(path, map_location="cpu", weights_only=True)
                for path in self.cache_files
            ]
            if self.preload
            else None
        )

    def __len__(self):
        """Return the repeated cache size."""
        return len(self.cache_files) * self.dataset_repeat

    def __getitem__(self, index):
        """Return one cached sample."""
        cache_index = index % len(self.cache_files)
        if self._cache is not None:
            return self._cache[cache_index]
        return torch.load(self.cache_files[cache_index], map_location="cpu", weights_only=True)

    @staticmethod
    def collate_fn(features):
        """Add the batch dimension while keeping RoPE ids shared across the batch."""
        if len(features) != 1:
            raise ValueError(f"FLUX.3 Image Klein requires micro_batch_size=1, got {len(features)}.")
        sample = features[0]
        batch = {}
        for key, value in sample.items():
            if key in ("img_ids", "txt_ids", "image_cond_ids"):
                batch[key] = value
            else:
                batch[key] = value.unsqueeze(0)
        return batch
