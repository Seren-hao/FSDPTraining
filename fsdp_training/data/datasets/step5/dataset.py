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

"""JSON/JSONL records for Step5's processor-backed collator."""

from datasets import Dataset, load_dataset

from fsdp_training.utils.register import data_register


@data_register.register("step5")
def load_step5_dataset(
    basic_param: dict, preprocess_param: dict | None = None, dataset_param: dict | None = None,
) -> Dataset:
    """Read local records without tokenizing or discarding image metadata."""
    max_samples = basic_param.get("max_samples")
    if max_samples is not None and (type(max_samples) is not int or max_samples < 0):
        raise ValueError("max_samples must be a nonnegative integer")
    dataset = load_dataset(
        "json",
        data_files=basic_param["dataset"],
        split="train",
        cache_dir=basic_param.get("cache_dir"),
    )
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    return dataset
