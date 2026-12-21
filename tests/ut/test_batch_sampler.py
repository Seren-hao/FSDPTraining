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

from itertools import islice

import pytest
import torch

from fsdp_training.data.dataloader.sampler import BaseRandomBatchSampler, SeedRandomBatchSampler


@pytest.mark.parametrize("sampler_cls", [BaseRandomBatchSampler, SeedRandomBatchSampler])
@pytest.mark.parametrize("size,batch_size,replicas", [(5, 1, 2), (14, 2, 4), (8, 2, 2)])
@pytest.mark.parametrize("shuffle", [False, True])
def test_drop_last_keeps_only_complete_distributed_microbatches(sampler_cls, size, batch_size, replicas, shuffle):
    global_size = batch_size * replicas
    active = size // global_size * global_size
    for rank in range(replicas):
        sampler = sampler_cls(range(size), batch_size=batch_size, num_replicas=replicas, rank=rank,
                              shuffle=shuffle, seed=0, drop_last=True)
        order = list(range(size))
        if shuffle:
            generator = torch.Generator().manual_seed(sampler._get_epoch_seed())
            order = torch.randperm(size, generator=generator).tolist()
        expected = [order[start + rank:start + global_size:replicas] for start in range(0, active, global_size)]
        assert list(sampler) == expected
        assert sampler.consumed_samples == active


@pytest.mark.parametrize("rank", [0, 1])
def test_infinite_sampler_resumes_across_incomplete_tail(rank):
    options = dict(batch_size=1, num_replicas=2, rank=rank, shuffle=False, drop_last=True, infinite=True)
    sampler = BaseRandomBatchSampler(range(5), **options)
    assert next(iter(sampler)) == [rank]
    resumed = BaseRandomBatchSampler(range(5), **options)
    resumed.load_state_dict(sampler.state_dict())
    assert list(islice(resumed, 4)) == [[rank + 2], [rank], [rank + 2], [rank]]


@pytest.mark.parametrize("sampler_cls", [BaseRandomBatchSampler, SeedRandomBatchSampler])
@pytest.mark.parametrize("mode", ["block_shuffle", "data_sharding"])
def test_distributed_sampling_and_resume_with_incomplete_tail(sampler_cls, mode):
    batch_size, replicas = 2, 2
    dataset = range(19)  # Four full global microbatches and three leftover samples.
    samples = []
    for rank in range(replicas):
        options = dict(batch_size=batch_size, num_replicas=replicas, rank=rank, shuffle=True,
                       seed=42, drop_last=True, block_shuffle=mode == "block_shuffle",
                       data_sharding=mode == "data_sharding")
        sampler = sampler_cls(dataset, **options)
        iterator = iter(sampler)
        first = next(iterator)
        checkpoint = sampler.state_dict()
        remaining = list(iterator)
        batches = [first, *remaining]
        assert len(batches) == 4
        assert all(len(batch) == batch_size for batch in batches)
        assert sampler.consumed_samples == 16
        samples.extend(idx for batch in batches for idx in batch)

        resumed = sampler_cls(dataset, **options)
        resumed.load_state_dict(checkpoint)
        assert list(resumed) == remaining
        assert list(resumed) == list(sampler)  # The next epoch must also match.

    assert sorted(samples) == list(range(16))
