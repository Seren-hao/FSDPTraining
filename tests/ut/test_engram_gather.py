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

"""CPU regression tests for Host Engram checkpoint save/load/gather utilities."""

import json
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from torch import nn

from fsdp_training.checkpoint import dcp_checkpointer
from fsdp_training.checkpoint import engram_utils as eu
from fsdp_training.checkpoint import hf_checkpointer

ROWS_PER_RANK = 3
DIM = 4
LOGICAL_ROWS = 5  # padded 6 -> one alignment row is trimmed
LAYER_ID = 2
KEY = f"layers.{LAYER_ID}.engram.embed.weight"
BASE_SHARD = torch.arange(ROWS_PER_RANK * DIM, dtype=torch.float32).reshape(ROWS_PER_RANK, DIM)


class _Mesh:
    """Minimal EP-mesh stand-in backed by a real gloo group."""

    def __init__(self, rank, ep_size, group):
        self._rank = rank
        self._size = ep_size
        self._group = group

    def size(self):
        return self._size

    def get_local_rank(self):
        return self._rank

    def get_group(self):
        return self._group


class _StubTable(nn.Module):
    def __init__(self, weight, row_start, logical):
        super().__init__()
        self.uses_host_offload = True
        self.layer_id = LAYER_ID
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.row_start = row_start
        self.local_rows = weight.shape[0]
        self.logical_num_embeddings = logical
        self.mesh = None
        self.num_embeddings = weight.shape[0]
        self.embedding_dim = weight.shape[1]
        self.hash_fingerprint = ""

    def _checkpoint_suffix(self):
        return ""


class _StubModel(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table


class _LinearEngramModel(nn.Module):
    def __init__(self, table=None):
        super().__init__()
        self.linear = nn.Linear(DIM, DIM, bias=False)
        if table is not None:
            self.table = table


def _prepare_hf_save_env(tmp_path, monkeypatch, weight_map=None):
    monkeypatch.setattr(eu, "empty_cache", lambda: None)
    monkeypatch.setattr(dcp_checkpointer, "get_parallel_state", lambda: object())
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "config.json").write_text(json.dumps({"model_type": "stub"}), encoding="utf-8")
    if weight_map is not None:
        index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
        (assets / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return assets


def _replica_worker(rank, world_size, init_file, out_dir):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        replica0 = dist.new_group(ranks=[0, 1], backend="gloo")
        replica1 = dist.new_group(ranks=[2, 3], backend="gloo")
        ep_rank = rank % 2
        table = _StubTable(
            weight=BASE_SHARD + (rank // 2) * 10000 + ep_rank * 1000,
            row_start=ep_rank * ROWS_PER_RANK,
            logical=LOGICAL_ROWS,
        )
        table.mesh = _Mesh(ep_rank, 2, replica0 if rank < 2 else replica1)
        result = eu.gather_engram_tables(_StubModel(table))
        if rank == 0:
            assert list(result.keys()) == [KEY]
            torch.save(result[KEY], os.path.join(out_dir, "result.pt"))
        else:
            assert result == {}
    finally:
        dist.destroy_process_group()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_gather_multi_replica_streams_only_rank0_replica(tmp_path):
    """Rank 0 streams shards from its EP replica into a preallocated table
    and trims alignment rows; other replicas stay idle."""
    out_dir = str(tmp_path)
    mp.start_processes(_replica_worker, args=(4, os.path.join(out_dir, "init"), out_dir), nprocs=4, join=True)
    gathered = torch.load(os.path.join(out_dir, "result.pt"))
    expected = torch.cat([BASE_SHARD, BASE_SHARD + 1000], dim=0)[:LOGICAL_ROWS]
    assert gathered.shape == (LOGICAL_ROWS, DIM)
    assert torch.equal(gathered, expected)


def test_gather_single_process_keeps_local_table():
    """Without a process group the local table is the released table."""
    table = _StubTable(torch.ones(4, 3), row_start=0, logical=4)
    result = eu.gather_engram_tables(_StubModel(table))
    assert list(result.keys()) == [KEY]
    assert torch.equal(result[KEY], torch.ones(4, 3))


def test_ensure_host_memory_fails_fast(monkeypatch):
    """Tables larger than available host memory fail fast with scenario guidance."""
    monkeypatch.setattr(eu.os, "sysconf", lambda name: 1)
    with pytest.raises(RuntimeError) as default_err:
        eu.ensure_host_memory(1 << 30)
    assert "save_format: dcp" not in str(default_err.value)

    with pytest.raises(RuntimeError, match="save_format: dcp"):
        eu.ensure_host_memory(1 << 30, hint=eu._ONLINE_GATHER_MEMORY_HINT)

    with pytest.raises(RuntimeError, match="larger host") as custom_err:
        eu.ensure_host_memory(1 << 30, hint="Retry on a larger host.")
    assert "save_format: dcp" not in str(custom_err.value)


def test_load_engram_tables_from_hf(tmp_path):
    """Covers owner-local slicing, padding zeroing, padding-only tail ranks,
    missing-key tolerance (strict=False), and truncated table failure."""
    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    full = torch.arange(5 * DIM, dtype=torch.float32).reshape(5, DIM)
    save_file({KEY: full}, hf_dir / "model.safetensors")

    rank0 = _StubTable(torch.full((3, DIM), 7.0, dtype=torch.bfloat16), row_start=0, logical=5)
    rank1 = _StubTable(torch.full((3, DIM), 7.0, dtype=torch.bfloat16), row_start=3, logical=5)
    eu.load_engram_tables_from_hf(_StubModel(rank0), hf_dir)
    eu.load_engram_tables_from_hf(_StubModel(rank1), hf_dir)
    assert torch.equal(rank0.weight, full[:3].bfloat16())
    assert torch.equal(rank1.weight[:2], full[3:5].bfloat16())
    assert torch.equal(rank1.weight[2], torch.zeros(DIM, dtype=torch.bfloat16))

    # Truncated table fails loudly; a padding-only tail rank zeroes safely.
    save_file({KEY: torch.ones(2, DIM)}, hf_dir / "model.safetensors")
    with pytest.raises(ValueError, match="fewer than the local range"):
        eu.load_engram_tables_from_hf(_StubModel(_StubTable(torch.zeros(3, DIM), row_start=0, logical=5)), hf_dir)

    tail_rank = _StubTable(torch.full((3, DIM), 5.0), row_start=3, logical=2)
    eu.load_engram_tables_from_hf(_StubModel(tail_rank), hf_dir)
    assert torch.equal(tail_rank.weight, torch.zeros(3, DIM))

    # Missing Engram key keeps random init when strict=False.
    save_file({"dense.weight": torch.ones(2, DIM)}, hf_dir / "model.safetensors")
    missing_table = _StubTable(torch.full((3, DIM), 9.0), row_start=0, logical=5)
    eu.load_engram_tables_from_hf(_StubModel(missing_table), hf_dir)
    assert torch.equal(missing_table.weight, torch.full((3, DIM), 9.0))


def test_restore_model_engram_state_fallback_and_missing_metadata():
    """Missing engram_tables hides Host weights for dense restore; having
    engram_tables without engram_metadata raises ValueError."""
    table = _StubTable(torch.full((3, DIM), 4.0), row_start=0, logical=3)
    model = _LinearEngramModel(table)
    tables = eu.find_model_engram_tables(model)

    new_weight = torch.full_like(model.linear.weight, 2.5)
    with torch.no_grad():
        eu.restore_model_engram_state(tables, model, {"linear.weight": new_weight})
    assert torch.equal(model.linear.weight, new_weight)
    assert torch.equal(table.weight, torch.full((3, DIM), 4.0))
    assert "weight" in table._parameters

    key = next(iter(tables))
    with pytest.raises(ValueError, match="missing engram_metadata"):
        eu.restore_model_engram_state(
            tables, model, {"linear.weight": new_weight, "engram_tables": {key: torch.ones(3, DIM)}}
        )


def test_hf_load_strict_and_non_strict_with_host_engram(tmp_path):
    """HuggingFaceCheckpointer.load hides Host weights during dense load,
    populates them when present, and enforces load_strict when absent."""
    hf_dir = tmp_path / "hf_load"
    hf_dir.mkdir()
    dense_w = torch.arange(DIM * DIM, dtype=torch.float32).reshape(DIM, DIM)
    engram_w = torch.arange(5 * DIM, dtype=torch.float32).reshape(5, DIM)
    save_file({"linear.weight": dense_w, KEY: engram_w}, hf_dir / "model.safetensors")

    table = _StubTable(torch.zeros(3, DIM, dtype=torch.float32), row_start=0, logical=5)
    model = _LinearEngramModel(table)
    hf_checkpointer.HuggingFaceCheckpointer.load(path=str(hf_dir), state={"model": model}, load_strict=True)
    assert torch.equal(model.linear.weight, dense_w)
    assert torch.equal(table.weight, engram_w[:3])

    # When the Engram key is absent: load_strict=True raises, load_strict=False keeps init.
    save_file({"linear.weight": dense_w}, hf_dir / "model.safetensors")
    table.weight.fill_(9.0)
    with pytest.raises(KeyError, match=KEY):
        hf_checkpointer.HuggingFaceCheckpointer.load(path=str(hf_dir), state={"model": model}, load_strict=True)

    hf_checkpointer.HuggingFaceCheckpointer.load(path=str(hf_dir), state={"model": model}, load_strict=False)
    assert torch.equal(model.linear.weight, dense_w)
    assert torch.equal(table.weight, torch.full((3, DIM), 9.0, dtype=torch.float32))


def test_hf_save_applies_save_dtype_to_engram_tables(tmp_path, monkeypatch):
    """Gathered Engram tables go through the same save_ckpt_dtype cast as dense weights."""
    assets = _prepare_hf_save_env(
        tmp_path,
        monkeypatch,
        weight_map={
            "linear.weight": "model-00001-of-00001.safetensors",
            KEY: "model-00001-of-00001.safetensors",
        },
    )
    table = _StubTable(torch.ones(4, DIM, dtype=torch.bfloat16), row_start=0, logical=4)
    hf_checkpointer.HuggingFaceCheckpointer.save(
        path=str(tmp_path / "ckpt"),
        state={"model": _LinearEngramModel(table)},
        iteration=1,
        save_ckpt_dtype=torch.float16,
        model_assets_dir=str(assets),
    )
    saved = load_file(tmp_path / "ckpt" / "iter_0000001" / "model-00001-of-00001.safetensors")
    assert set(saved) == {"linear.weight", KEY}
    assert saved["linear.weight"].dtype == torch.float16
    assert saved[KEY].dtype == torch.float16
    assert torch.equal(saved[KEY], torch.ones(4, DIM, dtype=torch.float16))


def test_hf_save_fails_fast_when_rank0_missing_planned_engram_table(tmp_path, monkeypatch):
    """Rank 0 must fail before creating output when a planned Engram table was not gathered."""
    assets = _prepare_hf_save_env(tmp_path, monkeypatch)
    monkeypatch.setattr(eu, "gather_engram_tables", lambda model: {})
    model = _LinearEngramModel(_StubTable(torch.ones(4, DIM), row_start=0, logical=4))
    ckpt_dir = tmp_path / "ckpt"
    with pytest.raises(RuntimeError, match=KEY):
        hf_checkpointer.HuggingFaceCheckpointer.save(
            path=str(ckpt_dir), state={"model": model}, iteration=1, model_assets_dir=str(assets)
        )
    assert not (ckpt_dir / "iter_0000001").exists()


def test_hf_save_fails_when_dcp_to_hf_output_keys_mismatch_plan(tmp_path, monkeypatch):
    """A transform whose dcp_to_hf disagrees with dcp_to_hf_output_keys must raise RuntimeError."""
    assets = _prepare_hf_save_env(tmp_path, monkeypatch)

    class _MismatchedTransform:
        def __init__(self, **kwargs):
            pass

        def dcp_to_hf_output_keys(self, key, tensor):
            return ["planned.weight"]

        def dcp_to_hf(self, key, tensor):
            return {"actual.weight": tensor}

    monkeypatch.setitem(hf_checkpointer.ckpt_register._registry, "mismatched_stub", _MismatchedTransform)
    with pytest.raises(RuntimeError, match="do not match planned keys"):
        hf_checkpointer.HuggingFaceCheckpointer.save(
            path=str(tmp_path / "ckpt"),
            state={"model": _LinearEngramModel()},
            iteration=1,
            model_assets_dir=str(assets),
            model_id="mismatched_stub",
        )


def test_turbo_host_offload_engram_load_gather_and_sync_storage(tmp_path):
    """Real FSDPTurbo HostOffloadEngram instances load, restore, gather, and
    sync active _elastic_buffers without touching legacy _buffer."""
    pytest.importorskip("fsdp_turbo")
    from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import TorchHostOffloadEngram

    table = TorchHostOffloadEngram(num_embeddings=5, embedding_dim=DIM, layer_id=LAYER_ID, pin_memory=False)
    table.local_rows = 3
    table.row_start = 0
    table.weight = nn.Parameter(torch.zeros(3, DIM, dtype=torch.bfloat16), requires_grad=False)

    synced = []

    class _FakeElasticBuffer:
        def engram_write(self, weight):
            synced.append(weight.clone())

    table._elastic_buffers[16] = _FakeElasticBuffer()

    hf_dir = tmp_path / "turbo_hf"
    hf_dir.mkdir()
    full = torch.arange(5 * DIM, dtype=torch.bfloat16).reshape(5, DIM)
    save_file({KEY: full}, hf_dir / "model.safetensors")

    model = _LinearEngramModel(table)
    eu.load_engram_tables_from_hf(model, hf_dir)
    assert torch.equal(table.weight, full[:3])
    assert len(synced) == 1 and torch.equal(synced[0], full[:3])

    gathered = eu.gather_engram_tables(model)
    assert list(gathered) == [KEY] and torch.equal(gathered[KEY], full[:3])

    tables = eu.find_model_engram_tables(model)
    ckpt_key = next(iter(tables))
    updated = full[:3] + 1
    with torch.no_grad():
        eu.restore_model_engram_state(
            tables,
            model,
            {
                "linear.weight": model.linear.weight.detach().clone(),
                "engram_tables": {ckpt_key: updated},
                "engram_metadata": {ckpt_key: eu.engram_table_metadata(table)},
            },
        )
    assert torch.equal(table.weight, updated)
    assert len(synced) == 2 and torch.equal(synced[1], updated)


def test_gather_gloo_group_rebuilds_after_process_group_restart(tmp_path):
    """Cached gloo gather group must automatically rebuild after destroy/re-init."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init1'}", rank=0, world_size=1)
    try:
        first = eu._get_gather_gloo_group()
        assert eu._get_gather_gloo_group() is first
    finally:
        dist.destroy_process_group()

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init2'}", rank=0, world_size=1)
    try:
        second = eu._get_gather_gloo_group()
        assert second is not first and dist.get_rank(second) == 0
    finally:
        dist.destroy_process_group()
