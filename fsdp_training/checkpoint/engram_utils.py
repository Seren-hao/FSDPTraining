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

"""Host Engram table checkpoint utilities.

Shared by the online HF/DCP checkpointers and the offline DCP-to-HF converter:

- Discovers Host-offloaded Engram tables via duck-typing and hides owner-local
  CPU shards during dense model/optimizer state-dict operations.
- Streams owner-local row slices on HF load, gathers full tables over CPU gloo
  on HF save, and synchronizes updated CPU weights into active elastic buffers.
- Rebuilds released tables offline from per-rank DCP shards on pure CPU.
"""

from collections import OrderedDict, defaultdict
from contextlib import contextmanager
import gc
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
from safetensors import safe_open
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

from fsdp_training import envs
from fsdp_training.checkpoint.broadcast_utils import rank0_load_and_broadcast_hf_weights
from fsdp_training.checkpoint.dcp_utils import load_dcp_entries
from fsdp_training.checkpoint.hf_utils import (
    find_safetensors_index,
    get_dtype_size,
    load_hf_weights,
    save_hf_assets,
    save_state_dict,
)
from fsdp_training.log import print_rank
from fsdp_training.utils.constants import FILE_MODE
from fsdp_training.utils.device import (
    empty_cache,
    get_device_type,
    get_dist_comm_backend,
    synchronize,
)

logger = logging.getLogger(__name__)

_DEFAULT_ENGRAM_ROWS_PER_CHUNK = 65_536

_ONLINE_GATHER_MEMORY_HINT = (
    "Save with save_format: dcp instead (shards stay per-rank, no "
    "full-table gather) and convert to HF offline on a larger-memory host."
)


def ensure_host_memory(num_bytes: int, *, hint: Optional[str] = None) -> None:
    """Fail fast with actionable guidance before a large host allocation.

    Used by the Engram full-table rebuilds (online gather and offline
    conversion alike), which hold a whole released table in CPU memory.
    """
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        available = os.sysconf("SC_AVPHYS_PAGES") * page_size
    except (ValueError, OSError, AttributeError):
        return
    if available < num_bytes:
        suffix = f" {hint}" if hint else ""
        raise RuntimeError(
            f"Rebuilding the released Engram table needs ~{num_bytes / 2**30:.1f} GiB "
            f"of host memory but only {available / 2**30:.1f} GiB is available.{suffix}"
        )


def iter_host_engram_tables(model) -> List[torch.nn.Module]:
    """Return Host-offloaded Engram tables on *model* via duck-typing."""
    return [m for m in model.modules() if getattr(m, "uses_host_offload", False)]


def _engram_hf_key(layer_id: int) -> str:
    return f"layers.{layer_id}.engram.embed.weight"


def _sync_table_storage(table) -> None:
    """Push updated CPU weights into any active elastic lookup buffers."""
    elastic_buffers = getattr(table, "_elastic_buffers", None)
    if elastic_buffers:
        storage = table.weight.detach()
        for buf in elastic_buffers.values():
            buf.engram_write(storage)


def find_model_engram_tables(model) -> Dict[str, torch.nn.Module]:
    """Discover Host tables on *model*, keyed for DCP containers."""
    return {
        f"layer_{table.layer_id}{table._checkpoint_suffix()}": table
        for table in iter_host_engram_tables(model)
    }


def find_optimizer_engram_tables(optimizer) -> tuple:
    """Host tables driven by the composite optimizer's sparse part."""
    return tuple(
        table
        for table in getattr(optimizer, "engram_tables", ())
        if getattr(table, "uses_host_offload", False)
    )


@contextmanager
def without_host_engram_weights(tables):
    """Exclude owner-local CPU shards from standard dense state-dict ops."""
    saved_weights = []
    try:
        for table in tables:
            if "weight" in table._parameters:
                saved_weights.append((table, table._parameters.pop("weight")))
        yield
    finally:
        for table, weight in saved_weights:
            table.register_parameter("weight", weight)


def engram_table_metadata(table) -> Dict:
    """Record table layout and hash identity for checkpoint compatibility checks."""
    return {
        "logical_num_embeddings": table.logical_num_embeddings,
        "physical_num_embeddings": table.num_embeddings,
        "embedding_dim": table.embedding_dim,
        "hash_fingerprint": getattr(table, "hash_fingerprint", ""),
    }


def planned_engram_hf_keys(model) -> List[str]:
    """Return the deterministic released HF keys for all Host Engram tables on
    *model* without collective communication so every rank plans identical shards."""
    return [_engram_hf_key(table.layer_id) for table in iter_host_engram_tables(model)]


_GATHER_GLOO_GROUP = None


def _get_gather_gloo_group():
    """Return (creating once per process-group lifecycle) a CPU gloo group over the world."""
    global _GATHER_GLOO_GROUP
    if _GATHER_GLOO_GROUP is not None:
        try:
            dist.get_rank(_GATHER_GLOO_GROUP)
            return _GATHER_GLOO_GROUP
        except (ValueError, RuntimeError):
            _GATHER_GLOO_GROUP = None
    _GATHER_GLOO_GROUP = dist.new_group(backend=get_dist_comm_backend(cpu=True))
    return _GATHER_GLOO_GROUP


def _gather_single_table(table, gloo_group) -> Optional[torch.Tensor]:
    """Stream rank 0's EP replica shards into a preallocated full CPU table."""
    local = table.weight.detach()
    if not dist.is_initialized():
        return local[: table.logical_num_embeddings].contiguous()
    if getattr(table, "mesh", None) is None:
        if dist.get_rank() != 0:
            return None
        return local[: table.logical_num_embeddings].contiguous()

    ep_group = table.mesh.get_group()
    group_id = min(dist.get_process_group_ranks(ep_group[0] if isinstance(ep_group, list) else ep_group))
    meta = torch.tensor([table.row_start, table.local_rows, group_id], dtype=torch.int64)
    gathered_meta = [torch.empty_like(meta) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered_meta, meta, group=gloo_group)
    rank = dist.get_rank()
    rank0_group = int(gathered_meta[0][2])
    members = [
        (int(m[0]), int(m[1]), src)
        for src, m in enumerate(gathered_meta)
        if int(m[2]) == rank0_group
    ]
    allocation_error = None
    padded_rows = 0
    dim = local.shape[1]
    if rank == 0:
        members.sort()
        padded_rows = max(start + rows for start, rows, _ in members)
        try:
            ensure_host_memory(
                padded_rows * dim * local.element_size(),
                hint=_ONLINE_GATHER_MEMORY_HINT,
            )
        except RuntimeError as error:
            allocation_error = error
    failed = torch.tensor([allocation_error is not None], dtype=torch.int64)
    dist.broadcast(failed, src=0, group=gloo_group)
    if failed.item():
        raise allocation_error or RuntimeError(
            "Rank 0 failed the host-memory precheck for the released Engram table."
        )
    full = None
    if rank == 0:
        full = torch.empty(padded_rows, dim, dtype=local.dtype)
        for start, rows, src in members:
            if rows == 0:
                continue
            if src == 0:
                full[start : start + rows].copy_(local)
            else:
                dist.recv(full[start : start + rows], src=src, group=gloo_group)
    elif table.local_rows > 0 and any(src == rank for _, _, src in members):
        dist.send(local.contiguous(), dst=0, group=gloo_group)
    if full is None:
        return None
    return full[: table.logical_num_embeddings].contiguous()


def gather_engram_tables(model) -> Dict[str, torch.Tensor]:
    """Gather per-rank Host Engram shards into released-checkpoint tables on
    rank 0; returns an empty dict on non-zero ranks.
    """
    tables = iter_host_engram_tables(model)
    if not tables:
        return {}

    gloo_group = _get_gather_gloo_group() if dist.is_initialized() else None
    results: Dict[str, torch.Tensor] = {}
    for table in tables:
        full = _gather_single_table(table, gloo_group)
        if full is not None:
            results[_engram_hf_key(table.layer_id)] = full
    return results


def _materialize_full(tensor):
    """Return the unsharded plain tensor behind a state-dict entry lazily."""
    base = tensor.data if hasattr(tensor, "data") else tensor
    if hasattr(base, "full_tensor"):
        return base.full_tensor()
    return base


def save_engram_hf_checkpoint(
    model: torch.nn.Module,
    save_state: Dict[str, torch.Tensor],
    checkpoint_dir: str,
    model_assets_dir: str,
    fqn_to_filename_mapping: Optional[Dict[str, str]],
    weight_transform,
    engram_keys: List[str],
    save_ckpt_dtype: Optional[torch.dtype] = None,
) -> None:
    """Save an HF checkpoint with Host Engram tables and/or lazy per-shard routing."""
    engram_key_set = set(engram_keys)
    engram_state = gather_engram_tables(model) if engram_keys else {}
    if save_ckpt_dtype is not None and engram_state:
        engram_state = {
            key: tensor.to(save_ckpt_dtype) if torch.is_floating_point(tensor) else tensor
            for key, tensor in engram_state.items()
        }

    dcp_to_hf_keys: Dict[str, List[str]] = {}
    hf_sources: Optional[Dict[str, str]] = None
    output_keys_fn = getattr(weight_transform, "dcp_to_hf_output_keys", None)
    if callable(output_keys_fn):
        dcp_to_hf_keys = {key: output_keys_fn(key, tensor) for key, tensor in save_state.items()}
        hf_sources = {hf_key: dcp_key for dcp_key, hf_keys in dcp_to_hf_keys.items() for hf_key in hf_keys}
        ordered_names = [hf_key for hf_keys in dcp_to_hf_keys.values() for hf_key in hf_keys]
    else:
        if weight_transform is not None:
            new_state = {}
            for key, tensor in save_state.items():
                new_state.update(weight_transform.dcp_to_hf(key, tensor))
            save_state = new_state
        ordered_names = list(save_state.keys())
    ordered_names.extend(engram_keys)

    is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    weights_name = SAFE_WEIGHTS_NAME
    weight_map = {}
    shard_files = OrderedDict()
    if fqn_to_filename_mapping:
        for name in ordered_names:
            fname = fqn_to_filename_mapping.get(name)
            if fname is None:
                print_rank(logger.info, f"Skipping weight not in HF weight_map: {name}")
                continue
            weight_map[name] = fname
            shard_files.setdefault(fname, []).append(name)
        if len(weight_map) < len(fqn_to_filename_mapping):
            print_rank(
                logger.info,
                f"Filtered fqn_to_index_mapping from {len(fqn_to_filename_mapping)} to "
                f"{len(weight_map)} keys to match actual model weights.",
            )
    if not shard_files:
        print_rank(
            logger.warning,
            "fqn_to_filename_mapping is None, saved safetensor will be a single file instead of sharded.",
        )
        weight_map = dict.fromkeys(ordered_names, weights_name)
        shard_files[weights_name] = list(ordered_names)

    if is_rank_0:
        missing_engram = [
            key for key in weight_map if key in engram_key_set and key not in engram_state
        ]
        if missing_engram:
            raise RuntimeError(
                f"Failed to gather planned Host Engram tables on rank 0: {missing_engram}"
            )

    num_shards = len(shard_files)
    sync_markers = [Path(checkpoint_dir) / f".hf-save-{i:05d}.done" for i in range(num_shards)]

    if is_rank_0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        if dist.is_initialized():
            for marker in sync_markers:
                marker.unlink(missing_ok=True)

    print_rank(logger.info, "Starting HuggingFace safetensors save from model...")
    if dist.is_initialized():
        dist.barrier()

    total_size = 0
    start_time = time.time()
    for shard_index, (fname, names) in enumerate(shard_files.items()):
        full_state_dict = OrderedDict()
        materialized: Dict[str, Dict[str, torch.Tensor]] = {}
        for name in names:
            if name in engram_key_set:
                tensor = engram_state[name] if is_rank_0 else None
            elif hf_sources is not None:
                source = hf_sources[name]
                if source not in materialized:
                    converted = weight_transform.dcp_to_hf(
                        source, _materialize_full(save_state[source])
                    )
                    planned_keys = set(dcp_to_hf_keys[source])
                    actual_keys = set(converted)
                    if actual_keys != planned_keys:
                        raise RuntimeError(
                            f"dcp_to_hf output keys for {source!r} do not match planned keys: "
                            f"missing={sorted(planned_keys - actual_keys)}, "
                            f"unexpected={sorted(actual_keys - planned_keys)}"
                        )
                    materialized[source] = converted
                tensor = materialized[source][name]
            else:
                tensor = _materialize_full(save_state[name])
            if is_rank_0 and tensor is not None:
                full_state_dict[name] = tensor.detach().cpu()
                total_size += tensor.numel() * get_dtype_size(tensor.dtype)
            del tensor

        if is_rank_0:
            save_state_dict(full_state_dict, os.path.join(checkpoint_dir, fname))
            del full_state_dict
            gc.collect()
        del materialized

        empty_cache()
        if dist.is_initialized():
            synchronize()
            if is_rank_0:
                sync_markers[shard_index].touch(mode=FILE_MODE)
            else:
                if envs.HF_SAVE_WAIT_MODE == "compute":
                    dummy_tensor = torch.ones((1024, 1024), dtype=torch.float16, device=get_device_type())
                    while not sync_markers[shard_index].is_file():
                        torch.matmul(dummy_tensor, dummy_tensor)
                        synchronize()
                    del dummy_tensor
                    empty_cache()
                else:
                    while not sync_markers[shard_index].is_file():
                        time.sleep(1)

    elapsed_time = time.time() - start_time
    print_rank(logger.info, f"HuggingFace safetensors save from live model took {elapsed_time:.2f}s")
    if is_rank_0:
        if num_shards > 1:
            index = {
                "metadata": {"total_size": total_size},
                "weight_map": weight_map,
            }
            with open(os.path.join(checkpoint_dir, SAFE_WEIGHTS_INDEX_NAME), "w", encoding="utf-8") as f:
                f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
            logger.info(f"Model weight splits saved in {checkpoint_dir}.")
        else:
            logger.info(f"Model weights saved at {os.path.join(checkpoint_dir, weights_name)}.")

        save_hf_assets(model_assets_dir, checkpoint_dir)
        logger.info(f"HuggingFace checkpoint saved at {checkpoint_dir} successfully!")

    if dist.is_initialized():
        dist.barrier()
        if is_rank_0:
            for marker in sync_markers:
                marker.unlink(missing_ok=True)


def load_engram_hf_checkpoint(
    model: torch.nn.Module,
    path: str,
    host_engram_tables: List[torch.nn.Module],
    load_rank0_and_broadcast: bool = False,
    load_strict: bool = False,
    enable_lora: bool = False,
    weight_transform=None,
) -> bool:
    """Load an HF checkpoint for a model with Host-offloaded Engram tables.

    Hides owner-local Host Engram weights during dense HF loading so
    ``load_strict=True`` succeeds, then restores owner-local slices.
    """
    original_num_threads = torch.get_num_threads()
    local_world_size = max(1, envs.LOCAL_WORLD_SIZE)
    load_num_threads = max(1, (os.cpu_count() or 1) // local_world_size)
    try:
        torch.set_num_threads(load_num_threads)
        if original_num_threads != load_num_threads:
            print_rank(
                logger.info,
                f"Changed PyTorch CPU thread count from {original_num_threads} to "
                f"{load_num_threads} for HF weight loading.",
            )
        loader = rank0_load_and_broadcast_hf_weights if load_rank0_and_broadcast else load_hf_weights
        with without_host_engram_weights(host_engram_tables):
            loader(
                model=model,
                hf_dir=path,
                enable_lora=enable_lora,
                load_strict=load_strict,
                weight_transform=weight_transform,
            )
    finally:
        torch.set_num_threads(original_num_threads)
        if original_num_threads != load_num_threads:
            print_rank(
                logger.info,
                f"Restored PyTorch CPU thread count from {load_num_threads} to "
                f"{original_num_threads} after HF weight loading.",
            )

    load_engram_tables_from_hf(model, path, strict=load_strict)
    return True


def load_engram_tables_from_hf(
    model,
    hf_dir,
    *,
    strict: bool = False,
    rows_per_chunk: int = _DEFAULT_ENGRAM_ROWS_PER_CHUNK,
) -> None:
    """Fill Host Engram tables from the released keys of an HF checkpoint.

    Each rank copies its owner-local row range in chunks (zeroing alignment
    padding) and synchronizes active elastic buffers. When ``strict=True``,
    missing Host Engram tables raise ``KeyError``; otherwise they warn and keep
    their random initialization.
    """
    tables = iter_host_engram_tables(model)
    if not tables:
        return
    hf_path = Path(hf_dir)
    wanted = {_engram_hf_key(table.layer_id): table for table in tables}
    index_file = find_safetensors_index(hf_path)
    located: Dict[str, Path] = {}
    if index_file is not None:
        weight_map = json.loads(Path(index_file).read_text(encoding="utf-8")).get("weight_map", {})
        for key in wanted:
            filename = weight_map.get(key)
            if filename:
                located[key] = hf_path / filename
    elif (hf_path / SAFE_WEIGHTS_NAME).is_file():
        single_path = hf_path / SAFE_WEIGHTS_NAME
        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            available = set(handle.keys())
        for key in wanted:
            if key in available:
                located[key] = single_path
    if not located:
        if strict:
            raise KeyError(
                f"HuggingFace checkpoint under {hf_dir} is missing Host Engram tables: {sorted(wanted)}."
            )
        logger.warning(
            "HF checkpoint has no Engram tables under %s; Host tables keep their random initialization.",
            hf_dir,
        )
        return

    loaded = 0
    with torch.no_grad():
        for key, table in wanted.items():
            if key not in located:
                if strict:
                    raise KeyError(f"HuggingFace checkpoint under {hf_dir} is missing {key}.")
                logger.warning(
                    "HF checkpoint is missing %s; the table keeps its random initialization.", key
                )
                continue
            with safe_open(str(located[key]), framework="pt", device="cpu") as handle:
                source = handle.get_slice(key)
                total_rows = source.get_shape()[0]
                source_end = min(table.row_start + table.local_rows, table.logical_num_embeddings)
                if source_end > table.row_start and total_rows < source_end:
                    raise ValueError(
                        f"Engram table {key} holds {total_rows} rows, fewer than the local "
                        f"range [{table.row_start}, {source_end})."
                    )
                table.weight.zero_()
                for start in range(table.row_start, source_end, rows_per_chunk):
                    end = min(start + rows_per_chunk, source_end)
                    table.weight[start - table.row_start : end - table.row_start].copy_(
                        source[start:end].to(table.weight.dtype)
                    )
                _sync_table_storage(table)
            loaded += 1
    print_rank(logger.info, f"Loaded {loaded} Host Engram tables from {hf_dir}")


def save_model_engram_state(tables, model_state_dict, save_ckpt_dtype=None) -> Dict:
    """Append Host weights and their layout separately from dense model state."""
    model_state_dict["engram_tables"] = {
        key: (
            table.weight.detach().to(save_ckpt_dtype)
            if save_ckpt_dtype is not None and torch.is_floating_point(table.weight)
            else table.weight.detach()
        )
        for key, table in tables.items()
    }
    model_state_dict["engram_metadata"] = {
        key: engram_table_metadata(table) for key, table in tables.items()
    }
    return model_state_dict


def strip_model_engram_state(model_state_dict: Dict) -> Dict:
    """Drop DCP-internal Host Engram payload keys before HF export."""
    model_state_dict.pop("engram_tables", None)
    model_state_dict.pop("engram_metadata", None)
    return model_state_dict


def restore_model_engram_state(tables, model, state_dict, logger=logger) -> None:
    """Restore Host table shards from a DCP model state dict.

    Dense weights always restore through ``set_model_state_dict`` with Host
    table parameters hidden so checkpoints without Engram state (e.g. offline
    hf_to_dcp products) leave Host tables at their random initialization
    instead of failing strict dense loading.
    """
    from torch.distributed.checkpoint.state_dict import set_model_state_dict

    model_state_dict = dict(state_dict)
    table_state = model_state_dict.pop("engram_tables", None)
    table_metadata = model_state_dict.pop("engram_metadata", None)
    if table_state and not table_metadata:
        raise ValueError("Engram checkpoint is missing engram_metadata for engram_tables.")
    if table_state and table_metadata:
        for key, table in tables.items():
            expected = engram_table_metadata(table)
            if table_metadata.get(key) != expected:
                raise ValueError(
                    f"Engram checkpoint metadata does not match {key}: {table_metadata.get(key)} != {expected}."
                )
    with without_host_engram_weights(tables.values()):
        set_model_state_dict(model=model, model_state_dict=model_state_dict)
    if table_state and table_metadata:
        for key, table in tables.items():
            table.weight.copy_(table_state[key])
            _sync_table_storage(table)
    else:
        logger.warning(
            "Checkpoint has no Engram state; Host tables keep their random initialization."
        )


def save_sparse_optimizer_engram_state(sparse_optimizer, tables) -> Dict:
    """Materialize lazy sparse moments and serialize owner-local optimizer state."""
    for table in tables:
        sparse_optimizer.initialize_state(table.weight)
    suffix = tables[0]._checkpoint_suffix()
    return {f"sparse_adam{suffix}": sparse_optimizer.state_dict()}


def load_sparse_optimizer_engram_state(sparse_optimizer, tables, sparse_state: Dict) -> None:
    """Restore owner-local sparse optimizer state."""
    suffix = tables[0]._checkpoint_suffix()
    sparse_optimizer.load_state_dict(sparse_state[f"sparse_adam{suffix}"])


ENGRAM_SHARD_KEY = re.compile(r"^(?:model\.){1,2}engram_tables\.layer_(\d+)\.(?:ep|vp)_shard_(\d+)_of_(\d+)$")
ENGRAM_META_KEY = re.compile(r"^(?:model\.){1,2}engram_metadata\.layer_(\d+)\.(?:ep|vp)_shard_(\d+)_of_(\d+)\.(\w+)$")


def has_engram_dcp_state(metadata) -> bool:
    """Fast check so non-Engram DCP checkpoints skip regex scanning."""
    return any("engram_tables." in fqn for fqn in metadata.state_dict_metadata)


def internal_engram_dcp_keys(metadata) -> set:
    """DCP-internal Engram shard/metadata FQNs that must not reach the weight
    transform during unindexed exports."""
    if not has_engram_dcp_state(metadata):
        return set()
    return {
        fqn
        for fqn in metadata.state_dict_metadata
        if ENGRAM_SHARD_KEY.match(fqn) or ENGRAM_META_KEY.match(fqn)
    }


def collect_engram_tables(
    load_dir: str | Path,
    metadata,
) -> Dict[str, torch.Tensor]:
    """Rebuild released-checkpoint Engram tables from per-rank DCP shards.

    Each shard streams one at a time into a preallocated host buffer; trailing
    alignment rows are trimmed to ``logical_num_embeddings``.
    """
    if not has_engram_dcp_state(metadata):
        return {}

    shards: dict[tuple[int, int], dict[int, str]] = defaultdict(dict)
    meta_fqns: dict[tuple[int, int], dict[str, str]] = defaultdict(dict)
    for fqn in metadata.state_dict_metadata:
        m = ENGRAM_SHARD_KEY.match(fqn)
        if m:
            layer, rank, size = int(m.group(1)), int(m.group(2)), int(m.group(3))
            shards[(layer, size)][rank] = fqn
            continue
        m = ENGRAM_META_KEY.match(fqn)
        if m:
            layer, rank, size, field = (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4))
            meta_fqns[(layer, size)][field] = fqn
    if not shards:
        return {}

    layouts: dict[tuple[int, int], tuple[list[tuple[str, int]], int, torch.dtype]] = {}
    total_bytes = 0
    for (layer, ep_size), shard_fqns in sorted(shards.items()):
        missing = [rank for rank in range(ep_size) if rank not in shard_fqns]
        if missing:
            logger.warning(
                "Engram table for layer %d is missing shards %s; skipping it.", layer, missing
            )
            continue
        pieces = [
            (fqn, metadata.state_dict_metadata[fqn].size[0])
            for _, fqn in sorted(shard_fqns.items())
        ]
        first_meta = metadata.state_dict_metadata[shard_fqns[0]]
        dim = first_meta.size[1]
        shard_dtype = first_meta.properties.dtype
        total_bytes += sum(rows for _, rows in pieces) * dim * get_dtype_size(shard_dtype)
        layouts[(layer, ep_size)] = (pieces, dim, shard_dtype)
    ensure_host_memory(
        total_bytes,
        hint="Run offline dcp_to_hf on a host with more available CPU memory.",
    )

    tables: dict[str, torch.Tensor] = {}
    for (layer, ep_size), (pieces, dim, shard_dtype) in sorted(layouts.items()):
        padded_rows = sum(rows for _, rows in pieces)
        physical = torch.empty(padded_rows, dim, dtype=shard_dtype)
        offset = 0
        for fqn, rows in pieces:
            entries = load_dcp_entries(load_dir, metadata, [fqn])
            piece = entries[fqn]
            physical[offset : offset + rows].copy_(piece)
            offset += rows
            del entries, piece

        logical_rows = padded_rows
        meta_fqn = meta_fqns.get((layer, ep_size))
        if meta_fqn and "logical_num_embeddings" in meta_fqn:
            meta_fqn = meta_fqn["logical_num_embeddings"]
            logical_value = load_dcp_entries(load_dir, metadata, [meta_fqn]).get(meta_fqn)
            if logical_value is not None:
                logical_rows = min(logical_rows, int(logical_value))

        hf_key = _engram_hf_key(layer)
        tables[hf_key] = physical[:logical_rows].contiguous()
        logger.info(
            "Rebuilt Engram table for layer %d: %d rows x %d dims from %d shards.",
            layer, logical_rows, dim, ep_size,
        )
    return tables
