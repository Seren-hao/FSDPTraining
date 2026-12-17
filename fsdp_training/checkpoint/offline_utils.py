"""Shard-aware offline HF and DCP checkpoint conversion utilities."""

from __future__ import annotations

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from tqdm import tqdm
from fsdp_training.checkpoint.dcp_utils import (
    extract_metadata,
    load_dcp_entries,
    load_metadata,
    merge_meta_info,
    partial_load_dcp_state_dict,
    partial_save_dcp_state_dict,
    save_metadata,
)
from fsdp_training.checkpoint.engram_utils import (
    collect_engram_tables,
    internal_engram_dcp_keys,
)
from fsdp_training.checkpoint.hf_utils import (
    find_safetensors_index,
    merge_lora_weights,
    save_hf_assets,
)
from fsdp_training.checkpoint.quant_utils import copy_hf_assets, strip_quantization_config
from fsdp_training.checkpoint.utils import get_checkpoint_name, read_metadata
from fsdp_training.utils.constants import (
    DCP_CHECKPOINT_VERSION,
    DIR_MODE,
    FILE_MODE,
    LATEST_TXT,
    LORA_A_SUFFIX,
    LORA_B_SUFFIX,
)

logger = logging.getLogger(__name__)


def set_directory_permissions(target_dir: str | Path) -> None:
    """Apply the repository checkpoint permissions to a directory tree."""
    target_dir = Path(target_dir)
    target_dir.chmod(DIR_MODE)
    try:
        for root, dirs, files in os.walk(target_dir):
            root_path = Path(root)
            for directory in dirs:
                (root_path / directory).chmod(DIR_MODE)
            for filename in files:
                (root_path / filename).chmod(FILE_MODE)
    except OSError as error:
        raise OSError(f"Failed to set checkpoint permissions under {target_dir}") from error


def _prepare_empty_output_dir(path: str | Path) -> Path:
    output = Path(path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _assert_transform_drained(weight_transform) -> None:
    """Fail when a stateful transform still waits for companion tensors."""
    if weight_transform is None:
        return
    pending = {
        name: sorted(value)[:5]
        for name, value in vars(weight_transform).items()
        if name.startswith("_buffered") and isinstance(value, dict) and value
    }
    if pending:
        raise RuntimeError(
            "Weight transform ended with incomplete buffered tensor groups: "
            f"{pending}"
        )


def locate_dcp_storage_dir(load_dir: str | Path) -> Path:
    """Locate the directory that contains DCP metadata and shard files."""
    load_path = Path(load_dir)
    if (load_path / ".metadata").is_file():
        return load_path
    if not load_path.is_dir():
        raise NotADirectoryError(f"DCP directory does not exist: {load_path}")

    tracker = load_path / LATEST_TXT
    if tracker.is_file():
        iteration, release = read_metadata(tracker)
        checkpoint_path = Path(
            get_checkpoint_name(str(load_path), iteration, release)
        )
        if (checkpoint_path / ".metadata").is_file():
            return checkpoint_path
        raise FileNotFoundError(
            f"DCP tracker points to a checkpoint without .metadata: {checkpoint_path}"
        )

    candidates = []
    release_path = load_path / "release"
    if (release_path / ".metadata").is_file():
        candidates.append(release_path)
    candidates.extend(
        path
        for path in sorted(load_path.glob("iter_*"))
        if (path / ".metadata").is_file()
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"DCP .metadata not found under {load_path}")
    raise ValueError(
        f"Multiple DCP checkpoints found under {load_path}; "
        f"pass one concrete directory or restore {LATEST_TXT}: {candidates}"
    )


def _load_weight_map(index_file: str | Path) -> dict[str, str]:
    with Path(index_file).open("r", encoding="utf-8") as file:
        return json.load(file)["weight_map"]


def _check_shard_files_exist(directory: Path, filenames) -> None:
    missing = sorted(name for name in filenames if not (directory / name).is_file())
    if missing:
        raise FileNotFoundError(
            f"Safetensors shards referenced by the index are missing under "
            f"{directory}: {missing}"
        )


def _list_hf_shard_files(hf_path: Path) -> list[Path]:
    """List HF shards from the index when present, otherwise from the directory."""
    index_file = find_safetensors_index(hf_path)
    if index_file is not None:
        filenames = set(_load_weight_map(index_file).values())
        _check_shard_files_exist(hf_path, filenames)
        files = [hf_path / name for name in sorted(filenames)]
    else:
        files = sorted(hf_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors files found under {hf_path}")
    return files


def _process_single_hf_file(
    idx: int,
    safe_path: str,
    save_path: str,
    weight_transform,
    add_checkpoint_version: bool,
    transform_lock: Optional[threading.Lock],
):
    state_dict = load_file(safe_path, device="cpu")
    converted_state_dict = {}
    lock_context = transform_lock if transform_lock is not None else nullcontext()
    with lock_context:
        for key, tensor in state_dict.items():
            converted = weight_transform.hf_to_dcp(key, tensor)
            if converted is None:
                continue
            converted_key, converted_tensor = converted
            converted_state_dict[converted_key] = converted_tensor

    save_dict = {"model": converted_state_dict}
    if add_checkpoint_version:
        save_dict["checkpoint_version"] = DCP_CHECKPOINT_VERSION
    writer = FileSystemWriter(Path(save_path))
    metadata, writes = partial_save_dcp_state_dict(
        save_dict,
        writer,
        part_idx=idx,
    )
    return idx, metadata, writes


def hf_to_dcp_sharded(
    hf_dir: str,
    dcp_dir: str,
    weight_transform,
    num_workers: int = 0,
) -> None:
    """Convert HF safetensor shards into a DCP release checkpoint."""
    hf_path = Path(hf_dir)
    if not hf_path.is_dir():
        raise NotADirectoryError(f"HF checkpoint directory does not exist: {hf_path}")
    files = _list_hf_shard_files(hf_path)

    save_root = _prepare_empty_output_dir(dcp_dir)
    save_path = save_root / "release"
    save_path.mkdir(parents=True, exist_ok=False)
    final_writer = FileSystemWriter(save_path)
    transform_lock = threading.Lock() if num_workers > 0 else None
    tasks = [
        (
            idx,
            str(safe_path),
            str(save_path),
            weight_transform,
            idx == 0,
            transform_lock,
        )
        for idx, safe_path in enumerate(files)
    ]

    metadata_parts = [None] * len(tasks)
    write_parts = [None] * len(tasks)
    if num_workers > 0 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_process_single_hf_file, *task) for task in tasks]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Converting HF shards",
            ):
                idx, metadata, writes = future.result()
                metadata_parts[idx] = metadata
                write_parts[idx] = writes
    else:
        for task in tqdm(tasks, desc="Converting HF shards"):
            idx, metadata, writes = _process_single_hf_file(*task)
            metadata_parts[idx] = metadata
            write_parts[idx] = writes

    _assert_transform_drained(weight_transform)
    merged_metadata = merge_meta_info(metadata_parts)
    save_metadata(merged_metadata, write_parts, final_writer)
    (save_root / LATEST_TXT).write_text("release", encoding="utf-8")
    set_directory_permissions(save_root)


def get_single_safetensors_filename(directory: Path) -> str:
    files = sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.name.endswith(".safetensors")
    )
    return files[0] if len(files) == 1 else "model.safetensors"


def _is_mtp_key(key: str) -> bool:
    return key.startswith(("mtp.", "model.mtp."))


def _merge_lora_keys_from_dcp(
    load_dir: str | Path,
    metadata,
    weight_transform,
    scaling: float,
) -> tuple[dict[str, torch.Tensor], set[str]]:
    """Merge DCP-stored LoRA adapters into their frozen base weights.

    Checkpoints saved with ``lora.enable`` keep the untouched base weight
    (``<prefix>.weight``, normalized by ``remove_base_layer_keys``) beside the
    separate ``<prefix>.lora_{A,B}.default.weight`` adapters. Rebuilding
    ``W + scaling * B @ A`` here reproduces the online ``save_format: "hf"``
    merged export; without it the adapters are silently dropped by the HF
    weight_map routing and the export degrades to the base model.

    Adapters are tiny (``rank x in`` plus ``out x rank`` per target), so all
    affected tensors are loaded eagerly. Returns ``(overrides, dropped_dcp_keys)``
    where ``overrides`` maps released HF keys to the merged tensors and
    ``dropped_dcp_keys`` lists the DCP keys (merged base keys and the adapter
    entries) that must be removed from the per-shard routing: the frozen base
    values otherwise shadow the merged ones via the ``setdefault`` backfill,
    and unindexed (``allowed_hf_keys is None``) shards would leak the raw
    adapters into the export.
    """
    a_keys = sorted(
        fqn for fqn in metadata.state_dict_metadata if fqn.endswith(LORA_A_SUFFIX)
    )
    if not a_keys:
        logger.warning(
            "LoRA scaling was provided but the checkpoint stores no %s adapters; nothing to merge.",
            LORA_A_SUFFIX,
        )
        return {}, set()

    needed = []
    for a_key in a_keys:
        prefix = a_key.removesuffix(LORA_A_SUFFIX)
        needed.extend((f"{prefix}.weight", a_key, f"{prefix}{LORA_B_SUFFIX}"))
    missing = [fqn for fqn in needed if fqn not in metadata.state_dict_metadata]
    if missing:
        raise KeyError(f"LoRA merge is missing expected DCP keys: {missing}")

    entries = load_dcp_entries(load_dir, metadata, needed)
    overrides: dict[str, torch.Tensor] = {}
    dropped_dcp_keys: set[str] = set(needed)
    for a_key in a_keys:
        prefix = a_key.removesuffix(LORA_A_SUFFIX)
        base_key = f"{prefix}.weight"
        b_key = f"{prefix}{LORA_B_SUFFIX}"
        merged = merge_lora_weights(
            {base_key: entries[base_key], a_key: entries[a_key], b_key: entries[b_key]},
            scaling=scaling,
        )
        # Strip one leading container segment, mirroring
        # _process_single_dcp_shard, so the pipeline sees at most one
        # ``model.`` prefix and emits the released key.
        transform_key = base_key.removeprefix("model.")
        for hf_key, hf_tensor in weight_transform.dcp_to_hf(transform_key, merged[base_key]).items():
            overrides[hf_key] = hf_tensor
        logger.info("Merged LoRA adapter %s into %s (scaling=%g).", prefix, transform_key, scaling)
    return overrides, dropped_dcp_keys


def has_mtp_expert_weights(load_dir: str | Path) -> bool:
    storage_path = locate_dcp_storage_dir(load_dir)
    metadata = load_metadata(FileSystemReader(str(storage_path)))
    return any(
        "mtp.layers." in key and ".mlp.experts." in key
        for key in metadata.state_dict_metadata
    )


def load_origin_mtp_weights(origin_hf_dir: str | Path):
    origin_dir = Path(origin_hf_dir)
    index_file = find_safetensors_index(origin_dir)
    if index_file is not None:
        weight_map = _load_weight_map(index_file)
        mtp_keys = [key for key in weight_map if _is_mtp_key(key)]
        mtp_files = {weight_map[key] for key in mtp_keys}
    else:
        mtp_files = {get_single_safetensors_filename(origin_dir)}
        mtp_keys = None
    _check_shard_files_exist(origin_dir, mtp_files)

    state_dict = {}
    for shard in mtp_files:
        shard_state = load_file(origin_dir / shard, device="cpu")
        keys = mtp_keys if mtp_keys is not None else shard_state.keys()
        for key in keys:
            if _is_mtp_key(key) and key in shard_state:
                state_dict[key] = shard_state[key]
    return state_dict


def _process_single_dcp_shard(
    idx: int,
    safetensor_file: str,
    selected_dcp_keys,
    allowed_hf_keys,
    extra_weights,
    load_dir: str | Path,
    save_dir: str | Path,
    metadata,
    weight_transform,
    to_bf16: bool,
    transform_lock: Optional[threading.Lock],
):
    converted_state = {}
    if selected_dcp_keys:
        reader = FileSystemReader(str(load_dir))
        partial_metadata = extract_metadata(list(selected_dcp_keys), metadata)
        partial_state = partial_load_dcp_state_dict(partial_metadata, reader)
        partial_state = partial_state.get("model", partial_state)

        lock_context = transform_lock if transform_lock is not None else nullcontext()
        with lock_context:
            for key, tensor in partial_state.items():
                converted = weight_transform.dcp_to_hf(key, tensor)
                for converted_key, converted_tensor in converted.items():
                    if allowed_hf_keys is not None and converted_key not in allowed_hf_keys:
                        continue
                    converted_state[converted_key] = converted_tensor

    # Weights restored from the original HF checkpoint only fill keys that the
    # DCP checkpoint does not provide.
    for key, tensor in (extra_weights or {}).items():
        converted_state.setdefault(key, tensor)

    if to_bf16:
        converted_state = {
            key: tensor.to(dtype=torch.bfloat16) if torch.is_floating_point(tensor) else tensor
            for key, tensor in converted_state.items()
        }

    if not converted_state:
        return idx, safetensor_file, {}

    save_file(
        converted_state,
        Path(save_dir) / safetensor_file,
        metadata={"format": "pt"},
    )
    written = {
        key: tensor.numel() * tensor.element_size()
        for key, tensor in converted_state.items()
    }
    return idx, safetensor_file, written


def _predict_hf_keys(dcp_fqn: str, tensor_metadata, weight_transform) -> set[str]:
    """Predict reverse-converted HF keys without materializing checkpoint data."""
    if not dcp_fqn.startswith("model.") or not hasattr(tensor_metadata, "size"):
        return set()
    dcp_key = dcp_fqn.removeprefix("model.")
    dtype = tensor_metadata.properties.dtype
    placeholder = torch.empty(tuple(tensor_metadata.size), dtype=dtype, device="meta")
    return set(weight_transform.dcp_to_hf(dcp_key, placeholder))


def _check_expected_hf_keys(expected_keys: set[str], available_keys: set[str], ignorable_keys=()) -> None:
    """Fail on missing regular weights and warn on missing MTP weights.

    ``ignorable_keys`` carries origin-HF keys that the training model never
    stores (e.g. FP8 ``.scale`` tensors); a pipeline declares them through
    ``WeightTransformPipeline.ignore_keys``."""
    missing = expected_keys - available_keys - set(ignorable_keys)
    missing_regular = sorted(key for key in missing if not _is_mtp_key(key))
    if missing_regular:
        raise RuntimeError(
            f"{len(missing_regular)} weights in the original HF index cannot be "
            f"produced from the DCP checkpoint, for example: {missing_regular[:5]}"
        )
    missing_mtp = sorted(key for key in missing if _is_mtp_key(key))
    if missing_mtp:
        logger.warning(
            "%d MTP weights are absent from the DCP checkpoint and will not be "
            "exported; pass --keep_origin_mtp_weights to keep the original ones. "
            "Examples: %s",
            len(missing_mtp),
            missing_mtp[:5],
        )


def _save_hf_index(index_file: Path, output_path: Path, written_parts) -> None:
    """Write an index that matches the exported shards."""
    with index_file.open("r", encoding="utf-8") as file:
        index = json.load(file)
    weight_map = {}
    total_size = 0
    for filename, written in written_parts:
        for key, nbytes in written.items():
            weight_map[key] = filename
            total_size += nbytes
    index_metadata = dict(index.get("metadata") or {})
    index_metadata["total_size"] = total_size
    index["metadata"] = index_metadata
    index["weight_map"] = dict(sorted(weight_map.items()))
    with (output_path / index_file.name).open("w", encoding="utf-8") as file:
        json.dump(index, file, indent=2)
        file.write("\n")


def merge_dcp_to_hf_sharded(
    load_dir: str | Path,
    save_dir: str | Path,
    model_assets_dir: str | Path,
    weight_transform,
    to_bf16: bool = False,
    num_workers: int = 0,
    keep_origin_mtp_weights: bool = False,
    lora_scaling: Optional[float] = None,
) -> None:
    """Convert a DCP checkpoint directory into HF-compatible safetensors.

    With ``lora_scaling`` (the training ``lora_alpha / lora_rank``), LoRA
    adapters stored in the checkpoint are merged into their base weights so
    the export matches the online ``save_format: "hf"`` merged output.
    """
    storage_path = locate_dcp_storage_dir(load_dir)
    assets_path = Path(model_assets_dir)
    if not assets_path.is_dir():
        raise NotADirectoryError(f"Original HF directory does not exist: {assets_path}")
    output_path = _prepare_empty_output_dir(save_dir)

    origin_mtp_weights = {}
    if keep_origin_mtp_weights and not has_mtp_expert_weights(storage_path):
        origin_mtp_weights = load_origin_mtp_weights(assets_path)

    reader = FileSystemReader(str(storage_path))
    metadata = load_metadata(reader)
    engram_tables = collect_engram_tables(storage_path, metadata)
    # Merge LoRA adapters before the routing pass so the merged values (not
    # the frozen DCP ones) reach the export.
    lora_overrides: dict[str, torch.Tensor] = {}
    lora_dcp_keys: set[str] = set()
    if lora_scaling is not None:
        if weight_transform is None:
            raise ValueError(
                "lora_scaling requires a registered weight transform pipeline "
                "to map merged weights onto the released keys."
            )
        lora_overrides, lora_dcp_keys = _merge_lora_keys_from_dcp(
            storage_path, metadata, weight_transform, lora_scaling
        )
    index_file = find_safetensors_index(assets_path)
    tasks = []
    if index_file is not None:
        weight_map = _load_weight_map(index_file)
        file_to_hf_keys = {}
        for hf_key, filename in weight_map.items():
            file_to_hf_keys.setdefault(filename, set()).add(hf_key)

        # Derive the reverse routing from DCP metadata with meta tensors. This
        # covers both explicit mappings (for example MTP experts) and dynamic
        # transforms such as fused QKV/MLP/conv weights without loading data.
        predicted_keys = set()
        file_to_dcp_keys = {filename: set() for filename in file_to_hf_keys}
        for dcp_fqn, tensor_metadata in metadata.state_dict_metadata.items():
            predicted_hf_keys = _predict_hf_keys(
                dcp_fqn,
                tensor_metadata,
                weight_transform,
            )
            predicted_keys |= predicted_hf_keys
            for filename, hf_keys in file_to_hf_keys.items():
                if predicted_hf_keys & hf_keys:
                    file_to_dcp_keys[filename].add(dcp_fqn)

        # Validate before writing anything so an incomplete export fails fast.
        ignorable_keys = getattr(weight_transform, "ignore_keys", frozenset())
        _check_expected_hf_keys(
            set(weight_map), predicted_keys | set(origin_mtp_weights), ignorable_keys
        )

        # Merged LoRA base weights arrive via extra_weights; drop their DCP
        # keys (and the raw adapter entries) from the routing so the frozen
        # values loaded there cannot shadow the merged ones.
        for keys in file_to_dcp_keys.values():
            keys -= lora_dcp_keys

        for idx, (filename, hf_keys) in enumerate(sorted(file_to_hf_keys.items())):
            extra_weights = {
                key: tensor
                for source in (origin_mtp_weights, engram_tables, lora_overrides)
                for key, tensor in source.items()
                if weight_map.get(key) == filename
            }
            tasks.append(
                (idx, filename, file_to_dcp_keys[filename], hf_keys, extra_weights, storage_path)
            )
    else:
        filename = get_single_safetensors_filename(assets_path)
        single_extra = {**origin_mtp_weights, **engram_tables, **lora_overrides}
        lora_adapter_keys = {
            fqn
            for fqn in metadata.state_dict_metadata
            if fqn.endswith((LORA_A_SUFFIX, LORA_B_SUFFIX))
        }
        # Non-empty only for checkpoints with Host Engram tables; drop raw
        # shard/metadata keys so only rebuilt tables (via extra_weights) export.
        engram_internal_keys = internal_engram_dcp_keys(metadata)
        tasks.append(
            (
                0,
                filename,
                set(metadata.state_dict_metadata) - lora_dcp_keys - lora_adapter_keys - engram_internal_keys,
                None,
                single_extra,
                storage_path,
            )
        )

    prepare_hf_export = getattr(weight_transform, "prepare_hf_export", None)
    if prepare_hf_export is not None:
        prepare_hf_export(assets_path)
    save_hf_assets(assets_path, output_path, include_generation_config=True)

    transform_lock = threading.Lock() if num_workers > 0 else None
    full_tasks = [
        (*task, output_path, metadata, weight_transform, to_bf16, transform_lock)
        for task in tasks
    ]
    written_parts = [None] * len(full_tasks)
    if num_workers > 0 and len(full_tasks) > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_process_single_dcp_shard, *task) for task in full_tasks]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Converting DCP shards",
            ):
                idx, filename, written = future.result()
                written_parts[idx] = (filename, written)
    else:
        for task in tqdm(full_tasks, desc="Converting DCP shards"):
            idx, filename, written = _process_single_dcp_shard(*task)
            written_parts[idx] = (filename, written)

    if index_file is not None:
        _save_hf_index(Path(index_file), output_path, written_parts)
    set_directory_permissions(output_path)


def _process_single_hf_weight_file(
    idx: int,
    safe_path: Path,
    output_path: Path,
    convert,
    transform_lock: Optional[threading.Lock],
):
    """Convert one HF shard with ``convert(key, tensor) -> dict`` and save it under the same file name."""
    state_dict = load_file(str(safe_path), device="cpu")
    converted_state_dict = {}
    lock_context = transform_lock if transform_lock is not None else nullcontext()
    with lock_context:
        for key, tensor in state_dict.items():
            converted_state_dict.update(convert(key, tensor))
    del state_dict
    written = {}
    if converted_state_dict:
        converted_state_dict = {key: tensor.contiguous() for key, tensor in converted_state_dict.items()}
        save_file(converted_state_dict, str(output_path / safe_path.name), metadata={"format": "pt"})
        written = {
            key: tensor.numel() * tensor.element_size()
            for key, tensor in converted_state_dict.items()
        }
    return idx, safe_path.name, written


def _convert_hf_weight_files(
    hf_dir: str | Path,
    save_dir: str | Path,
    convert,
    weight_transform,
    num_workers: int,
    desc: str,
) -> Path:
    """Run ``convert`` over every HF shard, keep the shard file names and write a matching index."""
    hf_path = Path(hf_dir)
    if not hf_path.is_dir():
        raise NotADirectoryError(f"HF checkpoint directory does not exist: {hf_path}")
    files = _list_hf_shard_files(hf_path)
    output_path = _prepare_empty_output_dir(save_dir)

    transform_lock = threading.Lock() if num_workers > 0 else None
    tasks = [(idx, path, output_path, convert, transform_lock) for idx, path in enumerate(files)]
    written_parts = [None] * len(tasks)
    if num_workers > 0 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_process_single_hf_weight_file, *task) for task in tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                idx, filename, written = future.result()
                written_parts[idx] = (filename, written)
    else:
        for task in tqdm(tasks, desc=desc):
            idx, filename, written = _process_single_hf_weight_file(*task)
            written_parts[idx] = (filename, written)

    _assert_transform_drained(weight_transform)
    index_file = find_safetensors_index(hf_path)
    if index_file is not None:
        _save_hf_index(Path(index_file), output_path, written_parts)
    return output_path


def dequantize_hf_sharded(
    hf_dir: str | Path,
    save_dir: str | Path,
    weight_transform,
    num_workers: int = 0,
) -> None:
    """Convert a quantized HF checkpoint into a high-precision HF checkpoint.

    Each tensor goes through ``weight_transform.dequantize``. A tensor emitted
    after its group completes is written to the shard being processed, so the
    output index is rebuilt from what was written. Every non-weight asset is
    copied unchanged; only the stale ``quantization_config`` is removed from
    ``config.json``.
    """

    def convert(key, tensor):
        converted = weight_transform.dequantize(key, tensor)
        return {} if converted is None else {converted[0]: converted[1]}

    output_path = _convert_hf_weight_files(
        hf_dir, save_dir, convert, weight_transform, num_workers, desc="Dequantizing HF shards"
    )
    copy_hf_assets(hf_dir, output_path)
    strip_quantization_config(output_path / "config.json")
    set_directory_permissions(output_path)


def quantize_hf_sharded(
    hf_dir: str | Path,
    save_dir: str | Path,
    origin_hf_dir: str | Path,
    weight_transform,
    num_workers: int = 0,
) -> None:
    """Convert a high-precision HF checkpoint back into the quantized format of ``origin_hf_dir``.

    Each tensor goes through ``weight_transform.quantize``; the transform reads
    the quantized layout from ``origin_hf_dir``. Non-weight assets, including
    ``quantization_config``, are copied from ``origin_hf_dir``.
    """
    origin_path = Path(origin_hf_dir)
    if not origin_path.is_dir():
        raise NotADirectoryError(f"Original quantized HF directory does not exist: {origin_path}")
    output_path = _convert_hf_weight_files(
        hf_dir, save_dir, weight_transform.quantize, weight_transform, num_workers, desc="Quantizing HF shards"
    )
    copy_hf_assets(origin_path, output_path)
    set_directory_permissions(output_path)
