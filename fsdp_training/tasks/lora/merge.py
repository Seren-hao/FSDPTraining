"""Merge a FSDPTraining LoRA adapter into a sharded Hugging Face model."""

import argparse
import json
from pathlib import Path
import shutil
from typing import Dict, Iterable, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME


LORA_A_SUFFIX = ".lora_A.default.weight"
LORA_B_SUFFIX = ".lora_B.default.weight"


def _load_safetensors(path: Path) -> Dict[str, torch.Tensor]:
    with safe_open(path, framework="pt", device="cpu") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}


def _adapter_settings(
    adapter_path: Path,
    lora_alpha: Optional[float],
    lora_rank: Optional[int],
) -> Tuple[float, int]:
    config_path = adapter_path.parent / "adapter_config.json"
    config = {}
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    alpha = lora_alpha if lora_alpha is not None else config.get("lora_alpha")
    rank = lora_rank if lora_rank is not None else config.get("r")
    if alpha is None or rank is None:
        raise ValueError(
            "LoRA alpha/rank are required. Put adapter_config.json next to the adapter "
            "or pass --lora-alpha and --lora-rank."
        )
    if int(rank) <= 0:
        raise ValueError("LoRA rank must be greater than zero.")
    return float(alpha), int(rank)


def _target_layers(
    adapter_state: Dict[str, torch.Tensor],
    target_modules: Optional[Iterable[str]] = None,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    filters = tuple(target_modules or ())
    targets: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for key, lora_a in adapter_state.items():
        if not key.endswith(LORA_A_SUFFIX):
            continue
        adapter_prefix = key.removesuffix(LORA_A_SUFFIX)
        base_prefix = adapter_prefix.replace(".base_layer", "")
        if filters and not any(module in base_prefix for module in filters):
            continue
        lora_b_key = f"{adapter_prefix}{LORA_B_SUFFIX}"
        if lora_b_key not in adapter_state:
            raise ValueError(f"Missing LoRA B tensor for '{adapter_prefix}'.")
        targets[base_prefix] = (lora_a, adapter_state[lora_b_key])
    if not targets:
        raise ValueError("The adapter does not contain any matching LoRA A/B tensor pairs.")
    return targets


def _base_shards(base_dir: Path) -> Tuple[Dict[str, str], Tuple[str, ...]]:
    index_path = base_dir / SAFE_WEIGHTS_INDEX_NAME
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as handle:
            weight_map = json.load(handle)["weight_map"]
        return weight_map, tuple(sorted(set(weight_map.values())))
    single_path = base_dir / SAFE_WEIGHTS_NAME
    if single_path.is_file():
        state = _load_safetensors(single_path)
        return {key: SAFE_WEIGHTS_NAME for key in state}, (SAFE_WEIGHTS_NAME,)
    raise FileNotFoundError(f"No Hugging Face safetensors weights found in {base_dir}.")


def _prepare_output(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)


def _copy_assets(base_dir: Path, output_dir: Path, shard_names: Iterable[str]) -> None:
    excluded = set(shard_names)
    excluded.add(SAFE_WEIGHTS_INDEX_NAME)
    for item in base_dir.iterdir():
        if item.name in excluded:
            continue
        destination = output_dir / item.name
        if item.is_dir():
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)


def merge_lora_checkpoint(
    base_hf_dir: str,
    lora_safetensors: str,
    output_dir: str,
    lora_alpha: Optional[float] = None,
    lora_rank: Optional[int] = None,
    target_modules: Optional[Iterable[str]] = None,
    device: str = "cpu",
) -> int:
    """Merge LoRA weights shard by shard and return the merged layer count."""
    base_dir = Path(base_hf_dir).expanduser().resolve()
    adapter_path = Path(lora_safetensors).expanduser().resolve()
    merged_dir = Path(output_dir).expanduser().resolve()
    if device not in {"cpu", "npu"}:
        raise ValueError("device must be 'cpu' or 'npu'.")
    if device == "npu" and not hasattr(torch, "npu"):
        raise RuntimeError("NPU merge requested but torch.npu is unavailable.")

    adapter_state = _load_safetensors(adapter_path)
    targets = _target_layers(adapter_state, target_modules)
    alpha, rank = _adapter_settings(adapter_path, lora_alpha, lora_rank)
    scaling = alpha / rank
    weight_map, shard_names = _base_shards(base_dir)
    missing = {f"{prefix}.weight" for prefix in targets} - set(weight_map)
    if missing:
        raise KeyError(f"Adapter targets are absent from the base checkpoint: {sorted(missing)}")

    _prepare_output(merged_dir)
    _copy_assets(base_dir, merged_dir, shard_names)
    merged_count = 0
    for shard_name in shard_names:
        state = _load_safetensors(base_dir / shard_name)
        for prefix, (lora_a, lora_b) in targets.items():
            base_key = f"{prefix}.weight"
            if base_key not in state:
                continue
            base_weight = state[base_key]
            delta = lora_b.to(device=device, dtype=torch.float32) @ lora_a.to(
                device=device, dtype=torch.float32
            )
            if tuple(delta.shape) != tuple(base_weight.shape):
                raise ValueError(
                    f"LoRA update shape mismatch for '{base_key}': "
                    f"update {tuple(delta.shape)}, base {tuple(base_weight.shape)}."
                )
            state[base_key] = (
                base_weight.to(device=device, dtype=torch.float32) + scaling * delta
            ).to(device="cpu", dtype=base_weight.dtype)
            merged_count += 1
        save_file(state, merged_dir / shard_name, metadata={"format": "pt"})
        if device == "npu":
            torch.npu.empty_cache()

    index_path = base_dir / SAFE_WEIGHTS_INDEX_NAME
    if index_path.is_file():
        shutil.copy2(index_path, merged_dir / SAFE_WEIGHTS_INDEX_NAME)
    if merged_count != len(targets):
        raise RuntimeError(f"Merged {merged_count} of {len(targets)} adapter target layers.")
    return merged_count


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-hf-dir", required=True)
    parser.add_argument("--lora-safetensors", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lora-alpha", type=float)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--target-modules", nargs="+")
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    merged_count = merge_lora_checkpoint(
        base_hf_dir=args.base_hf_dir,
        lora_safetensors=args.lora_safetensors,
        output_dir=args.output_dir,
        lora_alpha=args.lora_alpha,
        lora_rank=args.lora_rank,
        target_modules=args.target_modules,
        device=args.device,
    )
    print(f"Merged {merged_count} LoRA layers into {args.output_dir}")


if __name__ == "__main__":
    main()
