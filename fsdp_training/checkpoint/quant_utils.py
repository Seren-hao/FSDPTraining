# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Reusable helpers for block-scaled low-bit HF checkpoints (MXFP8 / NVFP4).

A ``WeightTransformPipeline`` implements ``dequantize`` / ``quantize`` with these
helpers and keeps only the model-specific decisions (which tensors use which
format, key renaming, extra assets) in its own ``convert.py``.

Contents:
  * Tensor kernels: ``dequant_mxfp8`` / ``quant_mxfp8`` and ``dequant_nvfp4`` / ``quant_nvfp4``.
  * Key conventions of the supported formats: ``parse_nvfp4_key``, ``MXFP8_SCALE_SUFFIX``.
  * ``QuantizedCheckpointLayout``: which weights of a quantized HF checkpoint use
    which format, read from its index without loading tensor data.
  * Asset helpers: ``copy_hf_assets`` and ``strip_quantization_config``.

Formats:
  * NVFP4 (compressed-tensors ``nvfp4-pack-quantized``): ``<base>.weight_packed``
    (two E2M1 codes per uint8, low nibble first), ``<base>.weight_scale`` (FP8
    E4M3, one per ``group_size`` columns) and ``<base>.weight_global_scale``
    (FP32). ``<base>.input_global_scale`` only serves inference.
  * MXFP8: FP8 E4M3 ``<base>.weight`` with ``<base>.weight_scale_inv`` (E8M0
    stored as uint8 with bias 127, one per ``block_size`` columns).
"""

import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
from safetensors import safe_open

NVFP4 = "nvfp4"
MXFP8 = "mxfp8"

FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
E8M0_BIAS = 127

# compressed-tensors NVFP4 members of one quantized weight.
NVFP4_REQUIRED_PARTS = ("weight_packed", "weight_scale", "weight_global_scale")
NVFP4_INFERENCE_PARTS = ("input_global_scale",)
MXFP8_SCALE_SUFFIX = ".weight_scale_inv"

# Files that hold tensors; every other top-level entry of an HF directory is an asset.
WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".distcp"})

# E2M1 values indexed by the raw 4-bit code; bit 3 is the sign.
_FP4_E2M1_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
# Midpoints between consecutive E2M1 magnitudes; bucketize maps a magnitude to its nearest code.
_FP4_E2M1_BOUNDARIES = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


# --------------------------------------------------------------------------- #
# Tensor kernels
# --------------------------------------------------------------------------- #
def dequant_mxfp8(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """MXFP8: FP8 E4M3 weight times an E8M0 (uint8, bias 127) scale shared by `block_size` columns."""
    rows, cols = weight.shape
    if cols % block_size != 0 or tuple(scale.shape) != (rows, cols // block_size):
        raise ValueError(
            f"MXFP8 scale shape {tuple(scale.shape)} does not match weight {tuple(weight.shape)} "
            f"with block size {block_size}."
        )
    block_scale = torch.exp2(scale.to(torch.float32) - E8M0_BIAS)
    out = weight.to(torch.float32).view(rows, -1, block_size) * block_scale.unsqueeze(-1)
    return out.view(rows, cols).to(dtype)


def quant_mxfp8(weight: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to MXFP8; the inverse of ``dequant_mxfp8``.

    Each block of `block_size` columns gets the smallest power-of-two scale that
    keeps the block inside the FP8 E4M3 range. Returns ``(fp8 weight, uint8 scale)``.
    """
    if weight.dim() != 2:
        raise ValueError(f"MXFP8 quantization expects a 2-D weight, got shape {tuple(weight.shape)}.")
    rows, cols = weight.shape
    if cols % block_size != 0:
        raise ValueError(f"MXFP8 weight columns ({cols}) must be a multiple of the block size {block_size}.")
    blocks = weight.to(torch.float32).view(rows, -1, block_size)
    amax = blocks.abs().amax(dim=-1)
    exponent = torch.where(
        amax > 0,
        torch.ceil(torch.log2(amax / FP8_E4M3_MAX)),
        torch.full_like(amax, -E8M0_BIAS),
    )
    code = (exponent + E8M0_BIAS).clamp(0, 254)
    scaled = blocks / torch.exp2(code - E8M0_BIAS).unsqueeze(-1)
    quantized = scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return quantized.view(rows, cols), code.to(torch.uint8)


def dequant_nvfp4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    group_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    compressed-tensors `nvfp4-pack-quantized`: each uint8 holds two E2M1 codes (low nibble first).
    The FP8 group scale covers `group_size` columns and is divided by the per-tensor global scale.
    """
    rows, cols = packed.shape[0], packed.shape[1] * 2
    if cols % group_size != 0 or tuple(scale.shape) != (rows, cols // group_size):
        raise ValueError(
            f"NVFP4 scale shape {tuple(scale.shape)} does not match unpacked weight ({rows}, {cols}) "
            f"with group size {group_size}."
        )
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).view(rows, cols)
    values = _FP4_E2M1_VALUES.to(codes.device)[codes.long()]
    group_scale = scale.to(torch.float32) / global_scale.to(torch.float32)
    out = values.view(rows, -1, group_size) * group_scale.unsqueeze(-1)
    return out.view(rows, cols).to(dtype)


def _encode_fp4(values: torch.Tensor) -> torch.Tensor:
    """Round FP32 values (already inside [-6, 6]) to the nearest E2M1 code."""
    codes = torch.bucketize(values.abs(), _FP4_E2M1_BOUNDARIES.to(values.device)).to(torch.uint8)
    negative = (values < 0) & (codes > 0)
    return torch.where(negative, codes | 0x08, codes)


def nvfp4_global_scale(*weights: torch.Tensor) -> torch.Tensor:
    """NVFP4 per-tensor global scale: maps the maximum over ``weights`` onto ``FP8_E4M3_MAX * FP4_E2M1_MAX``.

    Pass several weights to give them one shared global scale (for example the
    gate and up projections that inference fuses into one matrix).
    """
    amax = torch.stack([weight.detach().abs().amax().to(torch.float32) for weight in weights]).amax()
    if amax > 0:
        return FP8_E4M3_MAX * FP4_E2M1_MAX / amax
    return torch.tensor(1.0)


def quant_nvfp4(
    weight: torch.Tensor,
    group_size: int = 16,
    global_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to compressed-tensors NVFP4; the inverse of ``dequant_nvfp4``.

    The global scale maps the tensor maximum onto ``FP8_E4M3_MAX * FP4_E2M1_MAX``
    unless one is given. Each group of `group_size` columns gets an FP8 scale so
    that its maximum maps onto ``FP4_E2M1_MAX``.
    Returns ``(uint8 packed codes, FP8 group scale, FP32 global scale)``.
    """
    if weight.dim() != 2:
        raise ValueError(f"NVFP4 quantization expects a 2-D weight, got shape {tuple(weight.shape)}.")
    rows, cols = weight.shape
    if cols % group_size != 0 or cols % 2 != 0:
        raise ValueError(f"NVFP4 weight columns ({cols}) must be a multiple of the group size {group_size}.")
    values = weight.to(torch.float32)
    if global_scale is None:
        global_scale = nvfp4_global_scale(values)
    global_scale = torch.as_tensor(global_scale, dtype=torch.float32)

    groups = values.view(rows, -1, group_size)
    group_amax = groups.abs().amax(dim=-1)
    scale = (group_amax / FP4_E2M1_MAX * global_scale).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    multiplier = (scale.to(torch.float32) / global_scale).unsqueeze(-1)
    scaled = torch.where(multiplier > 0, groups / multiplier, torch.zeros_like(groups))
    codes = _encode_fp4(scaled.clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX)).view(rows, cols)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, scale, global_scale


# --------------------------------------------------------------------------- #
# Key conventions
# --------------------------------------------------------------------------- #
def parse_nvfp4_key(key: str) -> Optional[Tuple[str, str]]:
    """Split an NVFP4 member key into ``(base, part)``, or return None for other keys."""
    base, _, part = key.rpartition(".")
    if base and part in (*NVFP4_REQUIRED_PARTS, *NVFP4_INFERENCE_PARTS):
        return base, part
    return None


def is_quantized_tensor(key: str, tensor: torch.Tensor) -> bool:
    """Return True for a tensor that only exists in a quantized checkpoint (packed values or scales)."""
    return (
        parse_nvfp4_key(key) is not None
        or key.endswith(MXFP8_SCALE_SUFFIX)
        or tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    )


# --------------------------------------------------------------------------- #
# Checkpoint layout
# --------------------------------------------------------------------------- #
class QuantizedCheckpointLayout:
    """Formats used by the weights of a quantized HF checkpoint, read from its tensor keys.

    ``format_of("<base>.weight")`` returns ``NVFP4`` when the checkpoint stores
    ``<base>.weight_packed``, ``MXFP8`` when it stores ``<base>.weight_scale_inv``
    and None for a tensor kept in high precision. ``load`` reads one tensor
    (for example an inference-only ``input_global_scale``) without loading its shard.
    """

    def __init__(self, hf_dir: Union[str, Path]) -> None:
        self.hf_dir = Path(hf_dir)
        self._key_to_file = self._read_key_to_file(self.hf_dir)
        self._formats: Dict[str, str] = {}
        for key in self._key_to_file:
            if key.endswith(".weight_packed"):
                self._formats[key[: -len("_packed")]] = NVFP4
            elif key.endswith(MXFP8_SCALE_SUFFIX):
                self._formats[key[: -len(MXFP8_SCALE_SUFFIX)] + ".weight"] = MXFP8

    @staticmethod
    def _read_key_to_file(hf_dir: Path) -> Dict[str, str]:
        index_files = sorted(hf_dir.glob("*.safetensors.index.json"))
        if index_files:
            with index_files[0].open("r", encoding="utf-8") as file:
                return dict(json.load(file)["weight_map"])
        key_to_file = {}
        for path in sorted(hf_dir.glob("*.safetensors")):
            with safe_open(str(path), framework="pt") as file:
                key_to_file.update(dict.fromkeys(file.keys(), path.name))
        if not key_to_file:
            raise FileNotFoundError(f"No safetensors weights found under {hf_dir}")
        return key_to_file

    @property
    def is_quantized(self) -> bool:
        return bool(self._formats)

    def format_of(self, weight_key: str) -> Optional[str]:
        return self._formats.get(weight_key)

    def __contains__(self, key: str) -> bool:
        return key in self._key_to_file

    def load(self, key: str) -> torch.Tensor:
        with safe_open(str(self.hf_dir / self._key_to_file[key]), framework="pt") as file:
            return file.get_tensor(key)


# --------------------------------------------------------------------------- #
# Assets
# --------------------------------------------------------------------------- #
def copy_hf_assets(
    src_dir: Union[str, Path],
    dst_dir: Union[str, Path],
) -> None:
    """Copy the non-weight entries of an HF directory (config, tokenizer, processor, code, ...)."""
    src_root, dst_root = Path(src_dir), Path(dst_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_root.iterdir()):
        if (
            src.name.startswith(".")
            or src.name.endswith(".safetensors.index.json")
            or (src.is_file() and src.suffix in WEIGHT_SUFFIXES)
        ):
            continue
        dst = dst_root / src.name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def strip_quantization_config(config_path: Union[str, Path]) -> None:
    """Remove ``quantization_config`` from a config.json that now describes high-precision weights."""
    config_path = Path(config_path)
    if not config_path.is_file():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.pop("quantization_config", None) is not None:
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
