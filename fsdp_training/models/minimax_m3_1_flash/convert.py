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
"""Checkpoint weight conversion pipeline for MiniMax-M3.1-Flash / MiniMax-M3."""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from fsdp_training.checkpoint.convert import WeightTransformPipeline, to_full_tensor
from fsdp_training.checkpoint.quant_utils import (
    MXFP8,
    MXFP8_SCALE_SUFFIX,
    NVFP4,
    NVFP4_INFERENCE_PARTS,
    NVFP4_REQUIRED_PARTS,
    QuantizedCheckpointLayout,
    dequant_mxfp8,
    dequant_nvfp4,
    is_quantized_tensor,
    nvfp4_global_scale,
    parse_nvfp4_key,
    quant_mxfp8,
    quant_nvfp4,
)
from fsdp_training.utils.register import ckpt_register

_ROUTED_WEIGHTS = frozenset({"w1", "w2", "w3"})
_GATE_UP_ORDER = ("gate_proj", "up_proj")
_INDEXER_TAGS = ("q_proj.", "q_norm.", "k_proj.", "k_norm.")
_PREFIX_MAP = (
    ("language_model.lm_head.", "lm_head."),
    ("vision_tower.vision_model.embeddings.patch_embedding.", "model.vision_tower.embeddings.proj."),
    ("vision_tower.vision_model.encoder.layers.", "model.vision_tower.layers."),
    ("vision_tower.vision_model.", "model.vision_tower."),
    ("patch_merge_mlp.", "model.multi_modal_projector.merge_"),
    ("multi_modal_projector.", "model.multi_modal_projector."),
)


def _parse_routed_expert(key: str) -> Optional[Tuple[int, int, str]]:
    """Parse ``language_model.model.layers.<L>.block_sparse_moe.experts.<E>.<w1|w2|w3>.weight``."""
    parts = key.split(".")
    if (
        len(parts) == 9
        and parts[:3] == ["language_model", "model", "layers"]
        and parts[3].isdigit()
        and parts[4:6] == ["block_sparse_moe", "experts"]
        and parts[6].isdigit()
        and parts[7] in _ROUTED_WEIGHTS
        and parts[8] == "weight"
    ):
        return int(parts[3]), int(parts[6]), parts[7]
    return None


def _parse_gate_up(key: str) -> Optional[Tuple[str, str]]:
    """Parse dense or shared-expert ``gate_proj`` / ``up_proj`` keys into ``(dcp_prefix, proj_name)``."""
    parts = key.split(".")
    if len(parts) < 7 or parts[:3] != ["language_model", "model", "layers"] or not parts[3].isdigit():
        return None
    if len(parts) == 7 and parts[4] == "mlp" and parts[5] in _GATE_UP_ORDER and parts[6] == "weight":
        return f"model.language_model.layers.{parts[3]}.mlp", parts[5]
    if (
        len(parts) == 8
        and parts[4:6] == ["block_sparse_moe", "shared_experts"]
        and parts[6] in _GATE_UP_ORDER
        and parts[7] == "weight"
    ):
        return f"model.language_model.layers.{parts[3]}.mlp.shared_experts", parts[6]
    return None


def _parse_dcp_expert(key: str) -> Optional[Tuple[str, str]]:
    """Parse stacked DCP routed-expert tensor keys into ``(layer_idx, group_name)``."""
    parts = key.split(".")
    if (
        len(parts) == 7
        and parts[:3] == ["model", "language_model", "layers"]
        and parts[3].isdigit()
        and parts[4:6] == ["mlp", "experts"]
        and parts[6] in {"gate_up_proj", "down_proj"}
    ):
        return parts[3], parts[6]
    return None


def _parse_dcp_gate_up(key: str) -> Optional[Tuple[str, bool]]:
    """Parse fused DCP ``gate_up_proj.weight`` keys into ``(layer_idx, is_shared)``."""
    parts = key.split(".")
    if len(parts) < 7 or parts[:3] != ["model", "language_model", "layers"] or not parts[3].isdigit():
        return None
    if len(parts) == 7 and parts[4:7] == ["mlp", "gate_up_proj", "weight"]:
        return parts[3], False
    if len(parts) == 8 and parts[4:8] == ["mlp", "shared_experts", "gate_up_proj", "weight"]:
        return parts[3], True
    return None


def _hf_to_dcp_key(key: str) -> str:
    """Translate a non-packed Hugging Face parameter key to its FSDPTraining module key."""
    if key.startswith("language_model.model."):
        rest = key[len("language_model.model.") :]
        for tag in _INDEXER_TAGS:
            marker = f".self_attn.index_{tag}"
            if marker in rest:
                head, _, tail = rest.rpartition(marker)
                return f"model.language_model.{head}.self_attn.indexer.{tag}{tail}"
        for src_marker, dst_marker in (
            (".block_sparse_moe.gate.", ".mlp.gate."),
            (".block_sparse_moe.e_score_correction_bias", ".mlp.gate.e_score_correction_bias"),
            (".block_sparse_moe.shared_experts.", ".mlp.shared_experts."),
        ):
            if src_marker in rest:
                head, _, tail = rest.rpartition(src_marker)
                return f"model.language_model.{head}{dst_marker}{tail}"
        return f"model.language_model.{rest}"

    for hf_prefix, dcp_prefix in _PREFIX_MAP:
        if key.startswith(hf_prefix):
            return dcp_prefix + key[len(hf_prefix) :]
    return key


def _dcp_to_hf_key(key: str) -> str:
    """Translate an FSDPTraining module key back to its Hugging Face parameter key."""
    if key.startswith("model.language_model."):
        rest = key[len("model.language_model.") :]
        for tag in _INDEXER_TAGS:
            marker = f".self_attn.indexer.{tag}"
            if marker in rest:
                head, _, tail = rest.rpartition(marker)
                return f"language_model.model.{head}.self_attn.index_{tag}{tail}"
        for src_marker, dst_marker in (
            (".mlp.gate.e_score_correction_bias", ".block_sparse_moe.e_score_correction_bias"),
            (".mlp.gate.", ".block_sparse_moe.gate."),
            (".mlp.shared_experts.", ".block_sparse_moe.shared_experts."),
        ):
            if src_marker in rest:
                head, _, tail = rest.rpartition(src_marker)
                return f"language_model.model.{head}{dst_marker}{tail}"
        return f"language_model.model.{rest}"

    for hf_prefix, dcp_prefix in _PREFIX_MAP:
        if key.startswith(dcp_prefix):
            return hf_prefix + key[len(dcp_prefix) :]
    return key


@ckpt_register.register("minimax_m3_1_flash")
class MiniMaxM3WeightTransformPipeline(WeightTransformPipeline):
    """Weight transform pipeline for MiniMax-M3.1-Flash / MiniMax-M3 (``minimax_m3_1_flash``).

    Quantization (offline, ``offline_converter dequantize`` / ``quantize``):
      The released M3.1-Flash checkpoint stores routed experts as NVFP4
      (compressed-tensors, 16-column groups) and the other FP8 linears as MXFP8
      (32-column blocks). ``dequantize`` turns it into a BF16 HF checkpoint;
      ``quantize`` restores the same per-weight formats, read from the original
      quantized checkpoint passed as ``hf_dir``.

    HF -> DCP (BF16 input only):
      * renames HF keys to the module names of ``MiniMaxM31FlashSparseForConditionalGeneration``;
      * stacks routed experts per layer:
            experts.{e}.w1/w3.weight [I, H] -> experts.gate_up_proj [E, 2I, H]   (w1 first, then w3)
            experts.{e}.w2.weight    [H, I] -> experts.down_proj    [E, H, I]
      * concatenates dense / shared-expert ``gate_proj`` and ``up_proj`` into ``gate_up_proj``.
    """

    NVFP4_GROUP_SIZE = 16
    MXFP8_BLOCK_SIZE = 32
    DEQUANT_DTYPE = torch.bfloat16

    def __init__(self, hf_dir: str, mtp_num_layers: Optional[int] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.hf_dir = hf_dir
        config = json.loads((Path(hf_dir) / "config.json").read_text(encoding="utf-8"))
        text_config = config.get("text_config", config)
        self.num_experts = text_config.get("num_local_experts", text_config.get("num_experts", 0))
        if not self.num_experts:
            raise RuntimeError("Cannot infer num_local_experts/num_experts from the MiniMax-M3 config.")
        self._buffered_experts: Dict[Tuple[int, str], Dict[Tuple[int, str], torch.Tensor]] = {}
        self._buffered_gate_up: Dict[str, Dict[str, torch.Tensor]] = {}
        # dequantize(): quantized members waiting for the rest of their group.
        self._buffered_nvfp4: Dict[str, Dict[str, torch.Tensor]] = {}
        self._buffered_fp8_weights: Dict[str, torch.Tensor] = {}
        self._buffered_mxfp8_scales: Dict[str, torch.Tensor] = {}
        # quantize(): routed-expert w1/w3 waiting for their partner to share one global scale.
        self._buffered_nvfp4_gate_up: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
        # quantize(): per-weight formats of the original quantized checkpoint, read on first use.
        self._quant_layout: Optional[QuantizedCheckpointLayout] = None

    # ------------------------------------------------------------------ #
    # Quantized HF <-> BF16 HF
    # ------------------------------------------------------------------ #
    def dequantize(self, key: str, tensor: torch.Tensor, **kwargs) -> Optional[Tuple[str, torch.Tensor]]:
        """Return ``(key, BF16 tensor)``, or None while the group is incomplete or the tensor is dropped.

        Scales and weights may arrive in any order (and from different shards);
        each group is emitted once all of its members have arrived.
        """
        parsed = parse_nvfp4_key(key)
        if parsed is not None:
            return self._dequantize_nvfp4(*parsed, tensor)
        if key.endswith(MXFP8_SCALE_SUFFIX):
            weight_key = key[: -len(MXFP8_SCALE_SUFFIX)] + ".weight"
            weight = self._buffered_fp8_weights.pop(weight_key, None)
            if weight is None:
                self._buffered_mxfp8_scales[weight_key] = tensor
                return None
            return weight_key, self._dequant_mxfp8(weight, tensor)
        if key.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn:
            scale = self._buffered_mxfp8_scales.pop(key, None)
            if scale is None:
                self._buffered_fp8_weights[key] = tensor
                return None
            return key, self._dequant_mxfp8(tensor, scale)
        return key, tensor

    def _dequantize_nvfp4(self, base: str, part: str, tensor: torch.Tensor) -> Optional[Tuple[str, torch.Tensor]]:
        if part in NVFP4_INFERENCE_PARTS:
            return None
        group = self._buffered_nvfp4.setdefault(base, {})
        group[part] = tensor
        if any(name not in group for name in NVFP4_REQUIRED_PARTS):
            return None
        del self._buffered_nvfp4[base]
        return f"{base}.weight", dequant_nvfp4(
            group["weight_packed"],
            group["weight_scale"],
            group["weight_global_scale"],
            group_size=self.NVFP4_GROUP_SIZE,
            dtype=self.DEQUANT_DTYPE,
        )

    def _dequant_mxfp8(self, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return dequant_mxfp8(weight, scale, block_size=self.MXFP8_BLOCK_SIZE, dtype=self.DEQUANT_DTYPE)

    def quantize(self, key: str, tensor: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        """Quantize one BF16 HF tensor into the format it has in the original checkpoint (``hf_dir``).

        NVFP4 weights also get the original inference-only ``input_global_scale``,
        which cannot be recomputed from the weights. The w1 and w3 of one routed
        expert share one global scale, as in the original checkpoint, so the first
        of the pair returns ``{}`` until its partner arrives. Tensors stored in
        high precision in the original checkpoint are returned unchanged.
        """
        layout = self._layout()
        weight_format = layout.format_of(key)
        if weight_format is None:
            return {key: tensor}
        base = key[: -len(".weight")]
        if weight_format == MXFP8:
            weight, scale = quant_mxfp8(tensor, block_size=self.MXFP8_BLOCK_SIZE)
            return {key: weight, f"{base}{MXFP8_SCALE_SUFFIX}": scale}
        if weight_format == NVFP4:
            routed = _parse_routed_expert(key)
            if routed is None or routed[2] == "w2":
                return self._quantize_nvfp4(base, tensor)
            # w1 (gate) and w3 (up) of one expert share one global scale, so that
            # inference can run them as a single fused gate_up matrix.
            layer, expert, weight = routed
            partner = "w3" if weight == "w1" else "w1"
            partner_key = key.replace(f".{weight}.weight", f".{partner}.weight")
            if layout.format_of(partner_key) != NVFP4:
                return self._quantize_nvfp4(base, tensor)
            pair = self._buffered_nvfp4_gate_up.setdefault((layer, expert), {})
            pair[key] = tensor
            if partner_key not in pair:
                return {}
            del self._buffered_nvfp4_gate_up[(layer, expert)]
            global_scale = nvfp4_global_scale(*pair.values())
            result = {}
            for pair_key, pair_tensor in pair.items():
                result.update(self._quantize_nvfp4(pair_key[: -len(".weight")], pair_tensor, global_scale))
            return result
        raise ValueError(f"Unsupported quantization format {weight_format!r} for {key}.")

    def _quantize_nvfp4(
        self, base: str, tensor: torch.Tensor, global_scale: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        layout = self._layout()
        packed, scale, global_scale = quant_nvfp4(tensor, group_size=self.NVFP4_GROUP_SIZE, global_scale=global_scale)
        global_key = f"{base}.weight_global_scale"
        # Keep the original scale shape (a scalar or a one-element tensor).
        # Clone: a global scale shared by w1/w3 must not share storage, or safetensors refuses to save it.
        global_scale = global_scale.reshape(layout.load(global_key).shape).clone()
        result = {
            f"{base}.weight_packed": packed,
            f"{base}.weight_scale": scale,
            global_key: global_scale,
        }
        for part in NVFP4_INFERENCE_PARTS:
            if f"{base}.{part}" in layout:
                result[f"{base}.{part}"] = layout.load(f"{base}.{part}")
        return result

    def _layout(self) -> QuantizedCheckpointLayout:
        if self._quant_layout is None:
            layout = QuantizedCheckpointLayout(self.hf_dir)
            if not layout.is_quantized:
                raise ValueError(
                    f"{self.hf_dir} is not a quantized MiniMax checkpoint; "
                    "pass the original NVFP4/MXFP8 checkpoint as --origin_hf_dir."
                )
            self._quant_layout = layout
        return self._quant_layout

    # ------------------------------------------------------------------ #
    # BF16 HF <-> DCP
    # ------------------------------------------------------------------ #
    def hf_to_dcp(
        self, key: str, tensor: torch.Tensor, **kwargs
    ) -> Optional[Tuple[str, torch.Tensor]]:
        """Convert a BF16 Huggingface weight to DCP format.

        Shape symbols:
            e: Expert index.  E: Number of experts.
            H: Hidden size.   I: Expert intermediate size.
        """
        if is_quantized_tensor(key, tensor):
            raise ValueError(
                f"{key} is a quantized tensor. Convert the checkpoint to BF16 first: "
                "python -m fsdp_training.checkpoint.offline_converter dequantize "
                "--model_id minimax_m3_1_flash --hf_dir <quantized> --save_dir <bf16>"
            )

        routed = _parse_routed_expert(key)
        if routed is not None:
            layer, expert, weight = routed
            group = "down_proj" if weight == "w2" else "gate_up_proj"
            buffer = self._buffered_experts.setdefault((layer, group), {})
            buffer[(expert, weight)] = tensor
            if len(buffer) < self.num_experts * (1 if group == "down_proj" else 2):
                return None
            del self._buffered_experts[(layer, group)]
            dcp_key = f"model.language_model.layers.{layer}.mlp.experts.{group}"
            if group == "down_proj":
                return dcp_key, torch.stack([buffer.pop((e, "w2")) for e in range(self.num_experts)])
            return dcp_key, torch.stack(
                [torch.cat([buffer.pop((e, "w1")), buffer.pop((e, "w3"))], dim=0) for e in range(self.num_experts)]
            )

        gate_up = _parse_gate_up(key)
        if gate_up is not None:
            prefix, weight = gate_up
            group = self._buffered_gate_up.setdefault(prefix, {})
            group[weight] = tensor
            if len(group) < len(_GATE_UP_ORDER):
                return None
            del self._buffered_gate_up[prefix]
            return f"{prefix}.gate_up_proj.weight", torch.cat([group[w] for w in _GATE_UP_ORDER], dim=0)

        return _hf_to_dcp_key(key), tensor

    def dcp_to_hf(self, key: str, tensor: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        """Convert a DCP weight to Huggingface (BF16) format; the inverse of ``hf_to_dcp``."""
        dcp_expert = _parse_dcp_expert(key)
        if dcp_expert is not None:
            layer, group = dcp_expert
            prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts"
            result = {}
            for expert, expert_tensor in enumerate(to_full_tensor(tensor).unbind()):
                if group == "down_proj":
                    result[f"{prefix}.{expert}.w2.weight"] = expert_tensor.contiguous()
                    continue
                w1, w3 = torch.chunk(expert_tensor, 2, dim=0)
                result[f"{prefix}.{expert}.w1.weight"] = w1.contiguous()
                result[f"{prefix}.{expert}.w3.weight"] = w3.contiguous()
            return result

        dcp_gate_up = _parse_dcp_gate_up(key)
        if dcp_gate_up is not None:
            layer, shared = dcp_gate_up
            prefix = (
                f"language_model.model.layers.{layer}.block_sparse_moe.shared_experts"
                if shared
                else f"language_model.model.layers.{layer}.mlp"
            )
            chunks = torch.chunk(to_full_tensor(tensor), len(_GATE_UP_ORDER), dim=0)
            return {
                f"{prefix}.{name}.weight": chunk.contiguous()
                for name, chunk in zip(_GATE_UP_ORDER, chunks)
            }

        return {_dcp_to_hf_key(key): tensor}

    def prepare_hf_export(self, model_assets_dir: Path) -> None:
        """Register the Turbo config when the original assets use the Flash model type."""
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        model_type = "minimax_m3_1_flash"
        config = json.loads((model_assets_dir / "config.json").read_text(encoding="utf-8"))
        if (
            config.get("model_type") != model_type
            or model_type in CONFIG_MAPPING
            or (config.get("auto_map") or {}).get("AutoConfig")
        ):
            return

        try:
            from fsdp_turbo.models.minimax.minimax_m3_1_flash import register_minimax_m3_1_flash
        except ImportError as exc:
            raise ImportError(
                "Exporting a minimax_m3_1_flash config requires the FSDPTurbo MiniMax model package."
            ) from exc

        register_minimax_m3_1_flash()


__all__ = ["MiniMaxM3WeightTransformPipeline"]
