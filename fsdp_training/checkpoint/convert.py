from abc import ABC, abstractmethod
import re
from typing import Dict, List, Optional, Tuple

import torch

from fsdp_training.utils.constants import (
    DCP_DOWN_PROJ_SUFFIX,
    DCP_GATE_UP_PROJ_SUFFIX,
    HF_GATE_PROJ_SUFFIX,
    HF_UP_PROJ_SUFFIX,
)
from fsdp_training.utils.register import ckpt_register


def to_full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a plain CPU tensor, gathering the shards first when given a DTensor."""
    from torch.distributed.tensor import DTensor

    return tensor.full_tensor().cpu() if isinstance(tensor, DTensor) else tensor


def permute_moe_expert(
    key: str,
    tensor: torch.Tensor,
    patterns: List[str],
) -> torch.Tensor:
    """Permute MoE expert weights.

    - gate_up_proj: (num_experts, 2 * intermediate, hidden) <-> (num_experts, hidden, 2 * intermediate)
    - down_proj:    (num_experts, hidden, intermediate) <-> (num_experts, intermediate, hidden)

    Returns the tensor unchanged if the key does not match any pattern.
    """
    for pattern in patterns:
        if re.fullmatch(pattern, key):
            return tensor.permute(0, 2, 1).contiguous()
    return tensor


def reshape_fused_linear(
    key: str,
    tensor: torch.Tensor,
    fused_linear_names: Optional[List[str]],
) -> torch.Tensor:
    """Reshape fused-linear weights.

    (expert_num, input_dim, output_dim) -> (expert_num * input_dim, output_dim)

    No-op when ``fused_linear_names`` is None or empty.
    """
    if not fused_linear_names:
        return tensor
    if any(name in key for name in fused_linear_names):
        return tensor.view(-1, tensor.shape[-1])
    return tensor


def rename_key(key: str, hf_prefix: str, dcp_prefix: str) -> str:
    """Apply the (hf_prefix -> dcp_prefix) rename.
    """
    if len(hf_prefix) > 0:
        return key.replace(hf_prefix, dcp_prefix, 1)
    return f"{dcp_prefix}{key}"


def convert_diffusers_key(
    key: str,
    convert_mapping: Dict[str, str],
    str_replace_mapping: Dict[str, str],
) -> Optional[str]:
    """Convert one diffusers key to a native key using the supplied exact
    ``convert_mapping`` and ordered ``str_replace_mapping``.

    Returns ``None`` for keys to skip (e.g. ``_extra_state``).
    """
    # Skip diffusers internal keys
    if key.endswith("_extra_state"):
        return None

    # Exact key rename
    if key in convert_mapping:
        return convert_mapping[key]

    # Sub-string replacements (applied in order; single-character patterns are
    # skipped deliberately to avoid destructive replaces)
    for old_str, new_str in str_replace_mapping.items():
        if len(old_str) > 1:
            key = key.replace(old_str, new_str)

    return key


def merge_moe_expert_weights(
    state_dict: Dict[str, torch.Tensor],
    hf_keys: Tuple[str, ...],
    dcp_key: str,
    dcp_down_proj_suffix: str = DCP_DOWN_PROJ_SUFFIX,
    dcp_gate_up_proj_suffix: str = DCP_GATE_UP_PROJ_SUFFIX,
    hf_gate_proj_suffix: str = HF_GATE_PROJ_SUFFIX,
    hf_up_proj_suffix: str = HF_UP_PROJ_SUFFIX,
    transpose: bool = True,
) -> Optional[Tuple[str, torch.Tensor]]:
    """Merge a complete projection group from buffered MTP experts.
    """
    if not all(key in state_dict for key in hf_keys):
        return None
    if dcp_key.endswith(dcp_down_proj_suffix):
        down_proj_weights = [state_dict.pop(key) for key in hf_keys]
        if transpose:
            down_proj_weights = [weight.T for weight in down_proj_weights]
        return dcp_key, torch.stack(down_proj_weights)

    if dcp_key.endswith(dcp_gate_up_proj_suffix):
        gate_up_proj_weights = []
        # hf_keys is built as (gate, up) pairs for each expert, so even/odd slices align.
        for gate_proj, up_proj in zip(hf_keys[::2], hf_keys[1::2]):
            gate_prefix = gate_proj.removesuffix(hf_gate_proj_suffix)
            up_prefix = up_proj.removesuffix(hf_up_proj_suffix)
            if gate_prefix != up_prefix:
                raise ValueError(f"Mismatched gate/up expert keys: {gate_proj}, {up_proj}")
            weight = torch.concat(
                [state_dict.pop(gate_proj), state_dict.pop(up_proj)]
            )
            gate_up_proj_weights.append(weight.T if transpose else weight)
        return dcp_key, torch.stack(gate_up_proj_weights)

    raise ValueError(f"Unsupported DCP expert weight key: {dcp_key}")


def split_moe_expert_weights(
    tensor: torch.Tensor,
    hf_keys: Tuple[str, ...],
    dcp_key: str,
    dcp_down_proj_suffix: str = DCP_DOWN_PROJ_SUFFIX,
    dcp_gate_up_proj_suffix: str = DCP_GATE_UP_PROJ_SUFFIX,
    hf_gate_proj_suffix: str = HF_GATE_PROJ_SUFFIX,
    hf_up_proj_suffix: str = HF_UP_PROJ_SUFFIX,
    transpose: bool = True,
) -> Dict[str, torch.Tensor]:
    """Split a merged MTP expert tensor into individual HF tensors.
    """
    result = {}
    if dcp_key.endswith(dcp_gate_up_proj_suffix):
        # hf_keys preserves the (gate, up) order created during mapping, so even/odd slices align.
        for expert_tensor, gate_key, up_key in zip(
            tensor.unbind(), hf_keys[::2], hf_keys[1::2]
        ):
            gate_prefix = gate_key.removesuffix(hf_gate_proj_suffix)
            up_prefix = up_key.removesuffix(hf_up_proj_suffix)
            if gate_prefix != up_prefix:
                raise ValueError(f"Mismatched gate/up expert keys: {gate_key}, {up_key}")
            if transpose:
                expert_tensor = expert_tensor.T
            gate_proj, up_proj = torch.chunk(expert_tensor, 2, dim=0)
            result[gate_key] = gate_proj.contiguous()
            result[up_key] = up_proj.contiguous()
    elif dcp_key.endswith(dcp_down_proj_suffix):
        for expert_tensor, hf_key in zip(tensor.unbind(), hf_keys):
            if transpose:
                expert_tensor = expert_tensor.T
            result[hf_key] = expert_tensor.contiguous()
    else:
        raise ValueError(f"Unsupported DCP expert weight key: {dcp_key}")
    return result


def _validate_stacked_expert_keys(hf_keys: Tuple[str, ...]) -> None:
    if len(hf_keys) not in (1, 2) or len(set(hf_keys)) != len(hf_keys):
        raise ValueError("Provide one down key or an ordered pair of distinct gate and up keys.")


def _validate_expert_shape(key: str, tensor: torch.Tensor, expected_shape: Tuple[int, ...]) -> None:
    actual_shape = tuple(tensor.shape)
    if actual_shape != expected_shape:
        raise ValueError(
            f"MoE checkpoint shape mismatch for {key}: got {actual_shape}, expected {expected_shape}"
        )


def merge_stacked_moe_expert_weights(
    key: str,
    tensor: torch.Tensor,
    *,
    hf_keys: Tuple[str, ...],
    dcp_key: str,
    stacked_shape: Tuple[int, int, int],
    buffered_weights: Dict[str, torch.Tensor],
) -> Optional[Tuple[str, torch.Tensor]]:
    """Convert a layer-wide HF projection bank to training NK layout.

    The caller supplies one down key or a (gate, up) pair for the layer and
    the expected (experts, out_features, in_features) shape of each HF bank.
    Accept that shape or its packed (experts * out_features, in_features)
    form. For a pair, wait until both validated banks arrive, then emit the
    fused tensor and remove both entries from the caller's buffer.
    """
    _validate_stacked_expert_keys(hf_keys)
    if key not in hf_keys:
        raise ValueError(f"Unexpected HF expert weight {key} for group {hf_keys}.")

    experts, out_features, in_features = stacked_shape
    if tensor.ndim == 2:
        _validate_expert_shape(key, tensor, (experts * out_features, in_features))
        tensor = tensor.reshape(stacked_shape)
    else:
        _validate_expert_shape(key, tensor, stacked_shape)

    if len(hf_keys) == 1:
        return dcp_key, tensor

    gate_key, up_key = hf_keys
    buffered_weights[key] = tensor
    if gate_key not in buffered_weights or up_key not in buffered_weights:
        return None
    merged = torch.cat((buffered_weights[gate_key], buffered_weights[up_key]), dim=1)
    del buffered_weights[gate_key], buffered_weights[up_key]
    return dcp_key, merged


def split_stacked_moe_expert_weights(
    key: str,
    tensor: torch.Tensor,
    *,
    hf_keys: Tuple[str, ...],
    stacked_shape: Tuple[int, int, int],
) -> Dict[str, torch.Tensor]:
    """Return layer-wide HF banks in stacked form with their requested keys."""
    _validate_stacked_expert_keys(hf_keys)
    experts, out_features, in_features = stacked_shape
    if len(hf_keys) == 1:
        _validate_expert_shape(key, tensor, stacked_shape)
        return {hf_keys[0]: tensor}

    _validate_expert_shape(key, tensor, (experts, 2 * out_features, in_features))
    gate, up = tensor.chunk(2, dim=1)
    # These chunks may be written together in one safetensors shard.
    return {
        hf_keys[0]: gate.clone(memory_format=torch.contiguous_format),
        hf_keys[1]: up.clone(memory_format=torch.contiguous_format),
    }


def build_weight_transform(model_id: str, hf_dir: str) -> Optional["WeightTransformPipeline"]:
    transform_cls = ckpt_register.get(model_id)
    return transform_cls(hf_dir=hf_dir) if transform_cls is not None else None


class WeightTransformPipeline(ABC):
    """Base pipeline for weight format conversion.

    ``hf_to_dcp`` / ``dcp_to_hf`` convert between the HF layout and the training
    (DCP) layout. ``dequantize`` / ``quantize`` convert between a quantized HF
    checkpoint and a high-precision HF checkpoint; they run offline, before
    ``hf_to_dcp`` and after ``dcp_to_hf``, so the training conversion only sees
    high-precision tensors. A model that ships quantized checkpoints overrides
    them with the helpers in ``fsdp_training.checkpoint.quant_utils``.
    """

    def __init__(self, **kwargs) -> None:
        self.hf_to_dcp_mapping: Dict[Tuple[str, ...], str] = {}
        self.dcp_to_hf_mapping: Dict[str, Tuple[str, ...]] = {}
        # Released-checkpoint keys that may stay absent from a DCP-derived
        # export (e.g. FP8 ``.scale`` tensors or inference-only weights);
        # concrete pipelines populate this in ``__init__``.
        self.ignore_keys: set = set()

    @abstractmethod
    def hf_to_dcp(
        self,
        key: str,
        tensor: torch.Tensor,
        **kwargs,
    ) -> Optional[Tuple[str, torch.Tensor]]:
        """Convert one HuggingFace tensor into a DCP tensor.

        Returns ``None`` when the input tensor has been consumed or buffered but
        does not produce an immediate DCP entry. For example, a pipeline may
        buffer several expert tensors and emit their merged tensor only after
        the complete group has arrived.
        """
        pass

    @abstractmethod
    def dcp_to_hf(
        self,
        key: str,
        tensor: torch.Tensor,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Convert one DCP tensor into one or more HuggingFace tensors.

        Multiple tensors are returned when a DCP tensor stores weights that
        were merged during HF-to-DCP conversion. For example, a merged MoE
        expert tensor is split back into the individual ``gate_proj``,
        ``up_proj`` and/or ``down_proj`` HF expert weights.
        """
        pass

    def dequantize(
        self,
        key: str,
        tensor: torch.Tensor,
        **kwargs,
    ) -> Optional[Tuple[str, torch.Tensor]]:
        """Convert one tensor of a quantized HF checkpoint into a high-precision HF tensor.

        Returns ``None`` when the input tensor has been consumed or buffered but
        does not produce an immediate output. For example, a quantized weight
        waits for its scales, the scales are consumed by dequantization, and an
        inference-only tensor is dropped. A tensor that is not quantized is
        returned unchanged.

        Buffers must be stored in attributes whose names start with
        ``_buffered`` so the offline converter can detect incomplete groups.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support dequantization.")

    def quantize(
        self,
        key: str,
        tensor: torch.Tensor,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Convert one high-precision HF tensor into one or more quantized HF tensors.

        Multiple tensors are returned when a weight is stored as low-bit values
        plus scales. For example, an NVFP4 weight becomes ``weight_packed``,
        ``weight_scale`` and ``weight_global_scale``. A tensor that stays in
        high precision is returned as ``{key: tensor}``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support quantization.")
