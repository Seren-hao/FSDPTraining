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

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from fsdp_training.checkpoint.convert import (
    WeightTransformPipeline,
    merge_moe_expert_weights,
    split_moe_expert_weights,
    to_full_tensor,
)
from fsdp_training.utils.register import ckpt_register

logger = logging.getLogger(__name__)


@ckpt_register.register("deepseek_v41")
class DeepseekV41WeightTransformPipeline(WeightTransformPipeline):
    """Weight transform pipeline for DeepSeek-V4.1-Flash.

    Mirrors the ``DeepSeekV41StateDictAdapter`` of the FSDPTurbo model:

    - Non-expert keys only differ by the ``model.`` module prefix.
    - Routed experts are stored per-expert on HF
      (``layers.{L}.ffn.experts.{e}.{w1,w2,w3}.weight``) and packed in the
      training model (``model.layers.{L}.ffn.experts.{gate_up_proj,down_proj}``);
      ``gate_up_proj`` stacks each expert's ``[cat(w1, w3)]`` rows as
      ``[E, 2I, H]`` (w1 first), ``down_proj`` is ``[E, H, I]``. Key groups are
      declared through the base-class ``hf_to_dcp_mapping`` /
      ``dcp_to_hf_mapping`` (with an O(1) reverse lookup ``_source_groups``)
      and packed/split with the shared ``merge_moe_expert_weights`` /
      ``split_moe_expert_weights`` helpers (``transpose=False``).
    - ``vision.patch_embed.proj.weight`` is ``[O, 3, P, P]`` on HF and
      flattened to ``[O, 3 * P * P]`` in the training model.
    - FP8 ``.scale`` tensors, inference-only ``mtp.*`` weights and Host Engram
      tables have no counterpart in the BF16 training model: they are skipped
      on load and declared ignorable (``self.ignore_keys``) for DCP-to-HF
      export.
    """

    HF_EXPERT_KEY = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
    PATCH_EMBED_KEY = "vision.patch_embed.proj.weight"
    GATE_PROJECTION = "w1"
    UP_PROJECTION = "w3"
    DOWN_PROJECTION = "w2"
    DEFAULT_VISION_PATCH_SIZE = 14
    # The Host Engram table lives outside the dense state (per-rank CPU shards
    # in the engram_tables container, rebuilt by the offline dcp_to_hf path and
    # filled row-wise by the Engram-aware loaders); other Engram module
    # parameters (wkv.weight / q_weight / k_weight) are ordinary dense weights
    # and convert normally.
    HF_ENGRAM_HOST_TABLE_KEY = re.compile(r"^layers\.\d+\.engram\.embed\.weight$")

    def __init__(self, hf_dir=None, mtp_num_layers=None, **kwargs) -> None:
        super().__init__()
        config = self._read_raw_config(hf_dir)
        weight_map, origin_keys = self._read_origin_layout(hf_dir)
        self.vision_patch_size = self._read_vision_patch_size(config)
        self.num_experts = self._read_num_experts(origin_keys, config)
        # Released checkpoints store this key either flattened ([O, 3 * P * P])
        # or 4D ([O, 3, P, P]); probe the origin layout once so export matches.
        self.patch_embed_export_ndim = self._probe_patch_embed_ndim(hf_dir, weight_map)
        # Buffers expert tensors until their layer group is complete (drained
        # groups are checked by offline_utils._assert_transform_drained).
        self._buffered_weights: Dict[str, torch.Tensor] = {}
        # O(1) lookup from each individual HF expert key to its (hf_keys, dcp_key) group.
        self._source_groups: Dict[str, Tuple[Tuple[str, ...], str]] = {}
        self._declare_expert_mappings(origin_keys, config)
        self.ignore_keys = self._collect_ignorable_keys(origin_keys)

    @staticmethod
    def _read_raw_config(hf_dir) -> Dict[str, Any]:
        """Read config.json directly: transformers cannot parse custom model
        types through ``AutoConfig``."""
        if not hf_dir:
            return {}
        config_path = Path(hf_dir) / "config.json"
        if not config_path.is_file():
            return {}
        with config_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def _read_origin_layout(hf_dir) -> Tuple[Optional[Dict[str, str]], Optional[List[str]]]:
        """Read the origin checkpoint layout once: ``(weight_map, keys)`` from
        ``model.safetensors.index.json``, else header keys from a single
        safetensors file."""
        if not hf_dir:
            return None, None
        hf_path = Path(hf_dir)
        index_path = hf_path / "model.safetensors.index.json"
        if index_path.is_file():
            with index_path.open("r", encoding="utf-8") as file:
                weight_map = json.load(file).get("weight_map", {})
            return weight_map, list(weight_map)
        single = hf_path / "model.safetensors"
        if not single.is_file():
            safetensors_files = sorted(hf_path.glob("*.safetensors"))
            if len(safetensors_files) == 1:
                single = safetensors_files[0]
        if single.is_file():
            from safetensors import safe_open

            with safe_open(str(single), framework="pt", device="cpu") as handle:
                keys = list(handle.keys())
            return {key: single.name for key in keys}, keys
        return None, None

    def _read_vision_patch_size(self, config: Dict[str, Any]) -> int:
        vision_config = config.get("vision_config") or {}
        return int(vision_config.get("patch_size", self.DEFAULT_VISION_PATCH_SIZE))

    def _read_num_experts(self, origin_keys: Optional[List[str]], config: Dict[str, Any]) -> int:
        """Prefer counting the routed experts in the origin layout; fall back
        to ``n_routed_experts`` in config.json."""
        if origin_keys:
            expert_ids_by_layer: Dict[int, set] = {}
            for key in origin_keys:
                match = self.HF_EXPERT_KEY.match(key)
                if match is not None:
                    expert_ids_by_layer.setdefault(int(match.group(1)), set()).add(int(match.group(2)))
            if expert_ids_by_layer:
                first_moe_layer = min(expert_ids_by_layer)
                return len(expert_ids_by_layer[first_moe_layer])
        for source in (config, config.get("text_config") or {}):
            num_experts = source.get("n_routed_experts")
            if num_experts:
                return int(num_experts)
        raise ValueError(
            "DeepSeek-V4.1 conversion requires the routed expert count from "
            "model.safetensors.index.json or n_routed_experts in config.json."
        )

    def _register_layer_expert_group(
        self,
        layer_id: int,
        gate_up_hf_keys: Tuple[str, ...],
        down_hf_keys: Tuple[str, ...],
    ) -> None:
        pairs = (
            (gate_up_hf_keys, f"model.layers.{layer_id}.ffn.experts.gate_up_proj"),
            (down_hf_keys, f"model.layers.{layer_id}.ffn.experts.down_proj"),
        )
        for hf_keys, dcp_key in pairs:
            self.hf_to_dcp_mapping[hf_keys] = dcp_key
            self.dcp_to_hf_mapping[dcp_key] = hf_keys
            for key in hf_keys:
                self._source_groups[key] = (hf_keys, dcp_key)

    def _declare_expert_mappings(
        self,
        origin_keys: Optional[List[str]],
        config: Dict[str, Any],
    ) -> None:
        """Fill the base-class key mappings from the origin expert layout,
        falling back to config layer counts when no weight files exist."""
        if origin_keys:
            groups: Dict[int, Dict[int, Dict[str, str]]] = {}
            for key in origin_keys:
                match = self.HF_EXPERT_KEY.match(key)
                if match is None:
                    continue
                layer_id, expert_id, projection = int(match.group(1)), int(match.group(2)), match.group(3)
                groups.setdefault(layer_id, {}).setdefault(expert_id, {})[projection] = key
            for layer_id in sorted(groups):
                experts = sorted(groups[layer_id])
                if all(
                    self.GATE_PROJECTION in groups[layer_id][e]
                    and self.UP_PROJECTION in groups[layer_id][e]
                    and self.DOWN_PROJECTION in groups[layer_id][e]
                    for e in experts
                ):
                    gate_up_hf_keys = tuple(
                        groups[layer_id][expert_id][projection]
                        for expert_id in experts
                        for projection in (self.GATE_PROJECTION, self.UP_PROJECTION)
                    )
                    down_hf_keys = tuple(
                        groups[layer_id][expert_id][self.DOWN_PROJECTION] for expert_id in experts
                    )
                    self._register_layer_expert_group(layer_id, gate_up_hf_keys, down_hf_keys)
            if self.hf_to_dcp_mapping:
                return

        # Config fallback when hf_dir only holds config.json (no safetensors/index).
        text_cfg = config.get("text_config") or config
        num_layers = int(text_cfg.get("num_hidden_layers") or text_cfg.get("n_layers") or 0)
        first_dense = int(text_cfg.get("first_k_dense_replace") or text_cfg.get("n_dense_layers") or 0)
        for layer_id in range(first_dense, num_layers):
            prefix = f"layers.{layer_id}.ffn.experts"
            gate_up_hf_keys = tuple(
                f"{prefix}.{expert_id}.{projection}.weight"
                for expert_id in range(self.num_experts)
                for projection in (self.GATE_PROJECTION, self.UP_PROJECTION)
            )
            down_hf_keys = tuple(
                f"{prefix}.{expert_id}.{self.DOWN_PROJECTION}.weight"
                for expert_id in range(self.num_experts)
            )
            self._register_layer_expert_group(layer_id, gate_up_hf_keys, down_hf_keys)

    @classmethod
    def _is_ignorable_hf_key(cls, key: str) -> bool:
        """Whether *key* is a release-only weight absent from BF16 training."""
        return (
            key.endswith(".scale")
            or key.startswith("mtp.")
            or bool(cls.HF_ENGRAM_HOST_TABLE_KEY.match(key))
        )

    def _collect_ignorable_keys(self, origin_keys: Optional[Iterable[str]]) -> set:
        """Released keys with no BF16 training counterpart: FP8 scales,
        inference-only MTP weights and Host Engram tables."""
        if not origin_keys:
            return set()
        return {key for key in origin_keys if self._is_ignorable_hf_key(key)}

    def _probe_patch_embed_ndim(self, hf_dir, weight_map: Optional[Dict[str, str]]) -> int:
        """Return the storage ndim of ``vision.patch_embed.proj.weight`` in the
        origin checkpoint (2 = flattened, 4 = conv layout). Reads only the shard
        header; defaults to the flattened form."""
        if not hf_dir or not weight_map:
            return 2
        filename = weight_map.get(self.PATCH_EMBED_KEY)
        if not filename:
            return 2
        try:
            from safetensors import safe_open

            with safe_open(str(Path(hf_dir) / filename), framework="pt", device="cpu") as handle:
                return len(handle.get_slice(self.PATCH_EMBED_KEY).get_shape())
        except Exception as error:
            logger.warning(
                "Probing the patch_embed layout in %s failed (%s: %s); "
                "assuming the flattened [O, 3 * P * P] release layout.",
                filename,
                type(error).__name__,
                error,
            )
            return 2

    def hf_to_dcp(
        self, key: str, tensor: torch.Tensor
    ) -> Optional[Tuple[str, torch.Tensor]]:
        """Convert a Huggingface weight to DCP format.
        Shape symbols:
            e: Expert index.  E: Number of experts.
            H: Hidden size.   I: Intermediate size.  O: Patch-embed output.
        """
        if self._is_ignorable_hf_key(key):
            return None
        group = self._source_groups.get(key)
        if group is not None:
            hf_keys, dcp_key = group
            self._buffered_weights[key] = tensor
            return merge_moe_expert_weights(
                state_dict=self._buffered_weights,
                hf_keys=hf_keys,
                dcp_key=dcp_key,
                hf_gate_proj_suffix=f".{self.GATE_PROJECTION}.weight",
                hf_up_proj_suffix=f".{self.UP_PROJECTION}.weight",
                transpose=False,
            )
        if key == self.PATCH_EMBED_KEY and tensor.ndim == 4:
            tensor = tensor.flatten(1)  # [O, 3, P, P] -> [O, 3 * P * P]
        return f"model.{key}", tensor

    def dcp_to_hf_output_keys(self, key: str, tensor: torch.Tensor) -> List[str]:
        """Return the HF keys ``dcp_to_hf(key, tensor)`` will produce without
        materializing checkpoint data, enabling lazy per-shard online HF export."""
        hf_keys = self.dcp_to_hf_mapping.get(key)
        if hf_keys is not None:
            return list(hf_keys)
        return [key[len("model."):] if key.startswith("model.") else key]

    def dcp_to_hf(self, key: str, tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Convert a DCP weight to Huggingface format.
        Shape symbols:
            e: Expert index.  E: Number of experts.
            H: Hidden size.   I: Intermediate size.  O: Patch-embed output.
        """
        hf_keys = self.dcp_to_hf_mapping.get(key)
        if hf_keys is not None:
            # Gather before unbinding the sharded expert dimension.
            return split_moe_expert_weights(
                tensor=to_full_tensor(tensor),
                hf_keys=hf_keys,
                dcp_key=key,
                hf_gate_proj_suffix=f".{self.GATE_PROJECTION}.weight",
                hf_up_proj_suffix=f".{self.UP_PROJECTION}.weight",
                transpose=False,
            )
        hf_key = key[len("model."):] if key.startswith("model.") else key
        if hf_key == self.PATCH_EMBED_KEY and tensor.ndim == 2 and self.patch_embed_export_ndim == 4:
            patch = self.vision_patch_size
            tensor = tensor.reshape(tensor.shape[0], 3, patch, patch)  # [O, 3 * P * P] -> [O, 3, P, P]
        return {hf_key: tensor}
