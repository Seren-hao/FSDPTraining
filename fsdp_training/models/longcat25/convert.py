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


"""Translate LongCat HF names and group expert and n-gram weights for Training."""

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

from fsdp_training.checkpoint.convert import (
    WeightTransformPipeline, merge_moe_expert_weights, split_moe_expert_weights, to_full_tensor,
)
from fsdp_training.checkpoint.hf_utils import find_safetensors_index
from fsdp_training.utils.register import ckpt_register

_EXACT_KEYS = {
    'lm_head.weight': 'language_model.backbone.lm_head.weight',
    'model.embed_tokens.weight': 'language_model.embedding.weight',
    'model.norm.weight': 'language_model.backbone.norm.weight',
}
_LAYER_PREFIXES = {
    'self_attn.': 'attentions.',
    'input_layernorm.': 'input_norms.',
    'post_attention_layernorm.': 'post_attn_norms.',
    'mlp.router.classifier.weight': 'moe.router.weight',
    'mlp.router.e_score_correction_bias': 'moe.router_bias',
}
_VISUAL_PREFIXES = {
    'model.visual_bridge_model.embedding_layers.': 'mm_projector.embedding_layers.',
    'model.visual_bridge_model.transformer_block.post_attention_layernorm.': 'mm_projector.post_attention_layernorm.',
    'model.visual_bridge_model.transformer_block.mlp.': 'mm_projector.',
    'model.visual_model.discrete_visualModel.patch_embed.': 'vision_model.embedding.',
    'model.visual_model.discrete_visualModel.blocks.': 'vision_model.encoder_layers.',
    'model.visual_model.discrete_visualBridgeModel.': 'vision_model.merger.',
    'model.visual_model.visual_quantizer.quant_conv.': 'vision_model.tokenizer.quant_conv.',
}
_MTP_PREFIX = "language_model.backbone.mtp_layers.0."
_MTP_NAMES = {
    "enorm.m.": "embed_norm.",
    "hnorm.m.": "hidden_norm.",
    "input_layernorm.": "input_norm.",
    "self_attn.": "attention.",
    "post_attention_layernorm.": "post_attn_norm.",
    "transformer_layer.mlp.": "mlp.",
}
_PACKED_OE = 'language_model.tokenizer.ngram_embedding.weight'


def _replace_prefix(key, replacements):
    for old, new in replacements.items():
        if key.startswith(old):
            return new + key[len(old) :]
    return key


@ckpt_register.register("longcat25")
class LongCatWeightTransform(WeightTransformPipeline):
    """Use the native HF reader/writer with LongCat-specific tensor layouts."""

    def __init__(self, hf_dir: str, mtp_num_layers: int | None = None, **kwargs) -> None:
        super().__init__()
        root = Path(hf_dir)
        cfg = json.loads((root / "config.json").read_text())
        self.mtp_num_layers = cfg.get("mtp_num_layers", 3) if mtp_num_layers is None else mtp_num_layers
        count = (cfg.get("oe_neighbor_num", 5) - 1) * cfg.get("oe_split_num", 4)
        base = int(cfg["vocab_size"] * cfg.get("oe_vocab_size_ratio", 100.567))
        self.rows = [base + 2 * i + 1 for i in range(count)]
        self.codebook_size = (cfg.get("visual_quantizer_config") or {}).get("codebook_size")
        self.shared = (cfg.get("visual_quantizer_config") or {}).get("shared_codebook", True)
        index = find_safetensors_index(root)
        if index:
            names = json.loads(Path(index).read_text())["weight_map"]
        elif (root / "model.safetensors").is_file():
            with safe_open(root / "model.safetensors", framework="pt", device="cpu") as src:
                names = dict.fromkeys(src.keys(), "model.safetensors")
        else:
            names = {}
        self._buffered = {}
        self.groups = {}
        self.reverse = {}
        self._oe_keys = ()
        for prefix, suffix in (("model.oe_embed_tokens", ".weight"), ("language_model.tokenizer.tables.", ".weight")):
            keys = tuple(f"{prefix}{i}{suffix}" for i in range(count))
            if any(key in names for key in keys):
                if not all(key in names for key in keys):
                    raise ValueError("Incomplete LongCat OE tables in HF checkpoint.")
                self._oe_keys = keys
                self.groups.update(dict.fromkeys(keys, (_PACKED_OE, keys)))
                break
        for layer in range(cfg.get("num_layers", cfg.get("num_hidden_layers", 0))):
            source = f"model.layers.{layer}.mlp.experts."
            dest = f"language_model.backbone.encoder_layers.{layer}.moe.experts."
            for packed, projs in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))):
                keys = tuple(f"{source}{i}.{proj}_proj.weight" for i in range(cfg["n_routed_experts"]) for proj in projs)
                if any(key in names for key in keys):
                    if not all(key in names for key in keys):
                        raise ValueError(f"Incomplete HF expert group: {dest}{packed}")
                    self.groups.update(dict.fromkeys(keys, (dest + packed, keys)))
                    self.reverse[dest + packed] = keys
        self.codebook_files = {}
        self.rename = {}
        for key in names:
            if key in self.groups:
                continue
            if key == "model.visual_model.visual_quantizer.quantize.codebook_used":
                self.codebook_files.setdefault("vision_model.tokenizer.codebooks.0.weight", {})[key] = root / names[key]
                self.rename[key] = None
                continue
            code = re.fullmatch(r"model\.visual_model\.visual_quantizer\.quantize\.codebooks\.(\d+)\.(embed|embed_ema|cluster_size_ema)", key)
            if code:
                index = 0 if self.shared else int(code[1])
                target = f"vision_model.tokenizer.codebooks.{index}.weight"
                self.codebook_files.setdefault(target, {})[key] = root / names[key]
                self.rename[key] = target if code[2] == "embed" and int(code[1]) == index else None
                continue
            dest = self._name(key)
            self.rename[key] = dest
            if dest is not None:
                self.reverse[dest] = (key,)

    def _name(self, key):
        if key.startswith(("model.mtp.", "model.mtp_layers.", _MTP_PREFIX)):
            if not self.mtp_num_layers:
                return None
            if key == "model.mtp.norm.weight":
                return _MTP_PREFIX + "output_norm.weight"
            if key.startswith("model.mtp.layers.0."):
                return _MTP_PREFIX + _replace_prefix(key.removeprefix("model.mtp.layers.0."), _MTP_NAMES)
            if key.startswith("model.mtp_layers.0."):
                return _MTP_PREFIX + key.removeprefix("model.mtp_layers.0.")
            if key.startswith(_MTP_PREFIX):
                return key
            # The official model reuses the base embedding and disables OE in the draft block.
            return None
        if key in _EXACT_KEYS:
            return _EXACT_KEYS[key]
        layer = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", key)
        if layer:
            return f"language_model.backbone.encoder_layers.{layer[1]}." + _replace_prefix(layer[2], _LAYER_PREFIXES)
        proj = re.fullmatch(r"model\.oe_embed_proj(\d+)\.weight", key)
        if proj:
            return f"language_model.tokenizer.projections.{proj[1]}.weight"
        return _replace_prefix(key, _VISUAL_PREFIXES)

    def hf_to_dcp(self, key: str, tensor: torch.Tensor, **kwargs) -> tuple[str, torch.Tensor] | None:
        """Assemble complete parameter groups in checkpoint order on the CPU."""
        if key in self.groups:
            target, keys = self.groups[key]
            self._buffered[key] = tensor
            if target != _PACKED_OE:
                return merge_moe_expert_weights(self._buffered, keys, target, transpose=False)
            if all(part in self._buffered for part in keys):
                tables = [self._buffered.pop(part) for part in keys]
                if any(table.size(0) < rows for table, rows in zip(tables, self.rows, strict=True)):
                    raise ValueError("LongCat OE table is shorter than its logical size.")
                return target, torch.cat([table[:rows] for table, rows in zip(tables, self.rows, strict=True)])
            return None
        target = self.rename.get(key, key)
        if target is None:
            return None
        if target.startswith("vision_model.tokenizer.codebooks.") and self.codebook_size is not None:
            if tensor.shape[0] == self.codebook_size + 1:
                tensor = tensor[:-1]
        return target, tensor

    def dcp_to_hf(self, key: str, tensor: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        """Restore the HF layout selected by the reference assets."""
        if key == _PACKED_OE and self._oe_keys:
            return dict(zip(self._oe_keys, to_full_tensor(tensor).split(self.rows), strict=True))
        if key in self.codebook_files:
            # Inference expects a reserved row. EMA state belongs to the frozen RVQ.
            refs = self.codebook_files[key]
            if tensor.is_meta:
                return dict.fromkeys(refs, tensor)
            weight = to_full_tensor(tensor)
            result = {}
            for name, path in refs.items():
                with safe_open(path, framework="pt", device="cpu") as source:
                    if name.endswith(".embed"):
                        tail = source.get_slice(name)[weight.size(0):]
                        result[name] = torch.cat((weight, tail.to(weight)), dim=0)
                    else:
                        result[name] = source.get_tensor(name)
            return result
        names = self.reverse.get(key, (key,))
        if names[0] in self.groups:
            return split_moe_expert_weights(to_full_tensor(tensor), names, key, transpose=False)
        return {names[0]: tensor}
