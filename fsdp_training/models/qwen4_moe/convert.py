"""Convert Qwen4 MoE and PLE weights between HF and Training layouts."""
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


@ckpt_register.register("qwen4_moe")
class Qwen4WeightTransformPipeline(WeightTransformPipeline):
    def __init__(self, hf_dir, mtp_num_layers=None):
        super().__init__()
        directory = Path(hf_dir)
        config = json.loads((directory / "config.json").read_text())
        config = config.get("text_config", config)
        index = find_safetensors_index(directory)
        if index:
            files = json.loads(index.read_text())["weight_map"]
        else:
            files = {}
            for path in directory.glob("*.safetensors"):
                with safe_open(path, framework="pt") as shard:
                    files.update(dict.fromkeys(shard.keys(), path.name))

        self._buffered_weights = {}
        self._target = {}
        self._ple_rows = {}
        for key in files:
            ple = re.fullmatch(r"(.+\.ngram_embedding)\.shard_\d+\.weight", key)
            expert = re.fullmatch(r"(.+\.mlp\.experts)\.\d+\.(gate|up|down)_proj\.weight", key)
            if ple:
                prefix = ple[1]
                target = prefix + ".weight"
                if target in self.dcp_to_hf_mapping:
                    continue
                sources = tuple(f"{prefix}.shard_{i}.weight" for i in range(config["split_ngram_parts"]))
            elif expert:
                prefix = expert[1]
                down = expert[2] == "down"
                target = prefix + (".down_proj" if down else ".gate_up_proj")
                if target in self.dcp_to_hf_mapping:
                    continue
                projections = ("down",) if down else ("gate", "up")
                sources = tuple(f"{prefix}.{i}.{p}_proj.weight" for i in range(config["num_experts"])
                                for p in projections)
            else:
                continue
            missing = set(sources).difference(files)
            if missing or target in files:
                raise ValueError(f"Incomplete or mixed HF layout for {target}: missing={sorted(missing)}")
            self.hf_to_dcp_mapping[sources] = target
            self.dcp_to_hf_mapping[target] = sources
            self._target.update(dict.fromkeys(sources, target))
            if ple:
                rows = []
                for name in sources:
                    with safe_open(directory / files[name], framework="pt") as shard:
                        rows.append(shard.get_slice(name).get_shape()[0])
                self._ple_rows[target] = rows
        unexpected = [key for key in files if re.search(r"\.(?:ngram_embedding\.shard_\d+|mlp\.experts\.\d+\.(?:gate|up|down)_proj)\.weight$", key)
                      and key not in self._target]
        if unexpected:
            raise ValueError(f"Out-of-range HF shard or expert: {unexpected}")

    def hf_to_dcp(self, key, tensor):
        target = self._target.get(key)
        if target is None:
            # Official fused experts already use Training's [E, 2I, H] / [E, H, I].
            return key, tensor
        sources = self.dcp_to_hf_mapping[target]
        self._buffered_weights[key] = tensor
        if target not in self._ple_rows:
            return merge_moe_expert_weights(self._buffered_weights, sources, target, transpose=False)
        if all(name in self._buffered_weights for name in sources):
            return target, torch.cat([self._buffered_weights.pop(name) for name in sources], dim=0)
        return None

    def dcp_to_hf(self, key, tensor):
        sources = self.dcp_to_hf_mapping.get(key)
        if sources is None:
            return {key: tensor}
        tensor = to_full_tensor(tensor)
        if key in self._ple_rows:
            return dict(zip(sources, tensor.split(self._ple_rows[key], dim=0), strict=True))
        return split_moe_expert_weights(tensor, sources, key, transpose=False)
