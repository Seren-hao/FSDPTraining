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

"""Exercise K3 checkpoint registration and Training's actual HF loading path."""

import json
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("fsdp_turbo")
from fsdp_training.checkpoint.convert import build_weight_transform
from fsdp_training.checkpoint.hf_utils import load_hf_weights
from fsdp_training.models.kimi_k3.convert import KimiK3WeightTransformPipeline
from fsdp_turbo.models.kimi.kimi_k3.configuration_kimi_k3 import KimiK3Config
from fsdp_turbo.models.kimi.kimi_k3.kimi_moe_patch import PatchKimiMoeExperts


EXPERT_PREFIX = "language_model.model.layers.1.block_sparse_moe.experts"


@pytest.fixture
def expert_checkpoint(tmp_path):
    config = KimiK3Config(text_config=dict(
        hidden_size=4, moe_intermediate_size=3, num_hidden_layers=2,
        num_experts=2, first_k_dense_replace=1, moe_layer_freq=1,
        hidden_act="silu", use_grouped_expert_matmul=False,
    ))
    config.save_pretrained(tmp_path)
    model = torch.nn.Module()
    parent = model
    for name in EXPERT_PREFIX.split(".")[:-1]:
        child = torch.nn.Module()
        parent.add_module(name, child)
        parent = child
    parent.add_module("experts", PatchKimiMoeExperts(config.text_config))
    weights = {}
    for expert in range(2):
        for projection, shape, offset in (("w1", (3, 4), 10), ("w3", (3, 4), 20), ("w2", (4, 3), 30)):
            weights[f"{EXPERT_PREFIX}.{expert}.{projection}.weight"] = (
                torch.arange(12, dtype=torch.float32).reshape(shape) + offset + expert
            )
    return model, weights


@pytest.mark.parametrize("sharded", [False, True])
def test_training_hf_load_and_export(tmp_path, expert_checkpoint, sharded):
    model, weights = expert_checkpoint
    if sharded:
        keys = list(weights)
        mapping = {}
        for shard, chunk in enumerate((keys[::2], keys[1::2]), 1):
            name = f"model-{shard:05d}-of-00002.safetensors"
            save_file({key: weights[key] for key in chunk}, tmp_path / name)
            mapping.update({key: name for key in chunk})
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
    else:
        save_file(weights, tmp_path / "model.safetensors")

    transform = build_weight_transform("kimi_k3", str(tmp_path))
    assert isinstance(transform, KimiK3WeightTransformPipeline)
    load_hf_weights(model, str(tmp_path), load_strict=True, weight_transform=transform)
    assert not transform._buffered_weights
    experts = model.get_submodule(EXPERT_PREFIX)
    for expert in range(2):
        assert torch.equal(experts.gate_up_proj[expert, :, :3], weights[f"{EXPERT_PREFIX}.{expert}.w1.weight"].T)
        assert torch.equal(experts.gate_up_proj[expert, :, 3:], weights[f"{EXPERT_PREFIX}.{expert}.w3.weight"].T)
        assert torch.equal(experts.down_proj[expert], weights[f"{EXPERT_PREFIX}.{expert}.w2.weight"].T)
    restored = {}
    for key, parameter in model.named_parameters():
        restored.update(transform.dcp_to_hf(key, parameter.detach()))
    assert restored.keys() == weights.keys()
    for key, tensor in weights.items():
        assert torch.equal(restored[key], tensor)


@pytest.mark.parametrize("entrypoint", ["plugin", "cli"])
def test_converter_registration(entrypoint):
    script = f"""
import sys
from fsdp_training.checkpoint import offline_converter as cli
from fsdp_training.utils.register import ckpt_register, import_plugin

assert "kimi_k3" not in ckpt_register
if {entrypoint!r} == "plugin":
    import_plugin(["fsdp_training/models/kimi_k3"], strict=True)
else:
    cli.auto_loading_converter("kimi_k3", cli.build_parser())
    assert "fsdp_training.models.kimi_k3.modeling_kimi_k3" not in sys.modules
assert ckpt_register.get("kimi_k3").__name__ == "KimiK3WeightTransformPipeline"
"""
    # A cold import builds FSDPTurbo's block_sparse_attention extension, which
    # can exceed a minute on CI machines; use the same budget as the other
    # converter-entrypoint test.
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
