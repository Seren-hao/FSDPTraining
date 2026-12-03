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

"""CPU coverage for Kimi checkpoint registration and expert weight layouts."""

import json
import subprocess
import sys

import pytest
import torch

from fsdp_training.checkpoint.convert import build_weight_transform
from fsdp_training.models.kimi_k31_pro.convert import KimiK31ProWeightTransformPipeline
from fsdp_training.utils.register import ckpt_register


@pytest.fixture
def transform(tmp_path):
    config = {
        "model_type": "kimi_k31",
        "text_config": {
            "num_hidden_layers": 2,
            "num_experts": 2,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return build_weight_transform("kimi_k31_pro", str(tmp_path))


@pytest.mark.parametrize("model_type", ["kimi_k31", "kimi_k31_pro"])
def test_official_and_local_model_type_registration(tmp_path, model_type):
    from transformers import AutoConfig

    from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig
    from fsdp_training.utils.register import import_plugin

    config_data = {
        "model_type": model_type,
        "text_config": {"num_hidden_layers": 2},
        "auto_map": {"AutoConfig": "configuration_kimi_k3.KimiK3Config"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config_data), encoding="utf-8")
    import_plugin(["fsdp_training/models/kimi_k31_pro"], strict=True)
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert isinstance(config, KimiK31ProConfig)
    assert config.model_type == model_type
    assert config.text_config.num_hidden_layers == 2


def test_kimi_converter_registration(transform):
    assert ckpt_register.get("kimi_k31_pro") is KimiK31ProWeightTransformPipeline
    assert isinstance(transform, KimiK31ProWeightTransformPipeline)


def test_kimi_expert_weights_round_trip(transform):
    prefix = "language_model.model.layers.1.block_sparse_moe.experts"
    weights = {}
    for expert in range(2):
        for projection, shape, offset in (
            ("w1", (3, 4), 10),
            ("w3", (3, 4), 20),
            ("w2", (4, 3), 30),
        ):
            weights[f"{prefix}.{expert}.{projection}.weight"] = (
                torch.arange(12, dtype=torch.float32).reshape(shape) + offset + expert
            )
    packed = {}
    keys = list(weights)
    for index in (0, 4, 2, 3, 1, 5):
        key = keys[index]
        converted = transform.hf_to_dcp(key, weights[key])
        if converted is not None:
            packed[converted[0]] = converted[1]
    assert set(packed) == {f"{prefix}.gate_up_proj", f"{prefix}.down_proj"}
    expected_gate_up = torch.stack([
        torch.cat([weights[f"{prefix}.{expert}.w1.weight"], weights[f"{prefix}.{expert}.w3.weight"]]).T
        for expert in range(2)
    ])
    expected_down = torch.stack([weights[f"{prefix}.{expert}.w2.weight"].T for expert in range(2)])
    assert torch.equal(packed[f"{prefix}.gate_up_proj"], expected_gate_up)
    assert torch.equal(packed[f"{prefix}.down_proj"], expected_down)
    assert not transform._buffered_weights
    restored = {}
    for key, tensor in packed.items():
        restored.update(transform.dcp_to_hf(key, tensor))
    assert restored.keys() == weights.keys()
    for key, tensor in weights.items():
        assert torch.equal(restored[key], tensor)
    ordinary_key = "language_model.model.embed_tokens.weight"
    ordinary_tensor = torch.ones(3, 4)
    assert transform.hf_to_dcp(ordinary_key, ordinary_tensor)[1] is ordinary_tensor
    assert transform.dcp_to_hf(ordinary_key, ordinary_tensor)[ordinary_key] is ordinary_tensor


def test_kimi_incomplete_expert_group_is_buffered(transform):
    key = "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight"
    tensor = torch.ones(3, 4)
    assert transform.hf_to_dcp(key, tensor) is None
    assert transform._buffered_weights[key] is tensor


def test_kimi_cli_lazily_registers_converter():
    script = """
import sys
from fsdp_training.checkpoint import offline_converter as cli
from fsdp_training.utils.register import ckpt_register

assert not list(ckpt_register)
cli.auto_loading_converter("kimi_k31_pro", cli.build_parser())
assert list(ckpt_register) == ["kimi_k31_pro"]
assert "fsdp_training.models.kimi_k31_pro.modeling_kimi_k31_pro" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
