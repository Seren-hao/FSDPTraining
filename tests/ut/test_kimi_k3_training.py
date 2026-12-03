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

"""Exercise Training's Kimi config and parameter updates."""

from copy import deepcopy

import pytest
import torch

pytest.importorskip("fsdp_turbo")
from fsdp_training.models.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.params.feature_args import FeatureArguments
from fsdp_turbo.models.kimi.kimi_k3.configuration_kimi_k3 import KimiK3Config


@pytest.fixture(autouse=True)
def cpu_reference_backend(monkeypatch):
    from fsdp_turbo.models.kimi.kimi_k3 import modeling_kimi_k3, modeling_kimi_linear, kimi_moe_patch
    for module in [modeling_kimi_k3, modeling_kimi_linear, kimi_moe_patch]:
        monkeypatch.setattr(module, "get_accelerator_name", lambda: "cpu")


def tiny_config():
    return KimiK3Config(
        media_placeholder_token_id=63, pad_token_id=0,
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, head_dim=16, num_experts=4, num_experts_per_token=2,
                         num_shared_experts=1, moe_intermediate_size=16, hidden_act="silu",
                         q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, mla_use_nope=True,
                         linear_attn_config={"kda_layers": [1], "full_attn_layers": [2], "head_dim": 16,
                                             "num_heads": 2, "short_conv_kernel_size": 4}, attn_res_block_size=None),
        vision_config=dict(patch_size=2, init_pos_emb_height=4, init_pos_emb_width=4, init_pos_emb_time=1,
                           pos_emb_type="divided_fixed", vt_hidden_size=32, vt_num_attention_heads=2,
                           vt_num_hidden_layers=1, vt_intermediate_size=64, mm_hidden_size=32,
                           text_hidden_size=32, merge_kernel_size=[2, 2], merge_type="sd2_tpool",
                           mm_projector_type="patchmergerv2", projector_ln_eps=1e-5,
                           projector_hidden_act="gelu", norm_type="rmsnorm", qkv_hidden_size=96,
                           attn_bias=False, linear_bias=False, patch_embed_proj_bias=False),
    )


def training_config(config, **kwargs):
    args = ModelArguments(attn_implementation="eager", use_grouped_expert_matmul=False,
                          use_eager_situ_glu=True, **kwargs)
    features = FeatureArguments(loss_cfg={"loss_type": "raw", "router_aux_loss_coef": 0.0})
    return KimiK3ForConditionalGeneration.overwrite_transformer_config(config, args, features)


def test_official_model_type_registration(tmp_path):
    import json
    from transformers import AutoConfig
    from fsdp_training.utils.register import import_plugin

    config_data = {
        "model_type": "kimi_k3",
        "text_config": {"num_hidden_layers": 2},
        "auto_map": {"AutoConfig": "configuration_kimi_k3.KimiK3Config"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config_data), encoding="utf-8")
    import_plugin(["fsdp_training/models/kimi_k3"], strict=True)
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False, local_files_only=True)
    assert isinstance(config, KimiK3Config)
    assert config.model_type == "kimi_k3"
    assert config.text_config.num_hidden_layers == 2


def test_config_is_independent():
    config = tiny_config()
    before = deepcopy(config.to_dict())
    result = training_config(config)
    assert not result.text_config.use_cache
    assert config.to_dict() == before


def test_modelhub_meta_initialization_and_update(tmp_path, monkeypatch):
    from fsdp_training.models.modelhub import ModelHub
    from fsdp_training.params.training_args import TrainingArguments
    from fsdp_training.utils.utils import to_empty_if_needed
    for name, value in [("LOCAL_RANK", "0"), ("RANK", "0"), ("WORLD_SIZE", "1")]:
        monkeypatch.setenv(name, value)
    tiny_config().save_pretrained(tmp_path)
    model_args = ModelArguments(model_id="kimi_k3", model_name_or_path=str(tmp_path), dtype="fp32",
                                attn_implementation="eager", use_grouped_expert_matmul=False,
                                use_eager_situ_glu=True)
    features = FeatureArguments(loss_cfg={"loss_type": "raw", "router_aux_loss_coef": 0.0})
    model = ModelHub.build(model_args, features, TrainingArguments(init_model_with_meta_device=True))
    assert all(param.is_meta for param in model.parameters())
    from pathlib import Path
    import yaml
    from fsdp_training.utils.str_match import module_name_match
    example = yaml.safe_load((Path(__file__).parents[2] / "examples/kimi_k3/kimi_k3_config.yaml").read_text())
    patterns = example["parallel"]["ep_plan"]["apply_modules"]
    matches = [name for name, _ in model.named_modules() if any(module_name_match(pattern, name) for pattern in patterns)]
    assert len(matches) == 2

    to_empty_if_needed(model, device="cpu")
    torch.manual_seed(42)
    model.init_weights()
    assert all(torch.isfinite(param).all() for param in model.parameters())
    batch = {
        "input_ids": torch.tensor([[3, 63, 63, 63, 63, 4, 5, 6]]),
        "attention_mask": torch.ones(1, 8, dtype=torch.long),
        "labels": torch.tensor([[3, -100, -100, -100, -100, 4, 5, 6]]),
        "pixel_values": torch.randn(16, 3, 2, 2),
        "grid_thws": torch.tensor([[1, 4, 4]]),
    }
    loss = model(**batch, use_cache=False).loss
    assert torch.isfinite(loss)
    loss.backward()
    before = model.language_model.lm_head.weight.detach().clone()
    torch.optim.AdamW(model.parameters(), lr=0.001).step()
    assert not torch.equal(before, model.language_model.lm_head.weight)
