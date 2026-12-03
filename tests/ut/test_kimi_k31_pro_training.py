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

"""Exercise Training's Kimi K3.1 Pro lifecycle with KDA and DSA layers."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

pytest.importorskip("fsdp_turbo")
from fsdp_training.models.kimi_k31_pro.modeling_kimi_k31_pro import KimiK31ProForConditionalGeneration
from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig


@pytest.fixture(autouse=True)
def cpu_reference_backend(monkeypatch):
    from fsdp_turbo.models.kimi.kimi_k31_pro import modeling_kimi_k31_pro, modeling_kimi_linear

    for module in (modeling_kimi_k31_pro, modeling_kimi_linear):
        monkeypatch.setattr(module, "get_accelerator_name", lambda: "cpu")


def tiny_config():
    return KimiK31ProConfig(
        media_placeholder_token_id=63, pad_token_id=0,
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, head_dim=16, num_experts=4, num_experts_per_token=2,
                         num_shared_experts=1, moe_intermediate_size=16, hidden_act="silu",
                         q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=16, qk_rope_head_dim=8,
                         v_head_dim=16, mla_use_nope=True, attn_res_block_size=None,
                         linear_attn_config={"kda_layers": [1], "full_attn_layers": [2], "head_dim": 16,
                                             "num_heads": 2, "short_conv_kernel_size": 4},
                         dsa_config={"dsa_layers": [2], "index_num_heads": 2, "index_head_dim": 8,
                                     "index_topk": 2, "index_rope_dim": 0, "implementation": "eager"}),
        vision_config=dict(patch_size=2, init_pos_emb_height=4, init_pos_emb_width=4, init_pos_emb_time=1,
                           pos_emb_type="divided_fixed", vt_hidden_size=32, vt_num_attention_heads=2,
                           vt_num_hidden_layers=1, vt_intermediate_size=64, mm_hidden_size=32,
                           text_hidden_size=32, merge_kernel_size=[2, 2], merge_type="sd2_tpool",
                           mm_projector_type="patchmergerv2", projector_ln_eps=1e-5,
                           projector_hidden_act="gelu", norm_type="rmsnorm", qkv_hidden_size=96,
                           attn_bias=False, linear_bias=False, patch_embed_proj_bias=False),
    )


def training_config(config):
    args = ModelArguments(attn_implementation="eager", use_grouped_expert_matmul=False)
    features = FeatureArguments(loss_cfg={"loss_type": "raw", "router_aux_loss_coef": 0.0})
    return KimiK31ProForConditionalGeneration.overwrite_transformer_config(config, args, features)


def test_config_is_independent():
    config = tiny_config()
    before = deepcopy(config.to_dict())
    result = training_config(config)
    assert result is not config
    assert not result.use_cache and not result.text_config.use_cache
    assert config.to_dict() == before


@pytest.mark.parametrize("packing", [False, True])
def test_modelhub_meta_initialization_and_update(tmp_path, monkeypatch, packing):
    from fsdp_training.models.modelhub import ModelHub
    from fsdp_training.params.training_args import TrainingArguments
    from fsdp_training.utils.str_match import module_name_match
    from fsdp_training.utils.utils import to_empty_if_needed

    for name, value in (("LOCAL_RANK", "0"), ("RANK", "0"), ("WORLD_SIZE", "1")):
        monkeypatch.setenv(name, value)
    tiny_config().save_pretrained(tmp_path)
    model_args = ModelArguments(model_id="kimi_k31_pro", model_name_or_path=str(tmp_path), dtype="fp32",
                                attn_implementation="eager", use_grouped_expert_matmul=False)
    features = FeatureArguments(loss_cfg={"loss_type": "raw", "router_aux_loss_coef": 0.0})
    model = ModelHub.build(model_args, features, TrainingArguments(init_model_with_meta_device=True))
    assert all(parameter.is_meta for parameter in model.parameters())
    example = yaml.safe_load((Path(__file__).parents[2] / "examples/kimi_k31_pro/kimi_k31_pro_config.yaml").read_text())
    patterns = example["parallel"]["ep_plan"]["apply_modules"]
    matches = [name for name, _ in model.named_modules() if any(module_name_match(pattern, name) for pattern in patterns)]
    assert len(matches) == 2

    to_empty_if_needed(model, device="cpu")
    torch.manual_seed(42)
    model.init_weights()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    batch = {
        "input_ids": torch.tensor([[3, 63, 63, 63, 63, 4, 5, 6]]),
        "attention_mask": torch.ones(1, 8, dtype=torch.long),
        "labels": torch.tensor([[3, -100, -100, -100, -100, 4, 5, 6]]),
        "pixel_values": torch.randn(16, 3, 2, 2),
        "grid_thws": torch.tensor([[1, 4, 4]]),
    }
    if packing:
        batch["input_ids"] = torch.cat([batch["input_ids"], torch.tensor([[7, 63, 63, 63, 63, 8, 9, 10]])], dim=1)
        batch["labels"] = torch.cat([batch["labels"], torch.tensor([[7, -100, -100, -100, -100, 8, 9, 10]])], dim=1)
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        batch["pixel_values"] = torch.cat([batch["pixel_values"], torch.randn(16, 3, 2, 2)])
        batch["grid_thws"] = torch.tensor([[1, 4, 4], [1, 4, 4]])
        batch["cu_seqlens"] = torch.tensor([[0, 8, 16]], dtype=torch.int32)
    original_labels = batch["labels"].clone()
    output = model(**batch, use_cache=False)
    assert torch.isfinite(output.loss)
    torch.testing.assert_close(output.loss.detach(), output.loss_metrics["lm_loss"])
    output.loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    assert any(parameter.grad is not None for parameter in model.mm_projector.parameters())
    before = model.language_model.lm_head.weight.detach().clone()
    torch.optim.AdamW(model.parameters(), lr=0.001).step()
    assert not torch.equal(before, model.language_model.lm_head.weight)
    torch.testing.assert_close(batch["labels"], original_labels)


def test_preexpanded_packing_matches_separate_documents():
    torch.manual_seed(42)
    model = KimiK31ProForConditionalGeneration(training_config(tiny_config())).eval()
    tokens = torch.tensor([[3, 63, 63, 63, 63, 4, 5, 6, 63, 63, 63, 63, 7, 8]])
    labels = tokens.clone()
    pixels = torch.randn(32, 3, 2, 2)
    grids = torch.tensor([[1, 4, 4], [1, 4, 4]])
    packed = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), labels=labels,
                   pixel_values=pixels, grid_thws=grids,
                   cu_seqlens=torch.tensor([[0, 7, 14]], dtype=torch.int32), use_cache=False)
    separate = []
    for document, start in enumerate((0, 7)):
        separate.append(model(
            input_ids=tokens[:, start:start + 7], attention_mask=torch.ones(1, 7, dtype=torch.long),
            labels=labels[:, start:start + 7], pixel_values=pixels[document * 16:(document + 1) * 16],
            grid_thws=grids[document:document + 1], use_cache=False,
        ))
    torch.testing.assert_close(packed.logits, torch.cat([output.logits for output in separate], dim=1),
                               rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(packed.loss, (separate[0].loss + separate[1].loss) / 2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(labels, tokens)
