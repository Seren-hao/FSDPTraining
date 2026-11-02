from types import SimpleNamespace

import pytest
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

from fsdp_training.models.qwen3_5_moe import modeling_qwen3_5_moe as training_model
from fsdp_training.params.model_args import ModelArguments


def _config():
    return Qwen3_5MoeConfig()


def _features():
    return SimpleNamespace(loss_cfg=SimpleNamespace(router_aux_loss_coef=0.25))


def test_training_maps_explicit_backend_options_without_mutating_input(monkeypatch):
    monkeypatch.setattr(training_model, 'IS_NPU_AVAILABLE', True)
    original = _config()
    model_args = ModelArguments(gdn_implementation=' ASCENDC ', causal_conv1d_implementation='ascendc',
                                use_grouped_expert_matmul=True)
    result = training_model.Qwen3_5MoeForConditionalGeneration.overwrite_transformer_config(
        original, model_args, _features()
    )
    assert result is not original
    assert result.text_config.gdn_implementation == 'ascendc'
    assert result.text_config.causal_conv1d_implementation == 'ascendc'
    assert result.text_config.use_grouped_expert_matmul is True
    assert result.text_config.router_aux_loss_coef == 0.25
    assert not hasattr(original.text_config, 'gdn_implementation')


def test_training_accepts_turbo_fused_flags_and_explicit_options_take_precedence():
    model_args = SimpleNamespace(use_fused_gdn=True, use_fused_causal_conv1d=True,
                                 gdn_implementation='eager')
    result = training_model.Qwen3_5MoeForConditionalGeneration.overwrite_transformer_config(
        _config(), model_args, _features()
    )
    assert result.text_config.gdn_implementation == 'eager'
    assert result.text_config.causal_conv1d_implementation == 'auto'


def test_training_rejects_unsupported_backend():
    with pytest.raises(ValueError, match='gdn_implementation'):
        training_model.Qwen3_5MoeForConditionalGeneration.overwrite_transformer_config(
            _config(), SimpleNamespace(gdn_implementation='unknown'), _features()
        )
