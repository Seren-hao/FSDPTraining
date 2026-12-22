from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.config import OpsConfig, OpsPolicyConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

from fsdp_training.models.qwen3_5_moe import modeling_qwen3_5_moe as training_model
from fsdp_training.params.model_args import ModelArguments


@pytest.fixture(autouse=True)
def _isolate_turbo_ops(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def _config():
    return Qwen3_5MoeConfig()


def _features():
    return SimpleNamespace(loss_cfg=SimpleNamespace(router_aux_loss_coef=0.25))


@pytest.mark.parametrize(
    'settings, expected',
    [
        ({}, 'eager'),
        ({'use_fused_gdn': True}, None),
        ({'use_fused_gdn': False, 'gdn_implementation': 'auto'}, None),
        ({'gdn_implementation': ' EAGER '}, 'eager'),
        ({'gdn_implementation': ' ASCENDC '}, 'ascendc'),
    ],
)
def test_training_applies_gdn_choice_without_changing_other_ops(monkeypatch, settings, expected):
    monkeypatch.setattr(training_model, 'IS_NPU_AVAILABLE', True)
    previous = OpsConfig(
        chunk_gated_delta_rule='ascendc',
        rms_norm='eager',
        config=OpsPolicyConfig(enable_fallback=['rms_norm']),
    )
    registry.set_ops_backend_config(previous)
    config = training_model.Qwen3_5MoeForConditionalGeneration.overwrite_transformer_config(
        _config(), ModelArguments(**settings), _features()
    )
    assert registry.get_ops_backend_config() is previous
    with patch.object(training_model.TurboQwen3_5MoeForConditionalGeneration, '__init__', return_value=None):
        training_model.Qwen3_5MoeForConditionalGeneration(config)
    active = registry.get_ops_backend_config()
    assert active.chunk_gated_delta_rule == expected
    assert active.rms_norm == previous.rms_norm
    assert active.config == previous.config
    assert previous.chunk_gated_delta_rule == 'ascendc'


def test_invalid_npu_choice_leaves_ops_unchanged(monkeypatch):
    monkeypatch.setattr(training_model, 'IS_NPU_AVAILABLE', False)
    previous = OpsConfig(chunk_gated_delta_rule='eager')
    registry.set_ops_backend_config(previous)
    with pytest.raises(ValueError, match='requires an NPU'):
        training_model.Qwen3_5MoeForConditionalGeneration.overwrite_transformer_config(
            _config(), ModelArguments(gdn_implementation='ascendc'), _features()
        )
    assert registry.get_ops_backend_config() is previous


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
    assert result.text_config.gdn_qk_l2norm_mode == 'fused'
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


def test_training_maps_external_gdn_norm(monkeypatch):
    monkeypatch.setattr(training_model, 'IS_NPU_AVAILABLE', True)
    original = _config()
    args = ModelArguments(gdn_implementation='ascendc', gdn_qk_l2norm_mode='external')
    result = training_model.Qwen3_5MoeForConditionalGeneration.overwrite_transformer_config(original, args, _features())
    assert result.text_config.gdn_qk_l2norm_mode == 'external'
    assert not hasattr(original.text_config, 'gdn_qk_l2norm_mode')


@pytest.mark.parametrize('mode,backend', [('typo', 'ascendc'), ('external', 'auto'), ('external', 'eager')])
def test_training_rejects_invalid_gdn_norm(mode, backend):
    args = ModelArguments(gdn_implementation=backend, gdn_qk_l2norm_mode=mode)
    with pytest.raises(ValueError, match='gdn_qk_l2norm_mode'):
        training_model.Qwen3_5MoeForConditionalGeneration.overwrite_transformer_config(_config(), args, _features())
