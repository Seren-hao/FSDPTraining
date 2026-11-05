"""Unit tests for applying model quantization features."""

import sys
import types
from types import SimpleNamespace

import pytest

from fsdp_training.features.apply_features import FeaturesApplier


def _configs(
    *,
    enable_quantization=True,
    quant_recipe="mxfp8",
    recompute=True,
    enable_low_precision_all_gather=True,
    all_gather_mode="on-demand",
):
    quantization_plan = SimpleNamespace(
        quant_recipe=quant_recipe,
        enable_fsdp_low_precision_all_gather=enable_low_precision_all_gather,
        fsdp_low_precision_all_gather_mode=all_gather_mode,
    )
    feature_config = SimpleNamespace(
        enable_quantization=enable_quantization,
        quantization_plan=quantization_plan,
        recompute=recompute,
    )
    return feature_config


def _applier(feature_config):
    applier = object.__new__(FeaturesApplier)
    applier.config = feature_config
    return applier


def _install_converter(monkeypatch, build_model_converter):
    module_names = (
        "fsdp_turbo",
        "fsdp_turbo.quantization",
        "fsdp_turbo.quantization.converter",
    )
    for module_name in module_names:
        module = types.ModuleType(module_name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, module_name, module)

    converter_module = types.ModuleType("fsdp_turbo.quantization.converter.model_converter")
    converter_module.build_model_converter = build_model_converter
    monkeypatch.setitem(sys.modules, converter_module.__name__, converter_module)


def test_apply_quantization_modules_skips_when_quantization_is_disabled():
    feature_config = _configs(enable_quantization=False)

    _applier(feature_config).apply_quantization_modules(object())

    assert not hasattr(feature_config.quantization_plan, "fsdp_world_size")


@pytest.mark.parametrize(
    ("recompute", "enable_low_precision_all_gather", "all_gather_mode", "expected"),
    [
        (True, True, "on-demand", True),
        (False, True, "on-demand", False),
        (True, False, "on-demand", False),
        (True, True, "all", False),
    ],
)
def test_apply_quantization_modules_configures_and_converts_model(
    monkeypatch,
    recompute,
    enable_low_precision_all_gather,
    all_gather_mode,
    expected,
):
    feature_config = _configs(
        recompute=recompute,
        enable_low_precision_all_gather=enable_low_precision_all_gather,
        all_gather_mode=all_gather_mode,
    )
    model = object()
    converted_models = []

    class Converter:
        def convert(self, converted_model):
            converted_models.append(converted_model)

    def build_model_converter(quantization_plan):
        assert quantization_plan is feature_config.quantization_plan
        return Converter()

    _install_converter(monkeypatch, build_model_converter)
    monkeypatch.setattr(
        "fsdp_training.features.apply_features.get_parallel_state",
        lambda: SimpleNamespace(fully_shard_parallel_size=8),
    )

    _applier(feature_config).apply_quantization_modules(model)

    assert feature_config.quantization_plan.fsdp_world_size == 8
    assert feature_config.quantization_plan._recompute_aware is expected
    assert converted_models == [model]


def test_apply_quantization_modules_wraps_conversion_errors(monkeypatch):
    feature_config = _configs()

    def build_model_converter(_quantization_plan):
        raise ValueError("invalid recipe")

    _install_converter(monkeypatch, build_model_converter)
    monkeypatch.setattr(
        "fsdp_training.features.apply_features.get_parallel_state",
        lambda: SimpleNamespace(fully_shard_parallel_size=8),
    )

    with pytest.raises(RuntimeError, match="Failed to convert quantization plan") as exc_info:
        _applier(feature_config).apply_quantization_modules(object())

    assert isinstance(exc_info.value.__cause__, ValueError)
