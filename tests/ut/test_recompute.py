from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from fsdp_training.features.apply_features import FeaturesApplier
from fsdp_training.params.feature_args import (
    FeatureArguments,
    RecomputePlanConfig as FeatureRecomputePlanConfig,
)


class _CountingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)
        self.calls = 0
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    def forward(self, value):
        self.calls += 1
        result = self.linear(value).relu()
        return result


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_CountingLayer()])

    def forward(self, value):
        return self.layers[0](value)


def _feature_config(**plan_kwargs):
    return FeatureArguments(
        recompute=True,
        recompute_plan=FeatureRecomputePlanConfig(**plan_kwargs),
    )


def test_recompute_disabled_does_not_probe_turbo():
    applier = FeaturesApplier(FeatureArguments())
    with patch("fsdp_training.utils.import_utils.importlib.util.find_spec") as find_spec:
        applier.apply_recompute_models(nn.Linear(2, 2))
    find_spec.assert_not_called()


def test_recompute_enabled_requires_turbo():
    applier = FeaturesApplier(_feature_config(apply_modules=["layer"]))
    with patch("fsdp_training.utils.import_utils.importlib.util.find_spec", return_value=None):
        with pytest.raises(ModuleNotFoundError, match="required by recompute"):
            applier.apply_recompute_models(nn.Linear(2, 2))


def test_recompute_real_forward_backward_uses_turbo():
    model = _ToyModel()
    applier = FeaturesApplier(_feature_config(apply_modules=["layers.{*}"]))
    applier.apply_recompute_models(model)

    value = torch.ones(1, 2, requires_grad=True)
    model(value).sum().backward()

    assert model.layers[0].calls == 2
    assert torch.equal(value.grad, torch.tensor([[4.0, 6.0]]))
    assert torch.equal(model.layers[0].linear.weight.grad, torch.ones(2, 2))


def test_recompute_composes_op_replay_and_mxfp8_contexts():
    events = []

    @contextmanager
    def record(name):
        events.append(f"enter-{name}")
        try:
            yield
        finally:
            events.append(f"exit-{name}")

    op_replay_context_fn = lambda: (record("op-forward"), record("op-recompute"))
    applier = FeaturesApplier(_feature_config(
        apply_modules=["layer"],
        flatten_inputs=True,
        op_replay_scopes=[{
            "name": "scope",
            "apply_modules": ["layer"],
            "save_rng": True,
            "cache_ops": ["aten.mm.default"],
        }],
    ))
    applier.config.quantization_plan.quant_recipe = "mxfp8"
    applier.config.enable_quantization = True
    applier.swap_manager = Mock()
    applier.swap_manager.get_cache.return_value = "cache"
    model = nn.Linear(2, 2)

    with (
        patch(
            "fsdp_turbo.memory.op_replay.op_replay.build_op_replay_context_fn",
            return_value=op_replay_context_fn,
        ) as build_op_replay,
        patch("fsdp_turbo.memory.recompute.recompute.recompute_modules") as recompute_modules,
        patch("fsdp_turbo.quantization.mark_module_for_recompute", create=True) as mark_for_recompute,
        patch(
            "fsdp_turbo.quantization.mxfp8_recompute_context",
            side_effect=lambda module: record("mxfp8"),
            create=True,
        ),
    ):
        applier.apply_recompute_models(model)

    scope_configs = build_op_replay.call_args.args[1]
    assert len(scope_configs) == 1
    assert scope_configs[0].name == "scope"
    assert scope_configs[0].apply_modules == ["layer"]
    assert build_op_replay.call_args.args[2:] == (False, "cache")

    turbo_plan = recompute_modules.call_args.args[1]
    assert turbo_plan.apply_modules == ["layer"]
    assert turbo_plan.flatten_inputs is True
    assert recompute_modules.call_args.kwargs["reject_nested"] is True

    context_fn_factory = recompute_modules.call_args.kwargs["context_fn_factory"]
    assert context_fn_factory(None) is op_replay_context_fn

    module = nn.Linear(2, 2)
    context_fn = context_fn_factory(module)
    mark_for_recompute.assert_called_once_with(module)
    forward_context, recompute_context = context_fn()
    with forward_context:
        pass
    with recompute_context:
        pass

    assert events == [
        "enter-op-forward",
        "exit-op-forward",
        "enter-op-recompute",
        "enter-mxfp8",
        "exit-mxfp8",
        "exit-op-recompute",
    ]
