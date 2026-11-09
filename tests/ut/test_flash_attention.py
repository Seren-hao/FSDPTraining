"""Regression coverage for attention dispatch after removing local Ring CP."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fsdp_training.ops.flash_attn import flash_attn as attention
from fsdp_training.distributed import torch_parallelize
from fsdp_training.utils import device


def _sdpa_backend(query, key, value, attention_mask, **kwargs):
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attention_mask,
        dropout_p=kwargs["dropout"],
        is_causal=kwargs["is_causal"],
        scale=kwargs["softmax_scale"],
    ).transpose(1, 2)


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("is_causal", [False, True])
def test_non_ring_attention_preserves_output_and_gradients(monkeypatch, distributed, is_causal):
    parallel_state = SimpleNamespace(
        is_ulysses_enable=lambda: False,
        is_kvallgather_enable=lambda: False,
    )
    monkeypatch.setattr(attention, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(attention.dist, "is_initialized", lambda: distributed)
    monkeypatch.setattr(attention, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(attention, "_flash_attention_forward", _sdpa_backend)
    module = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="flash_attention_2"),
        is_causal=is_causal,
    )
    generator = torch.Generator().manual_seed(42)
    inputs = [torch.randn(2, 4, 6, 8, dtype=torch.float64, generator=generator).requires_grad_() for _ in range(3)]
    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in inputs]

    output, weights = attention.flash_attention_forward(module, *inputs, None, scaling=0.3)
    reference = F.scaled_dot_product_attention(
        *reference_inputs, is_causal=is_causal, scale=0.3
    ).transpose(1, 2)

    assert weights is None
    torch.testing.assert_close(output, reference)
    output.square().sum().backward()
    reference.square().sum().backward()
    for actual, expected in zip(inputs, reference_inputs):
        torch.testing.assert_close(actual.grad, expected.grad)


def test_ring_attention_is_rejected_when_applying_parallel_config(monkeypatch):
    monkeypatch.setattr(torch_parallelize, "get_parallel_state", lambda: None)
    config = SimpleNamespace(ring_attention_size=2, ulysses_parallel_size=1, kvallgather_parallel_size=1)
    applier = torch_parallelize.ParallelApplier(config, training_config=None)
    with pytest.raises(NotImplementedError, match="Ring Attention"):
        applier.apply_cp_modules(None)


def test_npu_attention_module_import_does_not_require_mindspeed(monkeypatch):
    try:
        with monkeypatch.context() as isolated:
            isolated.setattr(device, "IS_NPU_AVAILABLE", True)
            isolated.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
            isolated.setitem(sys.modules, "mindspeed", None)
            importlib.reload(attention)
    finally:
        importlib.reload(attention)
