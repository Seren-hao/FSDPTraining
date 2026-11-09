"""Training's merged-token chunks match dense loss and autograd through Turbo."""

import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fsdp_training.loss import loss_func
from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.utils.constants import AVG_PER_STEP_TOKEN_NUM


@pytest.fixture(autouse=True)
def without_context_parallel(monkeypatch):
    monkeypatch.setattr(loss_func, "get_parallel_state", lambda: SimpleNamespace(is_cp_enable=lambda: False))


def _inputs(dtype=torch.float32):
    torch.manual_seed(7)
    # Exercise a non-contiguous [B, S, H] input as well as unequal sample weights.
    hidden = torch.randn(3, 4, 7, dtype=dtype).transpose(1, 2).requires_grad_()
    weight = torch.randn(11, 4, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, 11, (3, 7))
    labels[1, 1:3] = -100
    labels[2, 3:6] = -100
    return hidden, weight, labels


def _dense_token_losses(hidden, weight, labels):
    # Shift each sample separately; never allow a target to cross a batch boundary.
    targets = F.pad(labels[:, 1:], (0, 1), value=-100)
    logits = F.linear(hidden, weight).float()
    losses = F.cross_entropy(logits.reshape(-1, 11), targets.reshape(-1), reduction="none")
    return losses.reshape_as(targets), targets != -100


def _check_chunked_gradients(hidden, weight, labels, expected, loss_type, chunk_size, **kwargs):
    chunk_hidden = hidden.detach().clone().requires_grad_()
    chunk_weight = weight.detach().clone().requires_grad_()
    compute_loss = loss_func.build_loss_func(loss_type, chunk_size=chunk_size, labels=labels, **kwargs)
    actual = compute_loss(chunk_hidden, chunk_weight, None)
    # The custom backward must also respect upstream scaling (e.g. gradient accumulation).
    (expected / 3).backward()
    (actual / 3).backward()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    tolerance = dict(rtol=0.03, atol=0.002) if hidden.dtype == torch.bfloat16 else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chunk_hidden.grad, hidden.grad, **tolerance)
    torch.testing.assert_close(chunk_weight.grad, weight.grad, **tolerance)
    assert chunk_hidden.grad.dtype == hidden.dtype
    assert chunk_weight.grad.dtype == weight.dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [3, 5, 64])
@pytest.mark.parametrize("loss_type", ["default", "per_sample_loss"])
def test_merged_chunks_match_dense_loss_and_gradients(dtype, chunk_size, loss_type):
    hidden, weight, labels = _inputs(dtype)
    losses, valid = _dense_token_losses(hidden, weight, labels)
    if loss_type == "default":
        expected = losses.sum() / valid.sum()
    else:
        expected = (losses.sum(1) / valid.sum(1)).mean()
    _check_chunked_gradients(hidden, weight, labels, expected, loss_type, chunk_size)


@pytest.mark.parametrize("denominator", [0.5, 19.5])
def test_per_token_normalizer_is_preserved(monkeypatch, denominator):
    reductions = []
    # Only isolate the distributed collective; execute the real Turbo loss/autograd.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, op: reductions.append(op))
    hidden, weight, labels = _inputs()
    losses, _ = _dense_token_losses(hidden, weight, labels)
    _check_chunked_gradients(
        hidden, weight, labels, losses.sum() / denominator, "per_token_loss", 5,
        **{AVG_PER_STEP_TOKEN_NUM: torch.tensor(denominator)},
    )
    assert reductions == [torch.distributed.ReduceOp.AVG]


@pytest.mark.parametrize("chunk_size", [3, 5])
def test_packed_token_alpha_matches_dense_sample_average(chunk_size):
    torch.manual_seed(11)
    hidden = torch.randn(1, 11, 4, requires_grad=True)
    weight = torch.randn(11, 4, requires_grad=True)
    labels = torch.randint(0, 11, (1, 11))
    boundaries = [0, 4, 7, 11]
    # Packing already masks sample starts; preserve those masks when shifting.
    labels[:, boundaries[:-1]] = -100
    labels[:, 5] = -100
    losses, valid = _dense_token_losses(hidden, weight, labels)
    expected = torch.stack([
        losses[:, start:stop].sum() / valid[:, start:stop].sum()
        for start, stop in zip(boundaries, boundaries[1:])
    ]).mean()
    _check_chunked_gradients(
        hidden, weight, labels, expected, "per_sample_loss", chunk_size,
        cu_seqlens=torch.tensor([boundaries]),
    )


def test_projection_chunks_obey_total_token_limit(monkeypatch):
    turbo_loss = importlib.import_module("fsdp_turbo.memory.chunk_loss.chunk_loss")
    original = turbo_loss.calculate_lm_loss
    chunk_lengths = []

    def record_projection(hidden, weight, bias, **kwargs):
        assert hidden.shape[0] == 1
        assert kwargs["shift_labels"].shape == kwargs["alpha"].shape == hidden.shape[:2]
        chunk_lengths.append(hidden.shape[1])
        return original(hidden, weight, bias, **kwargs)

    monkeypatch.setattr(turbo_loss, "calculate_lm_loss", record_projection)
    hidden, weight, labels = _inputs()
    loss_func.build_loss_func("per_sample_loss", chunk_size=5)(hidden, weight, None, labels)
    assert chunk_lengths == [5, 5, 5, 5, 1]  # 3 * 7 tokens; includes cross-sample chunks.


def test_non_power_of_two_config_and_single_switch():
    config = FeatureArguments(enable_chunk_loss=True, chunkloss_plan={"chunk_size": 1000})
    assert config.chunkloss_plan.chunk_size == 1000
    assert config.chunkloss_plan.vocab_tile_size is None
    assert "enable_dynamic_chunk_loss" not in config.model_dump()
    assert "total_chunk_size" not in config.chunkloss_plan.model_dump()


def test_training_passes_unsplit_labels_and_sample_denominators():
    _, _, labels = _inputs()
    arguments = loss_func.get_loss_func_params(labels, "per_sample_loss", chunk_size=5)
    assert len(arguments) == 1
    expected_labels = F.pad(labels[:, 1:], (0, 1), value=-100)
    torch.testing.assert_close(arguments[0]["shift_labels"], expected_labels)
    torch.testing.assert_close(arguments[0]["alpha"], expected_labels.ne(-100).sum(1) * labels.shape[0])
