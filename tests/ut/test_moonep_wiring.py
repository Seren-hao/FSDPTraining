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

import contextlib
import importlib.machinery
import io
import os
import sys
import types
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from fsdp_training.distributed.torch_parallelize import ParallelApplier
from fsdp_training.optimizer.optimizer import _is_ep_param
from fsdp_training.params.parallel_args import EPPlanConfig, FSDPPlanConfig, MoonEPConfig, ParallelArguments
from fsdp_training.params.training_args import TrainingArguments
from fsdp_training.train.trainer import Trainer
from fsdp_training.utils.utils import to_empty_if_needed

_DIST_ENV = {"WORLD_SIZE": "8", "RANK": "0", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "8"}


def _make_pkg_stub(name):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    return mod


def _install_fake_turbo_modules(mock_ep, mock_efsdp):
    """Stub FSDPTurbo submodules so CPU UTs run without CANN/fla_npu/triton."""

    @dataclass
    class _FakeTurboEPPlanConfig:
        apply_modules: list = field(default_factory=list)
        dispatcher: Any = "all2all"
        fixed_router: bool = False
        apply_efsdp_modules: list = field(default_factory=list)
        enable_efsdp_prefetch: bool = True
        moonep_config: Any = None
        gradient_divide_factor: float | None = None
        use_fused_ops: bool = True
        use_swiglu: bool = True
        reuse_dispatch_splits: bool = False
        moe_chunk_size: int = 0
        moe_num_chunks: int = 0
        chunk_moe_recompute: bool = False
        enable_ep_balance: bool = False
        max_dup_experts_num: int = 0

    def _fill_static_shape(plan, model, *, batch_size=None, max_seq_length=None, ulysses_size=1):
        moon = plan.moonep_config or types.SimpleNamespace(tokens_per_rank=None, top_k=None)
        if getattr(moon, "tokens_per_rank", None) is None and batch_size and max_seq_length:
            moon.tokens_per_rank = (batch_size * max_seq_length) // ulysses_size
        if getattr(moon, "top_k", None) is None:
            moon.top_k = model.config.text_config.num_experts_per_tok
        plan.moonep_config = moon

    m_cfg = types.ModuleType("fsdp_turbo.fsdp_turbo_config")
    m_cfg.MoonEPConfig = types.SimpleNamespace
    m_cfg.EPPlanConfig = _FakeTurboEPPlanConfig
    m_ep = types.ModuleType("fsdp_turbo.distributed.expert_parallel.expert_parallel")
    m_ep.expert_parallelize_modules = mock_ep
    m_efsdp = types.ModuleType("fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel")
    m_efsdp.expert_fully_shard_modules = mock_efsdp
    m_plan = types.ModuleType("fsdp_turbo.distributed.expert_parallel.moonep.plan")
    m_plan.fill_moonep_static_shape = _fill_static_shape

    return {
        "fsdp_turbo": _make_pkg_stub("fsdp_turbo"),
        "fsdp_turbo.fsdp_turbo_config": m_cfg,
        "fsdp_turbo.distributed": types.ModuleType("fsdp_turbo.distributed"),
        "fsdp_turbo.distributed.expert_parallel": types.ModuleType("fsdp_turbo.distributed.expert_parallel"),
        "fsdp_turbo.distributed.expert_parallel.expert_parallel": m_ep,
        "fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel": m_efsdp,
        "fsdp_turbo.distributed.expert_parallel.moonep": types.ModuleType("fsdp_turbo.distributed.expert_parallel.moonep"),
        "fsdp_turbo.distributed.expert_parallel.moonep.plan": m_plan,
    }


def test_moonep_config_validation():
    cfg = MoonEPConfig(dispatch_use_udma=True, combine_use_udma=False)
    assert cfg.dispatch_use_udma is True
    assert cfg.shmem_stream_barrier is True

    with pytest.raises(ValueError):
        MoonEPConfig(num_sms=0)
    with pytest.raises(ValueError):
        MoonEPConfig(tokens_per_rank=-1)
    with pytest.raises(ValueError):
        MoonEPConfig(top_k=0)

    with patch.dict(os.environ, _DIST_ENV):
        pa = ParallelArguments(
            fully_shard_parallel_size=8,
            expert_parallel_size=8,
            expert_fully_shard_parallel_size=1,
            ep_plan=EPPlanConfig(
                apply_modules=["model.language_model.layers.{*}.mlp.experts"],
                dispatcher="moonep",
            ),
        )
        assert pa.ep_plan.moonep_config is not None
        assert pa.ep_plan.apply_efsdp_modules == []

        with pytest.raises(ValueError, match="apply_efsdp_modules empty"):
            ParallelArguments(
                fully_shard_parallel_size=8,
                expert_parallel_size=8,
                expert_fully_shard_parallel_size=1,
                ep_plan=EPPlanConfig(
                    apply_modules=["model.language_model.layers.{*}.mlp.experts"],
                    apply_efsdp_modules=["model.language_model.layers.{*}.mlp.experts"],
                    dispatcher="moonep",
                ),
            )

        with pytest.raises(ValueError, match="expert_parallel_size > 1"):
            ParallelArguments(
                fully_shard_parallel_size=8,
                expert_parallel_size=1,
                expert_fully_shard_parallel_size=8,
                ep_plan=EPPlanConfig(
                    apply_modules=["model.language_model.layers.{*}.mlp.experts"],
                    dispatcher="moonep",
                ),
            )


def test_parallel_applier_moonep_efsdp1_ignores_experts_and_registers_lifecycle():
    with patch.dict(os.environ, _DIST_ENV):
        parallel_cfg = ParallelArguments(
            fully_shard_parallel_size=8,
            expert_parallel_size=8,
            expert_fully_shard_parallel_size=1,
            kvallgather_parallel_size=2,
            fsdp_plan=FSDPPlanConfig(
                apply_modules=["model.language_model.layers.{*}", "model.language_model.layers.{*}.mlp.experts"]
            ),
            ep_plan=EPPlanConfig(
                apply_modules=["model.language_model.layers.{*}.mlp.experts"],
                dispatcher="moonep",
                reuse_dispatch_splits=True,
                moonep_config=MoonEPConfig(dispatch_use_udma=True),
            ),
        )
        training_cfg = TrainingArguments(micro_batch_size=1)

    dummy_model = nn.Module()
    dummy_model.config = types.SimpleNamespace(text_config=types.SimpleNamespace(num_experts_per_tok=8))
    vmm_param = nn.Parameter(torch.ones(2, 4))
    fake_rt = types.SimpleNamespace(
        fsdp_owned_weights=False,
        closed=False,
        projections=lambda: [types.SimpleNamespace(parameter=vmm_param)],
    )
    fake_rt.close = MagicMock(side_effect=lambda: setattr(fake_rt, "closed", True))

    fake_ps = MagicMock()
    fake_ps.expert_fully_shard_parallel_size = 1
    fake_ps.expert_data_parallel_size = 1
    fake_ep_mesh = MagicMock(name="ep_mesh")
    fake_edp_mesh = MagicMock(name="edp_mesh")
    fake_ps.get_ep_device_mesh.return_value = fake_ep_mesh
    fake_ps.get_device_mesh.return_value = fake_edp_mesh

    def _fake_ep(m, *a, **kw):
        object.__setattr__(m, "_moonep_runtime", fake_rt)
        return m

    mock_ep = MagicMock(side_effect=_fake_ep)
    mock_efsdp = MagicMock(side_effect=lambda m, *a, **kw: m)

    with (
        patch.dict(sys.modules, _install_fake_turbo_modules(mock_ep, mock_efsdp)),
        patch("fsdp_training.distributed.torch_parallelize.get_parallel_state", return_value=fake_ps),
        patch("torch.distributed.get_world_size", return_value=8),
    ):
        applier = ParallelApplier(parallel_cfg, training_cfg, max_seq_length=1024)
        applier.apply_ep_modules(dummy_model)

    mock_ep.assert_called_once()
    ep_args, ep_kwargs = mock_ep.call_args
    assert ep_kwargs["edp_mesh"] is fake_edp_mesh
    assert ep_args[2].reuse_dispatch_splits is True
    mock_efsdp.assert_not_called()
    # kvallgather_parallel_size=2 divides 1024 -> 512 tokens_per_rank
    assert parallel_cfg.ep_plan.moonep_config.tokens_per_rank == 512
    assert parallel_cfg.ep_plan.moonep_config.top_k == 8
    assert parallel_cfg.ep_plan.moonep_config.dispatch_use_udma is True
    assert "model.language_model.layers.{*}.mlp.experts" in parallel_cfg.fsdp_plan.ignored_modules
    assert "model.language_model.layers.{*}.mlp.experts" not in parallel_cfg.fsdp_plan.apply_modules
    assert len(getattr(dummy_model, "_cleanup_hooks", [])) == 1
    assert len(getattr(dummy_model, "_preserve_on_to_empty", [])) == 1


def test_parallel_applier_moonep_efsdp_gt1_uses_efsdp():
    with patch.dict(os.environ, _DIST_ENV):
        parallel_cfg = ParallelArguments(
            fully_shard_parallel_size=8,
            expert_parallel_size=2,
            expert_fully_shard_parallel_size=4,
            fsdp_plan=FSDPPlanConfig(
                apply_modules=["model.language_model.layers.{*}", "model.language_model.layers.{*}.mlp.experts"]
            ),
            ep_plan=EPPlanConfig(
                apply_modules=["model.language_model.layers.{*}.mlp.experts"],
                dispatcher="moonep",
            ),
        )
        training_cfg = TrainingArguments(micro_batch_size=1)

    dummy_model = nn.Module()
    dummy_model.config = types.SimpleNamespace(text_config=types.SimpleNamespace(num_experts_per_tok=8))

    fake_ps = MagicMock()
    fake_ps.expert_fully_shard_parallel_size = 4
    fake_ps.expert_data_parallel_size = 1
    fake_ps.get_ep_device_mesh.return_value = MagicMock(name="ep_mesh")
    fake_ps.get_ehsdp_device_mesh.return_value = MagicMock(name="ehsdp_mesh")
    fake_ps.get_device_mesh.return_value = MagicMock(name="edp_mesh")

    mock_ep = MagicMock(side_effect=lambda m, *a, **kw: m)
    mock_efsdp = MagicMock(side_effect=lambda m, *a, **kw: m)

    with (
        patch.dict(sys.modules, _install_fake_turbo_modules(mock_ep, mock_efsdp)),
        patch("fsdp_training.distributed.torch_parallelize.get_parallel_state", return_value=fake_ps),
        patch("torch.distributed.get_world_size", return_value=8),
    ):
        applier = ParallelApplier(parallel_cfg, training_cfg, max_seq_length=1024)
        applier.apply_ep_modules(dummy_model)

    mock_ep.assert_called_once()
    mock_efsdp.assert_called_once()
    assert parallel_cfg.ep_plan.apply_efsdp_modules == ["model.language_model.layers.{*}.mlp.experts"]
    assert "model.language_model.layers.{*}.mlp.experts" not in parallel_cfg.fsdp_plan.apply_modules


def test_to_empty_if_needed_preserves_registered_and_runtime_vmm_params():
    class FakeExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.ones(2, 4, 4))
            self.down_proj = nn.Parameter(torch.ones(2, 4, 2))
            self.custom_vmm_weight = nn.Parameter(torch.ones(2, 4, 4))
            self.other = nn.Parameter(torch.ones(2, 2))
            projs = [
                types.SimpleNamespace(parameter=self.gate_up_proj),
                types.SimpleNamespace(parameter=self.down_proj),
            ]
            object.__setattr__(
                self,
                "_moonep_runtime",
                types.SimpleNamespace(fsdp_owned_weights=False, projections=lambda: projs),
            )
            object.__setattr__(self, "_preserve_on_to_empty", [lambda: [self.custom_vmm_weight]])

    mod = FakeExperts()
    orig_gu_ptr = mod.gate_up_proj.data_ptr()
    orig_dn_ptr = mod.down_proj.data_ptr()
    orig_custom_ptr = mod.custom_vmm_weight.data_ptr()
    to_empty_if_needed(mod, device="meta")
    assert mod.gate_up_proj.data_ptr() == orig_gu_ptr
    assert mod.down_proj.data_ptr() == orig_dn_ptr
    assert mod.custom_vmm_weight.data_ptr() == orig_custom_ptr
    assert mod.other.is_meta


def test_trainer_cleanup_runtime_resources_on_exception_and_idempotency():
    trainer = Trainer.__new__(Trainer)
    model = nn.Module()
    closed = []
    fake_rt = types.SimpleNamespace(closed=False)
    fake_rt.close = MagicMock(side_effect=lambda: (closed.append("rt"), setattr(fake_rt, "closed", True)))
    object.__setattr__(model, "_moonep_runtime", fake_rt)
    object.__setattr__(model, "_cleanup_hooks", [lambda: closed.append("hook")])
    ParallelApplier._register_moonep_lifecycle(model)
    trainer.model = model

    trainer.trainer = MagicMock()
    trainer.trainer.train.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        trainer.train()

    assert closed == ["hook", "rt"]
    fake_rt.close.assert_called_once()
    # Second cleanup call is idempotent
    trainer._cleanup_runtime_resources()
    assert closed == ["hook", "rt"]

    # Cleanup runs strictly via _cleanup_hooks without hardcoded _moonep_runtime coupling
    unregistered_model = nn.Module()
    unregistered_rt = types.SimpleNamespace(closed=False, close=MagicMock())
    object.__setattr__(unregistered_model, "_moonep_runtime", unregistered_rt)
    trainer.model = unregistered_model
    trainer._cleanup_runtime_resources()
    unregistered_rt.close.assert_not_called()

    # An exception in one hook must not prevent remaining hooks from running
    failing_model = nn.Module()
    ran = []

    def _failing_hook():
        ran.append("first")
        raise RuntimeError("hook failed")

    object.__setattr__(failing_model, "_cleanup_hooks", [_failing_hook, lambda: ran.append("second")])
    trainer.model = failing_model
    with pytest.raises(RuntimeError, match="hook failed"):
        trainer._cleanup_runtime_resources()
    assert ran == ["first", "second"]
    assert getattr(failing_model, "_cleanup_hooks") == []

    # Also verify _resolve_max_seq_length helper
    data_cfg = types.SimpleNamespace(dataset_param=types.SimpleNamespace(basic_parameters=types.SimpleNamespace(cutoff_len=16384)))
    assert Trainer._resolve_max_seq_length(data_cfg) == 16384
    assert Trainer._resolve_max_seq_length(None) is None


def test_is_ep_param_matches_ep_only_and_efsdp_dtensors():
    class _FakeDTensor:
        def __init__(self, mesh_dim_names):
            self.device_mesh = types.SimpleNamespace(mesh_dim_names=mesh_dim_names)

    with patch("fsdp_training.optimizer.optimizer.DTensor", _FakeDTensor):
        assert _is_ep_param(_FakeDTensor(("ep",))) is True
        assert _is_ep_param(_FakeDTensor(("edp", "efsdp"))) is True
        assert _is_ep_param(_FakeDTensor(("dp", "fsdp"))) is False
        assert _is_ep_param(nn.Parameter(torch.ones(2))) is False


def test_moonep_requires_fsdp_turbo_guard():
    with patch.dict(os.environ, _DIST_ENV):
        parallel_cfg = ParallelArguments(
            fully_shard_parallel_size=8,
            expert_parallel_size=8,
            expert_fully_shard_parallel_size=1,
            ep_plan=EPPlanConfig(
                apply_modules=["experts"],
                apply_efsdp_modules=[],
                dispatcher="moonep",
            ),
        )
        training_cfg = TrainingArguments(micro_batch_size=1)
    fake_ps = MagicMock()
    fake_ps.expert_fully_shard_parallel_size = 1
    fake_ps.expert_data_parallel_size = 1

    with (
        patch("fsdp_training.distributed.torch_parallelize.get_parallel_state", return_value=fake_ps),
        patch("torch.distributed.get_world_size", return_value=8),
        patch("importlib.util.find_spec", return_value=None),
    ):
        applier = ParallelApplier(parallel_cfg, training_cfg)
        with pytest.raises(ModuleNotFoundError, match="fsdp_turbo.*moonep"):
            applier._to_turbo_moonep_config(parallel_cfg.ep_plan.moonep_config)
        with pytest.raises(ModuleNotFoundError, match="fsdp_turbo.*moonep"):
            applier.apply_ep_modules(nn.Linear(4, 4))


def test_moonep_yaml_loads_cleanly_without_warnings(tmp_path):
    from fsdp_training.config.config_manager import ConfigManager
    from fsdp_training.params.argument import Arguments

    yaml_file = tmp_path / "moonep_minimal.yaml"
    yaml_file.write_text(
        """parallel:
  fully_shard_parallel_size: 8
  expert_parallel_size: 8
  expert_fully_shard_parallel_size: 1
  ep_plan:
    apply_modules:
      - model.language_model.layers.{*}.mlp.experts
    apply_efsdp_modules: []
    dispatcher: moonep
    fixed_router: true
    moonep_config:
      shmem_stream_barrier: true
      dispatch_use_udma: true
      combine_use_udma: true
      prefetch_use_udma: false
      grad_reduce_use_udma: true
data:
  dataset_param:
    dataset_type: dummy
  dataloader_param:
    dataloader_mode: sampler
    sampler_type: ContiguousBatchSampler
    shuffle: false
    drop_last: true
    pin_memory: false
training:
  micro_batch_size: 1
""",
        encoding="utf-8",
    )
    buf = io.StringIO()
    with (
        patch.dict(os.environ, _DIST_ENV),
        patch.object(sys, "argv", ["trainer.py", str(yaml_file)]),
        contextlib.redirect_stdout(buf),
        contextlib.redirect_stderr(buf),
    ):
        args = ConfigManager(config_class=Arguments).load_and_parse()
    warns = [line for line in buf.getvalue().splitlines() if "moonep_config" in line and "WARNING" in line]
    assert warns == []
    assert args.parallel.ep_plan.dispatcher == "moonep"
    assert args.parallel.ep_plan.apply_efsdp_modules == []
    mc = args.parallel.ep_plan.moonep_config
    assert mc.shmem_stream_barrier is True
    assert mc.dispatch_use_udma is True
    assert mc.combine_use_udma is True
    assert mc.prefetch_use_udma is False
    assert mc.grad_reduce_use_udma is True
