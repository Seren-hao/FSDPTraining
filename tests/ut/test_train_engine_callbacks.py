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

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from fsdp_training.train.train_engine import TrainEngine
from fsdp_training.callbacks.trainer_callback import (
    CallbackHandler,
    TrainerCallback,
    TrainerState,
)


class RecordingCallback(TrainerCallback):
    def __init__(self, events):
        self.events = events

    def on_train_begin(self, args, state):
        self.events.append("train_begin")

    def on_step_begin(self, args, state):
        self.events.append("step_begin")

    def on_step_end(self, args, state):
        self.events.append("step_end")

    def on_train_end(self, args, state):
        self.events.append("train_end")


def _engine(callback, *, train_step=None):
    args = SimpleNamespace(
        training=SimpleNamespace(
            train_iters=1,
            val_interval=0,
            save_interval=0,
            save=None,
            global_batch_size=2,
            clip_grad=0.0,
            clip_grad_foreach=True,
            manual_gc_interval=0,
        ),
        data=SimpleNamespace(dataloader_param=SimpleNamespace(enable_preload=False)),
        parallel=SimpleNamespace(
            fsdp_plan=SimpleNamespace(param_dtype=None, pregather=False)
        ),
        tools=SimpleNamespace(metrics=SimpleNamespace(grad_norm_per_layer=False)),
    )
    engine = TrainEngine.__new__(TrainEngine)
    engine.args = args
    engine.model = Mock()
    engine.train_dataloader = [object()]
    engine.val_dataloader = None
    engine.optimizer = Mock()
    engine.lr_scheduler = Mock()
    engine.lr_scheduler.get_last_lr.return_value = [1.0e-5]
    engine.iteration = 0
    engine.consumed_train_samples = 0
    engine.on_step_end = None
    engine.callback_handler = CallbackHandler([callback])
    engine.state = TrainerState()
    engine.train_step = train_step or Mock(return_value={"loss": 1.0})
    engine.training_log = Mock()
    return engine


def test_train_dispatches_callback_lifecycle_in_order():
    events = []
    engine = _engine(RecordingCallback(events))
    engine.args.training.save = True
    engine.save = Mock(side_effect=lambda *args: events.append("save"))

    with patch(
        "fsdp_training.train.train_engine.build_iterations",
        return_value=(iter([object()]), None, None),
    ):
        with patch("fsdp_training.train.train_engine.prime_cpu_affinity_binding"):
            with patch(
                "fsdp_training.train.train_engine.get_time", side_effect=[0.0, 0.1]
            ):
                with patch(
                    "fsdp_training.train.train_engine.clip_grad_norm", return_value=1.0
                ):
                    with patch.object(engine, "is_log_iteration", return_value=True):
                        engine.train()

    assert events == [
        "train_begin",
        "step_begin",
        "step_end",
        "train_end",
        "save",
    ]
    assert engine.state.global_step == 1
    assert engine.consumed_train_samples == 2


def test_training_exception_propagates_without_train_end():
    events = []
    error = RuntimeError("boom")
    engine = _engine(RecordingCallback(events), train_step=Mock(side_effect=error))

    with patch(
        "fsdp_training.train.train_engine.build_iterations",
        return_value=(iter([object()]), None, None),
    ):
        with patch("fsdp_training.train.train_engine.prime_cpu_affinity_binding"):
            with patch("fsdp_training.train.train_engine.get_time", return_value=0.0):
                with pytest.raises(RuntimeError, match="boom"):
                    engine.train()

    assert events == ["train_begin", "step_begin"]


def test_cpu_affinity_failure_propagates_without_train_end():
    events = []
    error = RuntimeError("prime failed")
    engine = _engine(RecordingCallback(events))

    with patch(
        "fsdp_training.train.train_engine.build_iterations",
        return_value=(iter([object()]), None, None),
    ):
        with patch(
            "fsdp_training.train.train_engine.prime_cpu_affinity_binding",
            side_effect=error,
        ):
            with pytest.raises(RuntimeError, match="prime failed"):
                engine.train()

    assert events == []
