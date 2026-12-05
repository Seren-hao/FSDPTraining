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
from unittest.mock import call, patch

from fsdp_training.callbacks.default_callbacks import (
    GarbageCollectionCallback,
    MemoryProfilerCallback,
    MemoryReportCallback,
    MetricsCallback,
    ProfilerCallback,
)
from fsdp_training.utils.constants import MEMORY_REPORT_ITERATION


def _args(*, manual_gc_interval=0, tensorboard_enable=False):
    return SimpleNamespace(
        training=SimpleNamespace(manual_gc_interval=manual_gc_interval),
        tools=SimpleNamespace(
            profile=object(),
            memory_profile=object(),
            tensorboard=SimpleNamespace(enable=tensorboard_enable),
            metrics=object(),
        ),
    )


def _state(global_step=0):
    return SimpleNamespace(global_step=global_step)


def test_profiler_callback_manages_profiler_lifecycle():
    args = _args()
    callback = ProfilerCallback()

    with patch("fsdp_training.callbacks.default_callbacks.profiler") as profiler:
        callback.on_init_end(args)
        callback.on_step_end(args, _state(1))
        callback.on_train_end(args, _state(1))

    assert profiler.mock_calls == [
        call.reset(args.tools.profile),
        call.step(),
        call.stop(),
    ]


def test_memory_profiler_callback_manages_profiler_lifecycle():
    args = _args()
    callback = MemoryProfilerCallback()

    with patch(
        "fsdp_training.callbacks.default_callbacks.memory_profiler"
    ) as memory_profiler:
        callback.on_init_end(args)
        callback.on_step_begin(args, _state())
        callback.on_train_end(args, _state(1))

    assert memory_profiler.mock_calls == [
        call.reset(args.tools.memory_profile),
        call.step(),
        call.stop(),
    ]


def test_metrics_callback_registers_tensorboard_and_closes():
    args = _args(tensorboard_enable=True)
    handler = object()
    callback = MetricsCallback()

    with patch("fsdp_training.callbacks.default_callbacks.metrics") as metrics:
        with patch(
            "fsdp_training.callbacks.default_callbacks.TensorBoardHandler",
            return_value=handler,
        ) as handler_cls:
            callback.on_init_end(args)
            callback.on_train_end(args, _state())

    handler_cls.assert_called_once_with(args.tools.tensorboard, args.tools.metrics)
    assert metrics.mock_calls == [
        call.reset(),
        call.add_handler(handler),
        call.setup(),
        call.close(),
    ]


def test_metrics_callback_skips_tensorboard_handler_when_disabled():
    args = _args(tensorboard_enable=False)

    with patch("fsdp_training.callbacks.default_callbacks.metrics") as metrics:
        with patch(
            "fsdp_training.callbacks.default_callbacks.TensorBoardHandler"
        ) as handler_cls:
            MetricsCallback().on_init_end(args)

    handler_cls.assert_not_called()
    assert metrics.mock_calls == [call.reset(), call.setup()]


def test_garbage_collection_callback_owns_gc_only_when_enabled():
    args = _args(manual_gc_interval=2)
    callback = GarbageCollectionCallback()

    with patch("fsdp_training.callbacks.default_callbacks.gc") as gc:
        gc.isenabled.return_value = True
        callback.on_train_begin(args, _state())
        callback.on_step_end(args, _state(1))
        callback.on_step_end(args, _state(2))
        callback.on_train_end(args, _state(2))

    assert gc.mock_calls == [
        call.isenabled(),
        call.disable(),
        call.collect(),
        call.collect(),
        call.enable(),
    ]


def test_garbage_collection_callback_preserves_disabled_gc_state():
    args = _args(manual_gc_interval=2)
    callback = GarbageCollectionCallback()

    with patch("fsdp_training.callbacks.default_callbacks.gc") as gc:
        gc.isenabled.return_value = False
        callback.on_train_begin(args, _state())
        callback.on_train_end(args, _state())

    assert gc.mock_calls == [call.isenabled(), call.collect()]


def test_garbage_collection_callback_is_noop_when_interval_is_zero():
    callback = GarbageCollectionCallback()

    with patch("fsdp_training.callbacks.default_callbacks.gc") as gc:
        callback.on_train_begin(_args(), _state())
        callback.on_step_end(_args(), _state(1))
        callback.on_train_end(_args(), _state(1))

    gc.assert_not_called()


def test_memory_report_callback_reports_only_at_configured_iteration():
    callback = MemoryReportCallback()

    with patch("fsdp_training.callbacks.default_callbacks.report_memory") as report_memory:
        callback.on_step_end(_args(), _state(MEMORY_REPORT_ITERATION - 1))
        callback.on_step_end(_args(), _state(MEMORY_REPORT_ITERATION))
        callback.on_step_end(_args(), _state(MEMORY_REPORT_ITERATION + 1))

    report_memory.assert_called_once_with(
        f"(after {MEMORY_REPORT_ITERATION} iterations)"
    )
