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

"""Built-in callbacks for non-core training lifecycle concerns."""

import gc

from fsdp_training.log.metrics import TensorBoardHandler, metrics
from fsdp_training.tools.memory_profiler import memory_profiler
from fsdp_training.tools.profiler import profiler
from fsdp_training.callbacks.trainer_callback import TrainerCallback
from fsdp_training.utils.constants import MEMORY_REPORT_ITERATION
from fsdp_training.utils.utils import report_memory


class ProfilerCallback(TrainerCallback):
    """Manage the performance profiler over the training lifecycle."""

    def on_init_end(self, args):
        profiler.reset(args.tools.profile)

    def on_step_end(self, args, state):
        profiler.step()

    def on_train_end(self, args, state):
        profiler.stop()


class MemoryProfilerCallback(TrainerCallback):
    """Manage memory profiling and preserve its existing step-begin timing."""

    def on_init_end(self, args):
        memory_profiler.reset(args.tools.memory_profile)

    def on_step_begin(self, args, state):
        memory_profiler.step()

    def on_train_end(self, args, state):
        memory_profiler.stop()


class MetricsCallback(TrainerCallback):
    """Set up and close configured metrics backends."""

    def on_init_end(self, args):
        metrics.reset()
        if args.tools.tensorboard.enable:
            metrics.add_handler(
                TensorBoardHandler(args.tools.tensorboard, args.tools.metrics)
            )
        metrics.setup()

    def on_train_end(self, args, state):
        metrics.close()


class GarbageCollectionCallback(TrainerCallback):
    """Run Python garbage collection at the configured training interval."""

    def __init__(self):
        self._enabled = False
        self._interval = 0
        self._gc_was_enabled = False

    def on_train_begin(self, args, state):
        self._interval = args.training.manual_gc_interval
        self._enabled = self._interval > 0
        if self._enabled:
            self._gc_was_enabled = gc.isenabled()
            if self._gc_was_enabled:
                gc.disable()
            gc.collect()

    def on_step_end(self, args, state):
        if self._enabled and state.global_step % self._interval == 0:
            gc.collect()

    def on_train_end(self, args, state):
        if self._enabled:
            if self._gc_was_enabled:
                gc.enable()
            self._enabled = False
            self._gc_was_enabled = False


class MemoryReportCallback(TrainerCallback):
    """Emit the one-time memory report after optimizer initialization."""

    def on_step_end(self, args, state):
        if state.global_step == MEMORY_REPORT_ITERATION:
            report_memory(f"(after {state.global_step} iterations)")
