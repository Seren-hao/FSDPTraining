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

"""Callback protocol and dispatcher for non-training lifecycle concerns."""

from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass
class TrainerState:
    """Read-only-by-convention state exposed to trainer callbacks."""

    global_step: int = 0


class TrainerCallback:
    """Base class for observing trainer lifecycle events."""

    def on_init_end(self, args):
        # Runs after distributed setup, before model, optimizer, and dataloader
        # construction. This marks a setup phase, not the end of Trainer.__init__.
        pass

    def on_train_begin(self, args, state):
        pass

    def on_epoch_begin(self, args, state):
        """Reserved hook for the beginning of an epoch."""
        pass

    def on_epoch_end(self, args, state):
        """Reserved hook for the end of an epoch."""
        pass

    def on_step_begin(self, args, state):
        pass

    def on_step_end(self, args, state):
        pass

    def on_train_end(self, args, state):
        pass


class CallbackHandler:
    """Own callbacks and dispatch lifecycle events."""

    def __init__(self, callbacks: Optional[Iterable[TrainerCallback]] = None):
        self.callbacks: List[TrainerCallback] = []
        for callback in callbacks or []:
            if not isinstance(callback, TrainerCallback):
                raise TypeError("callback must be a TrainerCallback instance")
            self.callbacks.append(callback)

    def call_event(self, event: str, *args, **kwargs) -> None:
        for callback in self.callbacks:
            getattr(callback, event)(*args, **kwargs)

    def on_init_end(self, args):
        self.call_event("on_init_end", args)

    def on_train_begin(self, args, state):
        self.call_event("on_train_begin", args, state)

    def on_epoch_begin(self, args, state):
        self.call_event("on_epoch_begin", args, state)

    def on_epoch_end(self, args, state):
        self.call_event("on_epoch_end", args, state)

    def on_step_begin(self, args, state):
        self.call_event("on_step_begin", args, state)

    def on_step_end(self, args, state):
        self.call_event("on_step_end", args, state)

    def on_train_end(self, args, state):
        self.call_event("on_train_end", args, state)
