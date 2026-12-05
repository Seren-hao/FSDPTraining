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

import pytest

from fsdp_training.callbacks.trainer_callback import (
    CallbackHandler,
    TrainerCallback,
    TrainerState,
)


class RecordingCallback(TrainerCallback):
    def __init__(self, name="recording", events=None):
        self.name = name
        self.events = [] if events is None else events

    def on_step_end(self, args, state):
        self.events.append(self.name)


def test_handler_accepts_callback_instances_in_order():
    events = []

    handler = CallbackHandler(
        [RecordingCallback("first", events), RecordingCallback("second", events)]
    )

    handler.on_step_end(None, TrainerState())

    assert events == ["first", "second"]


def test_init_end_runs_callbacks_in_registration_order():
    events = []

    class InitCallback(RecordingCallback):
        def on_init_end(self, args):
            self.events.append(self.name)

    handler = CallbackHandler(
        [InitCallback("first", events), InitCallback("second", events)]
    )

    handler.on_init_end(None)

    assert events == ["first", "second"]


def test_train_end_runs_callbacks_in_registration_order():
    events = []

    class TeardownCallback(RecordingCallback):
        def on_train_end(self, args, state):
            self.events.append(self.name)

    handler = CallbackHandler(
        [TeardownCallback("first", events), TeardownCallback("second", events)]
    )

    handler.on_train_end(None, TrainerState())

    assert events == ["first", "second"]


def test_train_end_stops_after_callback_error():
    events = []

    class CleanupCallback(TrainerCallback):
        def __init__(self, name, fail=False):
            self.name = name
            self.fail = fail

        def on_train_end(self, args, state):
            events.append(self.name)
            if self.fail:
                raise RuntimeError(self.name)

    handler = CallbackHandler(
        [CleanupCallback("failing", fail=True), CleanupCallback("resource")]
    )

    with pytest.raises(RuntimeError, match="failing"):
        handler.on_train_end(None, TrainerState())

    assert events == ["failing"]


def test_handler_rejects_invalid_callback():
    with pytest.raises(TypeError, match="TrainerCallback"):
        CallbackHandler([object()])


def test_regular_event_propagates_callback_error_immediately():
    events = []

    class FailingCallback(TrainerCallback):
        def on_step_end(self, args, state):
            events.append("failing")
            raise RuntimeError("boom")

    handler = CallbackHandler(
        [FailingCallback(), RecordingCallback("not-called", events)]
    )

    with pytest.raises(RuntimeError, match="boom"):
        handler.on_step_end(None, TrainerState())

    assert events == ["failing"]
