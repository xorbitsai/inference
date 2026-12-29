# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ..utils import ChatModelMixin

_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def _template(file_name):
    with open(os.path.join(_MODELS_DIR, file_name), encoding="utf-8") as f:
        return json.load(f)[0]["chat_template"]


@pytest.mark.parametrize(
    "file_name",
    [
        "llama-3.1-instruct.json",
        "llama-3.3-instruct.json",
        "gpt-oss.json",
        "mistral-instruct-v0.3.json",
        "mistral-nemo-instruct.json",
    ],
)
@pytest.mark.parametrize("tool_calls", [None, []])
def test_assistant_history_with_empty_tool_calls_renders(file_name, tool_calls):
    # Chat completions return "tool_calls": [] (or null) for a plain answer,
    # and clients send that message back unchanged in the next request.
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "tool_calls": tool_calls},
        {"role": "user", "content": "How are you?"},
    ]
    original = deepcopy(messages)
    model = ChatModelMixin()
    model.model_family = SimpleNamespace(model_name="test", model_ability=["chat"])

    prompt = model.get_full_context(messages, _template(file_name))

    assert "Hello!" in prompt
    assert "How are you?" in prompt
    assert messages == original


@pytest.mark.parametrize("tool_calls", [None, []])
def test_prefill_messages_drops_empty_tool_calls(tool_calls):
    message = {"role": "assistant", "content": None, "tool_calls": tool_calls}

    assert ChatModelMixin.prefill_messages([message]) == [
        {"role": "assistant", "content": ""}
    ]
    assert message == {"role": "assistant", "content": None, "tool_calls": tool_calls}
