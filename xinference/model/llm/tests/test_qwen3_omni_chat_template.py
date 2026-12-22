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

# CI: linux

import pytest

from ..utils import ChatModelMixin

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]


@pytest.mark.parametrize("model_name", ["Qwen3-Omni-Instruct", "Qwen3-Omni-Thinking"])
def test_qwen3_omni_renders_system_message_with_tools(model_name):
    # The vLLM engine turns string content into text parts before rendering
    # the catalog template, and passes tools for the qwen parser group.
    from .. import BUILTIN_LLM_FAMILIES

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    mixin = ChatModelMixin()
    mixin.model_family = family
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What's the weather in Paris?"},
    ]

    expected = mixin.get_full_context(messages, family.chat_template, tools=TOOLS)
    prompt = mixin.get_full_context(
        mixin._transform_messages(messages), family.chat_template, tools=TOOLS
    )

    assert prompt == expected
    assert prompt.startswith(
        "<|im_start|>system\nYou are a helpful assistant.\n\n# Tools\n"
    )
