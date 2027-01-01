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
from ..llm_family import BUILTIN_LLM_FAMILIES
from ..utils import ChatModelMixin

MESSAGES = [{"role": "user", "content": "Weather in Paris?"}]


def _render(**kwargs):
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "seed-oss")
    return ChatModelMixin()._build_from_raw_template(
        MESSAGES, family.chat_template, **kwargs
    )


def test_tool_definitions_keep_official_line_breaks():
    # The layout of ByteDance-Seed/Seed-OSS-36B-Instruct's own chat template.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City"},
                        "days": {"type": "integer"},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    assert _render(tools=tools).startswith(
        "<seed:bos>system\nYou are Doubao, a helpful AI assistant. You may call "
        "one or more functions to assist with the user query.\n\n"
        "Function:\n"
        "def get_weather(city: str,days: int):\n"
        '    """\n'
        "    Get the weather\n\n"
        "    Args:\n"
        "    - city (str) [必填]: City\n"
        "    - days (int) [选填]: \n\n"
        '    """\n'
        "工具调用请遵循如下格式:\n<seed:tool_call>\n"
    )


def test_thinking_budget_message_keeps_official_line_breaks():
    assert _render(thinking_budget=512).startswith(
        "<seed:bos>system\nYou are an intelligent assistant with reflective ability."
    )
    assert _render(thinking_budget=0).startswith(
        "<seed:bos>system\nYou are an intelligent assistant that can answer "
        "questions in one step"
    )
    assert "start answering the user's questions.\n<seed:eos>" in _render(
        thinking_budget=0
    )
