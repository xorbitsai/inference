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

HISTORY = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4", "reasoning_content": "2 plus 2 is 4."},
]


def _family():
    return next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "Nex-N2")


def _render(messages, **kwargs):
    return ChatModelMixin()._build_from_raw_template(
        messages, _family().chat_template, **kwargs
    )


def test_keeps_reasoning_of_earlier_turns():
    # nex-agi/Nex-N2-mini and Nex-N2-Pro keep every assistant turn's reasoning.
    prompt = _render(
        HISTORY + [{"role": "user", "content": "And 3+3?"}], enable_thinking=True
    )
    assert prompt == (
        "<|im_start|>system\nYou are a coding agent.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n2 plus 2 is 4.\n</think>\n\n4<|im_end|>\n"
        "<|im_start|>user\nAnd 3+3?<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )


def test_accepts_system_message_mid_conversation():
    messages = HISTORY + [
        {"role": "system", "content": "Reminder: answer in French."},
        {"role": "user", "content": "And 3+3?"},
    ]
    prompt = _render(messages, enable_thinking=False)
    assert prompt.endswith(
        "4<|im_end|>\n"
        "<|im_start|>system\nReminder: answer in French.<|im_end|>\n"
        "<|im_start|>user\nAnd 3+3?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    # The REST API must not reject these requests up front either.
    assert _family().to_description()["strict_system_first"] is False
