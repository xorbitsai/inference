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
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ...scheduler.request import InferenceRequest
from ..llm_family import BUILTIN_LLM_FAMILIES
from ..transformers.multimodal.qwen2_vl import Qwen2VLChatModel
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


# The default template of the Nex-N2-Pro-fp8 checkpoint rejects a system message
# anywhere but first.
CHECKPOINT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m.role == 'system' and not loop.first %}"
    "{{ raise_exception('System message must be at the beginning.') }}"
    "{% endif %}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
    "{% endfor %}"
)

REMINDER = HISTORY + [
    {"role": "system", "content": "Reminder: answer in French."},
    {"role": "user", "content": "And 3+3?"},
]


class _Inputs(dict):
    def to(self, device):
        return self


class _Processor:
    """Renders like a Transformers processor: its own template unless one is passed."""

    def __init__(self):
        self.texts = []

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        template = kwargs.get("chat_template") or CHECKPOINT_TEMPLATE
        render = ChatModelMixin()._build_from_raw_template
        if messages and isinstance(messages[0], list):
            return [render(m, template) for m in messages]
        return render(messages, template)

    def __call__(self, text, **kwargs):
        self.texts = text
        rows = len(text)
        return _Inputs(
            input_ids=torch.ones(rows, 3, dtype=torch.long),
            attention_mask=torch.ones(rows, 3, dtype=torch.long),
        )


def _adapter(model_name):
    model = object.__new__(Qwen2VLChatModel)
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name
    )
    model.reasoning_parser = None
    model._device = "cpu"
    model._model = SimpleNamespace(device="cpu")
    model._processor = _Processor()
    model.build_prefill_position_ids = Mock(return_value=None)
    return model


def _run(model, path):
    if path == "inputs":
        model.build_inputs_from_messages(REMINDER, {})
    elif path == "token_ids":
        model.build_prompt_token_ids(
            [REMINDER], [InferenceRequest(REMINDER, None, True, "chat", {})]
        )
    else:
        req = InferenceRequest(REMINDER, None, True, "chat", {})
        model.build_prefill_kwargs([REMINDER], [req])
    return model._processor.texts


@pytest.fixture(autouse=True)
def _vision_utils(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "qwen_vl_utils",
        SimpleNamespace(process_vision_info=lambda messages: (None, None)),
    )


@pytest.mark.parametrize("path", ["inputs", "token_ids", "prefill"])
def test_transformers_adapter_renders_catalog_template(path):
    texts = _run(_adapter("Nex-N2"), path)
    assert "<|im_start|>system\nReminder: answer in French.<|im_end|>" in texts[0]


@pytest.mark.parametrize("path", ["inputs", "token_ids", "prefill"])
def test_transformers_adapter_keeps_processor_template_for_other_models(path):
    from jinja2.exceptions import TemplateError

    with pytest.raises(TemplateError, match="System message must be at the beginning"):
        _run(_adapter("qwen3.5"), path)
