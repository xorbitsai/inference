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

from types import SimpleNamespace
from typing import List, Optional, Tuple

import pytest

from ....types import Completion, CompletionChunk
from ..core import LLM, chat_context_var
from ..llm_family import BUILTIN_LLM_FAMILIES
from ..transformers.core import PytorchChatModel
from ..utils import ChatModelMixin


def test_hybrid_reasoning_without_tool_parser():
    family = SimpleNamespace(
        model_name="qwen3",
        model_ability=["chat", "hybrid"],
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
    )
    model = SimpleNamespace(model_family=family)
    LLM.prepare_parse_reasoning_content(
        model, reasoning_content=True, enable_thinking=False
    )
    assert model.reasoning_parser.enable_thinking is False
    assert model.reasoning_parser.auto_insert_start_tag is False


def _parse_builtin_output(
    model_name: str,
    texts: List[str],
    streaming: bool,
    enable_thinking: bool = True,
    chat_template_kwargs: Optional[dict] = None,
) -> Tuple[str, str]:
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    model = PytorchChatModel("reasoning-tags", family, "unused")
    model.prepare_parse_reasoning_content(
        reasoning_content=True, enable_thinking=enable_thinking
    )
    parser = model.reasoning_parser
    assert parser is not None
    ctx = {"enable_thinking": parser.enable_thinking, "reasoning_content": True}
    if chat_template_kwargs is not None:
        template_kwargs = model._get_chat_template_kwargs_from_generate_config(
            {"chat_template_kwargs": chat_template_kwargs}, parser
        )
        assert template_kwargs is not None
        ctx = template_kwargs
        prompt = model.get_full_context(
            [{"role": "user", "content": "hello"}], family.chat_template, **ctx
        )
        last_tag = (
            family.reasoning_start_tag
            if ctx["enable_thinking"]
            else family.reasoning_end_tag
        )
        assert prompt.rstrip().endswith(last_tag)
    token = chat_context_var.set(ctx)
    try:
        assert parser.check_content_parser() is ctx["enable_thinking"]
        if streaming:
            chunks: List[CompletionChunk] = [
                {
                    "id": "test",
                    "object": "text_completion",
                    "created": 1,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": text,
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
                for text in texts
            ]
            chunks.append(
                {
                    "id": "test",
                    "object": "text_completion",
                    "created": 1,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": "",
                            "logprobs": None,
                            "finish_reason": "stop",
                        }
                    ],
                }
            )
            deltas = [
                chunk["choices"][0]["delta"]
                for chunk in ChatModelMixin._to_chat_completion_chunks(
                    iter(chunks), parser, ctx
                )
            ]
            return (
                "".join(delta.get("reasoning_content") or "" for delta in deltas),
                "".join(delta.get("content") or "" for delta in deltas),
            )
        completion = Completion(
            id="test",
            object="text_completion",
            created=1,
            model=model_name,
            choices=[
                {
                    "index": 0,
                    "text": "".join(texts),
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )
        message = ChatModelMixin._to_chat_completion(completion, parser)["choices"][0][
            "message"
        ]
        return message.get("reasoning_content") or "", message.get("content") or ""
    finally:
        chat_context_var.reset(token)


@pytest.mark.parametrize(
    "model_name",
    ["DeepSeek-V3.2", "DeepSeek-V3.2-Exp", "Kimi-K2.5", "skywork-or1-preview"],
)
@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize(
    "start_tag", ["", "<think>"], ids=["prompt-tag", "generated-tag"]
)
def test_builtin_reasoning_extraction(
    model_name: str, streaming: bool, start_tag: str
) -> None:
    # The template can supply the opening marker in the generation prompt.
    reasoning, content = _parse_builtin_output(
        model_name, [start_tag + "analysis", "</think>", "answer"], streaming
    )
    assert reasoning.strip() == "analysis"
    assert content == "answer"


@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
def test_kimi_k25_answer_without_thinking(streaming: bool) -> None:
    # The prompt holds an empty thinking block, so the output has no end tag.
    reasoning, content = _parse_builtin_output(
        "Kimi-K2.5",
        ["an", "swer"],
        streaming,
        chat_template_kwargs={"thinking": False},
    )
    assert reasoning == ""
    assert content == "answer"


@pytest.mark.parametrize(
    "family",
    [
        pytest.param(f, id=f.model_name)
        for f in BUILTIN_LLM_FAMILIES
        if "<think>" in (f.chat_template or "")
    ],
)
def test_templates_that_open_reasoning_have_tags(family) -> None:
    model = ChatModelMixin()
    model.model_family = family  # type: ignore
    prompt = model.get_full_context(
        [{"role": "user", "content": "hello"}], family.chat_template
    )
    if prompt.rstrip().endswith("<think>"):
        assert family.reasoning_start_tag == "<think>"
        assert family.reasoning_end_tag == "</think>"


@pytest.mark.parametrize(
    "family",
    [
        pytest.param(f, id=f.model_name)
        for f in BUILTIN_LLM_FAMILIES
        if "hybrid" in f.model_ability and f.reasoning_start_tag and f.chat_template
    ],
)
def test_hybrid_templates_can_disable_thinking(family) -> None:
    model = ChatModelMixin()
    model.model_family = family  # type: ignore

    def render(thinking: bool) -> str:
        # The names that the API sets for the request-level switch.
        return model.get_full_context(
            [{"role": "user", "content": "hello"}],
            family.chat_template,
            enable_thinking=thinking,
            thinking=thinking,
        )

    assert render(True) != render(False)


@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
def test_minimax_m27_always_thinks(streaming: bool) -> None:
    # The template opens reasoning in every prompt, so launching the model with
    # thinking disabled must not turn the reasoning into content.
    with pytest.warns(UserWarning, match="cannot be disabled"):
        reasoning, content = _parse_builtin_output(
            "MiniMax-M2.7",
            ["analysis", "</think>", "answer"],
            streaming,
            enable_thinking=False,
        )
    assert reasoning.strip() == "analysis"
    assert content == "answer"


@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize("switch", ["enable_thinking", "thinking"])
def test_minimax_m27_request_cannot_disable_thinking(
    switch: str, streaming: bool
) -> None:
    reasoning, content = _parse_builtin_output(
        "MiniMax-M2.7",
        ["analysis", "</think>", "answer"],
        streaming,
        chat_template_kwargs={switch: False},
    )
    assert reasoning.strip() == "analysis"
    assert content == "answer"
