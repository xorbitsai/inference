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
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Awaitable, Callable
from unittest.mock import AsyncMock

import pytest

from ...scheduler.request import InferenceRequest
from ..llm_family import BUILTIN_LLM_FAMILIES
from ..utils import ChatModelMixin, generate_completion, generate_completion_chunk

if TYPE_CHECKING:
    from ..transformers.core import PytorchChatModel


def _family():
    return next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "deepseek-v3")


def _stub_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")


def _render(render, messages):
    family = _family()
    if render == "raw":
        mixin = ChatModelMixin()
        mixin.tool_parser = None
        mixin.model_family = SimpleNamespace(
            model_name=family.model_name,
            model_family=None,
            model_ability=family.model_ability,
        )
        return mixin.get_full_context(messages, family.chat_template)
    # Call apply_chat_template directly: get_full_context falls back to the raw
    # template when tokenizer rendering raises, which would hide a failure.
    return _stub_tokenizer().apply_chat_template(
        messages,
        chat_template=family.chat_template,
        tokenize=False,
        add_generation_prompt=True,
    )


def _call(i):
    return {
        "id": f"call_{i}",
        "type": "function",
        "function": {"name": f"tool_{i}", "arguments": f'{{"n": {i}}}'},
    }


def _call_markup(i):
    return (
        f"<｜tool▁call▁begin｜>function<｜tool▁sep｜>tool_{i}\n"
        f'```json\n{{"n": {i}}}\n```<｜tool▁call▁end｜>'
    )


def _output_markup(i):
    return f"<｜tool▁output▁begin｜>RESULT_{i}<｜tool▁output▁end｜>"


RENDERS = ["raw", "tokenizer"]


@pytest.mark.parametrize("render", RENDERS)
def test_deepseek_v3_keeps_system_prompt_and_official_markup(render):
    # Same markup as the chat template in deepseek-ai/DeepSeek-V3's
    # tokenizer_config.json: no spaces around the special tokens.
    prompt = _render(
        render,
        [
            {"role": "system", "content": "SYS_PROMPT"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ],
    )

    assert prompt == (
        "SYS_PROMPT<｜User｜>hi<｜Assistant｜>hello<｜end▁of▁sentence｜>"
        "<｜User｜>again<｜Assistant｜>"
    )


@pytest.mark.parametrize("render", RENDERS)
@pytest.mark.parametrize("tool_calls", ["omitted", None, []])
def test_assistant_history_without_tool_calls_keeps_its_text(render, tool_calls):
    assistant = {"role": "assistant", "content": "DONE"}
    if tool_calls != "omitted":
        assistant["tool_calls"] = tool_calls
    prompt = _render(
        render,
        [
            {"role": "user", "content": "hi"},
            assistant,
            {"role": "user", "content": "again"},
        ],
    )

    assert prompt == (
        "<｜User｜>hi<｜Assistant｜>DONE<｜end▁of▁sentence｜>"
        "<｜User｜>again<｜Assistant｜>"
    )


@pytest.mark.parametrize("render", RENDERS)
@pytest.mark.parametrize("content", [None, "", "Checking."])
@pytest.mark.parametrize("n_calls", [1, 2, 3])
def test_parallel_tool_calls_render_one_balanced_group(render, content, n_calls):
    # /v1/responses input combines assistant text and the following function
    # calls into one message, so the text must be kept along with the calls.
    ids = range(1, n_calls + 1)
    messages = [
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [_call(i) for i in ids],
        },
    ]
    messages += [
        {"role": "tool", "tool_call_id": f"call_{i}", "content": f"RESULT_{i}"}
        for i in ids
    ]

    prompt = _render(render, messages)

    assert prompt == (
        "<｜User｜>Q<｜Assistant｜>"
        + (content or "")
        + "<｜tool▁calls▁begin｜>"
        + "\n".join(_call_markup(i) for i in ids)
        + "<｜tool▁calls▁end｜><｜end▁of▁sentence｜>"
        + "<｜tool▁outputs▁begin｜>"
        + "\n".join(_output_markup(i) for i in ids)
        + "<｜tool▁outputs▁end｜>"
    )


@pytest.mark.parametrize("render", RENDERS)
def test_sequential_tool_rounds_each_open_and_close_their_groups(render):
    prompt = _render(
        render,
        [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "Checking.", "tool_calls": [_call(1)]},
            {"role": "tool", "tool_call_id": "call_1", "content": "RESULT_1"},
            {"role": "assistant", "content": None, "tool_calls": [_call(2), _call(3)]},
            {"role": "tool", "tool_call_id": "call_2", "content": "RESULT_2"},
            {"role": "tool", "tool_call_id": "call_3", "content": "RESULT_3"},
            {"role": "assistant", "content": "", "tool_calls": [_call(4)]},
            {"role": "tool", "tool_call_id": "call_4", "content": "RESULT_4"},
            {"role": "assistant", "content": "DONE"},
            {"role": "user", "content": "again"},
        ],
    )

    assert prompt == (
        "SYS<｜User｜>Q<｜Assistant｜>"
        "Checking.<｜tool▁calls▁begin｜>"
        + _call_markup(1)
        + "<｜tool▁calls▁end｜><｜end▁of▁sentence｜>"
        "<｜tool▁outputs▁begin｜>" + _output_markup(1) + "<｜tool▁outputs▁end｜>"
        "<｜tool▁calls▁begin｜>"
        + _call_markup(2)
        + "\n"
        + _call_markup(3)
        + "<｜tool▁calls▁end｜><｜end▁of▁sentence｜>"
        "<｜tool▁outputs▁begin｜>"
        + _output_markup(2)
        + "\n"
        + _output_markup(3)
        + "<｜tool▁outputs▁end｜>"
        "<｜tool▁calls▁begin｜>"
        + _call_markup(4)
        + "<｜tool▁calls▁end｜><｜end▁of▁sentence｜>"
        "<｜tool▁outputs▁begin｜>" + _output_markup(4) + "<｜tool▁outputs▁end｜>"
        "DONE<｜end▁of▁sentence｜><｜User｜>again<｜Assistant｜>"
    )


@pytest.mark.parametrize("render", RENDERS)
def test_user_turn_after_tool_results_closes_the_output_group(render):
    prompt = _render(
        render,
        [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": None, "tool_calls": [_call(1)]},
            {"role": "tool", "tool_call_id": "call_1", "content": "RESULT_1"},
            {"role": "user", "content": "again"},
        ],
    )

    assert prompt == (
        "<｜User｜>Q<｜Assistant｜><｜tool▁calls▁begin｜>"
        + _call_markup(1)
        + "<｜tool▁calls▁end｜><｜end▁of▁sentence｜>"
        "<｜tool▁outputs▁begin｜>"
        + _output_markup(1)
        + "<｜tool▁outputs▁end｜><｜User｜>again<｜Assistant｜>"
    )


_EXP_BOS = "<｜begin▁of▁sentence｜>"


@pytest.fixture
def exp_model(monkeypatch: pytest.MonkeyPatch) -> "PytorchChatModel":
    from ..transformers.core import PytorchChatModel

    family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "DeepSeek-V3.2-Exp"
    )
    model = PytorchChatModel("deepseek-exp-test", family, "unused")
    tokenizer = _stub_tokenizer()
    tokenizer.bos_token = _EXP_BOS
    model._tokenizer = tokenizer

    def fail_fallback(*args, **kwargs):
        pytest.fail("Expected Transformers' tokenizer to render the catalog template")

    monkeypatch.setattr(model, "_build_from_raw_template", fail_fallback)
    return model


@pytest.mark.parametrize(
    "name, parameter",
    [("zq_get_weather", "zq_city"), ("zq_find_train", "zq_stop")],
)
def test_deepseek_v32_exp_renders_request_tool_schema(
    exp_model: "PytorchChatModel", name: str, parameter: str
) -> None:
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}]
    schema = {"type": "object", "properties": {parameter: {"type": "string"}}}
    function = {"name": name, "description": "Lookup", "parameters": schema}
    tools = [{"type": "function", "function": function}]
    prompt = exp_model._get_full_prompt(messages, tools, {})

    assert prompt.startswith(
        f"{_EXP_BOS}SYS\n\n## Tools\nYou have access to the following tools:\n\n"
        f"### {name}\nDescription: Lookup\n\nParameters: {json.dumps(schema)}\n"
    )
    assert "tool_call_name<｜tool▁sep｜>tool_call_arguments" in prompt
    assert prompt.endswith("<｜User｜>Q<｜Assistant｜></think>")


def test_deepseek_v32_exp_tool_history(exp_model: "PytorchChatModel") -> None:
    messages: list[dict] = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": None, "tool_calls": [_call(1)]},
        {"role": "tool", "tool_call_id": "call_1", "content": "RESULT_1"},
        {"role": "user", "content": "Again?"},
    ]
    history = (
        "<｜User｜>Q<｜Assistant｜></think>"
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>tool_1<｜tool▁sep｜>"
        '{"n": 1}<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>'
        "<｜tool▁output▁begin｜>RESULT_1<｜tool▁output▁end｜>"
        "<｜User｜>Again?<｜Assistant｜><think>"
    )
    config = {"chat_template_kwargs": {"thinking": True}}
    assert exp_model._get_full_prompt(messages, None, config) == _EXP_BOS + history
    assert exp_model._get_full_prompt(messages, [], config) == _EXP_BOS + history

    tools = [{"type": "function", "function": {"name": n}} for n in ("clock", "date")]
    prompt = exp_model._get_full_prompt(messages, tools, config)
    assert prompt.startswith(f"{_EXP_BOS}## Tools\n")
    assert "### clock\nDescription: \n\nParameters: {}\n\n### date\n" in prompt
    assert prompt.endswith(history)


_EXP_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
_EXP_CALL_CHUNKS = (
    "<｜tool▁calls▁be",
    "gin｜><｜tool▁call▁begin｜>get_",
    "weather<｜tool▁se",
    'p｜>{"ci',
    'ty": "Pa',
    'ris"}<｜tool▁call▁en',
    "d｜><｜tool▁calls▁end｜>",
)
_EXP_CALL = "".join(_EXP_CALL_CHUNKS)
_EXP_USAGE = {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}


def _replay_exp_chat(
    model: "PytorchChatModel",
    texts: tuple[str, ...],
    finish_reason: str = "stop",
    *,
    stream: bool = True,
    reasoning_content: bool = True,
    messages: list[dict] | None = None,
    template_kwargs: dict | None = None,
) -> list[dict]:
    model.prepare_parse_tool_calls()
    model.prepare_parse_reasoning_content(reasoning_content, enable_thinking=False)
    model._context_length = model.model_family.context_length
    config = {
        "stream": stream,
        "tools": [_EXP_TOOL],
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": (
            {"thinking": True} if template_kwargs is None else template_kwargs
        ),
    }
    req = InferenceRequest(
        messages or [{"role": "user", "content": "Q"}], None, True, "chat", config
    )
    model.prepare_batch_inference([req])
    assert req.error_msg is None
    if not stream:
        req.completion.append(
            generate_completion(
                model.model_uid, "".join(texts), finish_reason=finish_reason
            )
        )
        model.handle_batch_inference_results([req])
        return req.completion

    def chunk(text: str | None, reason: str | None = None, has_choice: bool = True):
        return generate_completion_chunk(
            text,
            reason,
            req.chunk_id,
            model.model_uid,
            **_EXP_USAGE,
            has_choice=has_choice,
        )

    chunks = []
    for i, text in enumerate(texts):
        if i == 0:
            req.completion.append("<bos_stream>")
        req.completion.append(chunk(text))
        if i == len(texts) - 1:
            req.stopped = True
            req.finish_reason = finish_reason
            req.completion.extend([chunk("", finish_reason), "<eos_stream>"])
            req.completion.append(chunk(None, has_choice=False))
        model.handle_batch_inference_results([req])
        chunks.extend(req.completion)
        req.completion = []
    return chunks


@pytest.fixture
def exp_chat(
    exp_model: "PytorchChatModel", monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Awaitable[tuple[InferenceRequest, dict]]]:
    from fastapi import Request

    from ....api import restful_api

    exp_model.prepare_parse_tool_calls()
    exp_model._context_length = exp_model.model_family.context_length
    api = object.__new__(restful_api.RESTfulAPI)
    api._advanced_auth_service = None
    monkeypatch.setattr(api, "_report_error_event", AsyncMock())
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)

    async def complete(
        messages: list[dict], **options
    ) -> tuple[InferenceRequest, dict]:
        request: InferenceRequest | None = None

        async def add_request(messages, future, ability, config):
            nonlocal request
            req = InferenceRequest(messages, future, True, ability, config)
            exp_model.prepare_batch_inference([req])
            assert req.error_msg is None
            request = req
            req.completion.append(generate_completion(exp_model.model_uid, _EXP_CALL))
            exp_model.handle_batch_inference_results([req])
            future.set_result(req.completion[0])

        monkeypatch.setattr(
            exp_model,
            "_batch_scheduler",
            SimpleNamespace(_running=True, add_request=add_request),
            raising=False,
        )

        async def chat(messages, config, **_kwargs) -> str:
            return json.dumps(await exp_model.chat(messages, config))

        model = SimpleNamespace(
            uid=b"deepseek-exp-test-0",
            is_vllm_backend=AsyncMock(return_value=False),
            chat=chat,
        )
        supervisor = SimpleNamespace(
            get_model=AsyncMock(return_value=model),
            get_chat_model=AsyncMock(return_value=(model, False)),
            describe_model=AsyncMock(
                return_value={"model_family": exp_model.model_family.model_name}
            ),
        )
        monkeypatch.setattr(
            api, "_get_supervisor_ref", AsyncMock(return_value=supervisor)
        )

        async def receive() -> dict:
            body = {
                "model": exp_model.model_uid,
                "messages": messages,
                "tools": [_EXP_TOOL],
                **options,
            }
            return {"type": "http.request", "body": json.dumps(body).encode()}

        response = await api.create_chat_completion(
            Request({"type": "http", "headers": []}, receive)
        )
        assert request is not None
        assert response.status_code == 200, response.body
        return request, json.loads(response.body)["choices"][0]

    return complete


@pytest.mark.asyncio
async def test_deepseek_v32_exp_tool_call_round_trip(exp_chat: Callable) -> None:
    req, choice = await exp_chat([{"role": "user", "content": "Weather in Paris?"}])

    assert "### get_weather\nDescription: Look up the weather" in req.full_prompt
    assert "tool_call_name<｜tool▁sep｜>tool_call_arguments" in req.full_prompt
    message = choice["message"]
    assert len(message["tool_calls"]) == 1, choice
    function = message["tool_calls"][0]["function"]
    assert function["name"] == "get_weather"
    assert json.loads(function["arguments"]) == {"city": "Paris"}
    assert choice["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options", [{}, {"tool_choice": "none"}], ids=["default", "none"]
)
async def test_deepseek_v32_exp_tool_choice_prompt(
    exp_chat: Callable, options: dict
) -> None:
    req, _ = await exp_chat(
        [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": None, "tool_calls": [_call(1)]},
            {"role": "tool", "tool_call_id": "call_1", "content": "RESULT_1"},
            {"role": "user", "content": "Again?"},
        ],
        **options,
    )
    prompt = req.full_prompt
    assert "<｜tool▁call▁begin｜>tool_1<｜tool▁sep｜>" in prompt
    assert "<｜tool▁output▁begin｜>RESULT_1<｜tool▁output▁end｜>" in prompt
    if options:
        assert "## Tools" not in prompt
        assert "get_weather" not in prompt
        assert "tool_call_name<｜tool▁sep｜>tool_call_arguments" not in prompt
    else:
        assert "### get_weather" in prompt
        assert "tool_call_name<｜tool▁sep｜>tool_call_arguments" in prompt


@pytest.mark.asyncio
async def test_deepseek_v32_exp_tool_choice_none_skips_parsing(
    exp_chat: Callable,
) -> None:
    req, choice = await exp_chat(
        [{"role": "user", "content": "Weather in Paris?"}],
        tool_choice="none",
        chat_template_kwargs={"tools": [_EXP_TOOL]},
    )

    assert req.tools is None
    assert not req.generate_config.get("tools")
    assert not req.generate_config["chat_template_kwargs"].get("tools")
    assert not choice["message"].get("tool_calls")
    assert choice["message"]["content"] == _EXP_CALL
    assert choice["finish_reason"] == "stop"


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("final_call", [False, True], ids=["final-text", "final-call"])
@pytest.mark.parametrize("reasoning_content", [False, True], ids=["inline", "separate"])
def test_tool_calls_after_reasoning(
    exp_model: "PytorchChatModel",
    stream: bool,
    final_call: bool,
    reasoning_content: bool,
) -> None:
    hidden = _EXP_CALL.replace("Paris", "Rome")
    first = _EXP_CALL_CHUNKS[0]
    final = _EXP_CALL_CHUNKS if final_call else ("Final. ",)
    opening = ("<th", "ink>") if final_call else ()
    texts = ("Consider " + first, hidden[len(first) :] + "</th", "ink>" + final[0])
    chunks = _replay_exp_chat(
        exp_model,
        opening + texts + final[1:],
        stream=stream,
        reasoning_content=reasoning_content,
    )
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    parts = [c["delta" if stream else "message"] for c in choices]
    functions = [call["function"] for p in parts for call in p.get("tool_calls") or []]

    if final_call:
        assert [f["name"] for f in functions if "name" in f] == ["get_weather"]
        assert json.loads("".join(f["arguments"] for f in functions)) == {
            "city": "Paris"
        }
    else:
        assert not functions
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == [
        "tool_calls" if final_call else "stop"
    ]
    reasoning = "Consider " + hidden
    assert "".join(p.get("reasoning_content") or "" for p in parts) == (
        reasoning if reasoning_content else ""
    )
    prefix = "" if reasoning_content else "".join(opening) + reasoning + "</think>"
    assert "".join(p.get("content") or "" for p in parts) == prefix + (
        "" if final_call else "Final. "
    )


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("case", ["closed-prompt", "tool-result", "untagged-alias"])
def test_call_outside_reasoning(
    exp_model: "PytorchChatModel", stream: bool, case: str
) -> None:
    messages: list[dict] = [{"role": "user", "content": "Q"}]
    kwargs = {"enable_thinking": True}
    if case == "tool-result":
        kwargs = {"thinking": True}
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [_call(1)]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Result"},
        ]
    elif case == "untagged-alias":
        exp_model.model_family = exp_model.model_family.copy(
            update={
                "model_family": exp_model.model_family.model_name,
                "model_name": "alias",
                "chat_template": "{{ messages[-1].content }}",
                "reasoning_start_tag": None,
                "reasoning_end_tag": None,
            }
        )
    chunks = _replay_exp_chat(
        exp_model,
        _EXP_CALL_CHUNKS,
        stream=stream,
        reasoning_content=False,
        messages=messages,
        template_kwargs=kwargs,
    )
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["tool_calls"]


def test_streams_split_tool_call(exp_model: "PytorchChatModel") -> None:
    texts = ("<think>Check", ".</think>Looking up. " + _EXP_CALL_CHUNKS[0])
    chunks = _replay_exp_chat(exp_model, texts + _EXP_CALL_CHUNKS[1:])
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    deltas = [choice["delta"] for choice in choices]
    functions = [
        call["function"] for delta in deltas for call in delta.get("tool_calls") or []
    ]

    assert [f["name"] for f in functions if "name" in f] == ["get_weather"]
    assert json.loads("".join(f["arguments"] for f in functions)) == {"city": "Paris"}
    assert "".join(d.get("content") or "" for d in deltas) == "Looking up. "
    assert "".join(d.get("reasoning_content") or "" for d in deltas) == "Check."
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["tool_calls"]
    assert (chunks[-1]["choices"], chunks[-1]["usage"]) == ([], _EXP_USAGE)


def test_stream_flushes_partial_marker_at_length_limit(
    exp_model: "PytorchChatModel",
) -> None:
    prefix = _EXP_CALL_CHUNKS[0]
    chunks = _replay_exp_chat(exp_model, ("<think></think>Text " + prefix,), "length")
    choices = [choice for chunk in chunks for choice in chunk["choices"]]

    assert "".join(c["delta"].get("content") or "" for c in choices) == "Text " + prefix
    assert not any(c["delta"].get("tool_calls") for c in choices)
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["length"]
    assert (chunks[-1]["choices"], chunks[-1]["usage"]) == ([], _EXP_USAGE)


def test_stream_flushes_partial_reasoning_end_at_length_limit(
    exp_model: "PytorchChatModel",
) -> None:
    reasoning = "Consider " + _EXP_CALL + "</th"
    chunks = _replay_exp_chat(exp_model, ("<think>" + reasoning,), "length")
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    deltas = [choice["delta"] for choice in choices]

    assert "".join(d.get("reasoning_content") or "" for d in deltas) == reasoning
    assert not any(d.get("tool_calls") or d.get("content") for d in deltas)
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["length"]
    assert (chunks[-1]["choices"], chunks[-1]["usage"]) == ([], _EXP_USAGE)
