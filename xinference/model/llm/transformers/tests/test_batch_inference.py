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

import asyncio
from concurrent.futures import Future
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from ....scheduler.request import InferenceRequest
from .. import utils as batch_utils
from ..utils import _get_token_from_logits


def _make_request() -> InferenceRequest:
    request = InferenceRequest("prompt", object(), True, "generate", {})
    request.prompt_tokens = [1, 2, 3]
    return request


@pytest.mark.parametrize(
    "model_name",
    ["Baichuan-M2", "Deepseek-V3.1", "QwQ-32B", "deepseek-r1-0528", "marco-o1"],
)
@pytest.mark.parametrize("content", [None, "omitted", ""])
def test_chat_batch_renders_tool_call_turn_without_content(model_name, content):
    from ... import BUILTIN_LLM_FAMILIES
    from ..core import PytorchChatModel

    model = object.__new__(PytorchChatModel)
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name
    )
    model.reasoning_parser = None
    model._tokenizer = None
    model._context_length = 8192
    call = {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": "call_read",
                "type": "function",
                "function": {"name": "Read", "arguments": '{"file_path":"a"}'},
            }
        ],
    }
    if content == "omitted":
        del call["content"]

    def prepare(assistant):
        messages = [
            {"role": "user", "content": "read a"},
            assistant,
            {"role": "tool", "tool_call_id": "call_read", "content": "TOOL_RESULT_42"},
        ]
        original = deepcopy(messages)
        request = InferenceRequest(messages, None, True, "chat", {})
        request.sanitized_generate_config = {"max_tokens": 16, "stream_interval": 1}
        model.prepare_batch_inference([request])
        assert request.error_msg is None
        assert not request.stopped
        assert messages == original
        return request.full_prompt

    prompt = prepare(call)
    assert prompt == prepare({**call, "content": ""})
    assert "TOOL_RESULT_42" in prompt


def test_chat_model_batch_keeps_generate_prompt_raw():
    from ... import BUILTIN_LLM_FAMILIES
    from ..core import PytorchChatModel

    model = object.__new__(PytorchChatModel)
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "qwen2.5-instruct"
    )
    model.reasoning_parser = None
    model._tokenizer = None
    model._context_length = 8192

    # /v1/completions on a chat model sends a plain prompt string through the
    # same batch as chat requests.
    generate = InferenceRequest("Once upon a time", None, True, "generate", {})
    chat = InferenceRequest(
        [{"role": "user", "content": "Once upon a time"}], None, True, "chat", {}
    )
    for request in (generate, chat):
        request.sanitized_generate_config = {"max_tokens": 16, "stream_interval": 1}
    model.prepare_batch_inference([generate, chat])

    assert generate.error_msg is None
    assert not generate.stopped
    assert generate.full_prompt is None
    assert chat.error_msg is None
    assert "<|im_start|>user\nOnce upon a time<|im_end|>" in chat.full_prompt


def test_chatglm_batch_keeps_generate_prompt_raw():
    from ... import BUILTIN_LLM_FAMILIES
    from ..chatglm import ChatglmPytorchChatModel

    model = object.__new__(ChatglmPytorchChatModel)
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "glm4-chat"
    )
    model.reasoning_parser = None
    model._tokenizer = None
    model._context_length = 8192

    # /v1/completions on a chat model sends a plain prompt string through the
    # same batch as chat requests.
    generate = InferenceRequest("Once upon a time", None, True, "generate", {})
    chat = InferenceRequest(
        [{"role": "user", "content": "Once upon a time"}], None, True, "chat", {}
    )
    for request in (generate, chat):
        request.sanitized_generate_config = {"max_tokens": 16, "stream_interval": 1}
    model.prepare_batch_inference([generate, chat])

    assert generate.error_msg is None
    assert not generate.stopped
    assert generate.prompt == "Once upon a time"
    assert generate.full_prompt is None
    assert chat.error_msg is None
    assert not chat.stopped
    assert isinstance(chat.prompt, list)
    assert chat.prompt[-1]["content"] == "Once upon a time"
    assert "Once upon a time" in chat.full_prompt


@pytest.mark.parametrize(
    "temperature,repetition_penalty,top_p,top_k",
    [
        (0.0, 1.0, 1.0, -1),
        (0.0, 1.0, 1.0, 2),
    ],
)
def test_get_token_from_batched_logits(
    temperature: float, repetition_penalty: float, top_p: float, top_k: int
):
    logits = torch.zeros((2, 1, 4))
    logits[1, -1, 3] = 10

    token = _get_token_from_logits(
        _make_request(),
        1,
        logits,
        temperature,
        repetition_penalty,
        top_p,
        top_k,
    )

    assert token == 3


@pytest.mark.parametrize("penalty, expected", [(0.0, 0), (0.8, 1), (1.0, 0), (1.1, 0)])
def test_repetition_penalty_below_one_rewards_seen_tokens(penalty, expected):
    # Token 1 occurs in the prompt. Only a penalty below one boosts it past 0.
    logits = torch.tensor([[[4.5, 4.0, 0.0, 0.0]]])
    token = _get_token_from_logits(_make_request(), 0, logits, 0.0, penalty, 1.0, -1)
    assert token == expected


def test_top_p_applies_to_the_tokens_top_k_keeps():
    # Probabilities 0.4/0.3/0.2/0.1. Top-k=2 keeps 0.4/0.3, renormalized to
    # 0.57/0.43, and top-p=0.5 of that keeps only the first token, as in
    # Transformers' generate() and vLLM. Taking top-p over the whole
    # vocabulary first would keep the second token too.
    logits = torch.log(torch.tensor([[[0.4, 0.3, 0.2, 0.1]]]))
    torch.manual_seed(0)

    tokens = {
        _get_token_from_logits(_make_request(), 0, logits, 1.0, 1.0, 0.5, 2)
        for _ in range(64)
    }

    assert tokens == {0}


@pytest.mark.parametrize(
    "temperature,repetition_penalty,top_p,top_k",
    [(0.7, 1.0, 0.9, 3), (1.3, 1.2, 0.6, 5), (0.5, 1.1, 0.95, 40)],
)
def test_logits_processor_matches_transformers_order(
    temperature: float, repetition_penalty: float, top_p: float, top_k: int
):
    from transformers import (
        LogitsProcessorList,
        RepetitionPenaltyLogitsProcessor,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    torch.manual_seed(0)
    scores = torch.randn(1, 64)
    input_ids = torch.tensor([[1, 5, 9]])
    reference = LogitsProcessorList(
        [
            RepetitionPenaltyLogitsProcessor(repetition_penalty),
            TemperatureLogitsWarper(temperature),
            TopKLogitsWarper(top_k),
            TopPLogitsWarper(top_p),
        ]
    )(input_ids, scores.clone())

    processed = batch_utils.prepare_logits_processor(
        temperature, repetition_penalty, top_p, top_k
    )(input_ids, scores.clone())

    assert torch.equal(torch.isinf(processed), torch.isinf(reference))
    assert torch.allclose(torch.softmax(processed, -1), torch.softmax(reference, -1))


@pytest.mark.parametrize("top_p", [1.0, 0.95])
def test_get_token_from_fp16_logits_with_small_temperature(top_p: float):
    # Only the second request's last position can produce token 2 or 3.
    logits = torch.zeros((2, 2, 4), dtype=torch.float16)
    logits[..., :2] = 1.0
    logits[1, -1, 2:] = 8.0

    token = _get_token_from_logits(_make_request(), 1, logits, 1e-4, 1.0, top_p, -1)
    assert token in (2, 3)


def test_get_token_from_fp16_logits_greedy_with_small_temperature():
    # top_p=0 is greedy, but the temperature still scales the scores. Both
    # 8.0 / 1e-4 and 7.9 / 1e-4 pass the fp16 maximum, so fp16 scores tie.
    logits = torch.tensor([[[8.0, 7.9, 0.0, -1.0]]], dtype=torch.float16)

    token = _get_token_from_logits(_make_request(), 0, logits, 1e-4, 1.0, 0.0, -1)

    assert token == 0


def _make_legacy_cache(batch_size: int, seq_len: int):
    return (
        (
            torch.zeros((batch_size, 2, seq_len, 4)),
            torch.zeros((batch_size, 2, seq_len, 4)),
        ),
    )


class _TokenStreamModel:
    def __call__(self, **kwargs):
        input_ids = kwargs["input_ids"]
        batch_size, seq_len = input_ids.shape
        token = (seq_len + 1) % 10
        logits = torch.full((batch_size, seq_len, 12), -100.0)
        logits[:, :, token] = 100.0
        return SimpleNamespace(
            logits=logits,
            past_key_values=_make_legacy_cache(batch_size, seq_len + 1),
        )


class _TokenStreamTokenizer:
    eos_token_id = 11

    def decode(self, tokens, **kwargs):
        return "".join(str(token % 10) for token in tokens)


class _TokenStreamRuntime:
    model_uid = "length-limit-model"

    def __init__(self, context_length: int = 32):
        self.context_length = context_length

    def get_context_len(self) -> int:
        return self.context_length

    def get_builtin_stop_token_ids(self):
        return ()

    @staticmethod
    def get_batch_size_and_seq_len_indexes_from_kv():
        return 0, 2

    def build_prefill_kwargs(self, prompts, req_list):
        for request in req_list:
            if request.prompt_tokens is None:
                request.prompt_tokens = list(range(14))
        token_count = len(req_list[0].prompt_tokens)
        return {"input_ids": torch.ones((len(req_list), token_count), dtype=torch.long)}

    def build_decode_kwargs(self, prompts, req_list, batch_size, seq_len):
        return {"input_ids": torch.ones((len(prompts), 1), dtype=torch.long)}


def _load_token_stream_model(
    monkeypatch, tmp_path, model_class, model_config, load=True
):
    family = SimpleNamespace(
        model_name="test",
        model_family=None,
        model_ability=["generate", "chat"],
        model_specs=[
            SimpleNamespace(
                model_revision=None, model_format="pytorch", quantization="none"
            )
        ],
        stop=None,
        stop_token_ids=None,
        reasoning_start_tag=None,
        reasoning_end_tag=None,
        tool_parser=None,
    )
    model = model_class(
        "test-0",
        family,
        str(tmp_path),
        {"device": "cpu", "enable_thinking": True, **model_config},
    )
    fake = Mock(
        wraps=_TokenStreamModel(),
        config=SimpleNamespace(max_position_embeddings=32),
        to=Mock(),
        get_memory_footprint=Mock(return_value=0),
    )
    monkeypatch.setattr(
        model, "_load_model", lambda **kwargs: (fake, _TokenStreamTokenizer())
    )
    runtime = _TokenStreamRuntime()
    monkeypatch.setattr(model, "build_prefill_kwargs", runtime.build_prefill_kwargs)
    monkeypatch.setattr(model, "build_decode_kwargs", runtime.build_decode_kwargs)
    if hasattr(model, "chat"):
        monkeypatch.setattr(model, "_get_full_prompt", lambda *args: "prompt")
    if load:
        model.load()
    return model


@pytest.mark.asyncio
async def test_single_slot_batch_only_text_model(monkeypatch, tmp_path):
    from ..core import PytorchChatModel

    results = []
    for model_config in ({}, {"max_num_seqs": 1}):
        model = _load_token_stream_model(
            monkeypatch, tmp_path, PytorchChatModel, model_config
        )
        inference = model.batch_inference
        batches = []

        def infer(requests):
            if model_config:
                assert len(requests) == 1
                if batches and requests[0] is not batches[-1][0]:
                    assert batches[-1][0].stopped
            batches.append(tuple(requests))
            inference(requests)

        monkeypatch.setattr(model, "batch_inference", infer)
        config = {"max_tokens": 18, "temperature": 0.0, "repetition_penalty": 1.0}
        try:
            completion, chat = await asyncio.wait_for(
                asyncio.gather(
                    model.generate("prompt", config),
                    model.chat([{"role": "user", "content": "hi"}], config),
                ),
                5,
            )
            assert model._batch_scheduler is not None
            assert model.get_request_priority_capacity() == model_config.get(
                "max_num_seqs", 16
            )
            # Each request spans multiple scheduler steps.
            if model_config:
                assert len(batches) > 2
            results.append(
                (
                    completion["choices"][0]["text"],
                    chat["choices"][0]["message"]["content"],
                    completion["usage"],
                    chat["usage"],
                )
            )
        finally:
            await model.stop_scheduler()

    usage = {"prompt_tokens": 14, "completion_tokens": 18, "total_tokens": 32}
    expected = ("5" + "2" * 17, "5" + "2" * 17, usage, usage)
    assert results[0] == results[1] == expected


@pytest.mark.asyncio
async def test_single_slot_keeps_direct_chat(monkeypatch, tmp_path):
    from ..gemma4 import Gemma4ChatModel

    model = _load_token_stream_model(
        monkeypatch, tmp_path, Gemma4ChatModel, {"max_num_seqs": 1}
    )
    direct = Mock(return_value="direct chat")
    monkeypatch.setattr(model, "build_direct_chat_result", direct)
    messages = [{"role": "user", "content": "hi"}]
    assert model._batch_scheduler is None
    assert await model.chat(messages) == "direct chat"
    direct.assert_called_once_with(messages, None)


def _make_token_limit_request(
    max_tokens,
    *,
    stream: bool,
    include_usage: bool = False,
    set_prompt_tokens: bool = True,
    stop=None,
):
    generate_config = {
        "max_tokens": max_tokens,
        "stream": stream,
        "stream_interval": 1,
        "stop": stop,
    }
    if include_usage:
        generate_config["stream_options"] = {"include_usage": True}
    request = InferenceRequest("prompt", object(), True, "generate", generate_config)
    request.sanitized_generate_config = {
        "max_tokens": max_tokens,
        "stream_interval": 1,
        "stream_options": generate_config.get("stream_options"),
        "stop": stop,
        "temperature": 0.0,
    }
    if set_prompt_tokens:
        request.prompt_tokens = list(range(14))
    return request


def _run_step(monkeypatch, request, *, decode_round: int):
    monkeypatch.setattr(
        batch_utils,
        "_get_token_from_logits",
        lambda req, i, logits, *args: int(torch.argmax(logits[i, -1]).item()),
    )
    runtime = _TokenStreamRuntime()
    batch_utils._batch_inference_one_step_internal(
        runtime,
        [request],
        runtime.model_uid,
        _TokenStreamModel(),
        _TokenStreamTokenizer(),
        decode_round=decode_round,
    )


def test_none_max_tokens_persists_across_decode_steps(monkeypatch):
    request = _make_token_limit_request(None, stream=False)

    _run_step(monkeypatch, request, decode_round=15)

    assert request.effective_max_new_tokens == 18
    assert request.visible_new_tokens_count == 16
    assert not request.stopped

    _run_step(monkeypatch, request, decode_round=15)

    assert request.stopped
    assert request.finish_reason == "length"
    assert request.visible_new_tokens_count == 18
    assert len(request.new_tokens) == 31
    assert request.completion[0]["choices"][0]["text"] == "5" + "2" * 17
    assert request.completion[0]["usage"] == {
        "prompt_tokens": 14,
        "completion_tokens": 18,
        "total_tokens": 32,
    }


def test_stream_output_and_usage_do_not_exceed_max_tokens(monkeypatch):
    request = _make_token_limit_request(3, stream=True, include_usage=True)

    _run_step(monkeypatch, request, decode_round=5)

    assert request.stopped
    assert request.finish_reason == "length"
    assert request.visible_new_tokens_count == 3
    assert len(request.new_tokens) == 6
    text_chunks = [
        chunk["choices"][0]["text"]
        for chunk in request.completion
        if isinstance(chunk, dict) and chunk.get("choices")
    ]
    assert "".join(text_chunks) == "522"
    assert request.completion[-1]["choices"] == []
    assert request.completion[-1]["usage"] == {
        "prompt_tokens": 14,
        "completion_tokens": 3,
        "total_tokens": 17,
    }


def test_none_max_tokens_is_resolved_after_fresh_request_prefill(monkeypatch):
    request = _make_token_limit_request(None, stream=False, set_prompt_tokens=False)

    _run_step(monkeypatch, request, decode_round=1)

    assert request.prompt_tokens == list(range(14))
    assert request.effective_max_new_tokens == 18
    assert request.visible_new_tokens_count == 2
    assert not request.stopped


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stop", ["ZZ", "2"])
def test_stop_strings_cannot_observe_tokens_beyond_max_tokens(
    monkeypatch, stream, stop
):
    request = _make_token_limit_request(
        1, stream=stream, include_usage=stream, stop=stop
    )

    _run_step(monkeypatch, request, decode_round=2)

    if stream:
        text = "".join(
            chunk["choices"][0]["text"]
            for chunk in request.completion
            if isinstance(chunk, dict) and chunk.get("choices")
        )
        usage = request.completion[-1]["usage"]
    else:
        text = request.completion[0]["choices"][0]["text"]
        usage = request.completion[0]["usage"]
    assert text == "5"
    assert request.finish_reason == "length"
    assert usage == {
        "prompt_tokens": 14,
        "completion_tokens": 1,
        "total_tokens": 15,
    }


def test_zero_elapsed_time_does_not_fail(monkeypatch):
    request = _make_token_limit_request(1, stream=False)
    monkeypatch.setattr(batch_utils.time, "time", lambda: 1.0)

    _run_step(monkeypatch, request, decode_round=1)

    assert request.stopped
    assert request.finish_reason == "length"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "stop,suffix",
    [("\n", "\n\n"), (["B", "A"], "AB"), (["A", "B"], "AB")],
    ids=["repeated-stop", "later-stop-first", "earlier-stop-first"],
)
def test_stop_strings_use_earliest_match(monkeypatch, stream, stop, suffix):
    request = _make_token_limit_request(8, stream=stream, stop=stop)
    monkeypatch.setattr(
        _TokenStreamTokenizer,
        "decode",
        lambda self, tokens, **kwargs: "".join(
            "hello" if token == 5 else suffix for token in tokens
        ),
    )

    _run_step(monkeypatch, request, decode_round=2)

    chunks = [chunk for chunk in request.completion if isinstance(chunk, dict)]
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "hello"
    assert request.finish_reason == "stop"


@pytest.mark.parametrize(
    "stop,expected,finish_reason",
    [("22", "5", "stop"), ("23", "5222", "length"), (["9", "222"], "5", "stop")],
)
def test_stream_holds_back_partial_stop_strings(
    monkeypatch, stop, expected, finish_reason
):
    # The tokens decode to "5222"; streamed chunks must not contain the start
    # of a stop string that completes on a later token.
    request = _make_token_limit_request(4, stream=True, stop=stop)

    _run_step(monkeypatch, request, decode_round=5)

    chunks = [chunk for chunk in request.completion if isinstance(chunk, dict)]
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == expected
    assert request.finish_reason == finish_reason


def test_stream_opens_once_while_stop_prefix_is_held(monkeypatch):
    # "5", "52" and "522" are all held as prefixes of the stop string, so no
    # text is sent before it completes; the stream must still open only once.
    request = _make_token_limit_request(4, stream=True, stop="522")

    _run_step(monkeypatch, request, decode_round=5)

    assert request.completion.count("<bos_stream>") == 1
    chunks = [chunk for chunk in request.completion if isinstance(chunk, dict)]
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == ""
    assert request.finish_reason == "stop"


class _Fp16TokenStreamModel(_TokenStreamModel):
    def __call__(self, **kwargs):
        out = super().__call__(**kwargs)
        out.logits = out.logits.half()
        return out


def test_legacy_batch_keeps_the_neighbours_of_a_small_temperature_request():
    # fp16 logits of 100 / 1e-4 are past the fp16 maximum. The three requests
    # share one batch, and a failed sample fails every request in it.
    requests = [_make_token_limit_request(3, stream=False) for _ in range(3)]
    for request, temperature in zip(requests, (1e-4, 0.8, 0.0)):
        request.sanitized_generate_config["temperature"] = temperature
    runtime = _TokenStreamRuntime()

    batch_utils.batch_inference_one_step(
        runtime,
        requests,
        runtime.model_uid,
        _Fp16TokenStreamModel(),
        _TokenStreamTokenizer(),
    )

    assert [bool(request.error_msg) for request in requests] == [False] * 3
    for request in requests:
        assert request.finish_reason == "length"
        assert request.completion[0]["choices"][0]["text"] == "522"


def _chunk(text):
    return {
        "id": "test",
        "object": "text_completion",
        "created": 0,
        "model": "seed-oss",
        "choices": [
            {"index": 0, "text": text, "finish_reason": None, "logprobs": None}
        ],
        "usage": None,
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("zero_budget_first", [True, False])
def test_chat_batch_formats_each_request_with_its_own_reasoning_context(
    stream, zero_budget_first
):
    from ... import BUILTIN_LLM_FAMILIES
    from ...core import LLM, chat_context_var
    from ..core import PytorchChatModel

    model = object.__new__(PytorchChatModel)
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "seed-oss"
    )
    model.model_uid = "seed-oss"
    model._tokenizer = None
    model._context_length = 8192
    LLM.prepare_parse_reasoning_content(model, True)

    def request(chat_template_kwargs, output):
        messages = [{"role": "user", "content": "What is 2 + 2?"}]
        req = InferenceRequest(
            messages,
            None,
            True,
            "chat",
            {"stream": stream, "chat_template_kwargs": chat_template_kwargs},
        )
        req.sanitized_generate_config = {"max_tokens": 16, "stream_interval": 1}
        req.output = output
        return req

    # With thinking_budget=0 the template closes reasoning, so the answer has
    # no tag; without a budget the model writes its own <seed:think>.
    zero = request({"thinking_budget": 0}, ["It", " is 4."])
    default = request(
        {}, ["<seed:think>", "Two plus two.", "</seed:think>", "It", " is 4."]
    )
    batch = [zero, default] if zero_budget_first else [default, zero]
    token = chat_context_var.set({})
    try:
        model.prepare_batch_inference(batch)
        for req in batch:
            assert req.error_msg is None
            if stream:
                req.completion = ["<bos_stream>"] + [_chunk(t) for t in req.output]
            else:
                req.completion = [_chunk("".join(req.output))]
        model.handle_batch_inference_results(batch)
    finally:
        chat_context_var.reset(token)

    def split(req):
        if not stream:
            message = req.completion[0]["choices"][0]["message"]
            return message.get("reasoning_content") or "", message["content"] or ""
        deltas = [c["choices"][0]["delta"] for c in req.completion]
        return (
            "".join(d.get("reasoning_content") or "" for d in deltas),
            "".join(d.get("content") or "" for d in deltas),
        )

    assert split(zero) == ("", "It is 4.")
    assert split(default) == ("Two plus two.", "It is 4.")


def _assert_legacy_stop(
    request: InferenceRequest,
    text: str,
    completion_tokens: int,
    stop_sequence: str | None = None,
) -> None:
    assert request.finish_reason == "stop"
    completion = request.completion
    if request.stream:
        assert completion[0] == "<bos_stream>"
        assert completion.count("<bos_stream>") == 1
        assert completion[-2] == "<eos_stream>"
        assert completion.count("<eos_stream>") == 1
        assert completion[-1]["choices"] == []
        chunks = completion[1:-2]
    else:
        assert len(completion) == 1
        chunks = completion

    choices = [chunk["choices"][0] for chunk in chunks]
    assert "".join(choice["text"] for choice in choices) == text
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["stop"]
    assert choices[-1]["finish_reason"] == "stop"
    assert choices[-1].get("stop_sequence") == stop_sequence
    assert completion[-1]["usage"] == {
        "prompt_tokens": 14,
        "completion_tokens": completion_tokens,
        "total_tokens": 14 + completion_tokens,
    }


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize("max_tokens", [3, 1])
@pytest.mark.parametrize("source", ["caller", "eos"])
def test_legacy_stop_id_includes_prefill_token(monkeypatch, stream, max_tokens, source):
    request = _make_token_limit_request(max_tokens, stream=stream, include_usage=stream)
    if source == "eos":
        monkeypatch.setattr(_TokenStreamTokenizer, "eos_token_id", 5)
    else:
        request.sanitized_generate_config["stop_token_ids"] = [5]

    _run_step(monkeypatch, request, decode_round=3)

    _assert_legacy_stop(request, "", int(stream))
    assert request.visible_new_tokens_count == 1
    assert request.new_tokens == [5, 2, 2, 2]


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    "stop_ids, text, stop_sequence", [([], "User", ":"), ([5], "", None)]
)
def test_legacy_stop_string_includes_prefill_token(
    monkeypatch, stream, stop_ids, text, stop_sequence
):
    # The second token completes "er:,", which starts before the first match.
    request = _make_token_limit_request(
        3, stream=stream, include_usage=stream, stop=[":", "er:,"]
    )
    request.sanitized_generate_config["stop_token_ids"] = stop_ids
    monkeypatch.setattr(
        _TokenStreamTokenizer,
        "decode",
        lambda self, tokens, **kwargs: "".join(
            "User:" if token == 5 else "," for token in tokens
        ),
    )

    _run_step(monkeypatch, request, decode_round=3)

    _assert_legacy_stop(request, text, int(stream), stop_sequence)


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize("stop, text", [(None, "5"), ("52", "")])
def test_legacy_stop_id_on_second_token(monkeypatch, stream, stop, text):
    # On later tokens a simultaneous string match still sets the text boundary.
    request = _make_token_limit_request(
        3, stream=stream, include_usage=stream, stop=stop
    )
    request.sanitized_generate_config["stop_token_ids"] = [2]

    _run_step(monkeypatch, request, decode_round=3)

    _assert_legacy_stop(request, text, 1 + int(stream), stop)


@pytest.mark.asyncio
async def test_legacy_prefill_stop_keeps_batch_peer(monkeypatch, tmp_path):
    from transformers import LlamaConfig

    from ....scheduler.batch import BatchScheduler
    from ..core import PytorchChatModel

    model = _load_token_stream_model(
        monkeypatch,
        tmp_path,
        PytorchChatModel,
        {"enable_chunked_prefill": False, "max_num_seqs": 2, "context_length": 64},
    )
    model._model.config = LlamaConfig(num_hidden_layers=1)
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, BatchScheduler)
    peer = Future()
    await scheduler.add_request(
        "peer",
        peer,
        "generate",
        {"max_tokens": 40, "temperature": 0.0, "repetition_penalty": 1.0},
    )
    await scheduler.step()

    stream_queue = asyncio.Queue()
    await scheduler.add_request(
        [{"role": "user", "content": "hi"}],
        stream_queue,
        "chat",
        {
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 3,
            "temperature": 0.0,
            "repetition_penalty": 1.0,
            "stop_token_ids": [5],
        },
    )
    model._model.reset_mock()
    await scheduler.step()

    async def drain_stream():
        return [chunk async for chunk in model._queue_to_async_generator(stream_queue)]

    chunks = await asyncio.wait_for(drain_stream(), timeout=5)
    choices = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["stop"]
    assert [c["delta"]["role"] for c in choices if "role" in c["delta"]] == [
        "assistant"
    ]
    assert "".join(c["delta"].get("content") or "" for c in choices) == ""
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["completion_tokens"] == 1

    batch_sizes = [
        call.kwargs["input_ids"].shape[0] for call in model._model.call_args_list
    ]
    assert batch_sizes == [1] + [2] * 16
    assert not peer.done()
    await scheduler.step()
    result = peer.result(timeout=0)
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["choices"][0]["text"] == "5" + "2" * 39


def _model_actor(monkeypatch, model):
    from .....core.model import ModelActor
    from ..core import logger

    model.model_family.to_description = lambda: {}
    actor = ModelActor("supervisor", "worker", model, "test-0")
    actor._model_state, actor.record_metrics = "ready", AsyncMock()
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    return actor, warning


@pytest.mark.asyncio
@pytest.mark.parametrize("max_num_seqs", [1, 16])
async def test_ignored_params_warn_direct_and_batched(
    monkeypatch, tmp_path, max_num_seqs
):
    from ..gemma4 import Gemma4ChatModel

    model = _load_token_stream_model(
        monkeypatch, tmp_path, Gemma4ChatModel, {"max_num_seqs": max_num_seqs}
    )
    assert (model._batch_scheduler is None) == (max_num_seqs == 1)
    monkeypatch.setattr(model, "build_direct_chat_result", Mock(return_value={}))
    actor, warning = _model_actor(monkeypatch, model)
    messages = [{"role": "user", "content": "hi"}]
    try:
        for config in (
            {"seed": None, "logprobs": False, "presence_penalty": 0.0},
            {"response_format": {"type": "text"}},
            {"seed": 0, "response_format": {"type": "json_object"}},
            {"seed": 1, "logprobs": 0, "guided_decoding_backend": "outlines"},
        ):
            await actor.chat(
                messages, {"max_tokens": 2, "repetition_penalty": 1.0, **config}
            )
    finally:
        model.stop()
    assert [call.args[-1] for call in warning.call_args_list] == [
        "response_format, seed",
        "guided_decoding_backend, logprobs",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module, name",
    [
        ("chatglm", "ChatglmPytorchChatModel"),
        ("gpt_oss", "GPTOSSPytorchChatModel"),
        ("multimodal.glm4v", "Glm4VModel"),
        ("multimodal.minicpmv26", "MiniCPMV26Model"),
        ("multimodal.minicpmv45", "MiniCPMV45Model"),
        ("multimodal.minicpmv46", "MiniCPMV46Model"),
        ("multimodal.minicpmv47", "MiniCPMV47Model"),
        ("multimodal.qwen2_vl", "Qwen2VLChatModel"),
    ],
)
async def test_ignored_params_warn_for_overriding_models(
    monkeypatch, tmp_path, module, name
):
    model_class = getattr(import_module(f"...{module}", __name__), name)
    model = _load_token_stream_model(monkeypatch, tmp_path, model_class, {}, load=False)
    monkeypatch.setattr(model, "chat", AsyncMock(return_value={}))
    monkeypatch.setattr(model, "generate", AsyncMock(return_value={}))
    actor, warning = _model_actor(monkeypatch, model)
    await actor.chat([], {"seed": 1})
    await actor.generate("prompt", {"presence_penalty": 1.5})
    assert [call.args[-1] for call in warning.call_args_list] == [
        "seed",
        "presence_penalty",
    ]


@pytest.mark.asyncio
async def test_ignored_response_format_warns_for_completions(monkeypatch, tmp_path):
    from .....api.restful_api import RESTfulAPI
    from ..core import PytorchModel

    model = _load_token_stream_model(
        monkeypatch, tmp_path, PytorchModel, {}, load=False
    )
    generate = AsyncMock(return_value="{}")
    monkeypatch.setattr(model, "generate", generate)
    actor, warning = _model_actor(monkeypatch, model)
    ref = SimpleNamespace(
        uid=b"m-0",
        is_vllm_backend=AsyncMock(return_value=False),
        generate=actor.generate,
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=ref),
        describe_model=AsyncMock(return_value={"model_engine": "transformers"}),
    )
    api = object.__new__(RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._set_trace_model = api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api._report_error_event = AsyncMock()

    counts = []
    for kind in ("text", "json_object", "json_object"):
        body = {"model": "m", "prompt": "hi", "response_format": {"type": kind}}
        request = SimpleNamespace(
            json=AsyncMock(return_value=body), headers={}, state=SimpleNamespace()
        )
        await api.create_completion(request)
        assert "response_format" not in generate.await_args.args[1]
        counts.append(warning.call_count)
    assert counts == [0, 1, 1]
    assert warning.call_args.args[-1] == "response_format"


@pytest.mark.asyncio
@pytest.mark.parametrize("multimodal", [False, True])
async def test_load_retry_keeps_the_launch_options(monkeypatch, tmp_path, multimodal):
    from ..core import PytorchChatModel
    from ..multimodal.core import PytorchMultiModalModel

    model_class = PytorchChatModel
    if multimodal:
        model_class = type("Model", (PytorchMultiModalModel,), {})
        model_class.__abstractmethods__ = frozenset()
    model = _load_token_stream_model(
        monkeypatch, tmp_path, model_class, {"reasoning_content": True}, load=False
    )
    loaded = model._load_model()
    busy = RuntimeError("CUDA-capable device(s) is/are busy or unavailable")
    load = Mock(side_effect=[busy, loaded])

    def load_multimodal_model():
        model._model, model._tokenizer = load()

    monkeypatch.setattr(model, "_load_model", load)
    monkeypatch.setattr(
        model, "load_multimodal_model", load_multimodal_model, raising=False
    )
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    actor, _ = _model_actor(monkeypatch, model)
    await actor.load()

    assert load.call_count == 2
    assert model._model is loaded[0]
    assert model.reasoning_parser.reasoning_content is True
