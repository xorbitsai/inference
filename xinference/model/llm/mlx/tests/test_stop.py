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
import sys
from contextlib import aclosing
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from ...reasoning_parser import ReasoningParser
from .. import core


def make_model(monkeypatch, parts, engine, max_tokens=100, family_stop=None):
    family = SimpleNamespace(
        model_specs=[SimpleNamespace(model_revision="test", quantization="4bit")],
        has_architecture=lambda *_: False,
        model_name="stop-test",
        model_family="stop-test",
        model_ability=["chat"],
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
        stop=family_stop,
        stop_token_ids=None,
    )
    cls = core.MLXVisionModel if engine == "vision" else core.MLXChatModel
    model = cls("stop-test", family, "/unused", {})
    model._model = object()
    model._context_length = 1024
    tokenizer = SimpleNamespace(
        encode=lambda prompt: [1, 2, 3],
        decode=lambda tokens, **kwargs: "".join(parts[token - 10] for token in tokens),
        eos_token_ids={999},
    )
    model._tokenizer = tokenizer
    cache = SimpleNamespace(tokens=[1, 2, 3])
    model._prompt_cache = core.PromptCache(cache=[cache], tokens=[1, 2, 3])
    model._prepare_inputs = lambda *args: ([3], 3, 2)
    model._structured_processor = lambda config: []
    consumed = []
    closed = Mock()

    def source(**kwargs):
        try:
            for index, text in enumerate(parts[: kwargs["max_tokens"]]):
                token = 10 + index
                consumed.append(token)
                cache.tokens.append(token)
                yield SimpleNamespace(
                    token=token,
                    text=text,
                    generation_tokens=index + 1,
                    finish_reason=None,
                )
        finally:
            closed()

    model._generate_stream_inner = source
    calls = []
    generator = SimpleNamespace(remove=Mock())
    state = {
        "generator": generator,
        "queues": {99: object()},
        "pending": {99: [object()]},
        "active": {99},
        "cache_boundaries": {99: 17},
        "cache_salts": {99: "other-request"},
    }
    if engine == "batch":

        class RecordingBatchModel(core.MLXBatchModel):
            async def generate_stream(self, *args, **kwargs):
                calls.append(kwargs.copy())
                async with aclosing(super().generate_stream(*args, **kwargs)) as chunks:
                    async for chunk in chunks:
                        yield chunk

        batch = object.__new__(RecordingBatchModel)
        batch._prompt_cache = None
        batch._xavier = None
        batch._get_or_create_generator = lambda *args: state
        batch._ensure_background_worker = lambda gen_dict: None
        uids = iter(range(7, 100))

        def insert(*args, **kwargs):
            uid = next(uids)
            state["pending"][uid] = [
                SimpleNamespace(uid=uid, token=10 + index, finish_reason=None)
                for index, _ in enumerate(parts[:max_tokens])
            ] + [
                SimpleNamespace(
                    uid=uid,
                    token=None,
                    finish_reason="length" if len(parts) >= max_tokens else "stop",
                )
            ]
            return uid, 2, 2

        batch._insert_request = insert
        monkeypatch.setattr(core.MLXBatchModel, "_tokenizer_ref", tokenizer)
        monkeypatch.setattr(core.MLXBatchModel, "_lock", None)
        model._batch_model = batch
    return model, consumed, closed, calls, generator, state


@pytest.mark.parametrize("engine", ["serial", "vision", "batch"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "parts,stop,expected,count,maximum,matched",
    [
        (
            ["Hello ", "world ", "END after", "unread"],
            "END",
            "Hello world ",
            3,
            100,
            True,
        ),
        (["Hello ", "END after", "unread"], ["END"], "Hello ", 2, 100, True),
        (["Hello E", "ND after", "unread"], "END", "Hello ", 2, 100, True),
        (["Hello E", "N", "D after", "unread"], ["END"], "Hello ", 3, 100, True),
        (["Hello END LATER after", "unread"], ["LATER", "END"], "Hello ", 1, 100, True),
        (["Hello ", "EN"], "END", "Hello EN", 2, 100, False),
        (["Hello ", "EN", "D unread"], ["END"], "Hello EN", 2, 2, False),
        (["END after", "unread"], "END", "", 1, 1, True),
        (["Hello 停", "止 after", "unread"], ["停止"], "Hello ", 2, 100, True),
        (["Hello E", "NX", "END unread"], "END", "Hello ENX", 3, 100, True),
        (["Hello END"], None, "Hello END", 1, 100, False),
        (["Hello END"], [], "Hello END", 1, 100, False),
        (["Hello", "unread"], "", "Hellounread", 2, 100, False),
        (["Hello", "unread"], [""], "Hellounread", 2, 100, False),
        (["Hello ", "END after", "unread"], ["", "END"], "Hello ", 2, 100, True),
        (["Hello E", "ND after"], ["END!", "END"], "Hello ", 2, 100, True),
        (["Hello a", "bab after"], ["bab", "abab"], "Hello ", 2, 100, True),
        (["END"], "END", "", 1, 100, True),
    ],
    ids=[
        "string",
        "list",
        "split",
        "split-three",
        "earliest",
        "partial-eof",
        "partial-limit",
        "first-token",
        "unicode",
        "false-prefix",
        "no-stop",
        "empty-list",
        "empty-string",
        "empty-string-list",
        "empty-string-with-stop",
        "overlapping-prefix",
        "overlapping-position",
        "whole-output",
    ],
)
@pytest.mark.asyncio
async def test_stop_strings(
    monkeypatch, engine, stream, parts, stop, expected, count, maximum, matched
):
    model, consumed, closed, calls, generator, state = make_model(
        monkeypatch, parts, engine, maximum
    )
    config = {
        "stream": stream,
        "stream_options": {"include_usage": True},
        "stop": stop,
        "max_tokens": maximum,
    }
    try:
        if engine == "vision":
            result = model.generate({"prompt": "prompt"}, config)
            chunks = list(result) if stream else [result]
        else:
            result = await model.async_generate("prompt", config)
            chunks = [chunk async for chunk in result] if stream else [result]
        choices = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
        assert "".join(choice["text"] for choice in choices) == expected
        if matched:
            assert choices[-1]["finish_reason"] == "stop"
        else:
            assert choices[-1]["finish_reason"] == (
                "length" if count >= maximum else "stop"
            )
        assert chunks[-1]["usage"]["completion_tokens"] == count
        assert chunks[-1]["usage"]["prompt_tokens"] == 3
        assert chunks[-1]["usage"]["total_tokens"] == 3 + count
        assert chunks[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 2}
        if stream:
            assert chunks[-1]["choices"] == []
            assert all(
                choice["text"] == ""
                for choice in choices
                if choice["finish_reason"] is not None
            )
        if engine == "batch":
            expected_stop = (
                [item for item in stop if item] if isinstance(stop, list) else stop
            )
            if expected_stop:
                assert calls[0]["stop"] == expected_stop
            elif stop is not None:
                assert not calls[0]["stop"]
            if matched:
                generator.remove.assert_called_once_with([7])
            assert set(state["queues"]) == set(state["pending"]) == {99}
            assert state["active"] == {99}
            assert state["cache_boundaries"] == {99: 17}
            assert state["cache_salts"] == {99: "other-request"}
        else:
            assert consumed == list(range(10, 10 + count))
            closed.assert_called_once()
            assert model._prompt_cache.tokens == [1, 2, 3] + consumed
            assert model._prompt_cache.cache[0].tokens == model._prompt_cache.tokens
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["serial", "vision", "batch"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stop", ["", [""]])
async def test_family_stop_strings_fallback_for_empty_stop(
    monkeypatch, engine, stream, stop
):
    model, _, _, calls, generator, _ = make_model(
        monkeypatch, ["Hello E", "ND after", "unread"], engine, family_stop=["END"]
    )
    try:
        config = {"stream": stream, "max_tokens": 100, "stop": stop}
        if engine == "vision":
            result = model.generate({"prompt": "prompt"}, config)
            chunks = list(result) if stream else [result]
        else:
            result = await model.async_generate("prompt", config)
            chunks = [chunk async for chunk in result] if stream else [result]
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "Hello "
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        if engine == "batch":
            assert calls[0]["stop"] == ["END"]
            generator.remove.assert_called_once_with([7])
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["serial", "vision", "batch"])
@pytest.mark.parametrize("stream", [False, True])
async def test_family_stop_strings(monkeypatch, engine, stream):
    model, _, _, calls, generator, _ = make_model(
        monkeypatch, ["Hello E", "ND after", "unread"], engine, family_stop=["END"]
    )
    try:
        config = {"stream": stream, "max_tokens": 100}
        if engine == "vision":
            result = model.generate({"prompt": "prompt"}, config)
            chunks = list(result) if stream else [result]
        else:
            result = await model.async_generate("prompt", config)
            chunks = [chunk async for chunk in result] if stream else [result]
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "Hello "
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        if engine == "batch":
            assert calls[0]["stop"] == ["END"]
            generator.remove.assert_called_once_with([7])
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("matched", [False, True])
async def test_batch_stream_close_ends_request(monkeypatch, matched):
    parts = ["Hello END after", "unread"] if matched else ["Hello ", "END after"]
    model, _, _, _, generator, state = make_model(monkeypatch, parts, "batch")
    chunks = await model.async_generate("prompt", {"stream": True, "stop": "END"})
    try:
        assert (await anext(chunks))["choices"][0]["text"] == "Hello "
        if matched:
            # End native generation as soon as a match is seen, even if the
            # client pauses before reading the terminal chunk.
            generator.remove.assert_called_once_with([7])
        await chunks.aclose()
        generator.remove.assert_called_once_with([7])
        assert state["active"] == {99}
        assert set(state["queues"]) == {99}
    finally:
        await chunks.aclose()
        model.stop()


@pytest.mark.asyncio
async def test_batch_stop_matching_is_request_local(monkeypatch):
    parts = ["Hello E", "ND after", "unread"]
    model, _, _, _, generator, state = make_model(monkeypatch, parts, "batch")

    async def collect(stop):
        result = await model.async_generate(
            "prompt", {"stream": True, "stop": stop, "max_tokens": 100}
        )
        return [chunk async for chunk in result]

    try:
        stopped, uninterrupted = await asyncio.gather(collect("END"), collect("OTHER"))
        assert "".join(c["choices"][0]["text"] for c in stopped) == "Hello "
        assert "".join(c["choices"][0]["text"] for c in uninterrupted) == "".join(parts)
        assert stopped[-1]["usage"]["completion_tokens"] == 2
        assert uninterrupted[-1]["usage"]["completion_tokens"] == 3
        generator.remove.assert_called_once_with([7])
        assert state["active"] == {99}
        assert set(state["queues"]) == {99}
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["serial", "vision", "batch"])
@pytest.mark.parametrize(
    "parts,stop,expected",
    [
        (["<think>reason E"], "END", "reason E"),
        (["<think>reason</think>"], "</think>END", "reason"),
    ],
    ids=["reasoning-suffix", "reasoning-end-tag"],
)
async def test_chat_terminal_flush_parses_reasoning(
    monkeypatch, engine, parts, stop, expected
):
    model, _, _, _, _, _ = make_model(monkeypatch, parts, engine)
    model.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    if engine == "vision":
        model._prepare_chat_inputs = lambda messages, config: (
            {"prompt": "prompt"},
            [],
            {"enable_thinking": True},
            config,
        )
    messages = [{"role": "user", "content": "prompt"}]
    try:
        config = {"stop": stop, "max_tokens": 100}
        if engine == "vision":
            completion = model.chat(messages, dict(config))
            chunks = list(model.chat(messages, {**config, "stream": True}))
        else:
            completion = await model.async_chat(messages, dict(config))
            source = await model.async_chat(messages, {**config, "stream": True})
            chunks = [chunk async for chunk in source]
        message = completion["choices"][0]["message"]
        choices = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
        assert (
            "".join(
                choice["delta"].get("reasoning_content") or "" for choice in choices
            )
            == (message["reasoning_content"])
            == expected
        )
        assert (
            "".join(choice["delta"].get("content") or "" for choice in choices)
            == (message.get("content") or "")
            == ""
        )
        assert choices[-1]["finish_reason"] == "stop"
        assert chunks[-1]["usage"] == completion["usage"]
        assert completion["usage"]["completion_tokens"] == len(parts)
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "stop,expected,count",
    [(None, "Hello . after", 4), (".", "Hello ", 3)],
    ids=["ordinary-output", "period-stop"],
)
async def test_batch_slow_tokenizer_cleanup(monkeypatch, stream, stop, expected, count):
    from transformers import PreTrainedTokenizer

    parts = ["Hello", " ", ".", " after"]
    vocabulary = {
        character: index for index, character in enumerate(dict.fromkeys("prompt"))
    }
    vocabulary.update({part: 10 + index for index, part in enumerate(parts)})
    tokens = {index: token for token, index in vocabulary.items()}

    class SlowTokenizer(PreTrainedTokenizer):
        @property
        def vocab_size(self):
            return len(vocabulary)

        def get_vocab(self):
            return vocabulary.copy()

        def _tokenize(self, text):
            return list(text)

        def _convert_token_to_id(self, token):
            return vocabulary[token]

        def _convert_id_to_token(self, index):
            return tokens[index]

        def convert_tokens_to_string(self, tokens):
            return "".join(tokens)

    tokenizer = SlowTokenizer(clean_up_tokenization_spaces=True)
    assert not tokenizer.is_fast
    assert tokenizer.clean_up_tokenization_spaces
    assert tokenizer.decode([10, 11, 12, 13]) == "Hello. after"
    assert (
        tokenizer.decode([10, 11, 12, 13], clean_up_tokenization_spaces=False)
        == "Hello . after"
    )
    model, _, _, _, generator, state = make_model(monkeypatch, parts, "batch")
    monkeypatch.setattr(core.MLXBatchModel, "_tokenizer_ref", tokenizer)
    try:
        result = await model.async_generate(
            "prompt", {"stream": stream, "stop": stop, "max_tokens": 100}
        )
        chunks = [chunk async for chunk in result] if stream else [result]
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == expected
        assert chunks[-1]["usage"]["completion_tokens"] == count
        assert chunks[-1]["usage"]["prompt_tokens"] == 6
        assert chunks[-1]["usage"]["total_tokens"] == 6 + count
        assert chunks[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 2}
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        if stop:
            generator.remove.assert_called_once_with([7])
        else:
            generator.remove.assert_not_called()
        assert state["active"] == {99}
        assert set(state["queues"]) == set(state["pending"]) == {99}
    finally:
        model.stop()


def byte_fallback_tokenizer(parts):
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    vocabulary = {
        character: index for index, character in enumerate(dict.fromkeys("prompt"))
    }
    vocabulary.update({f"unused-{index}": index for index in range(5, 10)})
    vocabulary.update({part: 10 + index for index, part in enumerate(parts)})
    tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[], byte_fallback=True))
    tokenizer.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, clean_up_tokenization_spaces=False
    )


@pytest.mark.parametrize("skip_special_tokens", [False, True])
def test_batch_raw_tokenizer_without_decode_stream(monkeypatch, skip_special_tokens):
    from tokenizers import decoders

    parts = ["Hello ", "<0xE5>", "<0x81>", "<0x9C>", " after"]
    tokenizer = byte_fallback_tokenizer(parts).backend_tokenizer
    monkeypatch.delattr(decoders, "DecodeStream", raising=False)
    detokenizer = core._BatchDetokenizer(tokenizer, skip_special_tokens)
    text = "".join(detokenizer.append(token) for token in range(10, 15))
    assert text + detokenizer.finalize() == "Hello 停 after"
    assert detokenizer.finalize() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("stop", ["停", ["停"], "OTHER", None])
async def test_batch_byte_fallback_stop(monkeypatch, stream, fast, stop):
    parts = ["Hello ", "<0xE5>", "<0x81>", "<0x9C>", " after"]
    model, _, _, _, generator, state = make_model(monkeypatch, parts, "batch")
    tokenizer = byte_fallback_tokenizer(parts)
    monkeypatch.setattr(
        core.MLXBatchModel,
        "_tokenizer_ref",
        (
            tokenizer
            if fast
            else SimpleNamespace(encode=tokenizer.encode, decode=tokenizer.decode)
        ),
    )
    assert tokenizer.decode([10, 11, 12, 13, 14]) == "Hello 停 after"
    assert tokenizer.decode([11]) == "�"
    matched = stop in ("停", ["停"])
    count = 4 if matched else 5
    try:
        result = await model.async_generate(
            "prompt", {"stream": stream, "stop": stop, "max_tokens": 100}
        )
        chunks = [chunk async for chunk in result] if stream else [result]
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == (
            "Hello " if matched else "Hello 停 after"
        )
        assert chunks[-1]["usage"]["completion_tokens"] == count
        assert chunks[-1]["usage"]["prompt_tokens"] == 6
        assert chunks[-1]["usage"]["total_tokens"] == 6 + count
        assert chunks[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 2}
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        if matched:
            generator.remove.assert_called_once_with([7])
        else:
            generator.remove.assert_not_called()
        assert state["active"] == {99}
        assert set(state["queues"]) == set(state["pending"]) == {99}
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize(
    "parts,expected",
    [
        (["Hello ", "�", " after"], "Hello � after"),
        (["Hello ", "�"], "Hello �"),
        (["Hello ", "<0xE5>", "<0x81>"], "Hello ��"),
    ],
    ids=["literal-replacement", "literal-replacement-at-eof", "incomplete-at-eof"],
)
async def test_batch_byte_fallback_finalization(
    monkeypatch, stream, fast, parts, expected
):
    model, _, _, _, generator, _ = make_model(monkeypatch, parts, "batch")
    tokenizer = byte_fallback_tokenizer(parts)
    monkeypatch.setattr(
        core.MLXBatchModel,
        "_tokenizer_ref",
        (
            tokenizer
            if fast
            else SimpleNamespace(encode=tokenizer.encode, decode=tokenizer.decode)
        ),
    )
    try:
        result = await model.async_generate(
            "prompt", {"stream": stream, "max_tokens": 100, "stop": "END"}
        )
        chunks = [chunk async for chunk in result] if stream else [result]
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == expected
        assert chunks[-1]["usage"]["completion_tokens"] == len(parts)
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        if stream:
            assert chunks[-1]["choices"][0]["text"] == ""
        generator.remove.assert_not_called()
    finally:
        model.stop()


@pytest.mark.asyncio
async def test_batch_byte_fallback_detokenizer_is_request_local(monkeypatch):
    parts = ["Hello ", "<0xE5>", "<0x81>", "<0x9C>", " after"]
    model, _, _, _, generator, state = make_model(monkeypatch, parts, "batch")
    tokenizer = byte_fallback_tokenizer(parts)
    monkeypatch.setattr(core.MLXBatchModel, "_tokenizer_ref", tokenizer)
    stopped = await model.async_generate("prompt", {"stream": True, "stop": "停"})
    uninterrupted = await model.async_generate("prompt", {"stream": True})
    try:
        first, second = [], []
        # Pause after an incomplete byte on the first request, then interleave
        # both streams to expose any shared incremental decoding state.
        for _ in range(2):
            first.append(await anext(stopped))
        for _ in range(3):
            second.append(await anext(uninterrupted))
        first.extend([chunk async for chunk in stopped])
        second.extend([chunk async for chunk in uninterrupted])
        assert "".join(chunk["choices"][0]["text"] for chunk in first) == "Hello "
        assert (
            "".join(chunk["choices"][0]["text"] for chunk in second) == "Hello 停 after"
        )
        assert first[-1]["usage"]["completion_tokens"] == 4
        assert second[-1]["usage"]["completion_tokens"] == 5
        generator.remove.assert_called_once_with([7])
        assert state["active"] == {99}
        assert set(state["queues"]) == {99}
    finally:
        await stopped.aclose()
        await uninterrupted.aclose()
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["serial", "batch"])
@pytest.mark.parametrize("stream", [False, True])
async def test_request_stop_token_ids(monkeypatch, engine, stream):
    # Token 11 ("world ") is a request stop token: the continuous batching
    # path must stop on it like the serial path instead of running on.
    parts = ["Hello ", "world ", "more ", "unread"]
    model, _, _, _, generator, state = make_model(monkeypatch, parts, engine)
    config = {"stream": stream, "stop_token_ids": [11], "max_tokens": 100}
    try:
        result = await model.async_generate("prompt", config)
        if stream:
            chunks = [chunk async for chunk in result]
            text = "".join(c["choices"][0]["text"] for c in chunks if c["choices"])
            finish = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
            usage = chunks[-1]["usage"]
            assert finish[-1] == "stop"
        else:
            text = result["choices"][0]["text"]
            usage = result["usage"]
            assert result["choices"][0]["finish_reason"] == "stop"
        assert text == "Hello "
        assert usage["completion_tokens"] == 2
        if engine == "batch":
            generator.remove.assert_called_once_with([7])
            assert state["active"] == {99}
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_batch_request_repetition_penalty(monkeypatch, stream):
    mx = pytest.importorskip("mlx.core")
    model, _, _, _, _, _ = make_model(monkeypatch, ["Hello ", "world"], "batch")
    original = model._batch_model._insert_request
    inserted = []

    def insert(*args, **kwargs):
        inserted.append(kwargs)
        return original(*args, **kwargs)

    model._batch_model._insert_request = insert
    try:
        for config in (
            {"repetition_penalty": 2.0, "repetition_context_size": 4},
            {},
        ):
            result = await model.async_generate(
                "prompt", {"stream": stream, "max_tokens": 100, **config}
            )
            if stream:
                [chunk async for chunk in result]
        with_penalty, without_penalty = inserted
        assert "logits_processors" not in without_penalty
        (processor,) = with_penalty["logits_processors"]
        logits = mx.array([[1.0, 1.0, -1.0]])
        penalized = processor(mx.array([0, 2]), logits).tolist()[0]
        assert penalized == [0.5, 1.0, -2.0]
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["serial", "batch", "vision"])
@pytest.mark.parametrize("stream", [False, True])
async def test_presence_and_frequency_penalty(monkeypatch, engine, stream):
    calls = []
    sample_utils = ModuleType("mlx_lm.sample_utils")
    sample_utils.make_sampler = lambda **kwargs: None
    sample_utils.make_logits_processors = lambda **kwargs: calls.append(kwargs) or []
    generate = ModuleType("mlx_lm.generate")
    for module in (ModuleType("mlx_lm"), sample_utils, generate):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", ModuleType("mlx_lm.utils"))
    model, _, _, _, _, _ = make_model(monkeypatch, ["Hello"], engine)
    source = model._generate_stream_inner
    if engine == "serial":
        del model._generate_stream_inner
        model._cleanup_memory = lambda: None
        generate.stream_generate = lambda *args, **kwargs: source(**kwargs)
    elif engine == "vision":
        # mlx-vlm takes the penalties themselves.
        model._generate_stream_inner = lambda **kwargs: (
            calls.append(kwargs) or source(**kwargs)
        )
    penalties = {"presence_penalty": 0.5, "frequency_penalty": 1.5}
    try:
        for config in (penalties, {}):
            result = await model.async_generate(
                "prompt", {"stream": stream, "max_tokens": 1, **config}
            )
            if stream:
                [chunk async for chunk in result]
    finally:
        model.stop()

    assert {name: calls[0][name] for name in penalties} == penalties
    for call in calls[1:]:
        assert not any(call.get(name) for name in penalties)


@pytest.mark.parametrize("new_api", [True, False])
def test_batch_insert_passes_request_logits_processors(monkeypatch, new_api):
    monkeypatch.setattr(
        core.MLXBatchModel, "_is_new_mlx_lm", staticmethod(lambda: new_api)
    )
    batch = object.__new__(core.MLXBatchModel)
    batch._prompt_cache = None
    generator = SimpleNamespace(insert=Mock(return_value=[5]))
    processor = object()

    batch._insert_request(generator, [1, 2, 3], 8, None, logits_processors=[processor])
    assert generator.insert.call_args.kwargs["logits_processors"] == [[processor]]

    generator.insert.reset_mock()
    batch._insert_request(generator, [1, 2, 3], 8, None)
    assert "logits_processors" not in generator.insert.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("context_size", [0, None])
async def test_batch_repetition_context_size_matches_serial(monkeypatch, context_size):
    # Token 0 sits outside the last 20 positions: an explicit size of 0 means
    # the whole history on the serial path (tokens[-0:]), and only a missing
    # size falls back to mlx-lm's default window of 20.
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.sample_utils import make_logits_processors

    model, _, _, _, _, _ = make_model(monkeypatch, ["Hello "], "batch")
    original = model._batch_model._insert_request
    inserted = []

    def insert(*args, **kwargs):
        inserted.append(kwargs)
        return original(*args, **kwargs)

    model._batch_model._insert_request = insert
    config = {"repetition_penalty": 2.0, "repetition_context_size": context_size}
    try:
        await model.async_generate("prompt", {"max_tokens": 100, **config})
    finally:
        model.stop()
    (batch_processor,) = inserted[0]["logits_processors"]
    (serial_processor,) = make_logits_processors(
        repetition_penalty=2.0,
        repetition_context_size=20 if context_size is None else context_size,
    )
    history = mx.array([0] + [1] * 20)
    batch = batch_processor(history, mx.array([[1.0, 1.0]])).tolist()
    serial = serial_processor(history, mx.array([[1.0, 1.0]])).tolist()
    assert batch == serial
    assert batch == ([[0.5, 0.5]] if context_size == 0 else [[1.0, 0.5]])


def test_batch_generator_reuse_keeps_request_penalty(monkeypatch):
    # On mlx-lm < 0.32, draining a request without processors left a stale
    # empty processor slot in the shared generation batch, so a penalized
    # request inserted later on the same generator lost its penalty after
    # the first decode step.
    mx = pytest.importorskip("mlx.core")
    llama = pytest.importorskip("mlx_lm.models.llama")
    from mlx_lm.sample_utils import make_logits_processors

    mx.random.seed(42)
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=32,
    )
    tiny = llama.Model(args)
    mx.eval(tiny.parameters())
    monkeypatch.setattr(core.MLXBatchModel, "_model_ref", tiny)
    monkeypatch.setattr(core.MLXBatchModel, "_stop_tokens", set())
    batch = object.__new__(core.MLXBatchModel)
    batch._prompt_cache = None

    def run(generator, logits_processors):
        uid, _, _ = batch._insert_request(
            generator, [1, 2, 3], 5, None, logits_processors=logits_processors
        )
        tokens = []
        while True:
            for response in generator.next()[1]:
                if response.uid == uid:
                    tokens.append(response.token)
                    if response.finish_reason is not None:
                        return tokens

    def penalty():
        return make_logits_processors(repetition_penalty=2.0)

    def new_generator():
        monkeypatch.setattr(core.MLXBatchModel, "_batch_generators", {})
        return batch._get_or_create_generator(0.0, 1.0, 0)["generator"]

    expected = run(new_generator(), penalty())
    reused = new_generator()
    run(reused, None)
    assert run(reused, penalty()) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["serial", "batch"])
@pytest.mark.parametrize("stream", [False, True])
async def test_prefill_cancellation_and_initial_cached_usage(
    monkeypatch, engine, stream
):
    model, consumed, closed, calls, _, _ = make_model(monkeypatch, ["a", "b"], engine)
    assert model.prefill_metrics() is not None
    model._init_prefill({"prefill_admission": {"long_tokens": 2, "max_long": 1}})

    async def run():
        result = await model.async_generate("prompt", {"stream": stream}, "request")
        if stream:
            async with aclosing(result):
                await anext(result)
                assert model.prefill_metrics()["pending_prefill_tokens"] == 0

    try:
        async with model._admit_prefill("running", 3, None):
            task = asyncio.create_task(run())
            async with asyncio.timeout(2):
                while not model.prefill_metrics()["waiting_long_prefills"]:
                    await asyncio.sleep(0)
            assert model.prefill_metrics()["waiting_long_prefills"] == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert model.prefill_metrics()["pending_prefill_tokens"] == 3
            assert not calls and not consumed
        await run()
        assert model.prefill_metrics()["long_prefill_reclassified_short"] == 1
        assert model.prefill_metrics()["pending_prefill_tokens"] == 0
        if engine == "serial":
            closed.assert_called_once()
    finally:
        model.stop()


def test_prefill_checkpoint_probe_respects_expiry_without_renewing(monkeypatch):
    from .. import prompt_cache

    clock = SimpleNamespace(monotonic=lambda: 1)
    monkeypatch.setattr(prompt_cache, "time", clock)
    cache = prompt_cache.TimedPromptCache()
    assert cache.store([1, 2], [], 5)
    assert cache.store([9], [], 10)
    clock.monotonic = lambda: 4
    assert cache.resident_prefix([1, 2, 3], [2]) == 2
    assert cache.resident_prefix([1, 2, 3], [1, 2]) == 0
    assert list(cache.entries) == [(1, 2), (9,)]
    clock.monotonic = lambda: 7
    assert cache.resident_prefix([1, 2, 3], [2]) == 0
    assert list(cache.entries) == [(1, 2), (9,)]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
async def test_serial_prefill_admits_only_reusable_prefix(monkeypatch, explicit):
    from ..prompt_cache import TimedPromptCache

    model, *_ = make_model(monkeypatch, ["a"], "serial")
    del model._prepare_inputs  # Use the same cache lookup as real generation.
    model._init_prefill({"prefill_admission": {"long_tokens": 2, "max_long": 1}})
    config = {"cache_salt": "a"}
    scope = core.cache_scope("a")
    if explicit:
        config["_mlx_cache_boundaries"] = [(2, 300)]
        model._explicit_cache_key = (id(model._model), None, scope)
        model._explicit_cache = TimedPromptCache()
        assert model._explicit_cache.store([1, 2], [], 300)
    else:
        model._prompt_cache.model_key = (model.model_path, None, scope)
        model._prompt_cache.tokens = [1, 2]
        for option in (
            {"_mlx_thinking_budget": 0},
            {"response_format": {"type": "json_object"}},
        ):
            assert model._fallback_resident_prefix([1, 2, 3], {**config, **option}) == 0
    assert (
        model._fallback_resident_prefix([1, 2, 3], dict(config, lora_name="other")) == 0
    )
    model._fallback_active = True
    assert model._fallback_resident_prefix([1, 2, 3], config) == 0
    model._fallback_active = False

    try:
        async with model._admit_prefill("busy", 3, "b"):
            cold = asyncio.create_task(
                model.async_generate("prompt", dict(config, cache_salt="b"), "cold")
            )
            async with asyncio.timeout(2):
                while not model.prefill_metrics()["waiting_long_prefills"]:
                    await asyncio.sleep(0)
            assert model.prefill_metrics()["waiting_long_prefills"] == 1
            try:
                warm = await asyncio.wait_for(
                    model.async_generate("prompt", config, "warm"), 2
                )
                assert warm["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
                assert not cold.done()
                assert model.prefill_metrics()["waiting_long_prefills"] == 1
            finally:
                cold.cancel()
                await asyncio.gather(cold, return_exceptions=True)
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["batch", "serial", "checkpoint"])
async def test_prefill_tokenizes_full_prompt_once_off_loop(monkeypatch, path):
    import threading

    model, *_ = make_model(monkeypatch, ["a"], "batch" if path == "batch" else "serial")
    model._init_prefill({"prefill_admission": {"long_tokens": 2}})
    owner = threading.get_ident()
    encoded = []

    def encode(text):
        encoded.append((text, threading.get_ident()))
        return list(text.encode())

    model._tokenizer.encode = encode
    model.reasoning_parser = None
    config = {"max_tokens": 1}
    if path != "batch":
        del model._prepare_inputs
        model._prompt_cache.model_key = (model.model_path, None)
        model._prompt_cache.tokens = [97, 98]
    try:
        if path == "checkpoint":
            from ..prompt_cache import TimedPromptCache

            model._explicit_cache_key = (id(model._model), None)
            model._explicit_cache = TimedPromptCache()
            assert model._explicit_cache.store([97, 98], [], 300)
            config["_anthropic_cache_control"] = {
                "messages": [{"role": "user", "content": "ab"}],
                "ttl": 300,
            }
            result = await model.async_chat(
                [{"role": "user", "content": "abc"}], config
            )
        else:
            result = await model.async_generate("abc", config)
        assert result["usage"]["prompt_tokens"] == 3
        assert [text for text, _ in encoded].count("abc") == 1
        assert all(thread != owner for _, thread in encoded)
        if path == "checkpoint":
            assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
            assert "ab" in [text for text, _ in encoded]
    finally:
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [1, 2, 4])
async def test_batch_prefill_reserves_short_slot(monkeypatch, size):
    import sys

    from .....core.exceptions import RequestQueueFullError

    model, *_ = make_model(monkeypatch, ["a"], "serial")
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.utils",
        SimpleNamespace(load_config=lambda path: {"max_position_embeddings": 1024}),
    )
    monkeypatch.setattr(core, "MLXBatchModel", Mock())
    model._model_config["batch_size"] = size
    model.wait_for_load()
    limit = max(1, size - 1)
    assert model._prefill._actor_limit == limit
    async with model._admit_prefill("first", 30000, None):

        async def long_request(i):
            async with model._admit_prefill(str(i), 30000, None):
                pass

        queued = [asyncio.create_task(long_request(i)) for i in range(1, limit)]
        try:
            await asyncio.sleep(0)
            assert model.prefill_metrics()["waiting_long_prefills"] == limit - 1
            with pytest.raises(RequestQueueFullError, match="queue full"):
                await asyncio.wait_for(long_request(limit), 1)
            async with model._admit_prefill("short", 2, None):
                pass
        finally:
            for task in queued:
                task.cancel()
            await asyncio.gather(*queued, return_exceptions=True)
