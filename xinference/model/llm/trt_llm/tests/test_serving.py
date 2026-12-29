# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""TRT request preparation without an engine install."""

import asyncio
import threading
from contextvars import ContextVar
from unittest.mock import Mock

import pytest

from .....core.replica_load import EngineLoad
from .. import preparation
from . import test_core

model = test_core.model
pytestmark = pytest.mark.asyncio


async def test_long_prompt_does_not_block_short_requests(model, monkeypatch):
    loop = asyncio.get_running_loop()
    actor = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    context = ContextVar("request")
    long_prompt = "长" * preparation.OFFLOAD_CHARS
    seen = []

    def encode(prompt, add_special_tokens):
        assert not add_special_tokens
        if prompt == long_prompt:
            assert threading.get_ident() != actor
            assert context.get() == "long"
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
        else:
            assert threading.get_ident() == actor
        return [1, 2]

    native = model._engine.generate_async

    def submit(*args, **kwargs):
        seen.append(threading.get_ident())
        return native(*args, **kwargs)

    monkeypatch.setattr(model._tokenizer, "encode", encode)
    monkeypatch.setattr(model._engine, "generate_async", submit)
    model.enable_engine_load_reporting()
    token = context.set("long")
    task = asyncio.create_task(model.async_generate(long_prompt, request_id="long"))
    context.reset(token)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert model.get_engine_load() == EngineLoad(running=1)
        with pytest.raises(ValueError, match="already active"):
            await model.async_generate("hi", request_id="long")
        await model.async_generate("hi", request_id="short")
        assert seen == [actor]
        assert model.prefill_metrics()["pending_prefill_tokens"] == 0
    finally:
        release.set()
        await task
    assert seen == [actor, actor]
    assert model.get_engine_load() == EngineLoad()


@pytest.mark.parametrize("cancel", ["active", "waiting"])
async def test_cancel_prompt_work_never_submits_late(model, monkeypatch, cancel):
    loop = asyncio.get_running_loop()
    ready = asyncio.Queue()
    release = threading.Event()
    prompt = "x" * preparation.OFFLOAD_CHARS

    def encode(text, **kwargs):
        loop.call_soon_threadsafe(ready.put_nowait, text[-1])
        assert release.wait(5)
        return [1, 2]

    monkeypatch.setattr(model._tokenizer, "encode", encode)
    n = preparation._WORKERS
    tasks = [
        asyncio.create_task(model.async_generate(prompt + str(i), request_id=str(i)))
        for i in range(n + 1)
    ]
    try:
        for _ in range(n):
            await asyncio.wait_for(ready.get(), 2)
        victim = 0 if cancel == "active" else n
        assert await model.abort_request(str(victim)) == "DONE"
        with pytest.raises(asyncio.CancelledError):
            await tasks[victim]
        assert not model._engine.requests and ready.empty()
        assert await model.abort_request(str(victim)) == "NO_OP"
    finally:
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    assert sum(isinstance(x, dict) for x in results) == n
    assert len(model._engine.requests) == n
    assert ready.qsize() == int(cancel == "active")
    assert not model._prompts.pending and not model._requests


@pytest.mark.parametrize("many", [False, True])
async def test_large_chat_template_runs_off_loop_and_keeps_context(model, many):
    actor = threading.get_ident()
    size = 1 if many else preparation.OFFLOAD_CHARS
    parts = [{"type": "text", "text": "z" * size}]
    messages = [{"role": "user", "content": parts}] * (
        preparation.OFFLOAD_MESSAGES if many else 1
    )
    seen = []

    def render(turns, **kwargs):
        seen.append((threading.get_ident(), turns[0]["content"], kwargs))
        return "hi"

    model._tokenizer.apply_chat_template = render
    result = await model.async_chat(
        messages, {"chat_template_kwargs": {"enable_thinking": True}}
    )
    assert result["choices"][0]["message"]["content"] == "abc"
    assert seen[0][0] != actor and seen[0][1] == "z" * size
    assert seen[0][2]["enable_thinking"] is True
    assert messages[0]["content"] is parts


async def test_preprocessing_rejects_invalid_input_and_recovers(model):
    prompt = "x" * preparation.OFFLOAD_CHARS
    encode = model._tokenizer.encode = Mock(side_effect=ValueError("bad input"))
    with pytest.raises(ValueError, match="max_tokens"):
        await model.async_generate(prompt, {"max_tokens": 0})
    encode.assert_not_called()
    with pytest.raises(ValueError, match="bad input"):
        await model.async_generate(prompt, request_id="retry")
    assert not model._prompts.pending and not model._engine.requests
    encode.side_effect = None
    encode.return_value = [2]
    await model.async_generate(prompt, request_id="retry")
    assert len(model._engine.requests) == 1


async def test_stop_drains_encoding_without_submitting_to_replacement(model):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    prompts = model._prompts

    def encode(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return [1]

    model._tokenizer.encode = encode
    old = model._engine
    task = asyncio.create_task(
        model.async_generate("x" * preparation.OFFLOAD_CHARS, request_id="old")
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        stopping = asyncio.create_task(asyncio.to_thread(model.stop))
        async with asyncio.timeout(2):
            while not prompts._closed:
                await asyncio.sleep(0)
    finally:
        release.set()
    await stopping
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not old.requests and not prompts.pending
    model.load()
    await model.async_generate("ok", request_id="old")
    assert len(model._engine.requests) == 1


async def test_lazy_stream_cannot_use_replaced_engine(model):
    stream = await model.async_generate("hi", {"stream": True})
    model.stop()
    model.load()
    with pytest.raises(RuntimeError, match="changed"):
        await anext(stream)
    assert not model._engine.requests


async def test_late_stream_close_preserves_reused_id_after_reload(model):
    stream = await model.async_generate("old", {"stream": True}, "same")
    await anext(stream)
    old = model._requests["same"]
    model.stop()
    old.abort = Mock()
    model.load()
    replacement = await model.async_generate("new", {"stream": True}, "same")
    await anext(replacement)
    current = model._requests["same"]
    try:
        await stream.aclose()
        assert model._requests["same"] is current
        old.abort.assert_not_called()
        assert await model.abort_request("same") == "DONE"
        assert current.aborted
    finally:
        await replacement.aclose()


async def test_native_stop_ids_are_private_to_each_request(model):
    custom = [5]
    for config, original in (
        ({}, model.model_family.stop_token_ids),
        ({"stop_token_ids": custom}, custom),
    ):
        await model.async_generate("hi", config)
        model._engine.params.stop_token_ids.append(7)
        assert 7 not in original


async def test_ordinary_xavier_does_not_build_unused_session_keys(model):
    # A session-less request should not even need the contract to submit.
    model._xavier_cache_config = {"uid": "cache"}
    await model.async_generate("hi")
    assert len(model._engine.requests) == 1
