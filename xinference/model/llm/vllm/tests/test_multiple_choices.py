# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import copy
import sys
from types import SimpleNamespace

import pytest
from packaging.version import Version

from ...utils import ChatModelMixin
from .. import core


def _sample(index, text, finish_reason=None):
    return SimpleNamespace(
        text=text,
        token_ids=list(range(len(text))),
        index=index,
        logprobs=None,
        finish_reason=finish_reason,
        stop_reason=None,
    )


# With n > 1, vLLM V1 returns each sample in its own RequestOutput, or merges
# the samples produced since the last read in arrival order. A sample that
# finished is not sent again.
ONE_SAMPLE_PER_OUTPUT = [
    [_sample(0, "Hi")],
    [_sample(1, "Hello")],
    [_sample(0, "Hi there", "stop")],
    [_sample(1, "Hello world")],
    [_sample(1, "Hello world!", "length")],
]
MERGED_OUT_OF_ORDER = [
    [_sample(1, "Hello"), _sample(0, "Hi")],
    [_sample(1, "Hello world"), _sample(0, "Hi there", "stop")],
    [_sample(1, "Hello world!", "length")],
]
EXPECTED = {0: "Hi there", 1: "Hello world!"}
# Every sample ends exactly once, with its own reason.
EXPECTED_TERMINAL = [(0, "stop"), (1, "length")]


def _model(monkeypatch, steps):
    class SamplingParams:
        def __init__(self, n=1, max_tokens=2):
            self.n = n
            self.max_tokens = max_tokens

    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(SamplingParams=SamplingParams),
    )
    monkeypatch.setattr(core, "VLLM_INSTALLED", False)
    monkeypatch.setattr(core, "VLLM_VERSION", Version("0.21.0"))
    model = object.__new__(core.VLLMModel)
    model.model_uid = "test"
    model.model_family = SimpleNamespace(
        model_name="test", model_family=None, has_architecture=lambda _: False
    )
    model._nixl_config = model._xavier_config = None
    model._active_request_ids = set()
    model.reasoning_parser = None

    async def generate(*args, **kwargs):
        for position, outputs in enumerate(steps):
            yield SimpleNamespace(
                prompt_token_ids=[1, 2, 3],
                outputs=outputs,
                finished=position == len(steps) - 1,
            )

    model._engine = SimpleNamespace(generate=generate)
    model.async_generate = core.VLLMModel.async_generate.__wrapped__.__get__(model)
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [ONE_SAMPLE_PER_OUTPUT, MERGED_OUT_OF_ORDER])
async def test_completion_returns_every_sample(monkeypatch, steps):
    model = _model(monkeypatch, steps)

    completion = await model.async_generate("prompt", {"n": 2, "max_tokens": 16})

    assert {c["index"]: c["text"] for c in completion["choices"]} == EXPECTED
    assert [c["finish_reason"] for c in completion["choices"]] == ["stop", "length"]
    assert completion["usage"]["completion_tokens"] == 20


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [ONE_SAMPLE_PER_OUTPUT, MERGED_OUT_OF_ORDER])
async def test_stream_keeps_samples_apart(monkeypatch, steps):
    model = _model(monkeypatch, steps)
    config = {
        "n": 2,
        "max_tokens": 16,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    texts: dict = {}
    terminal = []
    usage = None
    async for chunk in await model.async_generate("prompt", config):
        for choice in chunk["choices"]:
            texts[choice["index"]] = texts.get(choice["index"], "") + choice["text"]
            if choice["finish_reason"] is not None:
                terminal.append((choice["index"], choice["finish_reason"]))
        usage = chunk.get("usage") or usage
    assert texts == EXPECTED
    assert terminal == EXPECTED_TERMINAL
    assert usage["completion_tokens"] == 20

    raw_chunks = [
        chunk
        async for chunk in await _model(monkeypatch, steps).async_generate(
            "prompt", config
        )
    ]

    async def replay():
        for chunk in copy.deepcopy(raw_chunks):
            yield chunk

    _check_chat_chunks(
        [c async for c in ChatModelMixin._async_to_chat_completion_chunks(replay())]
    )
    _check_chat_chunks(
        list(ChatModelMixin._to_chat_completion_chunks(iter(copy.deepcopy(raw_chunks))))
    )


def _check_chat_chunks(chunks):
    texts: dict = {}
    terminal = []
    roles: dict = {}
    for chunk in chunks:
        for choice in chunk["choices"]:
            index = choice["index"]
            content = choice["delta"].get("content") or ""
            texts[index] = texts.get(index, "") + content
            # The role is on the first delta of each choice, and only there.
            roles.setdefault(index, []).append(choice["delta"].get("role"))
            if choice["finish_reason"] is not None:
                terminal.append((index, choice["finish_reason"]))
    assert texts == EXPECTED
    assert terminal == EXPECTED_TERMINAL
    assert sorted(roles) == [0, 1]
    for index_roles in roles.values():
        assert index_roles[0] == "assistant"
        assert set(index_roles[1:]) <= {None}
