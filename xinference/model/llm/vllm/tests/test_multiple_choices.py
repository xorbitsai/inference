# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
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
    [_sample(1, "Hello world!", "stop")],
]
MERGED_OUT_OF_ORDER = [
    [_sample(1, "Hello"), _sample(0, "Hi")],
    [_sample(1, "Hello world"), _sample(0, "Hi there", "stop")],
    [_sample(1, "Hello world!", "stop")],
]
EXPECTED = {0: "Hi there", 1: "Hello world!"}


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
    assert [c["finish_reason"] for c in completion["choices"]] == ["stop", "stop"]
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
    usage = None
    async for chunk in await model.async_generate("prompt", config):
        for choice in chunk["choices"]:
            texts[choice["index"]] = texts.get(choice["index"], "") + choice["text"]
        usage = chunk.get("usage") or usage
    assert texts == EXPECTED
    assert usage["completion_tokens"] == 20

    texts = {}
    stream = await _model(monkeypatch, steps).async_generate("prompt", config)
    async for chunk in ChatModelMixin._async_to_chat_completion_chunks(stream):
        for choice in chunk["choices"]:
            content = choice["delta"].get("content") or ""
            texts[choice["index"]] = texts.get(choice["index"], "") + content
    assert texts == EXPECTED
