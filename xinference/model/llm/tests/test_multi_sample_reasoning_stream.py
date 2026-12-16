# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import pytest

from ..reasoning_parser import ReasoningParser
from ..utils import ChatModelMixin


def _chunk(index, text, finish_reason=None):
    return {
        "id": "cmpl",
        "model": "m",
        "created": 0,
        "object": "text_completion",
        "choices": [
            {
                "index": index,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }


# Two samples of one request, interleaved as an engine streams them with n=2.
# Sample 0 finishes reasoning while sample 1 is still reasoning.
CHUNKS = [
    (0, "<think>"),
    (1, "<think>"),
    (0, "plan A"),
    (1, "plan B"),
    (0, "</think>"),
    (0, "answer A"),
    (1, " and more"),
    (1, "</think>"),
    (1, "answer B"),
    (0, "", "stop"),
    (1, "", "stop"),
]


def _split(chat_chunks):
    out = {}
    for chunk in chat_chunks:
        for choice in chunk["choices"]:
            sample = out.setdefault(choice["index"], {"reasoning": "", "content": ""})
            sample["reasoning"] += choice["delta"].get("reasoning_content") or ""
            sample["content"] += choice["delta"].get("content") or ""
    return out


EXPECTED = {
    0: {"reasoning": "plan A", "content": "answer A"},
    1: {"reasoning": "plan B and more", "content": "answer B"},
}


def _parser():
    return ReasoningParser(True, "<think>", "</think>", True, False)


def test_sync_stream_parses_reasoning_per_sample():
    chunks = iter([_chunk(*c) for c in CHUNKS])
    chat_chunks = ChatModelMixin._to_chat_completion_chunks(chunks, _parser())
    assert _split(chat_chunks) == EXPECTED


@pytest.mark.asyncio
async def test_async_stream_parses_reasoning_per_sample():
    async def chunks():
        for c in CHUNKS:
            yield _chunk(*c)

    chat_chunks = [
        c
        async for c in ChatModelMixin._async_to_chat_completion_chunks(
            chunks(), _parser()
        )
    ]
    assert _split(chat_chunks) == EXPECTED
