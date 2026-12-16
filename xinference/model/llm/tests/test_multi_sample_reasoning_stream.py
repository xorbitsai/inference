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

# With automatic start-tag insertion: sample 1 starts first, with whitespace
# and no start tag, before sample 0 sends its own start tag.
AUTO_INSERT_CHUNKS = [
    (1, "  "),
    (1, "plan B"),
    (0, "<think>"),
    (0, "plan A"),
    (0, "</think>"),
    (0, "answer A"),
    (1, "</think>"),
    (1, "answer B"),
    (0, "", "stop"),
    (1, "", "stop"),
]

AUTO_INSERT_EXPECTED = {
    0: {"reasoning": "plan A", "content": "answer A"},
    1: {"reasoning": "\n  plan B", "content": "answer B"},
}

CASES = [
    pytest.param(False, CHUNKS, EXPECTED, id="interleaved"),
    pytest.param(True, AUTO_INSERT_CHUNKS, AUTO_INSERT_EXPECTED, id="auto-start-tag"),
]


def _parser(auto_insert_start_tag):
    return ReasoningParser(True, "<think>", "</think>", True, auto_insert_start_tag)


@pytest.mark.parametrize("auto_insert, chunks, expected", CASES)
def test_sync_stream_parses_reasoning_per_sample(auto_insert, chunks, expected):
    chat_chunks = ChatModelMixin._to_chat_completion_chunks(
        iter([_chunk(*c) for c in chunks]), _parser(auto_insert)
    )
    assert _split(chat_chunks) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_insert, chunks, expected", CASES)
async def test_async_stream_parses_reasoning_per_sample(auto_insert, chunks, expected):
    async def stream():
        for c in chunks:
            yield _chunk(*c)

    chat_chunks = [
        c
        async for c in ChatModelMixin._async_to_chat_completion_chunks(
            stream(), _parser(auto_insert)
        )
    ]
    assert _split(chat_chunks) == expected
