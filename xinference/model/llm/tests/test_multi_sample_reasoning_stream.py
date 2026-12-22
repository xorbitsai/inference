# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import pytest

from ..reasoning_parser import ReasoningParser
from ..utils import ChatModelMixin


def _choice(chat, index, text, finish_reason=None):
    if chat:
        return {
            "index": index,
            "delta": {"content": text},
            "finish_reason": finish_reason,
        }
    return {
        "index": index,
        "text": text,
        "logprobs": None,
        "finish_reason": finish_reason,
    }


def _chunk(spec, chat=False):
    """A tuple is one choice; a list of tuples is one chunk that carries
    several samples, as vLLM sends when it merges them into one update.
    With ``chat`` the chunk is a native chat chunk with deltas."""
    parts = spec if isinstance(spec, list) else [spec]
    return {
        "id": "cmpl",
        "model": "m",
        "created": 0,
        "object": "chat.completion.chunk" if chat else "text_completion",
        "choices": [_choice(chat, *part) for part in parts],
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

# With automatic start-tag insertion: one chunk carries both samples' whole
# reasoning, then the samples continue in chunks of their own.
MERGED_CHUNKS = [
    [(0, "<think>plan A</think>"), (1, "<think>plan B</think>")],
    (1, "answer B"),
    (0, "answer A"),
    [(0, "", "stop"), (1, "", "stop")],
]

MERGED_EXPECTED = {
    0: {"reasoning": "plan A", "content": "answer A"},
    1: {"reasoning": "plan B", "content": "answer B"},
}

# With automatic start-tag insertion: one merged chunk starts both samples
# without a start tag, one of them after held-back whitespace.
MERGED_INSERT_CHUNKS = [
    (1, "  "),
    [(0, "plan A"), (1, "plan B")],
    [(0, "</think>answer A"), (1, "</think>answer B")],
    [(0, "", "stop"), (1, "", "stop")],
]

MERGED_INSERT_EXPECTED = {
    0: {"reasoning": "\nplan A", "content": "answer A"},
    1: {"reasoning": "\n  plan B", "content": "answer B"},
}

CASES = [
    pytest.param(False, CHUNKS, EXPECTED, id="interleaved"),
    pytest.param(
        False,
        [
            (0, "<think>plan A</thin"),
            (1, "plan B and more</"),
            (0, "k>answer A"),
            (1, "think>answer B"),
            [(0, "", "stop"), (1, "", "stop")],
        ],
        EXPECTED,
        id="split-end-tag",
    ),
    pytest.param(
        False,
        [(0, "<think>value </thin"), (0, "", "length")],
        {0: {"reasoning": "value </thin", "content": ""}},
        id="truncated-marker",
    ),
    pytest.param(
        False,
        [(0, "<think>3 <"), (0, " 4</th"), (0, "ink>answer <", "stop")],
        {0: {"reasoning": "3 < 4", "content": "answer <"}},
        id="end-tag-in-finish-chunk",
    ),
    pytest.param(True, AUTO_INSERT_CHUNKS, AUTO_INSERT_EXPECTED, id="auto-start-tag"),
    pytest.param(True, MERGED_CHUNKS, MERGED_EXPECTED, id="merged-then-single"),
    pytest.param(
        True, MERGED_INSERT_CHUNKS, MERGED_INSERT_EXPECTED, id="merged-start-tags"
    ),
]


def _parser(auto_insert_start_tag):
    return ReasoningParser(True, "<think>", "</think>", True, auto_insert_start_tag)


@pytest.mark.parametrize("chat", [False, True], ids=["text", "chat"])
@pytest.mark.parametrize("auto_insert, chunks, expected", CASES)
def test_sync_stream_parses_reasoning_per_sample(auto_insert, chunks, expected, chat):
    chat_chunks = ChatModelMixin._to_chat_completion_chunks(
        iter([_chunk(c, chat) for c in chunks]), _parser(auto_insert)
    )
    assert _split(chat_chunks) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True], ids=["text", "chat"])
@pytest.mark.parametrize("auto_insert, chunks, expected", CASES)
async def test_async_stream_parses_reasoning_per_sample(
    auto_insert, chunks, expected, chat
):
    async def stream():
        for c in chunks:
            yield _chunk(c, chat)

    chat_chunks = [
        c
        async for c in ChatModelMixin._async_to_chat_completion_chunks(
            stream(), _parser(auto_insert)
        )
    ]
    assert _split(chat_chunks) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True], ids=["text", "chat"])
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_empty_stop_flushes_only_unfinished_samples(chat, mode):
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    chunks = [
        _chunk([(0, "<think>value </thin"), (1, "<think>other </th")], chat),
        _chunk((1, "", "length"), chat),
        {"choices": [], "usage": usage},
        {"choices": []},
    ]

    async def stream():
        for chunk in chunks:
            yield chunk

    if mode == "sync":
        results = list(
            ChatModelMixin._to_chat_completion_chunks(iter(chunks), _parser(False))
        )
    else:
        results = [
            chunk
            async for chunk in ChatModelMixin._async_to_chat_completion_chunks(
                stream(), _parser(False)
            )
        ]

    assert _split(results) == {
        0: {"reasoning": "value </thin", "content": ""},
        1: {"reasoning": "other </th", "content": ""},
    }
    assert results[2]["choices"] == []
    assert results[2]["usage"] == usage
    assert results[3]["id"] == results[0]["id"]
    assert results[3]["choices"][0]["delta"]["reasoning_content"] == "</thin"
    assert results[3]["choices"][0]["finish_reason"] is None
    assert results[4]["choices"][0]["finish_reason"] == "stop"
