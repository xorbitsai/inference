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
import re

import pytest

from ..harmony import HarmonyStreamParser, async_stream_harmony_chat_completion


def _logprobs(tokens):
    return {
        "content": [
            {
                "token": token,
                "bytes": list(token.encode("utf-8")),
                "logprob": -0.1 * (i + 1),
                "top_logprobs": [],
            }
            for i, token in enumerate(tokens)
        ]
    }


@pytest.mark.parametrize("prefix", ["", "analysis\n"])
def test_structured_json_keeps_analysis_at_every_chunk_boundary(prefix):
    value = '{"answer":"analysis complete"}'
    text = prefix + value
    for cut in range(len(prefix) + 1, len(text)):
        parser = HarmonyStreamParser(structured_output=True)
        segments = parser.feed(text[:cut]) + parser.feed(text[cut:]) + parser.flush()
        content = "".join(s["content"] for s in segments if s["channel"] == "final")
        assert content == value


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("expose_reasoning", [False, True])
@pytest.mark.parametrize("group_size", [1, 3, 100])
@pytest.mark.parametrize("ending", ["stop", "usage", "eof"])
@pytest.mark.parametrize(
    "final_tokens,closing",
    [
        (["39", "1", " ", "<"], []),
        (["你好", " <"], []),
        (["39", "1"], ["<|return|>"]),
    ],
)
async def test_harmony_logprobs_only_include_final_tokens(
    stream, expose_reasoning, group_size, ending, final_tokens, closing
):
    tokens = (
        [
            "<|chan",
            "nel|>",
            "analysis",
            "<|message|>",
            "391",
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "fi",
            "nal",
            "<|message|>",
        ]
        + final_tokens
        + closing
    )
    logprobs = _logprobs(tokens)
    original = {
        "id": "logprobs",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 2,
                "message": {"role": "assistant", "content": "".join(tokens)},
                "finish_reason": "length",
                "logprobs": logprobs,
            }
        ],
        "usage": {},
    }

    async def chunks():
        for start in range(0, len(tokens), group_size):
            yield {
                "id": "logprobs",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "gpt-oss",
                "choices": [
                    {
                        "index": 2,
                        "delta": {
                            "role": "assistant",
                            "content": "".join(tokens[start : start + group_size]),
                        },
                        "finish_reason": None,
                        "logprobs": {
                            "content": logprobs["content"][start : start + group_size]
                        },
                    }
                ],
            }
        if ending == "stop":
            yield {
                **original,
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 2,
                        "delta": {},
                        "finish_reason": "length",
                    }
                ],
            }
        elif ending == "usage":
            yield {
                **original,
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": {"total_tokens": len(tokens)},
            }

    results = [
        item
        async for item in async_stream_harmony_chat_completion(
            chunks() if stream else original,
            expose_reasoning=expose_reasoning,
        )
    ]
    if stream:
        choices = [c for item in results for c in item["choices"]]
        assert all(c["index"] == 2 for c in choices)
        content = "".join(c["delta"].get("content") or "" for c in choices)
        entries = [
            entry
            for c in choices
            for entry in (c.get("logprobs") or {}).get("content", [])
        ]
        assert choices[0]["delta"]["role"] == "assistant"
    else:
        choice = results[0]["choices"][0]
        content = choice["message"]["content"]
        entries = choice["logprobs"]["content"]
        assert original["choices"][0]["logprobs"] == logprobs
    assert content == "".join(final_tokens)
    assert entries == logprobs["content"][12 : 12 + len(final_tokens)]


def test_streaming_parser_multiple_texts():
    parser = HarmonyStreamParser()

    texts = [
        'analysisThe user says "你好" (Hello). We need to respond in Chinese presumably. '
        "Should greet back and ask how can help.\n"
        "We should keep it short but friendly.assistantfinal你好！很高兴和你聊聊天。"
        "请问有什么我可以帮忙的？祝你今天愉快！",
        'analysisThe user wrote "你好" (Hello in Chinese). We need to respond appropriately, '
        "presumably in Chinese. The system instructions say we should produce natural, friendly tone, "
        "follow style guidelines.\n\n"
        "We can greet back and ask how we can help. "
        "Possibly ask if they want assistance with something specific. Use Chinese. "
        "Also note use of markdown optionally.\n\n"
        "Will respond with a friendly greeting and ask what they need."
        "assistantfinal你好！有什么我可以帮忙的吗？😊如果有任何问题或需要讨论的话题，尽管告诉我。",
    ]

    all_segments = []
    for text in texts:
        for seg in parser.feed(text):
            all_segments.append(seg)

    # We expect 4 segments total: 2 per text
    assert len(all_segments) == 4

    # Check channels
    assert all_segments[0]["channel"] == "analysis"
    assert all_segments[1]["channel"] == "final"
    assert all_segments[2]["channel"] == "analysis"
    assert all_segments[3]["channel"] == "final"

    # Optionally, check some content keywords
    assert "The user says" in all_segments[0]["content"]
    assert "你好！很高兴" in all_segments[1]["content"]
    assert "The user wrote" in all_segments[2]["content"]
    assert "你好！有什么我可以帮忙" in all_segments[3]["content"]


def test_parser_accepts_raw_harmony_control_tokens_split_across_chunks():
    parser = HarmonyStreamParser()
    segments = []
    for chunk in (
        "<|channel|>ana",
        "lysis<|message|>check the answer<|end|><|start|>assistant<|channel|>fin",
        "al<|message|>391<|end|>",
    ):
        segments.extend(parser.feed(chunk))

    assert segments == [
        {"channel": "analysis", "content": "check the answer"},
        {"channel": "final", "content": "391"},
    ]


def test_parser_keeps_literal_analysis_after_final_channel():
    parser = HarmonyStreamParser()
    segments = []
    for chunk in (
        "<|channel|>analysis<|message|>thinking<|end|>"
        "<|start|>assistant<|channel|>final<|message|>",
        "analysis",
        " complete<|end|>",
    ):
        segments.extend(parser.feed(chunk))
    segments.extend(parser.flush())

    assert (
        "".join(
            segment["content"]
            for segment in segments
            if segment["channel"] == "analysis"
        )
        == "thinking"
    )
    assert (
        "".join(
            segment["content"] for segment in segments if segment["channel"] == "final"
        )
        == "analysis complete"
    )


@pytest.mark.parametrize("chunk_size", [1, 7, 100])
def test_parser_keeps_literal_assistantfinal_in_raw_analysis(chunk_size):
    text = (
        "<|channel|>analysis<|message|>quote assistantfinal draft."
        "<|end|><|start|>assistant<|channel|>final<|message|>OK<|return|>"
    )
    parser = HarmonyStreamParser()
    segments = []
    for i in range(0, len(text), chunk_size):
        segments.extend(parser.feed(text[i : i + chunk_size]))
    segments.extend(parser.flush())

    assert (
        "".join(s["content"] for s in segments if s["channel"] == "analysis")
        == "quote assistantfinal draft."
    )
    assert "".join(s["content"] for s in segments if s["channel"] == "final") == "OK"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reasoning", ["User wants JSON.", ""])
@pytest.mark.parametrize(
    "content_type",
    [
        " <|constrain|>json",
        "<|constrain|>json",
        " <|constrain|>response_format=markdown",
        " json",
        " code",
        "\tjson",
        "\n<|constrain|>json",
    ],
)
async def test_final_header_with_content_type_is_framing(
    stream, reasoning, content_type
):
    answer = '{"answer": 391}'
    prefix = (
        f"<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant"
        if reasoning
        else ""
    )
    header = f"{prefix}<|channel|>final{content_type}<|message|>"
    text = f"{header}{answer}<|return|>"
    metadata = {"id": "typed-final", "created": 0, "model": "gpt-oss"}

    async def chunks(size):
        for start in range(0, len(text), size):
            token = text[start : start + size]
            yield {
                **metadata,
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token},
                        "logprobs": _logprobs([token]),
                        "finish_reason": None,
                    }
                ],
            }
        yield {
            **metadata,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }

    completion = {
        **metadata,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": _logprobs([header, answer, "<|return|>"]),
                "finish_reason": "stop",
            }
        ],
    }
    for source in [chunks(1), chunks(7)] if stream else [completion]:
        parsed_content = parsed_reasoning = visible_tokens = ""
        async for parsed in async_stream_harmony_chat_completion(source):
            choice = parsed["choices"][0]
            message = choice["delta"] if stream else choice["message"]
            parsed_content += message.get("content") or ""
            parsed_reasoning += message.get("reasoning_content") or ""
            for entry in (choice.get("logprobs") or {}).get("content", []):
                visible_tokens += entry["token"]
        assert parsed_content == answer
        assert parsed_reasoning == reasoning
        assert visible_tokens and visible_tokens in answer


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
@pytest.mark.parametrize("channel", ["finally", "finalize"])
def test_final_lookalike_does_not_open_the_final_channel(channel, chunk_size):
    text = (
        f"<|channel|>analysis<|message|>draft <|channel|>{channel}<|message|>"
        "private draft<|end|><|start|>assistant<|channel|>final<|message|>OK<|return|>"
    )
    parser = HarmonyStreamParser()
    segments = []
    for start in range(0, len(text), chunk_size):
        segments += parser.feed(text[start : start + chunk_size])
    segments += parser.flush()

    assert "".join(s["content"] for s in segments if s["channel"] == "final") == "OK"
    assert "private draft" in "".join(
        s["content"] for s in segments if s["channel"] == "analysis"
    )


def test_incomplete_final_header_with_content_type_is_released():
    # Text that only resembles the header must not be lost or held back.
    for tail in ("<|channel|>final <|constrain|>js", "<|channel|>final answer"):
        parser = HarmonyStreamParser()
        segments = parser.feed(f"<|channel|>analysis<|message|>see {tail}")
        segments += parser.flush()
        assert "".join(s["content"] for s in segments) == f"see {tail}"
        assert {s["channel"] for s in segments} == {"analysis"}


async def test_raw_harmony_completion_does_not_leak_literal_assistantfinal():
    raw_content = (
        "<|channel|>analysis<|message|>quote assistantfinal draft."
        "<|end|><|start|>assistant<|channel|>final<|message|>REAL_ANS<|return|>"
    )
    completion = {
        "id": "raw-assistantfinal",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {"content": raw_content, "reasoning_content": ""},
            }
        ],
        "usage": {},
    }

    async for parsed in async_stream_harmony_chat_completion(
        completion, expose_reasoning=False
    ):
        message = parsed["choices"][0]["message"]
        assert message["content"] == "REAL_ANS"
        assert "reasoning_content" not in message

    async for parsed in async_stream_harmony_chat_completion(
        completion, expose_reasoning=True
    ):
        message = parsed["choices"][0]["message"]
        assert message["content"] == "REAL_ANS"
        assert message["reasoning_content"] == "quote assistantfinal draft."


def test_raw_analysis_structured_output_and_prefix_streaming():
    # Structured output in raw analysis must not treat analysis JSON as final.
    parser = HarmonyStreamParser(structured_output=True)
    segments = (
        parser.feed(
            '<|channel|>analysis<|message|>{"draft": 1}'
            '<|end|><|start|>assistant<|channel|>final<|message|>{"answer": 2}<|return|>'
        )
        + parser.flush()
    )
    assert (
        "".join(s["content"] for s in segments if s["channel"] == "analysis")
        == '{"draft": 1}'
    )
    assert (
        "".join(s["content"] for s in segments if s["channel"] == "final")
        == '{"answer": 2}'
    )

    # Raw analysis chunks ending in prefixes of 'assistantfinal' emit immediately.
    stream_parser = HarmonyStreamParser()
    first = stream_parser.feed("<|channel|>analysis<|message|>consider assistant")
    assert first == [{"channel": "analysis", "content": "consider assistant"}]
    rest = (
        stream_parser.feed(
            "final<|end|><|start|>assistant<|channel|>final<|message|>done<|return|>"
        )
        + stream_parser.flush()
    )
    assert rest == [
        {"channel": "analysis", "content": "final"},
        {"channel": "final", "content": "done"},
    ]


async def test_harmony_flushes_partial_marker_and_preserves_stream_metadata():
    partial_content = (
        "<|channel|>analysis<|message|>thinking<|end|>"
        "<|start|>assistant<|channel|>final<|message|>a <"
    )
    completion = {
        "id": "partial-marker",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": partial_content,
                    "reasoning_content": "",
                },
                "finish_reason": "length",
            }
        ],
        "usage": {},
    }

    async for parsed in async_stream_harmony_chat_completion(
        completion, expose_reasoning=False
    ):
        assert parsed["choices"][0]["message"]["content"] == "a <"

    async def chunks():
        yield {
            "id": "partial-marker-stream",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-oss",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": partial_content},
                    "logprobs": _logprobs(
                        [
                            partial_content[:-3],
                            "a",
                            " ",
                            "<",
                        ]
                    ),
                    "finish_reason": None,
                }
            ],
        }
        yield {
            "id": "partial-marker-stream",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-oss",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        }

    results = [
        chunk
        async for chunk in async_stream_harmony_chat_completion(
            chunks(), expose_reasoning=False
        )
    ]
    assert results[0]["choices"][0]["delta"]["role"] == "assistant"
    assert results[0]["choices"][0]["delta"]["content"] == "a "
    assert results[0]["choices"][0]["logprobs"]["content"][0]["token"] == "a"
    assert results[1]["choices"][0]["delta"]["content"] == "<"
    assert results[1]["choices"][0]["logprobs"]["content"][0]["token"] == "<"


async def test_raw_harmony_completion_can_hide_reasoning_content():
    completion = {
        "id": "raw-harmony",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {
                    "content": (
                        "<|channel|>analysis<|message|>internal"
                        "<|end|><|start|>assistant<|channel|>final<|message|>391<|end|>"
                    ),
                    "reasoning_content": "",
                },
            }
        ],
        "usage": {},
    }

    parsed = []
    async for result in async_stream_harmony_chat_completion(
        completion, expose_reasoning=False
    ):
        parsed.append(result)

    message = parsed[0]["choices"][0]["message"]
    assert message["content"] == "391"
    assert "reasoning_content" not in message


async def test_structured_output_treats_bare_analysis_prefix_as_content():
    completion = {
        "id": "structured-harmony",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {
                    "content": 'analysis\n{"answer": 391}',
                    "reasoning_content": "",
                },
            }
        ],
        "usage": {},
    }

    async for parsed in async_stream_harmony_chat_completion(
        completion,
        expose_reasoning=False,
        structured_output=True,
    ):
        message = parsed["choices"][0]["message"]
        assert json.loads(message["content"]) == {"answer": 391}
        assert "reasoning_content" not in message


async def test_streaming_structured_output_preserves_finish_and_usage():
    async def chunks():
        for text in ("analysis", "\n", '{"answer":', " 391}"):
            yield {
                "id": "structured-stream",
                "model": "gpt-oss",
                "object": "chat.completion.chunk",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text},
                        "finish_reason": None,
                    }
                ],
            }
        yield {
            "id": "structured-stream",
            "model": "gpt-oss",
            "object": "chat.completion.chunk",
            "created": 0,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield {
            "id": "structured-stream",
            "model": "gpt-oss",
            "object": "chat.completion.chunk",
            "created": 0,
            "choices": [],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
            },
        }

    content = ""
    results = []
    async for chunk in async_stream_harmony_chat_completion(
        chunks(),
        expose_reasoning=False,
        structured_output=True,
    ):
        results.append(chunk)
        if chunk["choices"]:
            content += chunk["choices"][0]["delta"].get("content") or ""

    assert json.loads(content) == {"answer": 391}
    assert results[-2]["choices"][0]["finish_reason"] == "stop"
    assert results[-1]["usage"]["total_tokens"] == 7


async def test_harmony_streaming_and_nonstreaming():
    texts = [
        'analysisThe user says "你好" (Hello). We need to respond in Chinese presumably. '
        "Should greet back and ask how can help.\n"
        "We should keep it short but friendly.assistantfinal你好！很高兴和你聊聊天。"
        "请问有什么我可以帮忙的？祝你今天愉快！",
        'analysisThe user wrote "你好" (Hello in Chinese). We need to respond appropriately, '
        "presumably in Chinese. The system instructions say we should produce natural, friendly tone, "
        "follow style guidelines.\n\n"
        "We can greet back and ask how we can help. "
        "Possibly ask if they want assistance with something specific. Use Chinese. "
        "Also note use of markdown optionally.\n\nWill respond with a friendly greeting and ask what they need."
        "assistantfinal你好！有什么我可以帮忙的吗？😊如果有任何问题或需要讨论的话题，尽管告诉我。",
    ]

    ### --- Non-streaming test ---
    full_chat = {
        "id": "full_test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {"index": 0, "message": {"content": t, "reasoning_content": ""}}
            for t in texts
        ],
        "usage": {},
    }

    parsed_full = []
    async for chunk in async_stream_harmony_chat_completion(full_chat):
        parsed_full.append(chunk)

    assert len(parsed_full) == 1
    for i, choice in enumerate(parsed_full[0]["choices"]):
        msg = choice["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content", "")
        assert "你好" in content, "Final content missing"
        assert "The user" in reasoning, "Reasoning content missing"
        assert not content.startswith(
            "analysis"
        ), "Final content incorrectly contains analysis prefix"

    ### --- Streaming test (realistic incremental chunks) ---
    import asyncio

    async def async_chunk_generator():
        chunk_size = 15  # simulate token-level streaming

        for t in texts:
            # Split by key prefixes, keep prefixes with content
            segments = re.split(r"(analysis|assistantfinal)", t)
            segs_with_prefix = []

            i = 0
            while i < len(segments):
                if segments[i] in ("analysis", "assistantfinal"):
                    segs_with_prefix.append(segments[i] + segments[i + 1])
                    i += 2
                else:
                    if segments[i]:
                        segs_with_prefix.append(segments[i])
                    i += 1

            # Now cut each segment into smaller chunks
            for seg in segs_with_prefix:
                for j in range(0, len(seg), chunk_size):
                    piece = seg[j : j + chunk_size]
                    yield {
                        "id": "stream_test",
                        "model": "test-model",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": piece},
                                "finish_reason": None,
                            }
                        ],
                    }
                    await asyncio.sleep(
                        0
                    )  # Small delay to simulate real async behavior

    incremental_results = []
    async for chunk in async_stream_harmony_chat_completion(async_chunk_generator()):
        incremental_results.append(chunk)

    # Streaming test: accumulate manually
    accum_content = ""
    accum_reasoning = ""

    for chunk in incremental_results:
        delta = chunk["choices"][0]["delta"]
        accum_content += delta.get("content", "") or ""
        reasoning_content = delta.get("reasoning_content", "")
        if reasoning_content is not None:
            accum_reasoning += reasoning_content

    # Verify accumulated result
    assert "你好" in accum_content, "Streaming final content missing"
    assert "The user" in accum_reasoning, "Streaming reasoning content missing"
    assert not accum_content.startswith(
        "analysis"
    ), "Streaming content incorrectly contains analysis prefix"


stream_chunks = [
    {
        "id": "chat1",
        "model": "gpt-oss",
        "created": 1755090509,
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
    },
    {
        "id": "chat2",
        "model": "gpt-oss",
        "created": 1755090509,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "analysis"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat3",
        "model": "gpt-oss",
        "created": 1755090509,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "The"}, "finish_reason": None}],
    },
    {
        "id": "chat4",
        "model": "gpt-oss",
        "created": 1755090509,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": " user says"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat5",
        "model": "gpt-oss",
        "created": 1755090510,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": ' "你好'}, "finish_reason": None}
        ],
    },
    {
        "id": "chat6",
        "model": "gpt-oss",
        "created": 1755090510,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": '" ('}, "finish_reason": None}],
    },
    {
        "id": "chat7",
        "model": "gpt-oss",
        "created": 1755090510,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "Hello)."}, "finish_reason": None}
        ],
    },
    {
        "id": "chat8",
        "model": "gpt-oss",
        "created": 1755090510,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": " We should"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat9",
        "model": "gpt-oss",
        "created": 1755090510,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": " respond in"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat10",
        "model": "gpt-oss",
        "created": 1755090510,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": " Chinese,"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat11",
        "model": "gpt-oss",
        "created": 1755090510,
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"content": " friendly greeting"},
                "finish_reason": None,
            }
        ],
    },
    {
        "id": "chat12",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": ".\n\n We"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat13",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": " can say"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat14",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": " something like"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat15",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": ' "你好'}, "finish_reason": None}
        ],
    },
    {
        "id": "chat16",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "！有什么"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat17",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "可以帮"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat18",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": '您?"'}, "finish_reason": None}],
    },
    {
        "id": "chat19",
        "model": "gpt-oss",
        "created": 1755090511,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": " Keep brief"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat20",
        "model": "gpt-oss",
        "created": 1755090512,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "."}, "finish_reason": None}],
    },
    {
        "id": "chat21",
        "model": "gpt-oss",
        "created": 1755090512,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "assistant"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat22",
        "model": "gpt-oss",
        "created": 1755090512,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "final"}, "finish_reason": None}],
    },
    {
        "id": "chat23",
        "model": "gpt-oss",
        "created": 1755090512,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "你好"}, "finish_reason": None}],
    },
    {
        "id": "chat24",
        "model": "gpt-oss",
        "created": 1755090512,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "！很"}, "finish_reason": None}],
    },
    {
        "id": "chat25",
        "model": "gpt-oss",
        "created": 1755090512,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "高兴"}, "finish_reason": None}],
    },
    {
        "id": "chat26",
        "model": "gpt-oss",
        "created": 1755090512,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "见到"}, "finish_reason": None}],
    },
    {
        "id": "chat27",
        "model": "gpt-oss",
        "created": 1755090513,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "你。"}, "finish_reason": None}],
    },
    {
        "id": "chat28",
        "model": "gpt-oss",
        "created": 1755090513,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "请问"}, "finish_reason": None}],
    },
    {
        "id": "chat29",
        "model": "gpt-oss",
        "created": 1755090513,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "有什么我"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat30",
        "model": "gpt-oss",
        "created": 1755090513,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "可以帮助"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat31",
        "model": "gpt-oss",
        "created": 1755090513,
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "你的？"}, "finish_reason": None}
        ],
    },
    {
        "id": "chat32",
        "model": "gpt-oss",
        "created": 1755090513,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}],
    },
]


async def test_async_stream_chunks():
    """Test with async generator instead of sync list"""
    import asyncio

    async def async_chunk_generator():
        for chunk in stream_chunks:
            yield chunk
            await asyncio.sleep(0)  # Small delay to simulate real async behavior

    content_accum = ""
    reasoning_accum = ""
    all_chunks = []

    # Test that reasoning_content is None when content has value but reasoning_content is empty
    chunk_with_content_count = 0
    async for chunk in async_stream_harmony_chat_completion(async_chunk_generator()):
        all_chunks.append(chunk)
        delta = chunk["choices"][0].get("delta", {})
        if delta.get("content"):
            chunk_with_content_count += 1
            # 当 content 不为空时，reasoning_content 应该为 None
            assert (
                delta.get("reasoning_content") is None
            ), f"Chunk {chunk_with_content_count}: reasoning_content should be None when content has value"

        if delta.get("reasoning_content"):
            reasoning_accum += delta.get("reasoning_content", "")
        else:
            content_accum += delta.get("content", "")

    # Check that the last chunk has finish_reason: "stop"
    last_chunk = all_chunks[-1]
    last_choice = last_chunk["choices"][0]
    assert (
        last_choice.get("finish_reason") == "stop"
    ), f"Last chunk should have finish_reason 'stop', got {last_choice.get('finish_reason')}"

    expected_content = "你好！很高兴见到你。请问有什么我可以帮助你的？"
    expected_reasoning = (
        'The user says "你好" (Hello). We should respond in Chinese, friendly greeting.\n\n'
        ' We can say something like "你好！有什么可以帮您?" Keep brief.'
    )

    assert content_accum == expected_content
    assert reasoning_accum == expected_reasoning
    assert chunk_with_content_count > 0, "Should have chunks with content"


def _parse_in_chunks(text, chunk_size=None, structured_output=False):
    parser = HarmonyStreamParser(structured_output=structured_output)
    segments = []
    if chunk_size is None:
        segments.extend(parser.feed(text))
    else:
        for start in range(0, len(text), chunk_size):
            segments.extend(parser.feed(text[start : start + chunk_size]))
    segments.extend(parser.flush())
    return (
        "".join(s["content"] for s in segments if s["channel"] == "analysis"),
        "".join(s["content"] for s in segments if s["channel"] == "final"),
    )


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 1000])
@pytest.mark.parametrize(
    "text, expected_analysis, expected_final",
    [
        (
            "<|channel|>analysis<|message|>step1"
            "<|channel|>analysis<|message|>step2"
            "<|channel|>final<|message|>ok<|return|>",
            "step1step2",
            "ok",
        ),
        (
            "<|channel|>analysis<|message|>s1<|end|>"
            "<|start|>assistant<|channel|>analysis<|message|>s2<|end|>"
            "<|start|>assistant<|channel|>final<|message|>ok<|return|>",
            "s1s2",
            "ok",
        ),
        (
            "analysisplanassistant"
            "<|channel|>analysis<|message|>assistantfinal kept"
            "<|channel|>final<|message|>ok<|return|>",
            "planassistantassistantfinal kept",
            "ok",
        ),
    ],
)
def test_repeated_raw_analysis_does_not_leak_sentinel(
    text, expected_analysis, expected_final, chunk_size
):
    assert _parse_in_chunks(text, chunk_size) == (expected_analysis, expected_final)


@pytest.mark.parametrize("chunk_size", [1, 5, 1000])
@pytest.mark.parametrize(
    "text, expected_analysis, expected_final",
    [
        (
            "<|channel|>final<|message|>before\x00analysisafter<|return|>",
            "",
            "before\x00analysisafter",
        ),
        (
            "<|channel|>analysis<|message|>before\x00assistantfinalafter"
            "<|channel|>final<|message|>ok<|return|>",
            "before\x00assistantfinalafter",
            "ok",
        ),
        (
            "<|channel|>analysis<|message|>before\x00analysisafter"
            "<|channel|>final<|message|>ok<|return|>",
            "before\x00analysisafter",
            "ok",
        ),
    ],
)
def test_literal_nul_marker_strings_stay_content(
    text, expected_analysis, expected_final, chunk_size
):
    assert _parse_in_chunks(text, chunk_size) == (expected_analysis, expected_final)


@pytest.mark.parametrize(
    "text, expected_analysis, expected_final",
    [
        ("analysisplanassistantfinalanswer", "plan", "answer"),
        ("assistantfinalanswer", "", "answer"),
        ("analysisthinking assistantfinaldone", "thinking ", "done"),
    ],
)
def test_compact_headers_split_across_chunks(text, expected_analysis, expected_final):
    expected = (expected_analysis, expected_final)
    for size in (1, 2, 3, 5, 9, len(text)):
        assert _parse_in_chunks(text, size) == expected, f"chunk_size={size}"
    for cut in range(1, len(text)):
        parser = HarmonyStreamParser()
        segments = parser.feed(text[:cut]) + parser.feed(text[cut:]) + parser.flush()
        actual = (
            "".join(s["content"] for s in segments if s["channel"] == "analysis"),
            "".join(s["content"] for s in segments if s["channel"] == "final"),
        )
        assert actual == expected, f"cut={cut}"


def test_compact_inline_analysis_stays_final_unless_chunk_starts_new_message():
    text = "assistantfinalhi analysisplan"
    for size in (1, 2, 3, 5, 9, len(text)):
        assert _parse_in_chunks(text, size) == ("", "hi analysisplan")
    parser = HarmonyStreamParser()
    segments = (
        parser.feed("assistantfinalhi ") + parser.feed("analysisplan") + parser.flush()
    )
    assert (
        "".join(s["content"] for s in segments if s["channel"] == "analysis"),
        "".join(s["content"] for s in segments if s["channel"] == "final"),
    ) == ("plan", "hi ")


@pytest.mark.parametrize(
    "text, expected_analysis, expected_final",
    [
        ('analysis\n{"a": 1}', "", '{"a": 1}'),
        ('analysisplanassistantfinal{"a": 1}', "plan", '{"a": 1}'),
        ('analysisassistantfinal{"a": 1}', "", '{"a": 1}'),
        ('{"a": "analysis"}', "", '{"a": "analysis"}'),
        ("alpha", "", "alpha"),
        ("ana", "", "ana"),
    ],
)
def test_structured_compact_headers_split_across_chunks(
    text, expected_analysis, expected_final
):
    expected = (expected_analysis, expected_final)
    for size in (1, 2, 3, 5, 9, len(text)):
        assert (
            _parse_in_chunks(text, size, structured_output=True) == expected
        ), f"chunk_size={size}"
    for cut in range(1, len(text)):
        parser = HarmonyStreamParser(structured_output=True)
        segments = parser.feed(text[:cut]) + parser.feed(text[cut:]) + parser.flush()
        actual = (
            "".join(s["content"] for s in segments if s["channel"] == "analysis"),
            "".join(s["content"] for s in segments if s["channel"] == "final"),
        )
        assert actual == expected, f"cut={cut}"


@pytest.mark.parametrize("chunk_size", [1, 3, 100])
@pytest.mark.parametrize(
    "structured_output, expected_final",
    [(False, "ok"), (True, "anaok")],
)
def test_compact_buffered_prefix_before_raw_marker(
    chunk_size, structured_output, expected_final
):
    text = "ana<|channel|>final<|message|>ok<|return|>"
    assert _parse_in_chunks(text, chunk_size, structured_output=structured_output) == (
        "",
        expected_final,
    )


async def test_compact_stream_split_headers_keep_final_logprobs():
    tokens = ["ana", "lysis", "plan", "ass", "istant", "final", "ok"]
    logprobs = _logprobs(tokens)

    async def chunks():
        for token, entry in zip(tokens, logprobs["content"]):
            yield {
                "id": "compact-split",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "gpt-oss",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token},
                        "logprobs": {"content": [entry]},
                        "finish_reason": None,
                    }
                ],
            }
        yield {
            "id": "compact-split",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-oss",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }

    content = ""
    reasoning = ""
    entries = []
    async for chunk in async_stream_harmony_chat_completion(chunks()):
        choice = chunk["choices"][0]
        content += choice["delta"].get("content") or ""
        reasoning += choice["delta"].get("reasoning_content") or ""
        entries.extend((choice.get("logprobs") or {}).get("content", []))

    assert reasoning == "plan"
    assert content == "ok"
    assert entries == logprobs["content"][-1:]


async def test_unframed_compact_prefix_at_eof_stays_empty_without_structured_output():
    async def chunks():
        yield {
            "id": "prefix-eof",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-oss",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "ana"},
                    "finish_reason": "stop",
                }
            ],
        }

    results = [chunk async for chunk in async_stream_harmony_chat_completion(chunks())]
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in results) == ""
    assert (
        "".join(
            c["choices"][0]["delta"].get("reasoning_content") or "" for c in results
        )
        == ""
    )


@pytest.mark.parametrize("expose_reasoning", [True, False])
@pytest.mark.parametrize("structured_output", [False, True])
async def test_non_streaming_preserves_existing_reasoning_content(
    expose_reasoning, structured_output
):
    answer = '{"a": 1}' if structured_output else "answer"
    raw_content = f"<|channel|>final<|message|>{answer}<|return|>"
    logprobs = _logprobs(["<|channel|>final<|message|>", answer, "<|return|>"])
    completion = {
        "id": "existing-reasoning",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": raw_content,
                    "reasoning_content": "thought",
                },
                "logprobs": logprobs,
                "finish_reason": "stop",
            }
        ],
        "usage": {},
    }

    results = [
        item
        async for item in async_stream_harmony_chat_completion(
            completion,
            expose_reasoning=expose_reasoning,
            structured_output=structured_output,
        )
    ]
    choice = results[0]["choices"][0]
    message = choice["message"]
    assert message["content"] == answer
    if expose_reasoning:
        assert message["reasoning_content"] == "thought"
    else:
        assert "reasoning_content" not in message
    assert choice["logprobs"]["content"] == [logprobs["content"][1]]


async def test_non_streaming_combines_parsed_and_existing_reasoning():
    completion = {
        "id": "combined-reasoning",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        "<|channel|>analysis<|message|>a<|end|>"
                        "<|start|>assistant<|channel|>analysis<|message|>b<|end|>"
                        "<|start|>assistant<|channel|>final<|message|>ok<|return|>"
                    ),
                    "reasoning_content": "c",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {},
    }
    results = [item async for item in async_stream_harmony_chat_completion(completion)]
    message = results[0]["choices"][0]["message"]
    assert message["content"] == "ok"
    assert message["reasoning_content"] == "abc"


@pytest.mark.parametrize(
    "prefix, body",
    [
        ("analysis", '{"x":"assistantfinal"}'),
        ("analysis\n  ", '[{"x":"assistantfinal"}]'),
    ],
)
def test_structured_json_with_split_assistantfinal_in_string(prefix, body):
    text = prefix + body
    expected = ("", body)
    assert _parse_in_chunks(text, None, structured_output=True) == expected
    for size in (1, 2, 3, 5, 9, len(text)):
        assert (
            _parse_in_chunks(text, size, structured_output=True) == expected
        ), f"chunk_size={size}"
    for cut in range(1, len(text)):
        parser = HarmonyStreamParser(structured_output=True)
        segments = parser.feed(text[:cut]) + parser.feed(text[cut:]) + parser.flush()
        actual = (
            "".join(s["content"] for s in segments if s["channel"] == "analysis"),
            "".join(s["content"] for s in segments if s["channel"] == "final"),
        )
        assert actual == expected, f"cut={cut}"


@pytest.mark.parametrize("reasoning", ["check x <", "check x <|"])
async def test_non_streaming_preserves_unframed_reasoning_with_trailing_angle(
    reasoning,
):
    completion = {
        "id": "trailing-angle-reasoning",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "assistantfinalok",
                    "reasoning_content": reasoning,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {},
    }
    results = [item async for item in async_stream_harmony_chat_completion(completion)]
    message = results[0]["choices"][0]["message"]
    assert message["content"] == "ok"
    assert message["reasoning_content"] == reasoning


async def test_non_streaming_ignores_framed_final_only_reasoning():
    completion = {
        "id": "framed-final-reasoning",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-oss",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "assistantfinalok",
                    "reasoning_content": "<|channel|>final<|message|>oops<|return|>",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {},
    }
    results = [item async for item in async_stream_harmony_chat_completion(completion)]
    message = results[0]["choices"][0]["message"]
    assert message["content"] == "ok"
    assert message["reasoning_content"] == ""


@pytest.mark.parametrize(
    "first, rest, expected_analysis, expected_final",
    [
        (
            "analysisCheck the list ",
            '[1,2] first.assistantfinal{"ok":true}',
            "Check the list [1,2] first.",
            '{"ok":true}',
        ),
        (
            "analysisCheck the map ",
            '{"a":1} first.assistantfinal{"ok":true}',
            'Check the map {"a":1} first.',
            '{"ok":true}',
        ),
    ],
)
def test_structured_analysis_prose_then_bracket_keeps_final_json(
    first, rest, expected_analysis, expected_final
):
    expected = (expected_analysis, expected_final)
    text = first + rest

    # Single chunk.
    assert _parse_in_chunks(text, None, structured_output=True) == expected

    # Split right before '[' or '{'.
    parser = HarmonyStreamParser(structured_output=True)
    segments = parser.feed(first) + parser.feed(rest) + parser.flush()
    assert (
        "".join(s["content"] for s in segments if s["channel"] == "analysis"),
        "".join(s["content"] for s in segments if s["channel"] == "final"),
    ) == expected

    # Split at every boundary within `rest`, including inside `assistantfinal`.
    for cut in range(1, len(rest)):
        parser = HarmonyStreamParser(structured_output=True)
        segments = (
            parser.feed(first)
            + parser.feed(rest[:cut])
            + parser.feed(rest[cut:])
            + parser.flush()
        )
        assert (
            "".join(s["content"] for s in segments if s["channel"] == "analysis"),
            "".join(s["content"] for s in segments if s["channel"] == "final"),
        ) == expected, f"cut={cut}"
