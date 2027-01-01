# CI: linux
import json

import pytest
from anthropic import NOT_GIVEN
from anthropic.lib.streaming import MessageStream
from anthropic.types import (
    Message,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
)

from xinference.api.protocols import (
    AnthropicProtocolError,
    anthropic_error_response,
    anthropic_stream_events,
    openai_to_anthropic,
    parse_anthropic_request,
)


def _base_request(**overrides):
    body = {
        "model": "virtual-model",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "hello"}],
    }
    body.update(overrides)
    return body


def test_context_management_clears_old_verified_thinking(monkeypatch):
    monkeypatch.setattr(
        "xinference.api.protocols.anthropic.verify_thinking",
        lambda text, model, signature: True,
    )
    request = parse_anthropic_request(
        _base_request(
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "old reasoning",
                            "signature": "xinference_v1:old",
                        },
                        {"type": "text", "text": "old answer"},
                    ],
                },
                {"role": "user", "content": "continue"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "new reasoning",
                            "signature": "xinference_v1:new",
                        },
                        {"type": "text", "text": "new answer"},
                    ],
                },
                {"role": "user", "content": "continue again"},
            ],
            context_management={
                "edits": [
                    {
                        "type": "clear_thinking_20251015",
                        "keep": {"type": "thinking_turns", "value": 1},
                    }
                ]
            },
        )
    )

    assistants = [
        message for message in request.messages if message["role"] == "assistant"
    ]
    assert "reasoning_content" not in assistants[0]
    assert assistants[0]["content"] == "old answer"
    assert assistants[1]["reasoning_content"] == "new reasoning"


def test_context_management_keep_all_is_a_noop(monkeypatch):
    monkeypatch.setattr(
        "xinference.api.protocols.anthropic.verify_thinking",
        lambda text, model, signature: True,
    )
    request = parse_anthropic_request(
        _base_request(
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "reasoning",
                            "signature": "xinference_v1:signed",
                        }
                    ],
                },
                {"role": "user", "content": "continue"},
            ],
            context_management={
                "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
            },
        )
    )

    assert request.messages[0]["reasoning_content"] == "reasoning"


@pytest.mark.parametrize(
    "context_management,message",
    [
        ("invalid", "context_management must be an object"),
        ({"edits": "invalid"}, "context_management.edits must be an array"),
        (
            {"edits": [{"type": "clear_tool_uses_20250919"}]},
            "Unsupported Anthropic context management edit type",
        ),
        (
            {"edits": [{"type": "clear_thinking_20251015", "keep": {"value": 1}}]},
            "clear_thinking_20251015.keep",
        ),
        (
            {
                "edits": [
                    {
                        "type": "clear_thinking_20251015",
                        "keep": {"type": "thinking_turns", "value": True},
                    }
                ]
            },
            "clear_thinking_20251015.keep",
        ),
        (
            {
                "edits": [
                    {
                        "type": "clear_thinking_20251015",
                        "keep": {"type": "thinking_turns", "value": 0},
                    }
                ]
            },
            "clear_thinking_20251015.keep",
        ),
        (
            {"edits": [{"type": "clear_thinking_20251015", "keep": []}]},
            "clear_thinking_20251015.keep",
        ),
    ],
)
def test_context_management_rejects_invalid_edits(context_management, message):
    with pytest.raises(AnthropicProtocolError, match=message):
        parse_anthropic_request(_base_request(context_management=context_management))


def test_context_management_preserves_unresolved_tool_thinking():
    from xinference.api.protocols.anthropic import (
        _apply_context_management,
        _plan_context_management,
    )

    messages = [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "needed by pending tool use",
            "tool_calls": [{"id": "pending"}],
        },
        {
            "role": "assistant",
            "content": "later answer",
            "reasoning_content": "later reasoning",
        },
    ]

    plan = _plan_context_management(messages, {"keep_turns": 1})
    prepared = _apply_context_management(messages, plan)

    assert prepared[0]["reasoning_content"] == "needed by pending tool use"
    assert prepared[1]["reasoning_content"] == "later reasoning"


@pytest.mark.parametrize(
    "keep_turns,expected",
    [
        (1, [None, "tool reasoning A", "tool reasoning B"]),
        (2, ["old reasoning", "tool reasoning A", "tool reasoning B"]),
    ],
)
def test_context_management_retains_complete_assistant_turns(
    monkeypatch, keep_turns, expected
):
    monkeypatch.setattr(
        "xinference.api.protocols.anthropic.verify_thinking",
        lambda text, model, signature: True,
    )
    messages = [
        {"role": "user", "content": "old question"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "old reasoning",
                    "signature": "xinference_v1:old",
                },
                {"type": "text", "text": "old answer"},
            ],
        },
        {"role": "user", "content": "new question"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "tool reasoning A",
                    "signature": "xinference_v1:a",
                },
                {"type": "tool_use", "id": "call-a", "name": "lookup", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call-a", "content": "A"}
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "tool reasoning B",
                    "signature": "xinference_v1:b",
                },
                {"type": "tool_use", "id": "call-b", "name": "lookup", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call-b", "content": "B"}
            ],
        },
    ]

    request = parse_anthropic_request(
        _base_request(
            messages=messages,
            context_management={
                "edits": [
                    {
                        "type": "clear_thinking_20251015",
                        "keep": {"type": "thinking_turns", "value": keep_turns},
                    }
                ]
            },
        )
    )

    assistants = [
        message for message in request.messages if message["role"] == "assistant"
    ]
    assert [message.get("reasoning_content") for message in assistants] == expected


def test_context_management_reuses_full_history_plan_for_cache_prefix(monkeypatch):
    monkeypatch.setattr(
        "xinference.api.protocols.anthropic.verify_thinking",
        lambda text, model, signature: True,
    )
    request = parse_anthropic_request(
        _base_request(
            messages=[
                {"role": "user", "content": "old question"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "old reasoning",
                            "signature": "xinference_v1:old",
                        },
                        {
                            "type": "text",
                            "text": "old answer",
                            "cache_control": {"type": "ephemeral"},
                        },
                    ],
                },
                {"role": "user", "content": "new question"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "new reasoning",
                            "signature": "xinference_v1:new",
                        },
                        {"type": "text", "text": "new answer"},
                    ],
                },
                {"role": "user", "content": "continue"},
            ],
            context_management={
                "edits": [
                    {
                        "type": "clear_thinking_20251015",
                        "keep": {"type": "thinking_turns", "value": 1},
                    }
                ]
            },
        )
    )

    assert "reasoning_content" not in request.messages[1]
    assert "reasoning_content" not in request.cache_control["messages"][1]
    assert request.cache_control["messages"] == request.messages[:2]


def test_parse_request_maps_system_stop_tools_and_thinking():
    request = parse_anthropic_request(
        _base_request(
            system=[
                {"type": "text", "text": "x-anthropic-billing-header: ignored"},
                {"type": "text", "text": "Be concise."},
            ],
            messages=[
                {"role": "system", "content": "Use metric units."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "weather",
                            "input": {"city": "Shanghai"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{"type": "text", "text": "sunny"}],
                        }
                    ],
                },
            ],
            stop_sequences=["END"],
            temperature=0.2,
            top_p=0.8,
            top_k=20,
            tools=[
                {
                    "name": "weather",
                    "description": "Get weather",
                    "strict": True,
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
            tool_choice={"type": "tool", "name": "weather"},
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
            stream=True,
        )
    )

    body = request.to_openai_body()
    assert body["model"] == "virtual-model"
    assert body["messages"] == [
        {"role": "system", "content": "Be concise.\nUse metric units."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": '{"city": "Shanghai"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "sunny"},
    ]
    assert body["stop"] == ["END"]
    assert body["tools"][0]["function"]["parameters"]["type"] == "object"
    assert body["tools"][0]["function"]["strict"] is True
    assert body["tool_choice"] == {
        "type": "function",
        "function": {"name": "weather"},
    }
    assert body["chat_template_kwargs"] == {
        "enable_thinking": True,
        "thinking": True,
        "reasoning_content": True,
        "thinking_budget": 1024,
    }
    assert body["stream_options"] == {"include_usage": True}


def test_parse_request_orders_tool_results_before_follow_up_text():
    request = parse_anthropic_request(
        _base_request(
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "weather",
                            "input": {"city": "Paris"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "sunny",
                        },
                        {"type": "text", "text": "Please summarize it."},
                    ],
                },
            ]
        )
    )

    assert request.messages == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "sunny"},
        {"role": "user", "content": "Please summarize it."},
    ]


def test_parse_request_enforces_minimum_thinking_budget():
    with pytest.raises(AnthropicProtocolError) as exc_info:
        parse_anthropic_request(
            _base_request(
                max_tokens=2048,
                thinking={"type": "enabled", "budget_tokens": 1023},
            )
        )
    assert (
        exc_info.value.message
        == "thinking.budget_tokens must be greater than or equal to 1024"
    )

    request = parse_anthropic_request(
        _base_request(
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
        )
    )
    assert request.thinking_budget_tokens == 1024


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"messages": [{"role": "user", "content": [{"type": "image"}]}]}, "image"),
        ({"stream": "true"}, "stream"),
        ({"temperature": 1.1}, "temperature"),
        ({"top_p": -0.1}, "top_p"),
        ({"top_k": 0}, "top_k"),
        (
            {"thinking": {"type": "enabled", "budget_tokens": 512}},
            "budget_tokens",
        ),
    ],
)
def test_parse_request_rejects_invalid_or_unsupported_fields(overrides, message):
    with pytest.raises(AnthropicProtocolError) as exc_info:
        parse_anthropic_request(_base_request(**overrides))
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "invalid_request_error"
    assert message in exc_info.value.message


def test_openai_response_omits_unsigned_thinking_and_maps_text_tools():
    response = openai_to_anthropic(
        {
            "choices": [
                {
                    "message": {
                        "reasoning_content": "reasoning",
                        "content": "answer",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "weather",
                                    "arguments": '{"city":"Beijing"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7},
        },
        "virtual-model",
    )

    assert response["id"].startswith("msg_")
    assert response["model"] == "virtual-model"
    assert response["stop_reason"] == "tool_use"
    assert response["content"] == [
        {"type": "text", "text": "answer"},
        {
            "type": "tool_use",
            "id": "call_1",
            "name": "weather",
            "input": {"city": "Beijing"},
        },
    ]
    assert response["usage"] == {"input_tokens": 12, "output_tokens": 7}
    sdk_message = Message(**response)
    assert [block.type for block in sdk_message.content] == ["text", "tool_use"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "finish_reason,expected",
    [("stop", "stop_sequence"), ("length", "max_tokens"), ("tool_calls", "tool_use")],
)
async def test_stop_sequence_preserves_length_and_tool_finish_reasons(
    stream, finish_reason, expected
):
    choice = {
        "message": {"content": "hello"},
        "delta": {"content": "hello"},
        "finish_reason": finish_reason,
        "stop_sequence": "HALT",
    }
    response = {"choices": [choice], "usage": {}}
    if stream:

        async def chunks():
            yield response

        events = [
            json.loads(e["data"])
            async for e in anthropic_stream_events(
                chunks(), "test", "req_test", stop_sequences=["HALT"]
            )
        ]
        result = next(e["delta"] for e in events if e["type"] == "message_delta")
    else:
        result = openai_to_anthropic(response, "test", stop_sequences=["HALT"])
    assert result["stop_reason"] == expected
    assert result["stop_sequence"] == ("HALT" if finish_reason == "stop" else None)


@pytest.mark.parametrize(
    "arguments",
    ["{invalid", "[]", '"value"', "1", "null", ["already-decoded"]],
)
def test_openai_response_defaults_invalid_tool_arguments_to_empty_object(arguments):
    response = openai_to_anthropic(
        {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "weather",
                                    "arguments": arguments,
                                }
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        "model",
    )

    assert response["content"] == [
        {
            "type": "tool_use",
            "id": response["content"][0]["id"],
            "name": "weather",
            "input": {},
        }
    ]


@pytest.mark.asyncio
async def test_stream_omits_unsigned_thinking_and_maps_text_tool_usage():
    async def chunks():
        yield {
            "choices": [
                {"delta": {"reasoning_content": "think"}, "finish_reason": None}
            ]
        }
        yield {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]}
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "function": {
                                    "name": "weather",
                                    "arguments": '{"city":',
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"Paris"}'}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        yield {
            "choices": [],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5},
        }

    events = [
        event
        async for event in anthropic_stream_events(chunks(), "virtual-model", "req_1")
    ]
    names = [event["event"] for event in events]
    assert names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    payloads = [json.loads(event["data"]) for event in events]
    assert payloads[0]["message"]["id"].startswith("msg_")
    tool_start = next(
        payload
        for payload in payloads
        if payload.get("type") == "content_block_start"
        and payload["content_block"]["type"] == "tool_use"
    )
    assert tool_start["content_block"]["id"] == "call_1"
    tool_deltas = [
        payload["delta"]["partial_json"]
        for payload in payloads
        if payload.get("type") == "content_block_delta"
        and payload["delta"]["type"] == "input_json_delta"
    ]
    assert tool_deltas == ['{"city":', '"Paris"}']
    assert payloads[-2]["delta"]["stop_reason"] == "tool_use"
    assert payloads[-2]["usage"] == {"input_tokens": 9, "output_tokens": 5}

    active_index = None
    for payload in payloads:
        if payload.get("type") == "content_block_start":
            assert active_index is None
            active_index = payload["index"]
        elif payload.get("type") == "content_block_stop":
            assert payload["index"] == active_index
            active_index = None
    assert active_index is None

    event_types = {
        "message_start": RawMessageStartEvent,
        "content_block_start": RawContentBlockStartEvent,
        "content_block_delta": RawContentBlockDeltaEvent,
        "content_block_stop": RawContentBlockStopEvent,
        "message_delta": RawMessageDeltaEvent,
        "message_stop": RawMessageStopEvent,
    }
    sdk_events = [event_types[payload["type"]](**payload) for payload in payloads]

    class RawStream:
        def __iter__(self):
            return iter(sdk_events)

        def close(self):
            pass

    sdk_message = MessageStream(
        RawStream(), output_format=NOT_GIVEN
    ).get_final_message()
    assert [block.type for block in sdk_message.content] == ["text", "tool_use"]
    assert sdk_message.content[0].text == "hello"


@pytest.mark.asyncio
async def test_stream_thinking_block_start_declares_empty_signature():
    async def chunks():
        yield {
            "choices": [
                {"delta": {"reasoning_content": "think"}, "finish_reason": None}
            ]
        }
        yield {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}

    payloads = [
        json.loads(event["data"])
        async for event in anthropic_stream_events(
            chunks(), "virtual-model", "req_signature", include_thinking=True
        )
    ]
    thinking_start = next(
        payload
        for payload in payloads
        if payload.get("type") == "content_block_start"
        and payload["content_block"]["type"] == "thinking"
    )
    assert thinking_start["content_block"]["signature"] == ""
    signature_delta = next(
        payload
        for payload in payloads
        if payload.get("type") == "content_block_delta"
        and payload["delta"]["type"] == "signature_delta"
    )
    assert signature_delta["delta"]["signature"].startswith("xinference_v1:")


@pytest.mark.asyncio
async def test_stream_buffers_multiple_tool_calls_by_index():
    async def chunks():
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_2",
                                "function": {"name": "time", "arguments": '{"tz":'},
                            },
                            {
                                "index": 0,
                                "id": "call_1",
                                "function": {
                                    "name": "weather",
                                    "arguments": '{"city":',
                                },
                            },
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 1, "function": {"arguments": '"UTC"}'}},
                            {
                                "index": 0,
                                "function": {"arguments": '"Paris"}'},
                            },
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    payloads = [
        json.loads(event["data"])
        async for event in anthropic_stream_events(chunks(), "model", "req_tools")
    ]
    starts = [
        payload["content_block"]
        for payload in payloads
        if payload.get("type") == "content_block_start"
    ]
    assert [block["id"] for block in starts] == ["call_1", "call_2"]
    deltas = [
        payload["delta"]["partial_json"]
        for payload in payloads
        if payload.get("type") == "content_block_delta"
    ]
    assert deltas == ['{"city":', '"Paris"}', '{"tz":', '"UTC"}']


def _tool_call_delta(
    index=0,
    call_id=None,
    name=None,
    arguments=None,
    *,
    include_index=True,
    include_id=True,
):
    function = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    fragment = {"type": "function", "function": function}
    if include_index:
        fragment["index"] = index
    if include_id and call_id is not None:
        fragment["id"] = call_id
    return fragment


async def _collect_stream(chunks, request_id, *, include_thinking=False):
    async def source():
        for chunk in chunks:
            yield chunk

    return [
        json.loads(event["data"])
        async for event in anthropic_stream_events(
            source(), "model", request_id, include_thinking=include_thinking
        )
    ]


def _tool_chunk(fragments, finish_reason=None):
    return {
        "choices": [
            {"delta": {"tool_calls": fragments}, "finish_reason": finish_reason}
        ]
    }


def _parse_sdk_stream(payloads):
    event_types = {
        "message_start": RawMessageStartEvent,
        "content_block_start": RawContentBlockStartEvent,
        "content_block_delta": RawContentBlockDeltaEvent,
        "content_block_stop": RawContentBlockStopEvent,
        "message_delta": RawMessageDeltaEvent,
        "message_stop": RawMessageStopEvent,
    }
    sdk_events = [event_types[payload["type"]](**payload) for payload in payloads]

    class RawStream:
        def __iter__(self):
            return iter(sdk_events)

        def close(self):
            pass

    return MessageStream(RawStream(), output_format=NOT_GIVEN).get_final_message()


def _assert_sequential_blocks(payloads):
    next_index = 0
    active_index = None
    for payload in payloads:
        if payload.get("type") == "content_block_start":
            assert active_index is None
            assert payload["index"] == next_index
            active_index = next_index
            next_index += 1
        elif payload.get("type") == "content_block_delta":
            assert payload["index"] == active_index
        elif payload.get("type") == "content_block_stop":
            assert payload["index"] == active_index
            active_index = None
    assert active_index is None


def _collect_tool_blocks(payloads):
    blocks = {}
    order = []
    for payload in payloads:
        event_type = payload.get("type")
        if event_type == "content_block_start":
            block = payload["content_block"]
            if block["type"] == "tool_use":
                idx = payload["index"]
                order.append(idx)
                blocks[idx] = {
                    "id": block["id"],
                    "name": block["name"],
                    "fragments": [],
                }
        elif event_type == "content_block_delta":
            delta = payload["delta"]
            if delta["type"] == "input_json_delta":
                blocks[payload["index"]]["fragments"].append(delta["partial_json"])
    return [blocks[idx] for idx in order]


@pytest.mark.asyncio
@pytest.mark.parametrize("same_chunk", [False, True])
async def test_stream_preserves_parallel_tool_calls_sharing_index_zero(same_chunk):
    first = _tool_call_delta(0, "call_1", "get_weather", '{"city": "NYC"}')
    second = _tool_call_delta(0, "call_2", "get_time", '{"tz": "UTC"}')
    chunks = (
        [_tool_chunk([first, second], "tool_calls")]
        if same_chunk
        else [_tool_chunk([first]), _tool_chunk([second], "tool_calls")]
    )
    payloads = await _collect_stream(chunks, "req_parallel")
    _assert_sequential_blocks(payloads)
    assert _collect_tool_blocks(payloads) == [
        {"id": "call_1", "name": "get_weather", "fragments": ['{"city": "NYC"}']},
        {"id": "call_2", "name": "get_time", "fragments": ['{"tz": "UTC"}']},
    ]
    message = _parse_sdk_stream(payloads)
    assert [(b.id, b.name, b.input) for b in message.content] == [
        ("call_1", "get_weather", {"city": "NYC"}),
        ("call_2", "get_time", {"tz": "UTC"}),
    ]


@pytest.mark.asyncio
async def test_stream_preserves_interleaved_tool_calls_sharing_index_zero():
    chunks = [
        _tool_chunk([_tool_call_delta(0, "call_1", "get_weather", '{"city":')]),
        _tool_chunk([_tool_call_delta(0, "call_2", "get_time", '{"tz":')]),
        _tool_chunk([_tool_call_delta(0, "call_1", arguments=' "NYC"}')]),
        _tool_chunk([_tool_call_delta(0, "call_2", arguments=' "UTC"}')], "tool_calls"),
    ]
    payloads = await _collect_stream(chunks, "req_interleaved")
    _assert_sequential_blocks(payloads)
    assert _collect_tool_blocks(payloads) == [
        {"id": "call_1", "name": "get_weather", "fragments": ['{"city":', ' "NYC"}']},
        {"id": "call_2", "name": "get_time", "fragments": ['{"tz":', ' "UTC"}']},
    ]
    message = _parse_sdk_stream(payloads)
    assert [(b.id, b.name, b.input) for b in message.content] == [
        ("call_1", "get_weather", {"city": "NYC"}),
        ("call_2", "get_time", {"tz": "UTC"}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_id", [None, ""])
async def test_stream_continues_latest_call_when_fragment_omits_id(empty_id):
    chunks = [
        _tool_chunk(
            [
                _tool_call_delta(0, "call_1", "first", '{"a":'),
                _tool_call_delta(0, "call_2", "second", '{"b":'),
            ]
        ),
        _tool_chunk(
            [
                _tool_call_delta(0, empty_id, arguments="2}"),
                _tool_call_delta(0, "call_1", arguments="1"),
                _tool_call_delta(0, empty_id, arguments="}"),
            ],
            "tool_calls",
        ),
    ]
    payloads = await _collect_stream(chunks, "req_empty_id")
    _assert_sequential_blocks(payloads)
    assert _collect_tool_blocks(payloads) == [
        {"id": "call_1", "name": "first", "fragments": ['{"a":', "1", "}"]},
        {"id": "call_2", "name": "second", "fragments": ['{"b":', "2}"]},
    ]


@pytest.mark.asyncio
async def test_stream_attaches_late_id_and_preserves_first_non_empty_name():
    chunks = [
        _tool_chunk(
            [
                _tool_call_delta(0, None, "", '{"city":'),
                _tool_call_delta(0, "call_1", "get_weather", ' "Paris"'),
                _tool_call_delta(0, "call_2", "get_time", '{"tz": "UTC"}'),
                _tool_call_delta(0, "call_1", "overwritten", "}"),
            ],
            "tool_calls",
        )
    ]
    payloads = await _collect_stream(chunks, "req_late_id")
    _assert_sequential_blocks(payloads)
    assert _collect_tool_blocks(payloads) == [
        {
            "id": "call_1",
            "name": "get_weather",
            "fragments": ['{"city":', ' "Paris"', "}"],
        },
        {"id": "call_2", "name": "get_time", "fragments": ['{"tz": "UTC"}']},
    ]


@pytest.mark.asyncio
async def test_stream_orders_distinct_indices_and_preserves_shared_index_order():
    chunks = [
        _tool_chunk(
            [
                _tool_call_delta(1, "call_c", "c", '{"c":'),
                _tool_call_delta(0, "call_a", "a", '{"a":'),
                _tool_call_delta(0, "call_b", "b", '{"b": 2}'),
            ]
        ),
        _tool_chunk(
            [
                _tool_call_delta(1, "call_c", arguments="3}"),
                _tool_call_delta(0, "call_a", arguments="1}"),
            ],
            "tool_calls",
        ),
    ]
    payloads = await _collect_stream(chunks, "req_order")
    _assert_sequential_blocks(payloads)
    assert _collect_tool_blocks(payloads) == [
        {"id": "call_a", "name": "a", "fragments": ['{"a":', "1}"]},
        {"id": "call_b", "name": "b", "fragments": ['{"b": 2}']},
        {"id": "call_c", "name": "c", "fragments": ['{"c":', "3}"]},
    ]


@pytest.mark.asyncio
async def test_stream_isolates_same_id_across_different_indices():
    chunks = [
        _tool_chunk(
            [
                _tool_call_delta(0, "shared_id", "first", '{"n": 1}'),
                _tool_call_delta(1, "shared_id", "second", '{"n": 2}'),
            ],
            "tool_calls",
        )
    ]
    payloads = await _collect_stream(chunks, "req_same_id")
    _assert_sequential_blocks(payloads)
    assert _collect_tool_blocks(payloads) == [
        {"id": "shared_id", "name": "first", "fragments": ['{"n": 1}']},
        {"id": "shared_id", "name": "second", "fragments": ['{"n": 2}']},
    ]


@pytest.mark.asyncio
async def test_stream_parallel_tool_calls_after_thinking_and_text():
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "plan"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "Calling tools."}, "finish_reason": None}]},
        _tool_chunk(
            [
                _tool_call_delta(0, "call_1", "get_weather", '{"city": "NYC"}'),
                _tool_call_delta(0, "call_2", "get_time", '{"tz": "UTC"}'),
            ],
            "tool_calls",
        ),
    ]
    payloads = await _collect_stream(chunks, "req_combo", include_thinking=True)
    _assert_sequential_blocks(payloads)
    assert [
        payload["content_block"]["type"]
        for payload in payloads
        if payload.get("type") == "content_block_start"
    ] == ["thinking", "text", "tool_use", "tool_use"]
    message = _parse_sdk_stream(payloads)
    assert [block.type for block in message.content] == [
        "thinking",
        "text",
        "tool_use",
        "tool_use",
    ]
    assert [(b.id, b.name, b.input) for b in message.content[2:]] == [
        ("call_1", "get_weather", {"city": "NYC"}),
        ("call_2", "get_time", {"tz": "UTC"}),
    ]


@pytest.mark.asyncio
async def test_stream_treats_missing_or_invalid_index_as_zero():
    chunks = [
        _tool_chunk(
            [
                _tool_call_delta(
                    call_id="call_1",
                    name="first",
                    arguments='{"a":',
                    include_index=False,
                ),
                _tool_call_delta("invalid", "call_2", "second", '{"b": 2}'),
                _tool_call_delta(None, "call_1", arguments=" 1}"),
            ],
            "tool_calls",
        )
    ]
    payloads = await _collect_stream(chunks, "req_bad_index")
    _assert_sequential_blocks(payloads)
    assert _collect_tool_blocks(payloads) == [
        {"id": "call_1", "name": "first", "fragments": ['{"a":', " 1}"]},
        {"id": "call_2", "name": "second", "fragments": ['{"b": 2}']},
    ]


@pytest.mark.asyncio
async def test_stream_error_terminates_without_message_stop():
    async def chunks():
        yield {"error": {"type": "rate_limit_error", "message": "slow down"}}
        yield {"choices": [{"delta": {"content": "not emitted"}}]}

    events = [
        event async for event in anthropic_stream_events(chunks(), "model", "req_2")
    ]
    assert [event["event"] for event in events] == ["message_start", "error"]
    assert json.loads(events[-1]["data"]) == anthropic_error_response(
        "rate_limit_error", "slow down", "req_2"
    )


@pytest.mark.asyncio
async def test_stream_closes_inner_iterator_when_consumer_stops_early():
    closed = False

    async def chunks():
        nonlocal closed
        try:
            yield {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]}
        finally:
            closed = True

    events = anthropic_stream_events(chunks(), "model", "req_disconnect")
    assert (await anext(events))["event"] == "message_start"
    assert (await anext(events))["event"] == "content_block_start"
    assert closed is False

    await events.aclose()

    assert closed is True


def test_cache_breakpoints_retain_individual_lifetimes():
    body = _base_request(
        system=[
            {
                "type": "text",
                "text": "stable system",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "stable user",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "uncached tail"},
                ],
            }
        ],
    )
    request = parse_anthropic_request(body)
    checkpoints = request.cache_control["breakpoints"]
    assert [item["ttl"] for item in checkpoints] == [3600, 300]
    assert checkpoints[0]["messages"] == [
        {"role": "system", "content": "stable system"}
    ]
    assert checkpoints[0]["tools"] == []
    assert checkpoints[1]["messages"][-1] == {"role": "user", "content": "stable user"}
    assert request.messages[-1]["content"] == "stable user\nuncached tail"
    body["system"][0]["cache_control"]["ttl"] = "5m"
    body["messages"][0]["content"][0]["cache_control"]["ttl"] = "1h"
    with pytest.raises(AnthropicProtocolError, match="Longer cache lifetimes"):
        parse_anthropic_request(body)


def test_cache_creation_lifetimes_are_preserved_in_usage():
    from xinference.api.protocols.anthropic import _anthropic_usage

    creation = {"ephemeral_5m_input_tokens": 20, "ephemeral_1h_input_tokens": 30}
    usage = _anthropic_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 40},
            "cache_creation_input_tokens": 50,
            "cache_creation": creation,
        }
    )
    assert usage["input_tokens"] == 10
    assert usage["cache_read_input_tokens"] == 40
    assert usage["cache_creation_input_tokens"] == 50
    assert usage["cache_creation"] == creation


def test_tool_cache_checkpoint_keeps_system_and_selected_tools():
    tool = {
        "name": "lookup",
        "input_schema": {"type": "object"},
        "cache_control": {"type": "ephemeral"},
    }
    request = parse_anthropic_request(
        _base_request(
            system="stable system",
            tools=[tool, {"name": "finish", "input_schema": {"type": "object"}}],
        )
    )
    assert request.cache_control["messages"] == [
        {"role": "system", "content": "stable system"}
    ]
    assert [tool["function"]["name"] for tool in request.cache_control["tools"]] == [
        "lookup"
    ]


def test_native_effort_preserves_messages_and_cache_checkpoints():
    from types import SimpleNamespace

    from xinference.model.llm.mlx.core import MLXChatModel

    request = parse_anthropic_request(
        _base_request(
            system=[
                {
                    "type": "text",
                    "text": "stable",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "cached",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ],
            output_config={"effort": "low"},
        )
    )
    model = object.__new__(MLXChatModel)
    model.model_uid = "effort-checkpoints"
    from xinference.model.llm.reasoning_controls import ReasoningEffortConfig

    model.model_family = SimpleNamespace(
        model_ability=["chat"], reasoning_effort=ReasoningEffortConfig(values=["low"])
    )
    model.reasoning_parser = None
    model._model_config = {}
    model.count_tokens = lambda *args: 10
    config = request.to_openai_body()
    config["_anthropic_cache_control"] = request.cache_control
    prepared = model.prepare_anthropic_request(request.messages, config)
    control = prepared["generate_config"]["_anthropic_cache_control"]
    for checkpoint in [control, *control["breakpoints"]]:
        system = checkpoint["messages"][0]["content"]
        assert system == "stable"
        assert system == prepared["messages"][0]["content"]
    assert (
        prepared["generate_config"]["chat_template_kwargs"]["reasoning_effort"] == "low"
    )
    assert request.cache_control["messages"][0]["content"] == "stable"


def test_content_documents_preserve_tool_references_and_image_origin():
    def content_doc(*blocks, **extra):
        return {
            "type": "document",
            "source": {"type": "content", "content": list(blocks)},
            **extra,
        }

    tools = [{"name": "Read", "input_schema": {"type": "object"}}]
    ref_block = {"type": "tool_reference", "tool_name": "Read"}
    direct_img = {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/direct.png"},
    }
    tool_img = {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/tool.png"},
    }
    parsed = parse_anthropic_request(
        _base_request(
            tools=tools,
            messages=[
                {
                    "role": "user",
                    "content": [
                        content_doc(ref_block, title="Catalog"),
                        content_doc(direct_img, cache_control={"type": "ephemeral"}),
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "Read",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [content_doc(ref_block, tool_img)],
                        }
                    ],
                },
            ],
        )
    )
    assert parsed.messages[0]["content"] == [
        {"type": "text", "text": "Catalog\nTool available: Read"},
        {"type": "image_url", "image_url": {"url": "https://example.com/direct.png"}},
    ]
    assert parsed.messages[2] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": [
            {"type": "text", "text": "Tool available: Read"},
            {"type": "image_url", "image_url": {"url": "https://example.com/tool.png"}},
        ],
    }
    assert parsed.content_metrics == {
        "direct_images": 1,
        "tool_result_images": 1,
        "document_pages": 0,
        "document_count": 3,
        "total_images": 2,
    }

    missing_ref = content_doc({"type": "tool_reference", "tool_name": "missing"})
    with pytest.raises(AnthropicProtocolError, match="Unknown tool reference: missing"):
        parse_anthropic_request(
            _base_request(
                tools=tools,
                messages=[{"role": "user", "content": [missing_ref]}],
            )
        )


def test_cache_breakpoints_handle_inline_system_and_billing_header_blocks():
    from types import SimpleNamespace

    from xinference.model.llm.mlx.core import MLXChatModel

    inline_sys = parse_anthropic_request(
        _base_request(
            system="Top system",
            tools=[
                {
                    "name": "Read",
                    "input_schema": {"type": "object"},
                }
            ],
            messages=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "Use metric units.",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        },
                        {"type": "text", "text": "Variable system tail."},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "x-anthropic-billing-header: cc_version=2.1.154",
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": "Weather in Paris?"},
                    ],
                },
                {"role": "system", "content": "Late inline system."},
            ],
        )
    )
    assert inline_sys.messages == [
        {
            "role": "system",
            "content": (
                "Top system\nUse metric units.\nVariable system tail.\n"
                "Late inline system."
            ),
        },
        {"role": "user", "content": "Weather in Paris?"},
    ]
    checkpoints = inline_sys.cache_control["breakpoints"]
    assert checkpoints[0] == {
        "messages": [{"role": "system", "content": "Top system\nUse metric units."}],
        "tools": [],
        "ttl": 3600,
    }
    assert checkpoints[1] == {
        "messages": [inline_sys.messages[0]],
        "ttl": 300,
    }

    tool_and_billing = parse_anthropic_request(
        _base_request(
            system=[
                {
                    "type": "text",
                    "text": "x-anthropic-billing-header: cc_version=2.1.154",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=[
                {
                    "name": "Read",
                    "input_schema": {"type": "object"},
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
            messages=[
                {"role": "system", "content": "Inline system only."},
                {"role": "user", "content": "Hello"},
            ],
        )
    )
    tool_checkpoints = tool_and_billing.cache_control["breakpoints"]
    assert tool_checkpoints[0]["messages"] == [
        {"role": "system", "content": "Inline system only."}
    ]
    assert [t["function"]["name"] for t in tool_checkpoints[0]["tools"]] == ["Read"]
    assert tool_checkpoints[1] == {"messages": [], "tools": [], "ttl": 300}

    user_billing_only = parse_anthropic_request(
        _base_request(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "x-anthropic-billing-header: cc_version=2.1.154",
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": "Hello"},
                    ],
                }
            ]
        )
    )
    assert user_billing_only.messages == [{"role": "user", "content": "Hello"}]
    assert user_billing_only.cache_control == {"messages": [], "ttl": 300}

    model = object.__new__(MLXChatModel)
    model._tokenizer = SimpleNamespace(encode=lambda value: list(value))
    model.get_full_context = lambda msgs, *args, **kwargs: "".join(
        f"{m['role']}:{m.get('content', '')}|tools={len(kwargs.get('tools') or [])}\n"
        for m in msgs
    )
    full_prompt = model.get_full_context(inline_sys.messages, tools=[{"name": "Read"}])
    prefix_len = model._get_reusable_prompt_prefix_len(
        inline_sys.messages,
        full_prompt,
        "unused",
        None,
        {"tools": [{"name": "Read"}]},
        checkpoints[0],
    )
    assert prefix_len is not None and prefix_len > 0

    after_user_system = parse_anthropic_request(
        _base_request(
            tools=[
                {
                    "name": "Read",
                    "input_schema": {"type": "object"},
                }
            ],
            messages=[
                {"role": "user", "content": "variable"},
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "fixed",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                {"role": "system", "content": "tail"},
            ],
        )
    )
    assert after_user_system.messages == [
        {"role": "system", "content": "fixed\ntail"},
        {"role": "user", "content": "variable"},
    ]
    assert after_user_system.cache_control == {
        "messages": [{"role": "system", "content": "fixed"}],
        "tools": [],
        "ttl": 300,
    }

    with pytest.raises(AnthropicProtocolError, match="Please specify the prompt"):
        parse_anthropic_request(
            _base_request(messages=[{"role": "system", "content": "No user turn"}])
        )


@pytest.mark.asyncio
async def test_stream_ignores_null_error_field_on_openai_chunks():
    chunks = [
        {
            "choices": [{"delta": {"content": "Hello"}, "finish_reason": None}],
            "error": None,
            "usage": None,
        },
        {
            "choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}],
            "error": None,
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        },
    ]
    payloads = await _collect_stream(chunks, "req_null_error")
    _assert_sequential_blocks(payloads)
    message = _parse_sdk_stream(payloads)
    assert [block.text for block in message.content] == ["Hello world"]
    assert message.usage.input_tokens == 12
    assert message.usage.output_tokens == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_error,expected_type,expected_message",
    [
        ("upstream worker disconnected", "api_error", "upstream worker disconnected"),
        (
            {"type": None, "message": None},
            "api_error",
            "Upstream stream failed",
        ),
    ],
)
async def test_stream_formats_non_dict_and_nullable_error_payloads(
    raw_error, expected_type, expected_message
):
    async def chunks():
        yield {"error": raw_error}
        yield {"choices": [{"delta": {"content": "unreachable"}}]}

    events = [
        event
        async for event in anthropic_stream_events(chunks(), "model", "req_err_norm")
    ]
    assert [event["event"] for event in events] == ["message_start", "error"]
    assert json.loads(events[-1]["data"]) == anthropic_error_response(
        expected_type, expected_message, "req_err_norm"
    )


@pytest.mark.asyncio
async def test_reasoning_alias_is_preserved_in_sync_and_stream_responses():
    sync_response = openai_to_anthropic(
        {
            "choices": [
                {
                    "message": {"reasoning": "deliberate first", "content": "42"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
        "virtual-model",
        include_thinking=True,
    )
    parsed_sync = Message(**sync_response)
    assert [block.type for block in parsed_sync.content] == ["thinking", "text"]
    assert parsed_sync.content[0].thinking == "deliberate first"
    assert parsed_sync.content[0].signature.startswith("xinference_v1:")
    assert parsed_sync.content[1].text == "42"

    stream_payloads = await _collect_stream(
        [
            {"choices": [{"delta": {"reasoning": "step 1"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]},
        ],
        "req_reasoning_alias",
        include_thinking=True,
    )
    _assert_sequential_blocks(stream_payloads)
    parsed_stream = _parse_sdk_stream(stream_payloads)
    assert [block.type for block in parsed_stream.content] == ["thinking", "text"]
    assert parsed_stream.content[0].thinking == "step 1"
    assert parsed_stream.content[0].signature.startswith("xinference_v1:")
    assert parsed_stream.content[1].text == "answer"


@pytest.mark.asyncio
async def test_stream_preserves_usage_across_null_fields_and_dict_tool_arguments():
    async def source():
        yield {
            "usage": {
                "prompt_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 80},
                "cache_creation_input_tokens": 10,
            },
            "choices": [],
        }
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_dict_1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": {"city": "Paris", "metric": True},
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": None,
                "prompt_tokens_details": None,
                "cache_creation_input_tokens": None,
                "completion_tokens": 9,
            },
        }

    payloads = [
        json.loads(event["data"])
        async for event in anthropic_stream_events(
            source(), "model", "req_partial_usage", input_tokens=25
        )
    ]
    _assert_sequential_blocks(payloads)
    message = _parse_sdk_stream(payloads)
    assert message.stop_reason == "tool_use"
    assert [(b.id, b.name, b.input) for b in message.content] == [
        ("call_dict_1", "get_weather", {"city": "Paris", "metric": True})
    ]
    assert message.usage.input_tokens == 30
    assert message.usage.cache_read_input_tokens == 80
    assert message.usage.cache_creation_input_tokens == 10
    assert message.usage.output_tokens == 9


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "argument_sequence,expected_input",
    [
        ([{}, '{"city":', '"Paris"}'], {"city": "Paris"}),
        ([{}], {}),
        ([{"city": "Paris", "metric": True}], {"city": "Paris", "metric": True}),
    ],
)
async def test_stream_tool_arguments_handle_empty_dict_placeholder_and_dicts(
    argument_sequence, expected_input
):
    chunks = []
    for idx, arguments in enumerate(argument_sequence):
        is_first = idx == 0
        is_last = idx == len(argument_sequence) - 1
        function_delta = {"arguments": arguments}
        if is_first:
            function_delta["name"] = "get_weather"
        chunks.append(
            _tool_chunk(
                [{"index": 0, "id": "call_dict_seq", "function": function_delta}],
                finish_reason="tool_calls" if is_last else None,
            )
        )

    payloads = await _collect_stream(chunks, "req_dict_seq")
    _assert_sequential_blocks(payloads)
    message = _parse_sdk_stream(payloads)
    assert message.stop_reason == "tool_use"
    assert [(b.id, b.name, b.input) for b in message.content] == [
        ("call_dict_seq", "get_weather", expected_input)
    ]
