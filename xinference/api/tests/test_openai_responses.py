# CI: linux
import asyncio
import json
from types import MethodType
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from xinference.api import restful_api as restful_api_module
from xinference.api.protocols.openai_responses import (
    ResponsesProtocolError,
    chat_to_response,
    parse_responses_request,
    responses_stream_events,
)
from xinference.api.responses import JSONResponse
from xinference.api.restful_api import RESTfulAPI
from xinference.core.exceptions import ModelNotReadyError
from xinference.model.llm import BUILTIN_LLM_FAMILIES
from xinference.model.llm.context_length import (
    CONTEXT_LENGTH_EXCEEDED_DETAIL,
    ContextLengthExceeded,
)

from .. import streaming

CODEX_TOOLS = [
    {
        "type": "function",
        "name": "shell",
        "description": "Run a command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "array", "items": {"type": "string"}}},
        },
    },
    {
        "type": "custom",
        "name": "apply_patch",
        "description": "Apply a patch",
        "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
    },
    {"type": "web_search"},
]


def _events(items):
    return [json.loads(item["data"]) for item in items]


async def _collect(chunks, req):
    async def source():
        for chunk in chunks:
            yield chunk

    return _events([item async for item in responses_stream_events(source(), req)])


def test_string_input_with_instructions():
    req = parse_responses_request(
        {
            "model": "m",
            "instructions": "Be brief.",
            "input": "hi",
            "max_output_tokens": 64,
            "temperature": 0.2,
            "stream": True,
        }
    )
    assert req.chat_body == {
        "model": "m",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
        ],
        "stream": True,
        "max_tokens": 64,
        "temperature": 0.2,
        "stream_options": {"include_usage": True},
    }


def test_codex_style_history_keeps_call_order_and_reasoning():
    req = parse_responses_request(
        {
            "model": "m",
            "instructions": "sys",
            "tools": CODEX_TOOLS,
            "tool_choice": "auto",
            "input": [
                {"type": "message", "role": "developer", "content": "perms"},
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "ls"}],
                },
                {
                    "type": "reasoning",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": "think"}],
                },
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "shell",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
                {
                    "type": "custom_tool_call",
                    "call_id": "c2",
                    "name": "apply_patch",
                    "input": "P",
                },
                {"type": "custom_tool_call_output", "call_id": "c2", "output": "ok"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ],
        }
    )
    messages = req.chat_body["messages"]
    assert messages[0] == {"role": "system", "content": "sys\n\nperms"}
    assert messages[1] == {"role": "user", "content": "ls"}
    # Serial calls stay serial: each call is followed by its own output.
    assert messages[2]["tool_calls"][0]["id"] == "c1"
    assert messages[2]["reasoning_content"] == "think"
    assert messages[3] == {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}
    assert messages[4]["tool_calls"][0]["function"] == {
        "name": "apply_patch",
        "arguments": json.dumps({"input": "P"}),
    }
    assert "reasoning_content" not in messages[4]
    assert messages[5]["role"] == "tool"
    assert messages[6] == {"role": "assistant", "content": "done"}

    names = [tool["function"]["name"] for tool in req.chat_body["tools"]]
    assert names == ["shell", "apply_patch"], "hosted tools are dropped"
    assert req.chat_body["tools"][1]["function"]["parameters"]["required"] == ["input"]
    assert "start: /.+/" in req.chat_body["tools"][1]["function"]["description"]
    assert req.custom_tools == {"apply_patch"}


def test_parallel_calls_share_one_assistant_message():
    req = parse_responses_request(
        {
            "model": "m",
            "input": [
                {
                    "type": "function_call",
                    "call_id": "a",
                    "name": "f",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "b",
                    "name": "f",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "a", "output": "1"},
                {"type": "function_call_output", "call_id": "b", "output": "2"},
            ],
        }
    )
    messages = req.chat_body["messages"]
    assert [c["id"] for c in messages[0]["tool_calls"]] == ["a", "b"]
    assert [m["tool_call_id"] for m in messages[1:]] == ["a", "b"]


def test_json_schema_format_and_unsupported_fields():
    req = parse_responses_request(
        {
            "model": "m",
            "input": "x",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "r",
                    "schema": {"type": "object"},
                }
            },
        }
    )
    assert req.chat_body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "r", "schema": {"type": "object"}},
    }
    with pytest.raises(ResponsesProtocolError) as exc:
        parse_responses_request(
            {"model": "m", "input": "x", "previous_response_id": "r"}
        )
    assert exc.value.param == "previous_response_id"


def test_thinking_extension_reaches_chat_template_kwargs():
    base = {"model": "m", "input": "x"}
    # Clients that send only the standard reasoning field keep today's request.
    plain = parse_responses_request({**base, "reasoning": {"effort": "medium"}})
    assert "chat_template_kwargs" not in plain.chat_body

    top = parse_responses_request({**base, "enable_thinking": False})
    extra = parse_responses_request({**base, "extra_body": {"enable_thinking": False}})
    for req in (top, extra):
        assert req.chat_body["chat_template_kwargs"] == {
            "enable_thinking": False,
            "thinking": False,
        }

    merged = parse_responses_request(
        {
            **base,
            "enable_thinking": True,
            "chat_template_kwargs": {"reasoning_effort": "none", "thinking": False},
        }
    )
    assert merged.chat_body["chat_template_kwargs"] == {
        "reasoning_effort": "none",
        "enable_thinking": True,
        "thinking": True,
    }

    for field, value in (("enable_thinking", "no"), ("chat_template_kwargs", "{}")):
        with pytest.raises(ResponsesProtocolError) as exc:
            parse_responses_request({**base, field: value})
        assert exc.value.status_code == 400
        assert exc.value.param == field


def test_chat_to_response_maps_reasoning_text_and_calls():
    req = parse_responses_request({"model": "m", "input": "x", "tools": CODEX_TOOLS})
    response = chat_to_response(
        {
            "choices": [
                {
                    "message": {
                        "content": "hello",
                        "reasoning_content": "hmm",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "shell", "arguments": "{}"},
                            },
                            {
                                "id": "c2",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": json.dumps({"input": "PATCH"}),
                                },
                            },
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        },
        req,
    )
    assert response["status"] == "completed"
    assert [item["type"] for item in response["output"]] == [
        "reasoning",
        "message",
        "function_call",
        "custom_tool_call",
    ]
    assert response["output"][0]["content"] == [
        {"type": "reasoning_text", "text": "hmm"}
    ]
    assert response["output"][3]["input"] == "PATCH"
    assert response["usage"]["input_tokens"] == 3
    assert response["usage"]["output_tokens"] == 5


def test_chat_refusal_round_trips_as_assistant_history():
    req = parse_responses_request({"model": "m", "input": "x"})
    message = {"content": None, "refusal": "I cannot answer."}
    response = chat_to_response({"choices": [{"message": message}]}, req)
    (item,) = response["output"]
    assert item["type"] == "message"
    assert item["role"] == "assistant"
    assert item["content"] == [{"type": "refusal", "refusal": "I cannot answer."}]

    history = parse_responses_request({"model": "m", "input": response["output"]})
    assert history.chat_body["messages"] == [
        {"role": "assistant", "content": "I cannot answer."}
    ]


def test_truncated_chat_is_incomplete():
    req = parse_responses_request({"model": "m", "input": "x"})
    response = chat_to_response(
        {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]}, req
    )
    assert response["status"] == "incomplete"
    assert response["incomplete_details"] == {"reason": "max_output_tokens"}


@pytest.mark.asyncio
async def test_stream_reasoning_then_text_then_tool_call():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    events = await _collect(
        [
            {"choices": [{"delta": {"reasoning_content": "th"}}]},
            {"choices": [{"delta": {"reasoning_content": "ink"}}]},
            {"choices": [{"delta": {"content": "Bon"}}]},
            {"choices": [{"delta": {"content": "jour"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "function": {"name": "shell", "arguments": '{"a"'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": ":1}"}}
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 7}},
        ],
        req,
    )
    types = [e["type"] for e in events]
    assert types[:2] == ["response.created", "response.in_progress"]
    assert types[-1] == "response.completed"
    assert [e["sequence_number"] for e in events] == list(range(len(events)))

    # Every delta must follow the output_item.added of its own item.
    added = set()
    for e in events:
        if e["type"] == "response.output_item.added":
            added.add(e["item"]["id"])
        elif e["type"].endswith(".delta"):
            assert e["item_id"] in added, e

    final = events[-1]["response"]
    assert [item["type"] for item in final["output"]] == [
        "reasoning",
        "message",
        "function_call",
    ]
    assert final["output"][0]["content"][0]["text"] == "think"
    assert final["output"][1]["content"][0]["text"] == "Bonjour"
    assert final["output"][2]["arguments"] == '{"a":1}'
    assert final["output"][2]["call_id"] == "c1"
    assert final["usage"]["output_tokens"] == 7
    done_items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    assert done_items == final["output"], "Codex rebuilds history from output_item.done"


@pytest.mark.asyncio
async def test_stream_error_and_truncation():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    events = await _collect(
        [
            {"choices": [{"delta": {"content": "a"}}]},
            {"error": {"message": "This model's maximum context length is 8 tokens"}},
        ],
        req,
    )
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["error"]["code"] == "context_length_exceeded"

    events = await _collect(
        [{"choices": [{"delta": {"content": "a"}, "finish_reason": "length"}]}], req
    )
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"]["incomplete_details"] == {
        "reason": "max_output_tokens"
    }


async def _aiter(items):
    for item in items:
        yield item


def _make_app(monkeypatch, model, *, describe_model=None):
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._advanced_auth_service = None
    api._uid_to_model_name = {}

    class FakeSupervisor:
        async def resolve_token_router_runtime(self, model_uid):
            return None

    supervisor = FakeSupervisor()
    supervisor.describe_model = describe_model

    async def get_supervisor_ref(_self):
        return supervisor

    async def fake_require_model(*args, **kwargs):
        return model

    api._get_supervisor_ref = MethodType(get_supervisor_ref, api)
    monkeypatch.setattr(restful_api_module, "require_model", fake_require_model)
    app = FastAPI()
    app.add_api_route("/v1/responses", api.create_response, methods=["POST"])
    app.add_api_route("/v1/messages", api.create_message, methods=["POST"])
    return app


class FakeModel:
    uid = b"m-rep0"

    def __init__(self):
        self.calls = []
        self.released = 0
        self.abort_request = AsyncMock(return_value="DONE")
        self.is_vllm_backend = AsyncMock(return_value=False)

    async def chat(self, messages, kwargs, raw_params=None, request_id=None):
        self.calls.append((messages, kwargs, raw_params))
        if not kwargs.get("stream"):
            return json.dumps(
                {
                    "choices": [
                        {"message": {"content": "pong"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                }
            ).encode()

        async def chunks():
            yield 'data: {"choices":[{"delta":{"reasoning_content":"r"}}]}\n\n'
            yield 'data: {"choices":[{"delta":{"content":"po"}}]}\n\n'
            yield 'data: {"choices":[{"delta":{"content":"ng"},"finish_reason":"stop"}]}\n\n'
            yield 'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
            yield "data: [DONE]\n\n"

        return chunks()

    async def decrease_serve_count(self):
        self.released += 1


@pytest.fixture
def responses_effort(monkeypatch):
    model = FakeModel()
    describe_model = AsyncMock()
    app = _make_app(monkeypatch, model, describe_model=describe_model)

    async def post(**fields):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/responses", json={"model": "m", "input": "ping", **fields}
            )

    return post, model, describe_model


def _family_description(name):
    return next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == name
    ).to_description()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "family,effort,expected",
    [
        ("glm-5.3", "high", "high"),
        ("glm-5.3", "medium", "high"),
        ("DeepSeek-V4.1-Flash", "none", "none"),
        pytest.param("qwen3", "medium", None, id="qwen3-undeclared"),
    ],
)
async def test_responses_generation_with_effort(
    responses_effort, stream, family, effort, expected
):
    post, model, describe_model = responses_effort
    describe_model.return_value = _family_description(family)
    reasoning = {"effort": effort, "summary": "auto"}
    response = await post(model=family, reasoning=reasoning, stream=stream)
    assert response.status_code == 200, response.text
    _, config, raw_params = model.calls[0]
    for arguments in (config, raw_params):
        if expected is None:
            assert "chat_template_kwargs" not in arguments
        else:
            assert arguments["chat_template_kwargs"] == {"reasoning_effort": expected}
        assert "reasoning_effort" not in arguments

    if stream:
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1]["type"] == "response.completed"
        payload = events[-1]["response"]
    else:
        payload = response.json()
    assert payload["reasoning"] == reasoning


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["xhigh", 3])
async def test_responses_rejects_effort_before_generation(responses_effort, effort):
    post, model, describe_model = responses_effort
    describe_model.return_value = _family_description("glm-5.3")
    response = await post(reasoning={"effort": effort}, stream=True)
    assert response.status_code == 400, response.text
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["param"] == "reasoning.effort"
    assert not model.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields", [{}, {"reasoning": {"effort": None}}, {"reasoning": {"summary": "auto"}}]
)
async def test_responses_without_effort_skips_description(responses_effort, fields):
    post, model, describe_model = responses_effort
    response = await post(**fields)
    assert response.status_code == 200, response.text
    if fields:
        assert response.json()["reasoning"] == fields["reasoning"]
    describe_model.assert_not_awaited()
    _, config, raw_params = model.calls[0]
    for arguments in (config, raw_params):
        assert "chat_template_kwargs" not in arguments


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,status,retry_after",
    [
        (ModelNotReadyError, 503, "30"),
        (ValueError, 400, None),
        (RuntimeError, 500, None),
    ],
)
async def test_responses_effort_selected_replica_unavailable(
    monkeypatch, responses_effort, error, status, retry_after
):
    post, model, describe_model = responses_effort
    describe_model.side_effect = error("Replica description unavailable")
    monkeypatch.setattr(RESTfulAPI, "_report_error_event", AsyncMock())
    response = await post(reasoning={"effort": "high"}, stream=True)
    assert response.status_code == status, response.text
    assert response.headers.get("retry-after") == retry_after
    assert response.json()["error"]["param"] is None
    describe_model.assert_awaited_once_with("m", selected_replica_uid="m-rep0")
    assert not model.calls


@pytest.mark.asyncio
async def test_endpoint_non_stream_and_stream(monkeypatch):
    model = FakeModel()
    app = _make_app(monkeypatch, model)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/responses", json={"model": "m", "input": "ping"}
        )
        assert response.status_code == 200
        assert response.json()["output"][0]["content"][0]["text"] == "pong"

        response = await client.post(
            "/v1/responses", json={"model": "m", "input": "ping", "stream": True}
        )
        assert response.status_code == 200
        assert "event: response.completed" in response.text

        response = await client.post(
            "/v1/responses",
            json={"model": "m", "input": "x", "previous_response_id": "r"},
        )
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "previous_response_id"

    assert model.calls[0][0] == [{"role": "user", "content": "ping"}]
    assert model.released == 1


@pytest.mark.asyncio
async def test_openai_sdk_parses_both_modes(monkeypatch):
    openai = pytest.importorskip("openai")
    if not hasattr(openai.AsyncOpenAI, "responses"):
        pytest.skip("openai SDK without the Responses API")
    app = _make_app(monkeypatch, FakeModel())
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
    client = openai.AsyncOpenAI(
        api_key="x", base_url="http://test/v1", http_client=http_client
    )

    response = await client.responses.create(model="m", input="ping")
    assert response.output_text == "pong"
    assert response.usage.input_tokens == 3

    # The stream helper rebuilds a snapshot from events and rejects
    # out-of-order ones, so this checks the event sequence too.
    async with client.responses.stream(model="m", input="ping") as stream:
        deltas = [
            event.delta
            async for event in stream
            if event.type == "response.output_text.delta"
        ]
        final = await stream.get_final_response()
    assert deltas == ["po", "ng"]
    assert final.output_text == "pong"
    assert final.output[0].type == "reasoning"
    await http_client.aclose()


def test_text_then_calls_in_one_turn_stay_one_assistant_message():
    # Codex's prompt makes the model say something before calling a tool.
    req = parse_responses_request(
        {
            "model": "m",
            "input": [
                {"role": "user", "content": "go"},
                {
                    "type": "reasoning",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": "r"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Checking."}],
                },
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "f",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "c1", "output": "x"},
                {"type": "message", "role": "developer", "content": "<model_switch>"},
            ],
        }
    )
    assert req.chat_body["messages"] == [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "Checking.",
            "reasoning_content": "r",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
        {"role": "user", "content": "<model_switch>"},
    ]


def test_namespaced_tools_round_trip():
    tools = [
        {
            "type": "namespace",
            "name": "mcp__repl__",
            "description": "d",
            "tools": [
                {"type": "function", "name": "js", "parameters": {"type": "object"}}
            ],
        }
    ]
    req = parse_responses_request(
        {
            "model": "m",
            "tools": tools,
            "input": [
                {
                    "type": "function_call",
                    "call_id": "c",
                    "name": "js",
                    "namespace": "mcp__repl__",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "c", "output": "1"},
            ],
        }
    )
    assert req.chat_body["tools"][0]["function"]["name"] == "mcp__repl__js"
    assert (
        req.chat_body["messages"][0]["tool_calls"][0]["function"]["name"]
        == "mcp__repl__js"
    )
    response = chat_to_response(
        {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "c2",
                                "function": {
                                    "name": "mcp__repl__js",
                                    "arguments": "{}",
                                },
                            }
                        ]
                    }
                }
            ]
        },
        req,
    )
    call = response["output"][0]
    assert (call["type"], call["name"], call["namespace"]) == (
        "function_call",
        "js",
        "mcp__repl__",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_reject_ambiguous_tool_names(responses_effort, reverse):
    post, model, _ = responses_effort
    function = {"type": "function", "name": "files__read"}
    namespace = {
        "type": "namespace",
        "name": "files",
        "tools": [{"type": "custom", "name": "read"}],
    }
    response = await post(
        tools=[namespace, function] if reverse else [function, namespace],
        tool_choice={"type": "allowed_tools", "mode": "auto", "tools": [function]},
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == "tools"
    assert "files__read" in error["message"]
    assert not model.calls


def test_custom_input_given_as_json_string_and_item_reference():
    req = parse_responses_request(
        {
            "model": "m",
            "input": "x",
            "tools": CODEX_TOOLS,
            "tool_choice": {"type": "custom", "name": "apply_patch"},
        }
    )
    response = chat_to_response(
        {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "c",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": '"PATCH"',
                                },
                            }
                        ]
                    }
                }
            ]
        },
        req,
    )
    assert response["output"][0]["input"] == "PATCH"
    with pytest.raises(ResponsesProtocolError):
        parse_responses_request(
            {"model": "m", "input": [{"type": "item_reference", "id": "x"}]}
        )


@pytest.mark.asyncio
async def test_stream_parallel_calls_sharing_index_zero():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    fragment = lambda cid, args: {  # noqa: E731
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": cid,
                            "function": {"name": "f", "arguments": args},
                        }
                    ]
                }
            }
        ]
    }
    events = await _collect([fragment("a", '{"q":1}'), fragment("b", '{"q":2}')], req)
    final = events[-1]["response"]
    assert [(i["call_id"], i["arguments"]) for i in final["output"]] == [
        ("a", '{"q":1}'),
        ("b", '{"q":2}'),
    ]


def _call_fragment(cid, arguments, name=None, index=0):
    function = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    fragment = {"index": index, "function": function}
    if cid is not None:
        fragment["id"] = cid
    return fragment


def _tool_chunk(*fragments):
    return {"choices": [{"delta": {"tool_calls": list(fragments)}}]}


def _text_chunk(text: str) -> dict:
    return {"choices": [{"delta": {"content": text}}]}


def _assert_output_item_history(
    events: list[dict], item_types: list[str]
) -> list[dict]:
    output = events[-1]["response"]["output"]
    assert [item["type"] for item in output] == item_types
    done = [event for event in events if event["type"] == "response.output_item.done"]
    assert [event["output_index"] for event in done] == list(range(len(output)))
    assert [event["item"] for event in done] == output
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    return output


@pytest.mark.asyncio
async def test_stream_refusal_after_reasoning():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    events = await _collect(
        [
            {"choices": [{"delta": {"reasoning_content": "why"}}]},
            {"choices": [{"delta": {"refusal": "I cannot "}}]},
            {"choices": [{"delta": {"refusal": "answer."}, "finish_reason": "stop"}]},
        ],
        req,
    )
    _, item = _assert_output_item_history(events, ["reasoning", "message"])
    part = {"type": "refusal", "refusal": "I cannot answer."}
    assert item["content"] == [part]
    added, first, second, done, closed = [
        event for event in events if event.get("item_id") == item["id"]
    ]
    assert added["part"] == {"type": "refusal", "refusal": ""}
    assert first["type"] == second["type"] == "response.refusal.delta"
    assert [first["delta"], second["delta"]] == ["I cannot ", "answer."]
    assert done["type"] == "response.refusal.done"
    assert done["refusal"] == part["refusal"]
    assert closed["part"] == part


@pytest.mark.asyncio
async def test_stream_preserves_many_deltas_and_completed_items():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    reasoning = ["why ", "文"] * 128
    text = ["a", "\r", "\n", "🙂"] * 64 + ["tail"]
    arguments = ['{"q":"', *["xy"] * 257, '"}']
    chunks = [{"choices": [{"delta": {"reasoning_content": p}}]} for p in reasoning]
    chunks.extend(_text_chunk(p) for p in text)
    chunks.extend(_tool_chunk(_call_fragment("a", p, "f")) for p in arguments)
    events = await _collect(chunks, req)

    output = _assert_output_item_history(
        events, ["reasoning", "message", "function_call"]
    )
    for kind, parts in [
        ("reasoning_text", reasoning),
        ("output_text", text),
        ("function_call_arguments", arguments),
    ]:
        assert [
            e["delta"] for e in events if e["type"] == f"response.{kind}.delta"
        ] == parts
    assert output[0]["content"][0]["text"] == "".join(reasoning)
    assert output[1]["content"][0]["text"] == "".join(text)
    assert output[2]["arguments"] == "".join(arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "order,finish_reason,ready_before_eof",
    [
        pytest.param(("text",), "stop", [], id="text-only"),
        pytest.param(("text", "first call"), "stop", [0], id="text-first"),
        pytest.param(
            ("reasoning", "text", "first call"), "stop", [0, 1], id="reasoning-first"
        ),
        pytest.param(("first call", "text"), "stop", [], id="call-text"),
        pytest.param(("first call", "reasoning"), "stop", [], id="call-reasoning"),
        pytest.param(
            ("first call", "text", "second call"), "stop", [], id="call-text-call"
        ),
        pytest.param(
            ("first call", "second call", "text"), "stop", [], id="call-call-text"
        ),
        # This order comes from the shipped DeepSeek V4.1 argument-stream fixture.
        pytest.param(
            ("first call", "text", "second call", "tail"),
            "tool_calls",
            [],
            id="deepseek-interleaved",
        ),
        pytest.param(
            ("first call", "text", "second call", "tail"), "length", [], id="truncated"
        ),
    ],
)
async def test_stream_output_item_done_matches_final_output(
    order: tuple[str, ...], finish_reason: str, ready_before_eof: list[int]
) -> None:
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    parts = {
        "first call": (_tool_chunk(_call_fragment("a", "{}", "f")), "function_call"),
        "second call": (
            _tool_chunk(_call_fragment("b", "{}", "g", 1)),
            "function_call",
        ),
        "text": (_text_chunk(" between "), "message"),
        "tail": (_text_chunk(" tail"), "message"),
        "reasoning": (
            {"choices": [{"delta": {"reasoning_content": "r"}}]},
            "reasoning",
        ),
    }
    events: list[dict] = []

    async def source():
        for part in order:
            yield parts[part][0]
        assert [
            event["output_index"]
            for event in events
            if event["type"] == "response.output_item.done"
        ] == ready_before_eof
        yield {"choices": [{"delta": {}, "finish_reason": finish_reason}]}

    async for event in responses_stream_events(source(), req):
        events.append(json.loads(event["data"]))

    if finish_reason == "length":
        assert events[-1]["type"] == "response.incomplete"
        assert events[-1]["response"]["incomplete_details"] == {
            "reason": "max_output_tokens"
        }
    else:
        assert events[-1]["type"] == "response.completed"
    _assert_output_item_history(events, [parts[part][1] for part in order])


@pytest.mark.asyncio
async def test_replay_interleaved_calls_keeps_their_results_in_one_turn() -> None:
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    events = await _collect(
        [
            {"choices": [{"delta": {"reasoning_content": "plan"}}]},
            _tool_chunk(_call_fragment("a", "{}", "f")),
            _text_chunk("Checking "),
            {"choices": [{"delta": {"reasoning_content": "verify"}}]},
            _tool_chunk(_call_fragment("b", "{}", "g", 1)),
            _text_chunk("both."),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ],
        req,
    )
    history = [
        *events[-1]["response"]["output"],
        {"type": "function_call_output", "call_id": "a", "output": "1"},
        {"type": "function_call_output", "call_id": "b", "output": "2"},
    ]
    replay = parse_responses_request({"model": "m", "input": history})
    assistant, first, second = replay.chat_body["messages"]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "Checking both."
    assert assistant["reasoning_content"] == "plan\nverify"
    assert [call["id"] for call in assistant["tool_calls"]] == ["a", "b"]
    assert first == {"role": "tool", "tool_call_id": "a", "content": "1"}
    assert second == {"role": "tool", "tool_call_id": "b", "content": "2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_id", ["a", None], ids=["explicit-id", "late-id"])
async def test_stream_resumed_call_keeps_its_place_after_text(first_id):
    req = parse_responses_request(
        {"model": "m", "input": "x", "stream": True, "tools": CODEX_TOOLS}
    )
    events = await _collect(
        [
            _tool_chunk(_call_fragment(first_id, '{"q":', "lookup")),
            _tool_chunk(_call_fragment("a", "1")),
            _text_chunk("Checking."),
            _tool_chunk(_call_fragment("b", '{"input":"one', "apply_patch")),
            _tool_chunk(_call_fragment("a", "}")),
            _tool_chunk(_call_fragment("b", r'\ntwo"}')),
        ],
        req,
    )
    added = [event for event in events if event["type"] == "response.output_item.added"]
    assert [event["output_index"] for event in added] == [0, 1, 2]
    for event_type in ("response.output_text.done", "response.content_part.done"):
        (text_done,) = (event for event in events if event["type"] == event_type)
        assert text_done["sequence_number"] < added[2]["sequence_number"]

    function, _, custom = _assert_output_item_history(
        events, ["function_call", "message", "custom_tool_call"]
    )
    assert function["id"] == added[0]["item"]["id"]
    assert function["call_id"] == added[0]["item"]["call_id"]
    assert function["arguments"] == '{"q":1}'
    assert custom["id"] == added[2]["item"]["id"]
    assert custom["call_id"] == "b"
    assert custom["input"] == "one\ntwo"
    types = [event["type"] for event in events]
    assert types.index("response.function_call_arguments.done") < types.index(
        "response.output_item.done"
    )


@pytest.mark.asyncio
async def test_stream_error_emits_only_closed_items_once():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    events = await _collect(
        [
            _text_chunk("Before."),
            _tool_chunk(_call_fragment("a", '{"q":', "f")),
            _text_chunk("Checking."),
            {"choices": [{"delta": {"reasoning_content": "r"}}]},
            {"error": {"message": "boom"}},
        ],
        req,
    )
    types = [e["type"] for e in events]
    assert types[-2:] == ["response.output_item.done", "response.failed"]
    assert "response.function_call_arguments.done" not in types
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    output = events[-1]["response"]["output"]
    assert [item["content"][0]["text"] for item in output] == ["Before.", "Checking."]
    done = [e for e in events if e["type"] == "response.output_item.done"]
    assert [e["output_index"] for e in done] == [0, 2]
    assert [e["item"] for e in done] == output


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_index", [True, False])
async def test_interleaved_calls_keep_their_output_items(shared_index):
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    second = 0 if shared_index else 1
    chunks = [
        {"choices": [{"delta": {"content": "Checking"}}]},
        _tool_chunk(
            _call_fragment("a", '{"q":', "lookup"),
            _call_fragment("b", '{"q":', "lookup", second),
        ),
        _tool_chunk(_call_fragment("a", '{"city":"東京"')),
        _tool_chunk(_call_fragment("", "}}")),
        _tool_chunk(_call_fragment("b", '"Rome"', index=second)),
        _tool_chunk(_call_fragment(None, "}", index=second)),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    events = await _collect(chunks, req)
    added = [
        e
        for e in events
        if e["type"] == "response.output_item.added"
        and e["item"]["type"] == "function_call"
    ]
    assert [(e["output_index"], e["item"]["call_id"]) for e in added] == [
        (1, "a"),
        (2, "b"),
    ]
    first_id, second_id = [e["item"]["id"] for e in added]
    deltas = [
        (e["output_index"], e["item_id"], e["delta"])
        for e in events
        if e["type"] == "response.function_call_arguments.delta"
    ]
    assert deltas == [
        (1, first_id, '{"q":'),
        (2, second_id, '{"q":'),
        (1, first_id, '{"city":"東京"'),
        (1, first_id, "}}"),
        (2, second_id, '"Rome"'),
        (2, second_id, "}"),
    ]
    done = [
        (e["output_index"], e["item_id"], e["arguments"])
        for e in events
        if e["type"] == "response.function_call_arguments.done"
    ]
    assert done == [
        (1, first_id, '{"q":{"city":"東京"}}'),
        (2, second_id, '{"q":"Rome"}'),
    ]
    output = events[-1]["response"]["output"]
    assert [
        e["item"] for e in events if e["type"] == "response.output_item.done"
    ] == output
    assert [(i["call_id"], i["id"], i["arguments"]) for i in output[1:]] == [
        ("a", first_id, '{"q":{"city":"東京"}}'),
        ("b", second_id, '{"q":"Rome"}'),
    ]


@pytest.mark.asyncio
async def test_interleaved_custom_call_keeps_its_type_and_input():
    req = parse_responses_request(
        {"model": "m", "input": "x", "stream": True, "tools": CODEX_TOOLS}
    )
    events = await _collect(
        [
            _tool_chunk(_call_fragment("a", '{"input":"one', "apply_patch")),
            _tool_chunk(_call_fragment("b", '{"command":[', "shell")),
            _tool_chunk(_call_fragment("a", r'\ntwo"}')),
            _tool_chunk(_call_fragment("b", '"ls"]}')),
        ],
        req,
    )
    custom, function = _assert_output_item_history(
        events, ["custom_tool_call", "function_call"]
    )
    assert custom["call_id"] == "a"
    assert custom["input"] == "one\ntwo"
    deltas = [e for e in events if e["type"] == "response.custom_tool_call_input.delta"]
    done = [e for e in events if e["type"] == "response.custom_tool_call_input.done"]
    assert "".join(e["delta"] for e in deltas) == custom["input"]
    assert [e["input"] for e in done] == [custom["input"]]
    for event in deltas + done:
        assert event["item_id"] == custom["id"]
        assert event["output_index"] == 0
    closed = next(e for e in events if e["type"] == "response.output_item.done")
    assert deltas[-1]["sequence_number"] < done[0]["sequence_number"]
    assert done[0]["sequence_number"] < closed["sequence_number"]
    assert function["call_id"] == "b"
    assert function["arguments"] == '{"command":["ls"]}'
    assert [
        e["delta"]
        for e in events
        if e["type"] == "response.function_call_arguments.delta"
    ] == ['{"command":[', '"ls"]}']


@pytest.mark.asyncio
async def test_empty_custom_input_still_emits_done():
    req = parse_responses_request(
        {"model": "m", "input": "x", "stream": True, "tools": CODEX_TOOLS}
    )
    events = await _collect(
        [_tool_chunk(_call_fragment("a", '{"input":""}', "apply_patch"))], req
    )
    (custom,) = _assert_output_item_history(events, ["custom_tool_call"])
    inputs = [
        e for e in events if e["type"].startswith("response.custom_tool_call_input.")
    ]
    assert [e["type"] for e in inputs] == ["response.custom_tool_call_input.done"]
    assert inputs[0]["input"] == custom["input"] == ""
    assert inputs[0]["item_id"] == custom["id"]


@pytest.mark.asyncio
async def test_interleaved_calls_with_late_first_id():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    events = await _collect(
        [
            _tool_chunk(_call_fragment(None, '{"x":', "f")),
            _tool_chunk(_call_fragment("a", "1")),
            _tool_chunk(_call_fragment("b", "{}", "g")),
            _tool_chunk(_call_fragment("a", "}")),
        ],
        req,
    )
    # The client already received a generated ID before the upstream ID arrived.
    first = next(e["item"] for e in events if e["type"] == "response.output_item.added")
    a, b = events[-1]["response"]["output"]
    assert a["call_id"] == first["call_id"]
    assert a["id"] == first["id"]
    assert a["arguments"] == '{"x":1}'
    assert b["call_id"] == "b"
    assert b["arguments"] == "{}"


@pytest.mark.asyncio
async def test_stream_closes_upstream_on_error():
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    closed = []

    async def source():
        try:
            yield {"error": {"message": "boom"}}
            yield {"choices": []}
        finally:
            closed.append(True)

    events = _events([item async for item in responses_stream_events(source(), req)])
    assert events[-1]["type"] == "response.failed"
    assert closed == [True], "serve count is released when the stream ends, not at GC"


@pytest.mark.asyncio
async def test_context_length_error_is_400_with_code(monkeypatch):
    class TooLong(FakeModel):
        async def chat(self, messages, kwargs, raw_params=None, request_id=None):
            raise RuntimeError("This model's maximum context length is 8 tokens")

    api_app = _make_app(monkeypatch, TooLong())

    async def no_last_error(self, uid, exc):
        return exc

    monkeypatch.setattr(RESTfulAPI, "_get_model_last_error", no_last_error)
    monkeypatch.setattr(RESTfulAPI, "_report_error_event", lambda *a, **k: _noop())
    transport = httpx.ASGITransport(app=api_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/responses", json={"model": "m", "input": "x"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/v1/responses", "/v1/messages"])
@pytest.mark.parametrize("stream", [False, True, "startup"])
@pytest.mark.parametrize(
    "exception,status",
    [(ContextLengthExceeded, 400), (RuntimeError, 500), (RuntimeError, 429)],
)
async def test_context_exception_endpoint_classification(
    monkeypatch, endpoint, stream, exception, status
):
    # The multimodal helper's exact message; a plain RuntimeError must stay 500.
    error = exception(
        "Rate limit reached"
        if status == 429
        else "Prompt length 8 reaches or exceeds context_length 8, leaving no output capacity."
    )

    class FailingModel(FakeModel):
        async def chat(self, *args, **kwargs):
            async def chunks():
                raise error
                yield  # pragma: no cover

            if stream is True:
                return chunks()
            raise error

    monkeypatch.setattr(RESTfulAPI, "_report_error_event", AsyncMock())
    app = _make_app(monkeypatch, FailingModel())
    body = {"model": "m", "stream": bool(stream)}
    if endpoint == "/v1/responses":
        body["input"] = "x"
        code_key = "code"
        expected = "context_length_exceeded" if status == 400 else "server_error"
        if status == 429:
            expected = "rate_limit_exceeded"
    else:
        body.update(messages=[{"role": "user", "content": "x"}], max_tokens=6)
        code_key = "type"
        expected = "invalid_request_error" if status == 400 else "api_error"
        if status == 429 and stream is not True:
            expected = "rate_limit_error"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            endpoint, json=body, headers={"anthropic-version": "2023-06-01"}
        )
    assert response.status_code == (200 if stream is True else status)
    if stream is True:
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        event = events[-1]
        if endpoint == "/v1/responses":
            assert event["type"] == "response.failed"
            error_body = event["response"]["error"]
        else:
            assert event["type"] == "error"
            error_body = event["error"]
    else:
        error_body = response.json()["error"]
    assert error_body[code_key] == expected
    expected_message = (
        CONTEXT_LENGTH_EXCEEDED_DETAIL
        if endpoint == "/v1/messages" and status == 400 and stream is not True
        else str(error)
    )
    assert error_body["message"] == expected_message


async def _noop():
    return None


@pytest.mark.asyncio
async def test_stream_call_continued_with_empty_ids_stays_one_call():
    # Some backends repeat the call with id="" and name=None on later fragments.
    req = parse_responses_request({"model": "m", "input": "x", "stream": True})
    first = {
        "index": 0,
        "id": "call_8f",
        "function": {"name": "weather", "arguments": '{"city":'},
    }
    rest = {
        "index": 0,
        "id": "",
        "function": {"name": None, "arguments": ' "Hangzhou"}'},
    }
    events = await _collect(
        [
            {"choices": [{"delta": {"tool_calls": [first]}}]},
            {"choices": [{"delta": {"tool_calls": [rest]}}]},
        ],
        req,
    )
    output = events[-1]["response"]["output"]
    assert [(i["call_id"], i["name"], i["arguments"]) for i in output] == [
        ("call_8f", "weather", '{"city": "Hangzhou"}')
    ]


def test_cached_tokens_passed_through():
    req = parse_responses_request({"model": "m", "input": "x"})
    reported = chat_to_response(
        {
            "choices": [{"message": {"content": "a"}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 8},
            },
        },
        req,
    )
    assert reported["usage"]["input_tokens_details"] == {"cached_tokens": 8}
    unreported = chat_to_response(
        {
            "choices": [{"message": {"content": "a"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        },
        req,
    )
    assert unreported["usage"]["input_tokens_details"] == {"cached_tokens": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase,stall_abort",
    [
        ("before_body", False),
        ("send", False),
        ("next_item", False),
        ("error", False),
        ("error_payload", False),
        ("complete", False),
        ("late_disconnect", False),
        ("close_failure", False),
        ("before_body", True),
        ("send", True),
    ],
)
async def test_responses_stream_lifecycle(monkeypatch, phase, stall_abort):
    from starlette.requests import Request
    from xoscar.api import IteratorWrapper

    model = FakeModel()
    gate, reading = asyncio.Event(), asyncio.Event()
    finalized = []
    abort_release = asyncio.Event()
    abort_rpc = None

    if stall_abort:
        controller_type = streaming._SSERequestAbortController

        def short_abort_timeout(*args, **kwargs):
            # Shorten an existing bound without adding one on unfixed code.
            if "abort_timeout" in kwargs:
                assert kwargs["abort_timeout"] == 5
                kwargs["abort_timeout"] = 0.01
            return controller_type(*args, **kwargs)

        monkeypatch.setattr(
            streaming, "_SSERequestAbortController", short_abort_timeout
        )

        async def stalled_abort(_request_id):
            nonlocal abort_rpc
            # A timed-out caller need not stop the RPC on the remote worker.
            abort_rpc = asyncio.create_task(abort_release.wait())
            await asyncio.shield(abort_rpc)

        model.abort_request.side_effect = stalled_abort

    async def chunks():
        try:
            yield {"choices": [{"delta": {"content": "pong"}}]}
            if phase == "next_item":
                reading.set()
                await asyncio.Event().wait()
            if phase == "error":
                raise RuntimeError("stream failed")
            if phase == "error_payload":
                yield {"error": {"message": "stream failed"}}
                pytest.fail("An error payload must end protocol conversion")
            yield {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }
        finally:
            await asyncio.sleep(0)
            finalized.append(True)
            if phase == "close_failure":
                raise RuntimeError("close failed")

    source = chunks()

    async def next_chunk(_uid):
        return await anext(source)

    async def destroy_source(_uid):
        await asyncio.sleep(0)
        await source.aclose()

    async def release():
        await asyncio.sleep(0)
        model.released += 1

    iterator = IteratorWrapper("stream", "unused", "m")
    iterator._actor_ref = model
    model.__xoscar_next__ = AsyncMock(side_effect=next_chunk)
    model.__xoscar_destroy_generator__ = AsyncMock(side_effect=destroy_source)
    model.decrease_serve_count = AsyncMock(side_effect=release)
    model.chat = AsyncMock(return_value=iterator)
    app = _make_app(monkeypatch, model)
    api = next(r.endpoint.__self__ for r in app.routes if r.path == "/v1/responses")
    body = json.dumps({"model": "m", "input": "ping", "stream": True}).encode()

    async def request_body():
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {"type": "http", "method": "POST", "path": "/v1/responses"}
    response = await api.create_response(
        Request({**scope, "headers": [(b"x-request-id", b"external")]}, request_body)
    )
    sent = []

    async def receive():
        await gate.wait()
        if phase == "next_item":
            await reading.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start" and phase == "before_body":
            gate.set()
            await asyncio.Event().wait()
        if message["type"] == "http.response.body" and message.get("body"):
            sent.append(message["body"])
            if phase in {"send", "next_item", "close_failure"}:
                gate.set()
                if phase != "next_item":
                    await asyncio.Event().wait()
            if (
                phase == "late_disconnect"
                and b"event: response.completed" in message["body"]
            ):
                gate.set()
                await asyncio.Event().wait()

    response_task = asyncio.create_task(response(scope, receive, send))
    try:
        with patch.object(iterator, "destroy", wraps=iterator.destroy) as destroy:
            if stall_abort:
                # Do not cancel the response on failure: teardown unblocks the RPC.
                await asyncio.wait([response_task], timeout=1)
                destroy.assert_awaited_once()
                model.decrease_serve_count.assert_awaited_once()
                assert abort_rpc is not None and not abort_rpc.done()
                assert not abort_release.is_set()
                assert response_task.done()
            await asyncio.wait_for(asyncio.shield(response_task), 5)
            await response.background()
            await response.background()
            destroy.assert_awaited_once()
            assert iterator._gc_destroy is False
            iterator.__del__()
            destroy.assert_awaited_once()
        model.decrease_serve_count.assert_awaited_once()
        assert model.released == 1
        assert len(finalized) == (0 if phase == "before_body" else 1)
        if phase == "before_body":
            model.__xoscar_next__.assert_not_awaited()
        call = model.chat.await_args
        request_id = call.kwargs["request_id"]
        assert request_id and request_id != "external"
        assert "request_id" not in call.args[1]
        assert "request_id" not in call.kwargs["raw_params"]
        if phase in {"complete", "late_disconnect"}:
            model.abort_request.assert_not_awaited()
            events = [
                json.loads(line[6:])
                for line in b"".join(sent).decode().splitlines()
                if line.startswith("data: ")
            ]
            final = events[-1]["response"]
            assert final["status"] == "completed"
            assert final["output"][0]["content"][0]["text"] == "pong"
            assert final["usage"]["total_tokens"] == 4
        else:
            model.abort_request.assert_awaited_once_with(request_id)
        if phase in {"error", "error_payload"}:
            assert b"event: response.failed" in b"".join(sent)
            assert b"event: response.completed" not in b"".join(sent)
    finally:
        abort_release.set()
        await asyncio.wait_for(response_task, 5)
        if abort_rpc is not None:
            await abort_rpc
        # Failed assertions must not let GC hide missing deterministic cleanup.
        iterator._gc_destroy = False
        try:
            await source.aclose()
        except RuntimeError:
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [True, False])
async def test_non_stream_disconnect_aborts_vllm_generation(monkeypatch, disconnect):
    model = FakeModel()
    model.is_vllm_backend = AsyncMock(return_value=True)
    reply, started, release = model.chat, asyncio.Event(), asyncio.Event()

    async def generate(*args, **kwargs):
        started.set()
        await release.wait()
        return await reply(*args, **kwargs)

    model.chat = AsyncMock(side_effect=generate)
    if not disconnect:
        release.set()
    app = _make_app(monkeypatch, model)
    body = json.dumps({"model": "m", "input": "ping"}).encode()
    requests = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        if requests:
            return requests.pop()
        await started.wait()
        if not disconnect:
            await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/responses",
        "query_string": b"",
        "headers": [(b"x-request-id", b"external")],
    }
    await asyncio.wait_for(app(scope, receive, send), 5)
    if disconnect:
        assert sent[0]["status"] == 499
        request_id = model.chat.await_args.kwargs["request_id"]
        assert request_id and request_id != "external"
        model.abort_request.assert_awaited_once_with(request_id)
    else:
        assert sent[0]["status"] == 200
        payload = json.loads(sent[1]["body"])
        assert payload["output"][0]["content"][0]["text"] == "pong"
        model.abort_request.assert_not_awaited()


def test_malformed_tools_and_history_items():
    with pytest.raises(ResponsesProtocolError) as exc:
        parse_responses_request({"model": "m", "input": "x", "tools": {"a": 1}})
    assert exc.value.param == "tools"

    req = parse_responses_request(
        {
            "model": "m",
            "input": [
                {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                {"type": "reasoning", "summary": "oops", "content": [{"text": 5}]},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "next"},
            ],
        }
    )
    assert req.chat_body["messages"] == [
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "next"},
    ]


IMAGE = "data:image/png;base64,iVBORw0KGgo="


def test_image_tool_outputs_reach_the_model():
    call = {"type": "function_call", "call_id": "c1", "name": "view_image"}
    req = parse_responses_request(
        {
            "model": "m",
            "input": [
                {"role": "user", "content": "look"},
                {**call, "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": [{"type": "input_image", "image_url": IMAGE}],
                },
                {
                    "type": "custom_tool_call",
                    "call_id": "c2",
                    "name": "shot",
                    "input": "",
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "c2",
                    "output": [
                        {"type": "input_text", "text": "saved"},
                        {"type": "input_image", "image_url": IMAGE},
                    ],
                },
            ],
        }
    )
    messages = req.chat_body["messages"]
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert messages[2]["content"] == "The tool returned 1 image(s)."
    assert messages[5]["content"] == "saved"
    for images in (messages[3]["content"], messages[6]["content"]):
        assert images[1] == {"type": "image_url", "image_url": {"url": IMAGE}}

    with pytest.raises(ResponsesProtocolError):
        parse_responses_request(
            {
                "model": "m",
                "input": [
                    {**call, "arguments": "{}"},
                    {
                        "type": "function_call_output",
                        "call_id": "c1",
                        "output": [{"type": "input_file", "file_id": "f"}],
                    },
                ],
            }
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "tools,choice",
    [
        (None, "required"),
        ([], {"type": "function", "name": "call_control"}),
        (CODEX_TOOLS, {"type": "custom", "name": "shell"}),
        (
            CODEX_TOOLS,
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "apply_patch"}],
            },
        ),
        ([{"type": "web_search"}], {"type": "web_search"}),
        (
            [{"type": "web_search"}],
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "web_search"}],
            },
        ),
    ],
)
async def test_reject_tool_choice_without_matching_tools(
    responses_effort, stream, tools, choice
):
    post, model, _ = responses_effort
    response = await post(tools=tools, tool_choice=choice, stream=stream)

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "tool_choice"
    assert not model.calls


@pytest.mark.parametrize("choice", [None, "auto", "none"])
def test_optional_tool_choice_without_callable_tools(choice):
    req = parse_responses_request(
        {"model": "m", "input": "Where am I?", "tools": [], "tool_choice": choice}
    )
    assert "tools" not in req.chat_body
    assert "tool_choice" not in req.chat_body


def test_allowed_tools_narrow_the_tool_list():
    tools = [
        {"type": "function", "name": "read_status", "parameters": {}},
        {"type": "function", "name": "delete_record", "parameters": {}},
    ]

    def convert(choice):
        body = parse_responses_request(
            {"model": "m", "input": "x", "tools": tools, "tool_choice": choice}
        ).chat_body
        return [t["function"]["name"] for t in body.get("tools", [])], body.get(
            "tool_choice"
        )

    allowed = [{"type": "function", "name": "read_status"}]
    assert convert({"type": "allowed_tools", "mode": "required", "tools": allowed}) == (
        ["read_status"],
        "required",
    )
    assert convert({"type": "allowed_tools", "mode": "auto", "tools": allowed}) == (
        ["read_status"],
        "auto",
    )
    assert convert({"type": "function", "name": "delete_record"}) == (
        ["read_status", "delete_record"],
        {"type": "function", "function": {"name": "delete_record"}},
    )
    for bad in (
        {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": "nope"}],
        },
        {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "web_search"}],
        },
        {"type": "web_search_preview"},
    ):
        with pytest.raises(ResponsesProtocolError) as exc:
            convert(bad)
        assert exc.value.param == "tool_choice"


def test_parallel_tool_calls_is_forwarded_with_tools():
    tools = [{"type": "function", "name": "get_weather", "parameters": {}}]

    def body(**extra):
        return parse_responses_request({"model": "m", "input": "x", **extra}).chat_body

    assert body(tools=tools, parallel_tool_calls=False)["parallel_tool_calls"] is False
    assert body(tools=tools, parallel_tool_calls=True)["parallel_tool_calls"] is True
    assert "parallel_tool_calls" not in body(tools=tools)
    # Chat completions only accept parallel_tool_calls together with tools.
    assert "parallel_tool_calls" not in body(parallel_tool_calls=False)
    assert "parallel_tool_calls" not in body(
        tools=[{"type": "web_search"}], parallel_tool_calls=False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_responses_echoes_integers_outside_64bit_range(responses_effort, stream):
    post, _, _ = responses_effort
    upper = 2**64
    lower = -(2**63) - 1
    tools = [
        {
            "type": "function",
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "integer",
                        "exclusiveMaximum": upper,
                        "exclusiveMinimum": lower,
                    }
                },
            },
        }
    ]

    response = await post(tools=tools, stream=stream)
    assert response.status_code == 200, response.text

    if stream:
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        payload = events[-1]["response"]
    else:
        payload = response.json()

    id_schema = payload["tools"][0]["parameters"]["properties"]["id"]
    assert id_schema["exclusiveMaximum"] == upper
    assert id_schema["exclusiveMinimum"] == lower


def test_json_response_large_int_fallback():
    upper = 2**64
    lower = -(2**63) - 1
    rendered = JSONResponse({"object": "response", "bounds": [upper, lower]}).body
    assert json.loads(rendered) == {"object": "response", "bounds": [upper, lower]}

    with pytest.raises(TypeError):
        JSONResponse({"object": "other", "n": upper})

    with pytest.raises(TypeError):
        JSONResponse({"object": "response", "bad": object()})
