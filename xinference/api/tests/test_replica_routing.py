# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Run protocol conversion and real Supervisor selection against CPU-only doubles."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from xinference.api import restful_api
from xinference.api.restful_api import RESTfulAPI
from xinference.core.supervisor import SupervisorActor

CHAT = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]
TOOL = {"type": "function", "function": {"name": "weather"}}


@pytest.fixture
async def cluster(monkeypatch):
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._advanced_auth_service = None
    api._uid_to_model_name = {}
    api._report_error_event = AsyncMock()
    sup = SupervisorActor.__new__(SupervisorActor)
    sup._pd_model_mapping = {}
    info = sup._build_replica_info(2)
    info.replica_capabilities = {
        0: frozenset(),
        1: frozenset(
            {
                "tools",
                "cache_salt",
                "logprobs",
                "n",
                "guided_decoding",
                "prompt_logprobs",
                "response_format",
                "priority",
            }
        ),
    }
    sup._model_uid_to_replica_info = {"mixed-api": info}
    sup._xavier_cache_mapping = {"mixed-api": object()}
    sup._replica_model_uid_to_worker = {}
    api._get_supervisor_ref = AsyncMock(return_value=sup)
    reply = json.dumps(
        {
            "model": "mixed-api",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }
    ).encode()
    models = []
    for idx in range(2):
        uid = f"mixed-api-rep{idx}"
        model = SimpleNamespace(
            uid=uid.encode(),
            is_vllm_backend=AsyncMock(return_value=bool(idx)),
            get_chat_routing_load=AsyncMock(return_value=idx),
            reserve_chat_request=AsyncMock(return_value=True),
            release_chat_reservation=AsyncMock(),
            is_transformers_batching_enabled=AsyncMock(return_value=False),
            chat=AsyncMock(return_value=reply),
            generate=AsyncMock(return_value=b'{"choices":[]}'),
        )
        models.append(model)
        sup._replica_model_uid_to_worker[uid] = SimpleNamespace(
            get_model=AsyncMock(return_value=model),
            describe_model=AsyncMock(
                return_value={"model_family": "qwen3", "supports_chat_tools": True}
            ),
        )

    app = FastAPI()
    app.post(CHAT)(api.create_chat_completion)
    app.post("/v1/completions")(api.create_completion)
    app.post("/v1/responses")(api.create_response)
    app.post("/v1/messages")(api.create_message)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client, info, models


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [CHAT, "/v1/completions"])
async def test_new_adapter_can_opt_in_to_multiple_choices(cluster, endpoint):
    client, info, (first, second) = cluster
    info.replica_capabilities = {0: frozenset({"n"}), 1: frozenset()}
    body = {"messages": MESSAGES} if endpoint == CHAT else {"prompt": "hi"}
    result = await client.post(endpoint, json={"model": "mixed-api", "n": 2, **body})
    assert result.status_code == 200, result.text
    call = first.chat if endpoint == CHAT else first.generate
    assert call.await_args.args[1]["n"] == 2
    second.chat.assert_not_awaited()
    second.generate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint, body, option",
    [
        (CHAT, {"messages": MESSAGES, "tools": [TOOL]}, "tools"),
        (CHAT, {"messages": MESSAGES, "priority": -2}, "priority"),
        (CHAT, {"messages": MESSAGES, "prompt_logprobs": 0}, "prompt_logprobs"),
        (
            CHAT,
            {"messages": MESSAGES, "extra_body": {"prompt_logprobs": 1}},
            "prompt_logprobs",
        ),
        (CHAT, {"messages": MESSAGES, "guided_json": {}}, "guided_json"),
        (
            CHAT,
            {"messages": MESSAGES, "extra_body": {"guided_json": {}}},
            "guided_json",
        ),
        ("/v1/completions", {"prompt": "x", "guided_json": {}}, "guided_json"),
        ("/v1/completions", {"prompt": "x", "prompt_logprobs": 1}, "prompt_logprobs"),
        (CHAT, {"messages": MESSAGES, "logprobs": True}, "logprobs"),
        (
            CHAT,
            {"messages": MESSAGES, "routing_key": "sticky", "cache_salt": "scope"},
            "cache_salt",
        ),
        (CHAT, {"messages": MESSAGES, "n": 2}, "n"),
        (
            CHAT,
            {"messages": MESSAGES, "extra_body": {"guided_regex": "ab+"}},
            "guided_regex",
        ),
        ("/v1/completions", {"prompt": "hi", "logprobs": 0}, "logprobs"),
        (
            "/v1/responses",
            {
                "input": "hi",
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "result",
                        "schema": {"type": "object"},
                    }
                },
            },
            "response_format",
        ),
        (
            "/v1/messages",
            {
                "messages": MESSAGES,
                "tools": [{"name": "weather", "input_schema": {"type": "object"}}],
                "max_tokens": 32,
            },
            "tools",
        ),
    ],
)
async def test_protocol_routes_before_dispatch(cluster, endpoint, body, option):
    client, _, (trt, vllm) = cluster
    response = await client.post(
        endpoint,
        json={"model": "mixed-api", **body},
        headers={"anthropic-version": "2023-06-01"},
    )
    assert response.status_code == 200, response.text
    trt.chat.assert_not_awaited()
    trt.generate.assert_not_awaited()
    call = vllm.generate if endpoint == "/v1/completions" else vllm.chat
    call.assert_awaited_once()
    config = call.await_args.args[1]
    assert option in config
    if option in {"guided_json", "prompt_logprobs"}:
        assert config[option] == body.get("extra_body", body)[option]
    assert "required_features" not in config
    assert "required_features" not in call.await_args.kwargs["raw_params"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"logprobs": True},
        {"tools": [TOOL], "tool_choice": "required"},
        {"lora_name": "private-adapter"},
        {"response_format": {"type": "json_object"}, "routing_key": "sticky"},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "private-image"}}
                    ],
                }
            ]
        },
    ],
)
async def test_unsupported_stream_fails_before_dispatch_without_negative_cache(
    cluster, extra
):
    client, info, (first, second) = cluster
    info.replica_capabilities[1] = frozenset({"tools"})
    body = {"model": "mixed-api", "messages": MESSAGES}
    response = await client.post(CHAT, json={**body, "stream": True, **extra})
    assert response.status_code == 400, response.text
    assert "No replica" in response.text and "private-" not in response.text
    for model in (first, second):
        model.chat.assert_not_awaited()
        model.reserve_chat_request.assert_not_awaited()
    response = await client.post(CHAT, json=body)
    assert response.status_code == 200, response.text
    first.chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_reserves_and_dispatches_only_the_compatible_replica(cluster):
    client, _, (trt, vllm) = cluster

    async def chunks():
        yield 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'

    vllm.chat.return_value = chunks()
    vllm.decrease_serve_count = AsyncMock()
    response = await client.post(
        CHAT,
        json={
            "model": "mixed-api",
            "messages": MESSAGES,
            "stream": True,
            "routing_key": "session",
            "logprobs": True,
        },
    )
    assert response.status_code == 200, response.text
    assert '"ok"' in response.text and "[DONE]" in response.text
    trt.reserve_chat_request.assert_not_awaited()
    trt.chat.assert_not_awaited()
    vllm.reserve_chat_request.assert_awaited_once()
    rid = vllm.reserve_chat_request.await_args.args[0]
    assert vllm.chat.await_args.kwargs["_chat_reservation_id"] == rid


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["text", "buffered", "split"])
async def test_prompt_scores_on_first_emitted_tool_stream_chunk(cluster, mode):
    from xinference.model.llm.llm_family import match_llm
    from xinference.model.llm.tool_parsers.qwen_tool_parser import QwenToolParser
    from xinference.model.llm.utils import generate_completion_chunk
    from xinference.model.llm.vllm.core import VLLMChatModel

    client, _, (trt, vllm) = cluster
    model = object.__new__(VLLMChatModel)
    model.model_family = match_llm("qwen3", download_hub="huggingface")
    model.model_uid = "mixed-api"
    model.reasoning_parser = None
    model.tool_parser = QwenToolParser()
    model._get_tokenizer = AsyncMock(return_value=None)
    scores = [None, {"42": {"logprob": -0.25, "rank": 1, "decoded_token": "hi"}}]
    call = '<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>'
    pieces = {
        "text": ["Hello"],
        "buffered": [call[:7], call[7:]],
        "split": ["Hello" + call],
    }[mode]

    async def generate(prompt, config, tools, request_id=None):
        assert config["stream"] and tools and config["prompt_logprobs"] == 0

        async def source():
            for i, piece in enumerate(pieces):
                chunk = generate_completion_chunk(
                    piece, None, "id", "mixed-api", 2, 1, 3
                )
                if i == 0:
                    chunk["prompt_logprobs"] = scores
                yield chunk
            yield generate_completion_chunk("", "stop", "id", "mixed-api", 2, 2, 4)

        return source()

    async def chat(messages, config, **kwargs):
        stream = await model.async_chat(messages, config)
        async for chunk in stream:
            yield {"data": json.dumps(chunk)}

    model.async_generate = generate
    vllm.chat.side_effect = chat
    vllm.decrease_serve_count = AsyncMock()
    response = await client.post(
        CHAT,
        json={
            "model": "mixed-api",
            "messages": MESSAGES,
            "tools": [TOOL],
            "stream": True,
            "prompt_logprobs": 0,
        },
    )
    assert response.status_code == 200, response.text
    trt.chat.assert_not_awaited()
    events = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert [
        (i, c["prompt_logprobs"])
        for i, c in enumerate(chunks)
        if "prompt_logprobs" in c
    ] == [(0, scores)]
    choices = [c["choices"][0] for c in chunks if c.get("choices")]
    assert choices[-1]["finish_reason"] == ("stop" if mode == "text" else "tool_calls")
    assert choices[0]["delta"]["content"] == ("" if mode == "buffered" else "Hello")
    if mode != "text":
        assert (
            choices[int(mode == "split")]["delta"]["tool_calls"][0]["function"]["name"]
            == "weather"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint,params",
    [(CHAT, {"messages": MESSAGES}), ("/v1/completions", {"prompt": "hi"})],
)
async def test_vllm_rejects_greedy_multiple_choices_before_generation(
    cluster, endpoint, params
):
    client, _, models = cluster
    response = await client.post(
        endpoint,
        json={"model": "mixed-api", "temperature": 0, "n": 2, **params},
    )
    assert response.status_code == 400
    assert "temperature" in response.json()["detail"]
    for model in models:
        model.chat.assert_not_awaited()
        model.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_mixed_completion_cannot_silently_ignore_echo(cluster):
    client, _, models = cluster
    response = await client.post(
        "/v1/completions", json={"model": "mixed-api", "prompt": "hi", "echo": True}
    )
    assert response.status_code == 400
    assert "echo" in response.json()["detail"]
    for model in models:
        model.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_compatible_replica_temporarily_missing(cluster):
    client, info, _ = cluster
    info.active_replica_ids.remove(1)
    response = await client.post(
        CHAT, json={"model": "mixed-api", "messages": MESSAGES, "logprobs": True}
    )
    assert response.status_code == 503
    assert response.headers["retry-after"]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [-1, True, 1.5, "1"])
async def test_prompt_logprobs_validation_precedes_dispatch(cluster, value):
    client, _, models = cluster
    r = await client.post(
        CHAT,
        json={"model": "mixed-api", "messages": MESSAGES, "prompt_logprobs": value},
    )
    assert r.status_code == 422
    for model in models:
        model.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_supervisor_uses_one_existing_lookup():
    from ..utils import require_model

    class LegacySupervisor:
        def __init__(self):
            self.lookups = 0

        async def get_model(self, uid, routing_key=None, *, for_inference=True):
            self.lookups += 1
            return model

        async def get_chat_model(
            self, uid, routing_key, reservation_id, routing_request=None
        ):
            self.lookups += 1
            assert routing_key is None and not reservation_id
            assert routing_request == {"required_features": ("tools",)}
            return model, False

    supervisor = LegacySupervisor()
    model = SimpleNamespace(uid=b"legacy-rep0")
    result = await require_model(
        AsyncMock(return_value=supervisor), "legacy", required_features=("tools",)
    )
    assert result is model and supervisor.lookups == 1
