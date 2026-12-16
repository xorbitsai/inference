# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from ...service_tier import (
    InvalidServiceTierError,
    echo_service_tier,
    parse_service_tier,
)
from .. import restful_api
from ..protocols.openai_responses import (
    ResponsesProtocolError,
    chat_to_response,
    parse_responses_request,
)


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, "default"),
        ("auto", "default"),
        ("default", "default"),
        ("flex", "flex"),
        ("batch", "batch"),
    ],
)
def test_parse_service_tier(value, expected):
    assert parse_service_tier(value) == expected


@pytest.mark.parametrize("value", ["priority", "FLEX", "", 1, True, [], {}])
def test_parse_service_tier_rejects_unknown(value):
    with pytest.raises(InvalidServiceTierError):
        parse_service_tier(value)


def test_echo_service_tier_handles_bytes_str_dict_and_garbage():
    for body in (b'{"a": 1}', '{"a": 1}', {"a": 1}):
        out = echo_service_tier(body, "flex")
        data = out if isinstance(out, dict) else json.loads(out)
        assert data == {"a": 1, "service_tier": "flex"}
    assert echo_service_tier(b"not json", "flex") == b"not json"
    assert echo_service_tier(b"[1]", "flex") == b"[1]"


def _api(model, engine="Transformers"):
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        get_chat_model=AsyncMock(return_value=(model, False)),
        describe_model=AsyncMock(
            return_value={"model_family": "f", "model_engine": engine}
        ),
    )
    api = object.__new__(restful_api.RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._set_trace_model = api._set_trace_model_type = MagicMock()
    api._check_model_access = MagicMock()
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    return api


def _model(vllm=False):
    return SimpleNamespace(
        uid=b"m-0",
        chat=AsyncMock(return_value=b'{"choices": []}'),
        generate=AsyncMock(return_value=b'{"choices": []}'),
        is_vllm_backend=AsyncMock(return_value=vllm),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
    )


def _request(body):
    return SimpleNamespace(
        json=AsyncMock(return_value=body), headers={}, state=SimpleNamespace()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("value", ["urgent", 3, True])
async def test_invalid_service_tier_is_a_400(endpoint, value):
    api = _api(_model())
    body = dict(model="m", prompt="hi", messages=[{"role": "user", "content": "hi"}])
    body["service_tier"] = value
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    with pytest.raises(HTTPException) as caught:
        await handler(_request(body))
    assert caught.value.status_code == 400
    assert caught.value.detail.startswith("invalid_service_tier")
    assert caught.value.headers["X-Xinference-Error-Code"] == "invalid_service_tier"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("vllm", [False, True])
@pytest.mark.parametrize(
    "value,echoed",
    [(None, "default"), ("auto", "default"), ("flex", "flex"), ("batch", "batch")],
)
async def test_service_tier_reaches_the_model_and_is_echoed(
    monkeypatch, endpoint, vllm, value, echoed
):
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    model = _model(vllm)
    api = _api(model, "vLLM" if vllm else "Transformers")
    body = dict(model="m", prompt="hi", messages=[{"role": "user", "content": "hi"}])
    if value is not None:
        body["service_tier"] = value
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    response = await handler(_request(body))
    call = model.chat if endpoint == "chat" else model.generate
    assert call.await_args.kwargs["raw_params"]["service_tier"] == echoed
    assert "service_tier" not in call.await_args.args[1]
    assert json.loads(response.body)["service_tier"] == echoed


def test_responses_parse_and_echo():
    base = {"model": "m", "input": "hi"}
    assert parse_responses_request(base).service_tier == "default"
    req = parse_responses_request({**base, "service_tier": "batch"})
    assert req.service_tier == "batch"
    assert chat_to_response({"choices": []}, req)["service_tier"] == "batch"
    assert "service_tier" not in req.chat_body
    with pytest.raises(ResponsesProtocolError) as caught:
        parse_responses_request({**base, "service_tier": "nope"})
    assert caught.value.status_code == 400
    assert caught.value.code == "invalid_service_tier"
    assert caught.value.param == "service_tier"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("stream", [False, True])
async def test_model_at_capacity_is_a_429_with_retry_after(
    monkeypatch, endpoint, stream
):
    from ...core.exceptions import ModelAtCapacityError

    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    model = _model()
    error = ModelAtCapacityError("Model is at capacity for batch requests", 17)
    model.chat = AsyncMock(side_effect=error)
    model.generate = AsyncMock(side_effect=error)
    api = _api(model)
    body = dict(
        model="m",
        prompt="hi",
        messages=[{"role": "user", "content": "hi"}],
        service_tier="batch",
        stream=stream,
    )
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    with pytest.raises(HTTPException) as caught:
        response = await handler(_request(body))
        # Streaming requests surface the refusal when the stream starts.
        [item async for item in response.body_iterator]
    assert caught.value.status_code == 429
    assert caught.value.headers["Retry-After"] == "17"
    assert caught.value.headers["X-Xinference-Error-Code"] == "model_at_capacity"
    assert caught.value.detail.startswith("model_at_capacity")


def test_responses_model_error_maps_model_at_capacity():
    from ...core.exceptions import ModelAtCapacityError

    response = restful_api.RESTfulAPI._responses_model_error(
        ModelAtCapacityError("full", 9)
    )
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "9"
    assert json.loads(response.body)["error"]["code"] == "model_at_capacity"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_low_tier_stream_opens_before_the_response_and_other_errors_stay_in_stream(
    monkeypatch, endpoint
):
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)

    async def chunks():
        yield {"data": '{"choices": []}'}

    model = _model()
    model.chat = AsyncMock(return_value=chunks())
    model.generate = AsyncMock(return_value=chunks())
    model.abort_request = AsyncMock()
    api = _api(model)
    body = dict(
        model="m",
        prompt="hi",
        messages=[{"role": "user", "content": "hi"}],
        service_tier="flex",
        stream=True,
    )
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    response = await handler(_request(dict(body)))
    call = model.chat if endpoint == "chat" else model.generate
    call.assert_awaited_once()
    assert response.status_code == 200
    assert [item async for item in response.body_iterator][0] == {
        "data": '{"choices": []}'
    }

    call.reset_mock()
    call.side_effect = RuntimeError("engine exploded")
    response = await handler(_request(dict(body)))
    assert response.status_code == 200
    chunks_out = [item async for item in response.body_iterator]
    assert "error" in json.loads(chunks_out[0]["data"])
