# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from ..._compat import ValidationError
from ...request_priority import PRIORITY_ERROR_MESSAGES
from ...types import CreateChatCompletion, CreateCompletion
from .. import restful_api


@pytest.mark.parametrize("schema", [CreateChatCompletion, CreateCompletion])
@pytest.mark.parametrize("priority", [True, False, 1.5, "1", None, [], {}])
def test_priority_requires_an_integer(schema, priority):
    with pytest.raises(ValidationError, match="priority must be an integer"):
        schema.parse_obj(
            dict(model="model", prompt="hello", messages=[], priority=priority)
        )


@pytest.mark.parametrize("schema", [CreateChatCompletion, CreateCompletion])
@pytest.mark.parametrize("priority", [-10001, 10001])
def test_priority_range_is_validated_without_clamping(schema, priority):
    with pytest.raises(ValidationError, match="between -10000 and 10000"):
        schema.parse_obj(
            dict(model="model", prompt="hello", messages=[], priority=priority)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("priority", [True, 1.5, "1", None])
async def test_invalid_priority_returns_a_client_error(endpoint, priority):
    api = object.__new__(restful_api.RESTfulAPI)
    request = SimpleNamespace(
        json=AsyncMock(
            return_value=dict(
                model="model", prompt="hello", messages=[], priority=priority
            )
        )
    )
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    with pytest.raises(HTTPException) as caught:
        await handler(request)
    assert caught.value.status_code == 422
    assert caught.value.detail[0]["loc"] == ("priority",)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_missing_model_returns_a_validation_error(endpoint):
    api = object.__new__(restful_api.RESTfulAPI)
    request = SimpleNamespace(
        json=AsyncMock(return_value={"prompt": "hello", "messages": []})
    )
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    with pytest.raises(HTTPException) as caught:
        await handler(request)
    assert caught.value.status_code == 422
    assert any(error["loc"] == ("model",) for error in caught.value.detail)


@pytest.mark.parametrize(
    "engine",
    ["vLLM", "SGLang", "Transformers", "MLX", "MLX-VLM", "llama.cpp", "TRT-LLM"],
)
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("priority", [-10, 0, 10, "omitted"])
@pytest.mark.asyncio
async def test_api_forwards_priority(monkeypatch, engine, endpoint, stream, priority):
    async def chunks():
        yield {"data": '{"choices": []}'}

    model = SimpleNamespace(
        uid=b"priority-model-0",
        chat=AsyncMock(return_value=chunks() if stream else b'{"choices": []}'),
        generate=AsyncMock(return_value=chunks() if stream else b'{"choices": []}'),
        is_vllm_backend=AsyncMock(return_value=engine == "vLLM"),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        get_chat_model=AsyncMock(return_value=(model, False)),
        describe_model=AsyncMock(
            return_value={"model_family": "test-family", "model_engine": engine}
        ),
    )
    api = object.__new__(restful_api.RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._set_trace_model = api._set_trace_model_type = MagicMock()
    api._check_model_access = MagicMock()
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    body = dict(
        model="priority-model",
        messages=[{"role": "user", "content": "hello"}],
        prompt="hello",
        stream=stream,
        priority=priority,
    )
    if priority == "omitted":
        body.pop("priority")
    if endpoint == "chat":
        body["priority_hint"] = -1
        monkeypatch.setattr(restful_api.inference_diagnostics, "ENABLED", True)
    request = SimpleNamespace(
        json=AsyncMock(return_value=body), headers={}, state=SimpleNamespace()
    )
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    response = await handler(request)
    if stream:
        assert [item async for item in response.body_iterator]
    call = model.chat if endpoint == "chat" else model.generate
    assert "priority_hint" not in call.await_args.args[1]
    if endpoint == "chat":
        assert call.await_args.kwargs["raw_params"]["priority_hint"] == -1
    if priority == "omitted":
        assert "priority" not in call.await_args.args[1]
    else:
        assert call.await_args.args[1]["priority"] == priority
    if endpoint == "chat" and priority == "omitted":
        supervisor.get_chat_model.assert_awaited_once()
        model_uid, routing_key, reservation_id = (
            supervisor.get_chat_model.await_args.args
        )
        assert model_uid == "priority-model"
        assert routing_key is None and reservation_id
        diagnostic_id = restful_api.inference_diagnostics.correlation_id(
            "chat" + call.await_args.kwargs["request_id"]
        )
        assert supervisor.get_chat_model.await_args.kwargs == {
            "routing_request": {"interactive": True, "diagnostic_id": diagnostic_id}
        }
        assert "diagnostic_id" not in call.await_args.args[1]
        assert "diagnostic_id" not in call.await_args.kwargs["raw_params"]
        supervisor.describe_model.assert_awaited_once_with(
            "priority-model", selected_replica_uid="priority-model-0"
        )
        supervisor.get_model.assert_not_awaited()
    else:
        if priority == "omitted":
            supervisor.get_chat_model.assert_not_awaited()
            supervisor.get_model.assert_awaited_once_with("priority-model")
        else:
            feature = "priority" if priority else "zero_priority"
            supervisor.get_model.assert_not_awaited()
            supervisor.get_chat_model.assert_awaited_once_with(
                "priority-model",
                None,
                "",
                routing_request={"required_features": (feature,)},
            )
            assert "required_features" not in call.await_args.args[1]
            assert "required_features" not in call.await_args.kwargs["raw_params"]
    api._report_error_event.assert_not_awaited()


@pytest.mark.parametrize("message", PRIORITY_ERROR_MESSAGES)
@pytest.mark.parametrize("sanitize", [False, True])
def test_priority_configuration_errors_are_bad_requests(message, sanitize):
    error = ValueError(f"[address=internal-worker, pid=123] {message}")
    with pytest.raises(HTTPException) as caught:
        restful_api.RESTfulAPI.handle_request_limit_error(error, sanitize=sanitize)
    assert caught.value.status_code == 400
    assert caught.value.detail == message


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("message", PRIORITY_ERROR_MESSAGES)
async def test_streaming_priority_configuration_errors_use_sse(
    monkeypatch, endpoint, message
):
    model = SimpleNamespace(
        uid=b"priority-model-0",
        chat=AsyncMock(side_effect=ValueError(message)),
        generate=AsyncMock(side_effect=ValueError(message)),
        is_vllm_backend=AsyncMock(return_value=False),
        abort_request=AsyncMock(),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        get_chat_model=AsyncMock(return_value=(model, False)),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
    )
    api = object.__new__(restful_api.RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._set_trace_model = api._set_trace_model_type = MagicMock()
    api._check_model_access = MagicMock()
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    request = SimpleNamespace(
        json=AsyncMock(
            return_value=dict(
                model="priority-model",
                messages=[{"role": "user", "content": "hello"}],
                prompt="hello",
                stream=True,
                priority=-10,
            )
        ),
        headers={},
        state=SimpleNamespace(),
    )
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    response = await handler(request)
    assert response.status_code == 200
    chunks = [chunk async for chunk in response.body_iterator]
    assert len(chunks) == 1
    assert json.loads(chunks[0]["data"]) == {"error": message}


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("state_handle", [None, "trusted-handle-0"])
@pytest.mark.parametrize("supports_handle", [True, False])
async def test_api_forwards_inference_execution_handle_from_state_only(
    monkeypatch, endpoint, stream, state_handle, supports_handle
):
    async def chunks():
        yield {"data": '{"choices": []}'}

    model = SimpleNamespace(
        uid=b"priority-model-0",
        chat=AsyncMock(return_value=chunks() if stream else b'{"choices": []}'),
        generate=AsyncMock(return_value=chunks() if stream else b'{"choices": []}'),
        supports_execution_handle=AsyncMock(return_value=supports_handle),
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        get_chat_model=AsyncMock(return_value=(model, False)),
        describe_model=AsyncMock(
            return_value={"model_family": "test-family", "model_engine": "transformers"}
        ),
    )
    api = object.__new__(restful_api.RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._set_trace_model = api._set_trace_model_type = MagicMock()
    api._check_model_access = MagicMock()
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    body = dict(
        model="priority-model",
        messages=[{"role": "user", "content": "hello"}],
        prompt="hello",
        stream=stream,
        inference_execution_handle="body-injected-handle",
    )
    if endpoint == "chat":
        body["priority_hint"] = -1
        monkeypatch.setattr(restful_api.inference_diagnostics, "ENABLED", True)
    state = SimpleNamespace()
    if state_handle is not None:
        state.inference_execution_handle = state_handle
    request = SimpleNamespace(
        json=AsyncMock(return_value=body), headers={}, state=state
    )
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    response = await handler(request)
    if stream:
        assert [item async for item in response.body_iterator]
    call = model.chat if endpoint == "chat" else model.generate
    call.assert_awaited_once()
    assert "inference_execution_handle" not in call.await_args.args[1]
    if state_handle is None or not supports_handle:
        assert "inference_execution_handle" not in call.await_args.kwargs
    else:
        assert call.await_args.kwargs["inference_execution_handle"] == state_handle


@pytest.mark.asyncio
async def test_supports_execution_handle_uses_bounded_xoscar_probe(monkeypatch):
    class TrueModel:
        async def supports_execution_handle(self):
            return True

    class FalseModel:
        async def supports_execution_handle(self):
            return 1

    async def fake_wait_for(awaitable, timeout):
        assert timeout == 1.0
        return await awaitable

    monkeypatch.setattr(restful_api.xo, "wait_for", fake_wait_for)
    assert await restful_api._supports_execution_handle(TrueModel()) is True
    assert await restful_api._supports_execution_handle(FalseModel()) is False
    assert await restful_api._supports_execution_handle(SimpleNamespace()) is False


@pytest.mark.asyncio
async def test_supports_execution_handle_fails_closed_on_timeout_and_error(monkeypatch):
    class Model:
        async def supports_execution_handle(self):
            return True

    async def timeout(awaitable, timeout):
        assert timeout == 1.0
        awaitable.close()
        raise asyncio.TimeoutError

    monkeypatch.setattr(restful_api.xo, "wait_for", timeout)
    assert await restful_api._supports_execution_handle(Model()) is False

    async def error(awaitable, timeout):
        await awaitable
        raise RuntimeError("reload not ready")

    monkeypatch.setattr(restful_api.xo, "wait_for", error)
    assert await restful_api._supports_execution_handle(Model()) is False


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_api_awaits_inference_admission_callback_and_forwards_trusted_handle(
    monkeypatch, endpoint, stream
):
    async def chunks():
        yield {"data": '{"choices": []}'}

    model = SimpleNamespace(
        uid=b"priority-model-0",
        chat=AsyncMock(return_value=chunks() if stream else b'{"choices": []}'),
        generate=AsyncMock(return_value=chunks() if stream else b'{"choices": []}'),
        supports_execution_handle=AsyncMock(return_value=True),
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        get_chat_model=AsyncMock(return_value=(model, False)),
        describe_model=AsyncMock(
            return_value={"model_family": "test-family", "model_engine": "transformers"}
        ),
    )
    api = object.__new__(restful_api.RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._set_trace_model = api._set_trace_model_type = MagicMock()
    api._check_model_access = MagicMock()
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    body = dict(
        model="priority-model",
        messages=[{"role": "user", "content": "hello"}],
        prompt="hello",
        stream=stream,
        inference_execution_handle="body-injected-handle",
    )
    if endpoint == "chat":
        body["priority_hint"] = -1
        monkeypatch.setattr(restful_api.inference_diagnostics, "ENABLED", True)
    state = SimpleNamespace()
    request = SimpleNamespace(
        json=AsyncMock(return_value=body), headers={}, state=state
    )
    request.receive = asyncio.Event().wait

    async def _set_trusted_admission_handle(*args, **kwargs):
        request.state.inference_execution_handle = "trusted-admission-handle"
        return None

    admission = AsyncMock(side_effect=_set_trusted_admission_handle)
    request.state.inference_admission = admission
    handler = (
        api.create_chat_completion if endpoint == "chat" else api.create_completion
    )
    response = await handler(request)
    if stream:
        assert [item async for item in response.body_iterator]
    call = model.chat if endpoint == "chat" else model.generate
    call.assert_awaited_once()
    assert "inference_execution_handle" not in call.await_args.args[1]
    admission.assert_awaited_once()
    assert call.await_args.kwargs["inference_execution_handle"] == (
        "trusted-admission-handle"
    )
    assert (
        call.await_args.kwargs["inference_execution_handle"] != "body-injected-handle"
    )
    raw_params = call.await_args.kwargs["raw_params"]
    assert raw_params["inference_execution_handle"] == "body-injected-handle"
    assert "execution_handle" not in raw_params
