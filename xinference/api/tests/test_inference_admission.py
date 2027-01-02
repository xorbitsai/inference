import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from xinference.api.handlers.llm import (
    INFERENCE_ADMISSION_VERSION,
    _run_inference_admission,
)

from .test_llm_request_abort import _new_api, _Request

# CI: linux


def _request():
    async def receive():
        await asyncio.sleep(3600)

    return Request({"type": "http", "method": "POST", "path": "/"}, receive)


@pytest.mark.asyncio
async def test_inference_admission_no_callback():
    assert await _run_inference_admission(_request(), "model") is None


@pytest.mark.asyncio
async def test_inference_admission_callback_once_and_response():
    request = _request()
    calls = []
    response = PlainTextResponse("blocked", status_code=403)

    async def callback(received_request, model_uid):
        calls.append((received_request, model_uid))
        return response

    request.state.inference_admission = callback
    assert await _run_inference_admission(request, "model") is response
    assert calls == [(request, "model")]


@pytest.mark.asyncio
async def test_inference_admission_exception_fails_closed():
    request = _request()

    async def callback(_request, _model_uid):
        raise RuntimeError("unavailable")

    request.state.inference_admission = callback
    with pytest.raises(HTTPException, match="Inference admission check failed"):
        await _run_inference_admission(request, "model")


def test_inference_admission_version():
    assert INFERENCE_ADMISSION_VERSION == 1


_ROUTE_CASES = [
    (
        "create_chat_completion",
        {"model": "m", "messages": [{"role": "user", "content": "hello"}]},
        None,
        "/v1/chat/completions",
        True,
    ),
    (
        "create_completion",
        {"model": "m", "prompt": "hello"},
        None,
        "/v1/completions",
        True,
    ),
    ("create_response", {"model": "m", "input": "hello"}, None, "/v1/responses", False),
    (
        "create_message",
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 32,
        },
        {"anthropic-version": "2023-06-01"},
        "/v1/messages",
        False,
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("method,body,headers,path,raises", _ROUTE_CASES)
async def test_inference_admission_allowed_routes(
    monkeypatch, method, body, headers, path, raises
):
    require_model_mock = AsyncMock(return_value=object())
    monkeypatch.setattr("xinference.api.restful_api.require_model", require_model_mock)
    api = _new_api()
    request = _Request(body, headers=headers)
    request.scope = {
        "type": "http",
        "path": path,
        "route": MagicMock(path=path),
        "headers": [],
    }

    async def receive():
        await asyncio.sleep(3600)

    request.receive = receive
    callback = AsyncMock(return_value=PlainTextResponse("blocked", status_code=429))
    request.state.inference_admission = callback

    response = await getattr(api, method)(request)

    callback.assert_awaited_once_with(request, "m")
    require_model_mock.assert_not_awaited()
    assert response is callback.return_value
    assert response.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("method,body,headers,path,raises", _ROUTE_CASES)
async def test_inference_admission_denied_routes(
    monkeypatch, method, body, headers, path, raises
):
    monkeypatch.setattr(
        "xinference.api.restful_api.require_model", AsyncMock(return_value=object())
    )
    api = _new_api()
    api._check_model_access.side_effect = HTTPException(403, "denied")
    request = _Request(body, headers=headers)
    request.scope = {
        "type": "http",
        "path": path,
        "route": MagicMock(path=path),
        "headers": [],
    }

    async def receive():
        await asyncio.sleep(3600)

    request.receive = receive
    callback = AsyncMock(return_value=PlainTextResponse("blocked", status_code=429))
    request.state.inference_admission = callback

    if raises:
        with pytest.raises(HTTPException) as exc_info:
            await getattr(api, method)(request)
        assert exc_info.value.status_code == 403
    else:
        response = await getattr(api, method)(request)
        assert response.status_code == 403
    callback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500])
@pytest.mark.parametrize("method,body,headers,path,raises", _ROUTE_CASES[2:])
async def test_native_inference_admission_errors(
    method, body, headers, path, raises, status
):
    import json

    request = _Request(body, headers=headers)
    request.scope = {
        "type": "http",
        "path": path,
        "route": MagicMock(path=path),
        "headers": [],
    }
    request.receive = asyncio.Event().wait
    request.state.inference_admission = AsyncMock(
        side_effect=(
            HTTPException(429, "quota", headers={"Retry-After": "9"})
            if status == 429
            else RuntimeError("internal detail")
        )
    )
    response = await getattr(_new_api(), method)(request)
    payload = json.loads(response.body)
    assert response.status_code == status
    assert isinstance(payload.get("error"), dict)
    assert "detail" not in payload
    serialized = json.dumps(payload)
    assert "internal detail" not in serialized
    if status == 429:
        assert response.headers.get("retry-after") == "9"
    if method == "create_message":
        assert payload.get("request_id") is not None


@pytest.mark.asyncio
async def test_disconnect_short_circuits_completion_before_model_lookup(monkeypatch):
    require_model = AsyncMock(return_value=object())
    monkeypatch.setattr("xinference.api.restful_api.require_model", require_model)
    api = _new_api()
    request = _Request({"model": "m", "prompt": "hello"})
    request.scope = {
        "type": "http",
        "path": "/v1/completions",
        "route": MagicMock(path="/v1/completions"),
        "headers": [],
    }

    async def receive_disconnect():
        return {"type": "http.disconnect"}

    request.receive = receive_disconnect
    request.state.inference_admission = AsyncMock(
        side_effect=asyncio.TimeoutError("must be cancelled")
    )

    response = await api.create_completion(request)

    assert response.status_code == 499
    require_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_response_admission_disconnect_drains_without_lookup(monkeypatch):
    entered = asyncio.Event()
    drained = asyncio.Event()
    disconnect_event = asyncio.Event()

    async def callback(_request, _model_uid):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            drained.set()

    async def receive():
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    request = _Request({"model": "m", "input": "hello"})
    request.scope = {
        "type": "http",
        "path": "/v1/responses",
        "route": MagicMock(path="/v1/responses"),
        "headers": [],
    }
    request.receive = receive
    request.state.inference_admission = callback
    require_model = AsyncMock()
    monkeypatch.setattr("xinference.api.restful_api.require_model", require_model)

    task = asyncio.create_task(_new_api().create_response(request))
    await asyncio.wait_for(entered.wait(), timeout=2)
    disconnect_event.set()
    response = await asyncio.wait_for(task, timeout=2)

    assert response.status_code == 499
    assert drained.is_set()
    require_model.assert_not_awaited()
