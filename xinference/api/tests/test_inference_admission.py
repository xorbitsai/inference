from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from xinference.api.restful_api import (
    INFERENCE_ADMISSION_VERSION,
    _run_inference_admission,
)

from .test_llm_request_abort import _new_api, _Request

# CI: linux


def _request():
    return Request({"type": "http", "method": "POST", "path": "/"})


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
    monkeypatch.setattr(
        "xinference.api.restful_api.require_model", AsyncMock(return_value=object())
    )
    api = _new_api()
    request = _Request(body, headers=headers)
    request.scope = {
        "type": "http",
        "path": path,
        "route": MagicMock(path=path),
        "headers": [],
    }
    callback = AsyncMock(return_value=PlainTextResponse("blocked", status_code=429))
    request.state.inference_admission = callback

    response = await getattr(api, method)(request)

    callback.assert_awaited_once_with(request, "m")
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
