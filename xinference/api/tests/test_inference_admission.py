import pytest
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from xinference.api.restful_api import (
    INFERENCE_ADMISSION_VERSION,
    _run_inference_admission,
)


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
