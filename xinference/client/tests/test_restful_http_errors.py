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

import asyncio
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from ..restful.async_restful_client import (
    AsyncClient,
    AsyncRESTfulChatModelHandle,
    _async_http_error,
)
from ..restful.restful_client import Client, RESTfulChatModelHandle


@pytest.fixture(scope="module")
def endpoint():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    endpoint: dict[str, Any] = {
        "url": "",
        "status": 200,
        "body": b"{}",
        "headers": {"Content-Type": "application/json"},
        "calls": 0,
    }

    class Handler(BaseHTTPRequestHandler):
        def _respond(self):
            if self.command == "POST":
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length:
                    self.rfile.read(content_length)
            if self.path == "/v1/cluster/auth":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"auth": false}')
                return
            endpoint["calls"] += 1
            self.send_response(endpoint["status"])
            for name, value in endpoint["headers"].items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(endpoint["body"])

        do_GET = do_POST = _respond

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint["url"] = f"http://127.0.0.1:{server.server_port}"
    try:
        yield endpoint
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "method",
    ["chat", "stream", "list_models", "get_model", "describe_model"],
)
async def test_restful_http_errors(endpoint, async_mode, method):
    endpoint["status"] = 429
    endpoint["body"] = (
        b'{"error": {"message": "slow down", "code": "rate_limit_exceeded", '
        b'"type": "rate_limit_error"}}'
    )
    endpoint["headers"] = {
        "Content-Type": "application/json",
        "Retry-After": "7",
    }
    endpoint["calls"] = 0

    if async_mode:
        client = AsyncClient(endpoint["url"])
        handle = AsyncRESTfulChatModelHandle("m", endpoint["url"], {})
    else:
        client = Client(endpoint["url"])
        handle = RESTfulChatModelHandle("m", endpoint["url"], {})

    try:
        if method in ("chat", "stream"):
            result = handle.chat(
                messages=[{"role": "user", "content": "hi"}],
                generate_config={"stream": method == "stream"},
            )
        elif method == "list_models":
            result = client.list_models()
        elif method == "get_model":
            result = client.get_model("m")
        else:
            result = client.describe_model("m")
        if async_mode:
            await result
    except RuntimeError as exc:
        assert getattr(exc, "status_code", None) == 429
        from ..restful import XinferenceAPIError

        assert isinstance(exc, XinferenceAPIError)
        assert exc.code == "rate_limit_exceeded"
        assert exc.type == "rate_limit_error"
        assert exc.message == "slow down"
        assert exc.headers["Retry-After"] == "7"
        assert exc.headers["retry-after"] == "7"
        assert exc.response.headers["Retry-After"] == "7"
        assert exc.response.headers["retry-after"] == "7"
        assert endpoint["calls"] == 1
    else:
        pytest.fail(f"Expected RuntimeError for {method}")
    finally:
        if async_mode:
            await handle.close()
            await client.close()
        else:
            handle.close()
            client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "status, body, expected_code, expected_type, expected_message",
    [
        (
            429,
            b'{"error": {"code": "quota", "type": "insufficient_quota"}}',
            "quota",
            "insufficient_quota",
            "HTTP 429",
        ),
        (401, b'{"detail": "upstream returned 429"}', None, None, "429"),
        (
            400,
            b'{"error": {"code": 13}, "detail": "bad request"}',
            13,
            None,
            "bad request",
        ),
        (
            422,
            b'{"detail": [{"msg": "required", "input": "private"}]}',
            None,
            None,
            "required",
        ),
        (502, b"<html><body>bad gateway</body></html>", None, None, "HTTP 502"),
        (429, b"[" * 2000, None, None, "HTTP 429"),
    ],
)
async def test_restful_list_models_nonstandard_http_errors(
    endpoint, async_mode, status, body, expected_code, expected_type, expected_message
):
    from ..restful import XinferenceAPIError

    endpoint["status"] = status
    endpoint["body"] = body
    endpoint["headers"] = {
        "Content-Type": "text/html" if status == 502 else "application/json",
        "x-should-retry": "false",
    }
    endpoint["calls"] = 0

    client = AsyncClient(endpoint["url"]) if async_mode else Client(endpoint["url"])
    try:
        with pytest.raises(XinferenceAPIError) as exc_info:
            result = client.list_models()
            if async_mode:
                await result

        exc = exc_info.value
        assert exc.response.headers["x-should-retry"] == "false"
        assert exc.status_code == status
        assert exc.code == expected_code
        assert exc.type == expected_type
        assert expected_message in exc.message
        assert "private" not in str(exc)
        assert endpoint["calls"] == 1
    finally:
        result = client.close()
        if async_mode:
            await result


def _list_models_worker(url):
    client = Client(url)
    try:
        client.list_models()
    finally:
        client.close()


def test_http_error_process_pool(endpoint):
    from ..restful import XinferenceAPIError

    endpoint["status"] = 429
    endpoint["body"] = (
        b'{"error": {"message": "slow down", "code": "rate_limit_exceeded", '
        b'"type": "rate_limit_error"}}'
    )
    endpoint["headers"] = {
        "Content-Type": "application/json",
        "Retry-After": "7",
    }
    endpoint["calls"] = 0

    mp_context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=mp_context) as pool:
        with pytest.raises(XinferenceAPIError) as exc_info:
            pool.submit(_list_models_worker, endpoint["url"]).result(timeout=30)

        error = exc_info.value
        assert error.status_code == 429
        assert error.code == "rate_limit_exceeded"
        assert error.type == "rate_limit_error"
        assert error.message == "slow down"
        assert str(error) == "Failed to list model, detail: slow down"
        assert error.args == ("Failed to list model, detail: slow down",)
        assert error.headers["Retry-After"] == "7"
        assert error.response.headers["Retry-After"] == "7"
        assert pool.submit(abs, -1).result(timeout=30) == 1


@pytest.mark.asyncio
async def test_async_http_error_body_timeout_preserves_status_and_headers():
    from ..restful import XinferenceAPIError

    response = Mock()
    response.status = 429
    response.reason = "Too Many Requests"
    response.headers = {"Retry-After": "7"}
    response.json = AsyncMock(side_effect=asyncio.TimeoutError())
    response.release = Mock()
    response.wait_for_close = AsyncMock()

    error = await _async_http_error("Failed to list model", response)

    assert isinstance(error, XinferenceAPIError)
    assert error.status_code == 429
    assert error.code is None
    assert error.type is None
    assert error.message == "HTTP 429 Too Many Requests"
    assert str(error) == "Failed to list model, detail: HTTP 429 Too Many Requests"
    assert error.headers["Retry-After"] == "7"
    assert error.headers["retry-after"] == "7"
    assert error.response.status_code == 429
    assert error.response.headers["Retry-After"] == "7"
    response.json.assert_awaited_once_with(content_type=None)
    response.release.assert_called_once_with()
    response.wait_for_close.assert_awaited_once_with()
