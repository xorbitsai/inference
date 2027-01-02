# CI: linux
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

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from .. import restful_api


class _DummyServer:
    def __init__(self, config):
        pass

    def run(self, sockets=None):
        pass


def _client(api):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api._app, raise_app_exceptions=False),
        base_url="http://test",
    )


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    # Serving the API in-process must not unregister worker metrics for later tests.
    monkeypatch.setenv("XINFERENCE_DISABLE_METRICS", "1")
    monkeypatch.setattr(restful_api, "XINFERENCE_HOME", str(tmp_path), raising=False)
    api = restful_api.RESTfulAPI("127.0.0.1:1", "127.0.0.1", 0)
    api.serve(server_factory=_DummyServer)
    model = SimpleNamespace(
        uid="m-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        chat=AsyncMock(return_value=b'{"choices": []}'),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
    )
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    return api


CHAT = '{"model": "m", "messages": [{"role": "user", "content": "hi"}]'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value,shown",
    [("Infinity", "Infinity"), ("-Infinity", "-Infinity"), ("NaN", "NaN")],
)
async def test_chat_non_finite_tool_choice_returns_422(api, value, shown):
    async with _client(api) as client:
        response = await client.post(
            "/v1/chat/completions",
            content=CHAT + ', "tool_choice": ' + value + "}",
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    errors = response.json()["detail"]
    assert errors[0]["loc"] == ["tool_choice"]
    assert errors[0]["ctx"]["given"] == shown


@pytest.mark.asyncio
async def test_chat_non_finite_response_format_type_returns_422(api):
    async with _client(api) as client:
        response = await client.post(
            "/v1/chat/completions",
            content=CHAT + ', "response_format": {"type": Infinity}}',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    assert "Infinity" in response.text


@pytest.mark.asyncio
async def test_request_validation_error_with_infinity_returns_422(api):
    async with _client(api) as client:
        response = await client.put(
            "/v1/model_favorites",
            content='{"a": Infinity}',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ordinary_validation_errors_are_unchanged(api):
    async with _client(api) as client:
        response = await client.post(
            "/v1/chat/completions",
            content=CHAT + ', "tool_choice": "x"}',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    assert response.json()["detail"][0]["ctx"]["given"] == "x"


@pytest.mark.asyncio
async def test_http_errors_keep_their_status_and_headers(api):
    async with _client(api) as client:
        missing = await client.get("/v1/does-not-exist")
        method = await client.delete("/v1/chat/completions")

    assert missing.status_code == 404
    assert missing.json() == {"detail": "Not Found"}
    assert method.status_code == 405
    assert "allow" in method.headers
