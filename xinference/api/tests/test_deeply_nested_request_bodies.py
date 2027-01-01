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

"""A JSON body nested past the decoder's depth limit is a client error on the
routes that read their body themselves."""

# CI: linux

from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from ..._compat import BaseModel
from ..handlers.common import _parse_kwargs
from ..restful_api import RESTfulAPI
from ..routers import admin
from ..routers.admin import cache_model
from ..routers.token_routers import _parse_payload
from .deep_json import too_deeply_nested


def _request(body: Optional[bytes] = None) -> Request:
    if body is None:
        # ``json.loads`` raises RecursionError for this body, not ValueError.
        body = too_deeply_nested(b'{"model": "test", "x": ', b"}")

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    return Request(scope, receive)


@pytest.fixture
def api():
    api = object.__new__(RESTfulAPI)
    api._check_model_access = Mock()
    api._get_supervisor_ref = AsyncMock()
    api._auth_service = api._advanced_auth_service = None
    return api


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler,args,status,detail",
    [
        ("update_cache_session", ("test",), 400, "Request body must be valid JSON"),
        ("reload_model", ("test",), 400, "Request body must be valid JSON"),
        ("upsert_autostart_model", (), 400, "Request body must be valid JSON"),
        (
            "release_assistant_autostart_model",
            (),
            400,
            "Request body must be valid JSON",
        ),
        (
            "build_llm_registration_from_config",
            (),
            400,
            "Request body must be valid JSON",
        ),
        ("register_model", ("LLM",), 400, "Request body must be valid JSON"),
        ("update_model_type", (), 400, "Invalid request body"),
        ("update_model_spec", (), 400, "Invalid request body"),
        ("recommend_model", (), 422, "Request body must be valid JSON"),
    ],
)
async def test_deeply_nested_body_is_a_client_error(api, handler, args, status, detail):
    with pytest.raises(HTTPException) as info:
        await getattr(api, handler)(*args, _request())
    assert info.value.status_code == status
    assert info.value.detail == detail
    api._get_supervisor_ref.assert_not_awaited()


@pytest.mark.asyncio
async def test_deeply_nested_sdapi_body_is_a_client_error():
    class Schema(BaseModel):
        model: str

    with pytest.raises(HTTPException) as info:
        await RESTfulAPI._parse_sdapi_request(Schema, _request())
    assert info.value.status_code == 422
    assert info.value.detail == "Request body must be valid JSON"


@pytest.mark.asyncio
async def test_sdapi_body_within_the_depth_limit_still_parses():
    class Schema(BaseModel):
        model: str

    body = await RESTfulAPI._parse_sdapi_request(Schema, _request(b'{"model": "m"}'))
    assert body.model == "m"


@pytest.mark.asyncio
async def test_deeply_nested_cache_model_body_is_a_client_error(api):
    with pytest.raises(HTTPException) as info:
        await cache_model(_request(), api=api)
    assert info.value.status_code == 400
    assert info.value.detail == "Request body must be valid JSON"
    api._get_supervisor_ref.assert_not_awaited()


@pytest.mark.asyncio
async def test_cache_model_backend_failure_is_still_a_503(api):
    supervisor = api._get_supervisor_ref.return_value
    supervisor.cache_builtin_model = AsyncMock(
        side_effect=RuntimeError("worker unavailable")
    )
    body = b'{"model_name": "qwen3", "model_type": "embedding"}'
    with pytest.raises(HTTPException) as info:
        await cache_model(_request(body), api=api)
    assert info.value.status_code == 503


@pytest.mark.asyncio
async def test_deeply_nested_token_router_body_is_a_client_error():
    class Schema(BaseModel):
        model: str

    with pytest.raises(HTTPException) as info:
        await _parse_payload(_request(), Schema)
    assert info.value.status_code == 422
    assert info.value.detail == "Request body must be valid JSON"


def test_deeply_nested_form_kwargs_is_a_client_error():
    # The image, audio and video routes take ``kwargs`` as a JSON form field.
    kwargs = too_deeply_nested(b'{"x": ', b"}").decode()
    with pytest.raises(HTTPException) as info:
        _parse_kwargs(kwargs)
    assert info.value.status_code == 400
    assert info.value.detail == "kwargs must be a valid JSON object"


def test_form_kwargs_within_the_depth_limit_still_parse():
    assert _parse_kwargs('{"x": [[1]]}') == {"x": [[1]]}


@pytest.mark.asyncio
async def test_deeply_nested_world_body_is_a_client_error(api):
    with pytest.raises(HTTPException) as info:
        await api.create_world(_request())
    assert info.value.status_code == 400
    assert info.value.detail == "Request body must be valid JSON"
    api._get_supervisor_ref.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["relaunch_api", "relaunch_supervisor"])
async def test_deeply_nested_service_relaunch_body_is_a_client_error(api, route):
    request = SimpleNamespace(
        body=AsyncMock(return_value=too_deeply_nested(b'{"x": ', b"}"))
    )
    with pytest.raises(HTTPException) as info:
        await getattr(admin, route)(request, api)
    assert info.value.status_code == 400
    assert info.value.detail == "Request body must be valid JSON"


@pytest.mark.asyncio
async def test_deeply_nested_worker_relaunch_body_is_a_client_error(api):
    request = SimpleNamespace(
        body=AsyncMock(return_value=too_deeply_nested(b'{"x": ', b"}"))
    )
    with pytest.raises(HTTPException) as info:
        await admin.relaunch_worker("worker", request, api)
    assert info.value.status_code == 400
    assert info.value.detail == "Request body must be valid JSON"
    api._get_supervisor_ref.assert_not_awaited()
