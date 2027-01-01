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
from fastapi import FastAPI

from ..restful_api import RESTfulAPI

BODY = {"model_name": "test", "model_engine": "vLLM"}
VERSION_BODY = {
    "model_version": "test--1B--pytorch--none",
    "model_type": "LLM",
    "model_engine": "vLLM",
}


def _launch_app(supervisor):
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor), _uid_to_model_name={}
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models", RESTfulAPI.launch_model.__get__(api), methods=["POST"]
    )
    app.add_api_route(
        "/v1/models/instance",
        RESTfulAPI.launch_model_by_version.__get__(api),
        methods=["POST"],
    )
    return app


async def _post(supervisor, path, body):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=_launch_app(supervisor), raise_app_exceptions=False
        ),
        base_url="http://test",
    ) as client:
        return await client.post(path, json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("model_uid", 5),
        ("model_uid", []),
        ("model_uid", {}),
        ("model_uid", True),
        ("model_uid", 1.5),
        ("model_name", 5),
        ("model_type", 5),
        ("model_engine", 5),
    ],
)
async def test_launch_rejects_non_string_fields(field, value):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    response = await _post(supervisor, "/v1/models", {**BODY, field: value})

    assert response.status_code == 400
    assert f"`{field}`" in response.json()["detail"]
    supervisor.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("model_uid", 5),
        ("model_uid", []),
        ("model_engine", 5),
        ("model_type", 5),
    ],
)
async def test_launch_by_version_rejects_non_string_fields(field, value):
    supervisor = SimpleNamespace(launch_model_by_version=AsyncMock(return_value="test"))
    response = await _post(
        supervisor, "/v1/models/instance", {**VERSION_BODY, field: value}
    )

    assert response.status_code == 400
    assert f"`{field}`" in response.json()["detail"]
    supervisor.launch_model_by_version.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"model_uid": None}, {"model_uid": "my-uid"}])
async def test_launch_accepts_string_or_missing_model_uid(extra):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    response = await _post(supervisor, "/v1/models", {**BODY, **extra})

    assert response.status_code == 200
    supervisor.launch_builtin_model.assert_awaited()
