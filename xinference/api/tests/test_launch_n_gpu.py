# Copyright 2022-2026 XProbe Inc.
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

# CI: linux

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from ..restful_api import RESTfulAPI

BODY = {"model_name": "test", "model_engine": "vLLM"}


def _launch_app(supervisor):
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor), _uid_to_model_name={}
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models", RESTfulAPI.launch_model.__get__(api), methods=["POST"]
    )
    return app


async def _post(payload):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_launch_app(supervisor)),
        base_url="http://test",
    ) as client:
        response = await client.post("/v1/models", json={**BODY, **payload})
    return response, supervisor.launch_builtin_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "n_gpu,expected",
    [(2, 2), (0, 0), ("2", 2), (" 4 ", 4), ("auto", "auto"), (None, None)],
)
async def test_launch_normalizes_n_gpu(n_gpu, expected):
    response, launch = await _post({"n_gpu": n_gpu})

    assert response.status_code == 200
    assert launch.await_args.kwargs["n_gpu"] == expected


@pytest.mark.asyncio
async def test_launch_defaults_n_gpu_to_auto():
    response, launch = await _post({})

    assert response.status_code == 200
    assert launch.await_args.kwargs["n_gpu"] == "auto"


@pytest.mark.asyncio
@pytest.mark.parametrize("n_gpu", ["two", "", "1.5", 1.5, -1, "-1", True, [1]])
async def test_launch_rejects_invalid_n_gpu(n_gpu):
    response, launch = await _post({"n_gpu": n_gpu})

    assert response.status_code == 400
    assert "n_gpu" in response.json()["detail"]
    launch.assert_not_awaited()
