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


def _launch_app(supervisor):
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor), _uid_to_model_name={}
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models", RESTfulAPI.launch_model.__get__(api), methods=["POST"]
    )
    return app


async def _post(supervisor, body):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_launch_app(supervisor)),
        base_url="http://test",
    ) as client:
        return await client.post("/v1/models", json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "envs",
    [["A=1"], "A=1", {"A": 1}, {"A": None}, {"A": ["1"]}],
)
async def test_launch_rejects_malformed_envs(envs):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    response = await _post(supervisor, {**BODY, "envs": envs})

    assert response.status_code == 400
    assert "`envs`" in response.json()["detail"]
    supervisor.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("packages", [[1], "numpy", ["numpy", 2], {"a": 1}])
async def test_launch_rejects_malformed_virtual_env_packages(packages):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    response = await _post(supervisor, {**BODY, "virtual_env_packages": packages})

    assert response.status_code == 400
    assert "`virtual_env_packages`" in response.json()["detail"]
    supervisor.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"envs": None, "virtual_env_packages": None},
        {"envs": {"A": "1"}, "virtual_env_packages": ["numpy", "pandas>=2"]},
        {"envs": {}, "virtual_env_packages": []},
    ],
)
async def test_launch_forwards_valid_envs_and_packages(extra):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    response = await _post(supervisor, {**BODY, **extra})

    assert response.status_code == 200
    kwargs = supervisor.launch_builtin_model.await_args.kwargs
    assert kwargs["envs"] == extra.get("envs")
    assert kwargs["virtual_env_packages"] == extra.get("virtual_env_packages")
