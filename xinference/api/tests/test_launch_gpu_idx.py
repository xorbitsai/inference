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
    "gpu_idx,expected",
    [(None, None), (0, [0]), (3, [3]), ([0, 1], [0, 1]), ([2], [2])],
)
async def test_launch_accepts_gpu_idx(gpu_idx, expected):
    response, launch = await _post({"gpu_idx": gpu_idx})

    assert response.status_code == 200
    assert launch.await_args.kwargs["gpu_idx"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpu_idx",
    ["0,1", "0", [0, 0], [True], True, [-1], -1, [0.5], ["0"], {"0": 1}],
)
async def test_launch_rejects_invalid_gpu_idx(gpu_idx):
    response, launch = await _post({"gpu_idx": gpu_idx})

    assert response.status_code == 400
    assert "gpu_idx" in response.json()["detail"]
    launch.assert_not_awaited()


@pytest.mark.asyncio
async def test_launch_gpu_idx_still_checked_against_replica():
    response, launch = await _post({"gpu_idx": [0, 1, 2], "replica": 2})

    assert response.status_code == 400
    launch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_idx", [[0, 0], [0, 1, 0, 1]])
async def test_launch_allows_same_gpu_indices_across_replicas(gpu_idx):
    response, launch = await _post({"gpu_idx": gpu_idx, "replica": 2})

    assert response.status_code == 200
    assert launch.await_args.kwargs["gpu_idx"] == gpu_idx


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_idx", [[0, 0, 1, 2], [0, 1, 2, 2]])
async def test_launch_rejects_duplicate_gpu_within_replica(gpu_idx):
    response, launch = await _post({"gpu_idx": gpu_idx, "replica": 2})

    assert response.status_code == 400
    assert "gpu_idx" in response.json()["detail"]
    launch.assert_not_awaited()
