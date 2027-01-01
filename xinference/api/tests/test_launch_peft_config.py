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
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from ...types import LoRA, PeftModelConfig
from ..restful_api import RESTfulAPI
from ..routers import admin

BODY = {"model_name": "test", "model_engine": "vLLM"}

INVALID_PEFT_CONFIGS = [
    # A LoRA entry without its local_path (e.g. a typo such as ``path``).
    ({"lora_list": [{"lora_name": "style", "path": "/models/style"}]}, "local_path"),
    ({"lora_list": [{"local_path": "/models/style"}]}, "lora_name"),
    ({"lora_list": ["/models/style"]}, "JSON object"),
    ({"lora_list": {"lora_name": "style", "local_path": "/models/style"}}, "list"),
    ([{"lora_name": "style", "local_path": "/models/style"}], "JSON object"),
]


def _launch_app(supervisor):
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor), _uid_to_model_name={}
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models", RESTfulAPI.launch_model.__get__(api), methods=["POST"]
    )
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("peft_model_config,detail", INVALID_PEFT_CONFIGS)
async def test_launch_rejects_malformed_peft_model_config(peft_model_config, detail):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_launch_app(supervisor)),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/models", json={**BODY, "peft_model_config": peft_model_config}
        )

    assert response.status_code == 400
    assert detail in response.json()["detail"]
    supervisor.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_launch_forwards_valid_peft_model_config():
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="test"))
    peft_model_config = {
        "lora_list": [
            {"lora_name": "style", "local_path": "/models/style", "lora_scale": 0.5}
        ]
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_launch_app(supervisor)),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/models", json={**BODY, "peft_model_config": peft_model_config}
        )

    assert response.status_code == 200
    forwarded = supervisor.launch_builtin_model.await_args.kwargs["peft_model_config"]
    assert forwarded.to_dict()["lora_list"] == peft_model_config["lora_list"]


@pytest.mark.asyncio
@pytest.mark.parametrize("peft_model_config,detail", INVALID_PEFT_CONFIGS)
async def test_cache_rejects_malformed_peft_model_config(peft_model_config, detail):
    supervisor = SimpleNamespace(cache_builtin_model=AsyncMock())
    api = SimpleNamespace(_get_supervisor_ref=AsyncMock(return_value=supervisor))
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            **BODY,
            "model_type": "LLM",
            "peft_model_config": peft_model_config,
        }
    )

    with pytest.raises(HTTPException) as exc_info:
        await admin.cache_model(request=request, api=api)

    assert exc_info.value.status_code == 400
    assert detail in exc_info.value.detail
    supervisor.cache_builtin_model.assert_not_awaited()


@pytest.mark.parametrize("peft_model_config,detail", INVALID_PEFT_CONFIGS)
def test_peft_model_config_from_dict_raises_value_error(peft_model_config, detail):
    with pytest.raises(ValueError, match=detail):
        PeftModelConfig.from_dict(peft_model_config)


def test_lora_from_dict_round_trip():
    lora = LoRA.from_dict({"lora_name": "style", "local_path": "/models/style"})
    assert (lora.lora_name, lora.local_path, lora.lora_scale) == (
        "style",
        "/models/style",
        1.0,
    )
