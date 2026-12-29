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
# CI: linux

from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

from ....types import LoRA, PeftModelConfig
from ..llm_family import match_llm


@pytest.mark.parametrize(
    "model_name, model_format",
    [
        ("qwen1.5-chat", "GGUFv2"),
        ("qwen1.5-chat", "PyTorch"),
        ("llama-2-chat", "GPTQ"),
    ],
)
def test_match_llm_model_format_is_case_insensitive(model_name, model_format):
    family = match_llm(model_name, model_format=model_format)
    assert family is not None
    assert family.model_specs[0].model_format == model_format.lower()


class _WorkerStub:
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("model_format", ["ggufv2", "GGUFv2"])
async def test_worker_launch_rejects_peft_for_gguf_any_case(model_format):
    from ....core.worker import WorkerActor

    worker = _WorkerStub()
    worker.address = "test:1"
    worker._event_collector_ref = None
    worker._model_uid_to_model = {}
    worker.get_supervisor_ref = AsyncMock()
    # Called right after the PEFT guard, before anything is loaded.
    worker._check_model_is_valid = MagicMock(
        side_effect=AssertionError("launch got past the PEFT guard")
    )

    with pytest.raises(ValueError, match="PEFT adaptors can only be applied"):
        await WorkerActor.launch_builtin_model(
            worker,
            model_uid="qwen-0",
            model_name="qwen1.5-chat",
            model_size_in_billions=None,
            model_format=model_format,
            quantization="q4_k_m",
            model_engine="llama.cpp",
            peft_model_config=PeftModelConfig(
                peft_model=[LoRA(lora_name="lora", local_path="/tmp/lora")]
            ),
        )


@pytest.mark.asyncio
async def test_worker_launch_rejects_non_string_model_format():
    from ....core.worker import WorkerActor

    worker = _WorkerStub()
    worker._check_model_is_valid = MagicMock(
        side_effect=AssertionError("launch got past the format check")
    )

    with pytest.raises(ValueError, match="model_format must be a string"):
        await WorkerActor.launch_builtin_model(
            worker,
            model_uid="qwen-0",
            model_name="qwen1.5-chat",
            model_size_in_billions=None,
            model_format=123,
            quantization="none",
            model_engine="transformers",
        )


class _SupervisorStub:
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"model_format": 123},
        {"model_format": ["pytorch"]},
        {"replica_config": [{"engine_config": {"model_format": 123}}]},
    ],
)
async def test_launch_rejects_non_string_model_format(payload):
    from ....api.restful_api import RESTfulAPI
    from ....core.supervisor import SupervisorActor

    supervisor = _SupervisorStub()
    supervisor._launch_builtin_model = MethodType(
        SupervisorActor._launch_builtin_model, supervisor
    )

    async def launch_builtin_model(**kwargs):
        return await SupervisorActor.launch_builtin_model(supervisor, **kwargs)

    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(
            return_value=SimpleNamespace(launch_builtin_model=launch_builtin_model)
        ),
        _uid_to_model_name={},
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models", RESTfulAPI.launch_model.__get__(api), methods=["POST"]
    )
    body = {
        "model_name": "qwen1.5-chat",
        "model_engine": "transformers",
        "quantization": "none",
        "enable_tensorizer": True,
        **payload,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/models", json=body)

    assert response.status_code == 400
    assert "model_format must be a string" in response.json()["detail"]
