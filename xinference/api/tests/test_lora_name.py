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

"""An unknown ``lora_name`` on the Transformers and vLLM engines gets a 400 from
``/v1/completions`` and ``/v1/chat/completions``, with and without streaming."""

from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import xoscar as xo
from fastapi import FastAPI

from ...core.exceptions import InvalidModelRequestError
from ...core.model import ModelActor
from ...model.llm.transformers.chatglm import ChatglmPytorchChatModel
from ...model.llm.transformers.core import PytorchChatModel
from ...model.llm.transformers.tests._prefill_utils import _family
from ...model.llm.vllm.core import VLLMChatModel
from ...model.scheduler.core import XINFERENCE_STREAMING_DONE_FLAG
from ...types import LoRA
from .. import restful_api
from ..handlers.llm import _reject_unknown_lora
from .test_llm_request_abort import _new_api

ENDPOINTS = {
    "/v1/completions": {"prompt": "hello"},
    "/v1/chat/completions": {"messages": [{"role": "user", "content": "hello"}]},
}


class _Worker(xo.StatelessActor):
    def record_metrics(self, *args, **kwargs):
        pass


class _Scheduler:
    """Finish every request at once and remember the LoRA that it named."""

    _running = True

    def __init__(self):
        self.lora_names = []

    async def add_request(self, prompt, target, call_ability, generate_config):
        self.lora_names.append(generate_config.get("lora_name"))
        if generate_config["stream"]:
            target.put_nowait(XINFERENCE_STREAMING_DONE_FLAG)
        else:
            target.set_result({"choices": []})


def _make_model(model_class, *lora_names):
    family = _family()
    family.to_description = lambda: {"model_type": "LLM", "model_name": "m"}
    family.has_architecture = lambda *names: False
    loras = [LoRA(name, "") for name in lora_names]
    model = model_class("m-rep0", family, "", None, loras)
    model.load = lambda: None
    if model_class is VLLMChatModel:
        model.lora_requests = loras
    else:
        model._batch_scheduler = _Scheduler()
    return model


@pytest.fixture(params=[PytorchChatModel])
async def served_model(request, monkeypatch):
    """A model with two LoRAs and an HTTP client for it."""
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    model = _make_model(request.param, "first", "second")

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    address = pool.external_address
    async with pool, AsyncExitStack() as cleanup:
        worker = await xo.create_actor(_Worker, uid=b"worker", address=address)
        cleanup.push_async_callback(xo.destroy_actor, worker)
        actor = await xo.create_actor(
            ModelActor,
            address,
            address,
            model,
            "m-rep0",
            uid=b"m-rep0",
            address=address,
        )
        cleanup.push_async_callback(xo.destroy_actor, actor)
        await actor.load()
        await actor.wait_for_load()

        api = _new_api()
        del api.handle_request_limit_error  # Use the real one.
        api._get_supervisor_ref = AsyncMock(
            return_value=SimpleNamespace(
                get_chat_model=AsyncMock(return_value=(actor, False)),
                describe_model=AsyncMock(return_value={"model_name": "m"}),
            )
        )
        app = FastAPI()
        app.post("/v1/completions")(api.create_completion)
        app.post("/v1/chat/completions")(api.create_chat_completion)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield model, client


async def _post(client, endpoint, stream, lora_name):
    body = {"model": "m", "stream": stream, "lora_name": lora_name}
    return await client.post(endpoint, json={**body, **ENDPOINTS[endpoint]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "served_model", [PytorchChatModel, VLLMChatModel], indirect=True
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_unknown_lora_name_is_rejected(served_model, endpoint, stream):
    model, client = served_model
    model.generate = model.chat = Mock()
    response = await _post(client, endpoint, stream, "other")
    assert response.status_code == 400
    assert response.json() == {"detail": "LoRA `other` is not loaded"}
    model.chat.assert_not_called()  # The request was not queued.


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_loaded_lora_name_reaches_the_scheduler(served_model, endpoint, stream):
    model, client = served_model
    response = await _post(client, endpoint, stream, "second")
    assert response.status_code == 200
    assert "error" not in response.text
    assert model._batch_scheduler.lora_names == ["second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_class", [PytorchChatModel, ChatglmPytorchChatModel])
async def test_model_checks_lora_name_itself(model_class):
    config = {"lora_name": "other"}
    model = _make_model(model_class, "first")
    with pytest.raises(InvalidModelRequestError):
        await model.generate("hello", config)
    with pytest.raises(InvalidModelRequestError):
        # GLM chats are not coroutines.
        await model.chat([{"role": "user", "content": "hello"}], config)

    _make_model(model_class).check_lora_name("other")  # No LoRA to choose from.


@pytest.mark.asyncio
async def test_actors_without_the_check_are_left_alone():
    other_engine = SimpleNamespace(_model=object())
    ModelActor.check_lora_name(other_engine, "other")
    older_release = SimpleNamespace()
    await _reject_unknown_lora(older_release, "other")
