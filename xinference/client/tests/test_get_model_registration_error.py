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

import aiohttp
import pytest
import requests
from aiohttp import web
from aiohttp.test_utils import TestServer

from xinference.client.restful.async_restful_client import AsyncClient
from xinference.client.restful.restful_client import Client

MESSAGE = "Failed to get model registration, detail: Model my-llm not found"


def test_get_model_registration_error_message(monkeypatch):
    def get(self, url, **kwargs):
        assert url.endswith("/v1/model_registrations/LLM/my-llm")
        response = requests.Response()
        response.status_code = 400
        response._content = b'{"detail": "Model my-llm not found"}'
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    client = Client.__new__(Client)
    client.base_url = "http://xinference.test"
    client._headers = {}
    client.session = requests.Session()

    with pytest.raises(RuntimeError) as exc_info:
        client.get_model_registration("LLM", "my-llm")
    assert str(exc_info.value) == MESSAGE


async def test_async_get_model_registration_error_message():
    async def failing(request: web.Request) -> web.Response:
        return web.json_response({"detail": "Model my-llm not found"}, status=400)

    app = web.Application()
    app.router.add_get("/v1/model_registrations/LLM/my-llm", failing)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        client = AsyncClient.__new__(AsyncClient)
        client.base_url = str(server.make_url("")).rstrip("/")
        client._headers = {}
        client._cluster_authed = True
        client.session = session

        with pytest.raises(RuntimeError) as exc_info:
            await client.get_model_registration("LLM", "my-llm")
        assert str(exc_info.value) == MESSAGE
