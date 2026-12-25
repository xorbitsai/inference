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
from aiohttp import web
from aiohttp.test_utils import TestServer

from xinference.client.restful.async_restful_client import AsyncClient


async def _failing(request: web.Request) -> web.Response:
    return web.json_response({"detail": "boom"}, status=401)


@pytest.mark.parametrize(
    "method, path, args, message",
    [
        ("login", "/token", ("user", "wrong"), "Failed to login, detail: boom"),
        (
            "vllm_models",
            "/v1/models/vllm-supported",
            (),
            "Failed to fetch VLLM models. detail: boom",
        ),
    ],
)
async def test_async_client_error_message_names_the_request(
    method, path, args, message
):
    app = web.Application()
    app.router.add_route("*", path, _failing)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        client = AsyncClient.__new__(AsyncClient)
        client.base_url = str(server.make_url("")).rstrip("/")
        client._headers = {}
        client._cluster_authed = True
        client.session = session

        with pytest.raises(RuntimeError) as exc_info:
            await getattr(client, method)(*args)
        assert str(exc_info.value) == message
