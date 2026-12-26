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


@pytest.mark.parametrize("detailed", [True, False])
async def test_async_list_model_registrations_detailed(detailed):
    async def registrations(request: web.Request) -> web.Response:
        assert request.match_info["model_type"] == "LLM"
        return web.json_response([dict(request.query)])

    app = web.Application()
    app.router.add_get("/v1/model_registrations/{model_type}", registrations)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        client = AsyncClient.__new__(AsyncClient)
        client.base_url = str(server.make_url("")).rstrip("/")
        client._headers = {}
        client._cluster_authed = False
        client.session = session

        expected = [{"detailed": "true" if detailed else "false"}]
        assert (
            await client.list_model_registrations("LLM", detailed=detailed) == expected
        )
        if not detailed:
            assert await client.list_model_registrations("LLM") == expected
