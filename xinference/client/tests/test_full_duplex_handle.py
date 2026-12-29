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

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ..restful.async_restful_client import AsyncRESTfulDuplexModelHandle
from ..restful.restful_client import RESTfulDuplexModelHandle


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_duplex_client_handshake_and_binary(asynchronous):
    received = []

    async def connect(request):
        received.append(
            (request.query.get("model_uid"), request.headers.get("Authorization"))
        )
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        received.append(await ws.receive_json())
        await ws.send_json({"event": "session.started"})
        received.append(await ws.receive_bytes())
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/model-instances/realtime", connect)
    async with TestServer(app) as server:
        args = (
            "group/live",
            str(server.make_url("")).rstrip("/"),
            {"Authorization": "Bearer test"},
        )

        def sync_client():
            model = RESTfulDuplexModelHandle(*args)
            try:
                with model.connect(language="zh") as ws:
                    assert json.loads(ws.recv(timeout=5))["event"] == "session.started"
                    ws.send(b"\0\0")
            finally:
                model.close()

        if asynchronous:
            model = AsyncRESTfulDuplexModelHandle(*args)
            try:
                async with model.connect(language="zh") as ws:
                    assert (await ws.receive_json(timeout=5))[
                        "event"
                    ] == "session.started"
                    await ws.send_bytes(b"\0\0")
            finally:
                await model.close()
        else:
            await asyncio.to_thread(sync_client)
    auth, start, pcm = received
    assert auth == ("group/live", "Bearer test")
    assert start["parameters"] == {"language": "zh"}
    assert start["task"] == "full_duplex"
    assert start["input"]["audio"]["encoding"] == "pcm_s16le"
    assert pcm == b"\0\0"
