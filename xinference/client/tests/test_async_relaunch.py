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

import pytest

from ..restful.async_restful_client import AsyncClient


class _Response:
    def __init__(self, status, payload):
        self.status = status
        self.content = True
        self._payload = payload

    async def json(self):
        return self._payload

    def release(self):
        return None

    async def wait_for_close(self):
        return None


class _Session:
    def __init__(self, status, payload):
        self.status = status
        self.payload = payload
        self.calls = []

    async def post(self, url, json=None, headers=None):
        self.calls.append(("POST", url, json, headers))
        return _Response(self.status, self.payload)

    async def get(self, url, headers=None):
        self.calls.append(("GET", url, None, headers))
        return _Response(self.status, self.payload)


def _client(status, payload):
    client = AsyncClient.__new__(AsyncClient)
    client.base_url = "http://localhost:9997"
    client._headers = {"Authorization": "Bearer token"}
    client._cluster_authed = False
    client.session = _Session(status, payload)
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("component", ["api", "supervisor"])
@pytest.mark.parametrize(
    "options,expected",
    [
        ({"python_executable": "/new/python"}, {"python_executable": "/new/python"}),
        ({"version": "9.0.0"}, {"python_executable": None, "version": "9.0.0"}),
    ],
)
async def test_async_client_relaunches_api_and_supervisor(component, options, expected):
    client = _client(202, {"operation_id": "one"})

    result = await getattr(client, f"relaunch_{component}")(
        request_id="request", **options
    )

    assert result == {"operation_id": "one"}
    assert client.session.calls == [
        (
            "POST",
            f"http://localhost:9997/v1/{component}/relaunch",
            {"request_id": "request", **expected},
            client._headers,
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("component", ["api", "supervisor"])
async def test_async_client_reads_api_and_supervisor_relaunches(component):
    client = _client(200, {"operation_id": "operation/id"})

    await getattr(client, f"get_{component}_relaunch")("operation/id")
    await getattr(client, f"list_{component}_relaunches")()

    assert [call[1] for call in client.session.calls] == [
        f"http://localhost:9997/v1/{component}-relaunches/operation%2Fid",
        f"http://localhost:9997/v1/{component}-relaunches",
    ]


@pytest.mark.asyncio
async def test_async_client_checks_component_updates():
    client = _client(200, {"latest_version": "1.2.3"})

    assert await client.check_component_update("api") == {"latest_version": "1.2.3"}
    await client.check_component_update("supervisor")
    await client.check_component_update("worker", "127.0.0.1:9978")

    assert [call[1] for call in client.session.calls] == [
        "http://localhost:9997/v1/api/updates",
        "http://localhost:9997/v1/supervisor/updates",
        "http://localhost:9997/v1/workers/127.0.0.1%3A9978/updates",
    ]

    with pytest.raises(ValueError):
        await client.check_component_update("worker")
    with pytest.raises(ValueError):
        await client.check_component_update("router")


@pytest.mark.asyncio
async def test_async_relaunch_worker_sends_version():
    client = _client(202, {"operation_id": "one"})

    await client.relaunch_worker("127.0.0.1:9978", version="1.2.3")
    await client.relaunch_worker("127.0.0.1:9978")

    assert client.session.calls[0][2] == {
        "python_executable": None,
        "request_id": None,
        "version": "1.2.3",
    }
    assert client.session.calls[1][2] == {
        "python_executable": None,
        "request_id": None,
    }


@pytest.mark.asyncio
async def test_async_relaunch_api_reports_errors():
    client = _client(400, {"detail": "nope"})

    with pytest.raises(RuntimeError, match="Failed to relaunch API"):
        await client.relaunch_api()
