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
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import xoscar as xo
from fastapi import APIRouter, FastAPI, Request
from starlette.responses import StreamingResponse
from xoscar.utils import get_next_port

from ...core.exceptions import InvalidModelRequestError
from ...core.model import ModelActor
from ...core.utils import CancelMixin
from ...model import three_d
from .. import restful_api as api_module
from ..model_request_logging import ModelRequestLoggingRoute
from ..restful_api import RESTfulAPI
from ..routers import meshes

PATH = "/v1/meshes/generations"
IMAGE = ("input.png", b"image", "application/octet-stream")
GLB = struct.pack("<4sII", b"glTF", 2, 24) + b"example\x00data"


class _API(RESTfulAPI):
    def __init__(self):
        CancelMixin.__init__(self)
        self._router = APIRouter(route_class=ModelRequestLoggingRoute)
        self._advanced_auth_service = None
        self._report_error_event = AsyncMock()


def _app(monkeypatch, model):
    require = AsyncMock(return_value=model)
    monkeypatch.setattr(api_module, "require_model", require)
    api = _API()
    meshes.register_routes(api)
    app = FastAPI()
    app.include_router(api._router)
    return app, require


async def _glb_chunks(**kwargs):
    async def chunks():
        yield GLB[:8]
        yield GLB[8:]

    return chunks()


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("textured", [None, "true", "false"])
async def test_mesh_returns_raw_glb_and_releases_admission(monkeypatch, textured):
    model = SimpleNamespace(
        image_to_mesh=AsyncMock(side_effect=_glb_chunks),
        decrease_serve_count=AsyncMock(),
    )
    app, require = _app(monkeypatch, model)
    check_access = Mock()
    monkeypatch.setattr(_API, "_check_model_access", check_access)

    async with _client(app) as client:
        response = await client.post(
            PATH,
            data={
                "model": "model",
                "seed": "2147483647",
                "num_inference_steps": "50",
                "request_id": "mesh-request",
                **({"textured": textured} if textured is not None else {}),
            },
            files={"image": IMAGE},
        )

    assert response.status_code == 200
    assert response.content == GLB
    assert response.headers["content-type"] == "model/gltf-binary"
    assert response.headers["content-disposition"] == 'attachment; filename="mesh.glb"'
    assert response.headers["content-length"] == str(len(GLB))
    assert response.headers["cache-control"] == "no-store"
    check_access.assert_called_once()
    assert check_access.call_args.args[1:] == ("model", "3d")
    require.assert_awaited_once()
    model.image_to_mesh.assert_awaited_once_with(
        image=b"image",
        seed=2147483647,
        num_inference_steps=50,
        request_id="mesh-request",
        **({"textured": True} if textured == "true" else {}),
    )
    model.decrease_serve_count.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, image, status",
    [
        ({"seed": "2147483648"}, IMAGE, 400),
        ({"seed": "no"}, IMAGE, 400),
        ({"num_inference_steps": "0"}, IMAGE, 400),
        ({"num_inference_steps": "51"}, IMAGE, 400),
        ({"response_format": "obj"}, IMAGE, 400),
        ({"textured": "maybe"}, IMAGE, 400),
        ({"request_id": ""}, IMAGE, 400),
        ({}, (IMAGE[0], b"", IMAGE[2]), 400),
        ({}, (IMAGE[0], b"x" * 33, IMAGE[2]), 413),
    ],
)
async def test_mesh_rejects_invalid_fields_before_actor(
    monkeypatch, fields, image, status
):
    monkeypatch.setattr(three_d, "MAX_MESH_IMAGE_BYTES", 32)
    app, require = _app(monkeypatch, None)
    async with _client(app) as client:
        result = await client.post(
            PATH, data={"model": "model", **fields}, files={"image": image}
        )
    assert result.status_code == status
    require.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("content_length", [None, "1", str(2**30)])
async def test_mesh_caps_multipart_body_even_without_valid_length(
    monkeypatch, content_length
):
    monkeypatch.setattr(three_d, "MAX_MESH_IMAGE_BYTES", 32)
    app, require = _app(monkeypatch, None)
    request = httpx.Request(
        "POST",
        "http://test" + PATH,
        data={"model": "model"},
        files={"image": ("large.png", b"x" * (1024 * 1024 + 32), "image/png")},
    )
    body = await request.aread()
    headers = {"content-type": request.headers["content-type"]}
    if content_length is not None:
        headers["content-length"] = content_length

    async def payload():
        for start in range(0, len(body), 128 * 1024):
            yield body[start : start + 128 * 1024]

    async with _client(app) as client:
        response = await client.post(PATH, headers=headers, content=payload())
    assert response.status_code == 413
    require.assert_not_awaited()


@pytest.mark.asyncio
async def test_mesh_decoder_error_is_json_before_download(monkeypatch):
    model = SimpleNamespace(
        image_to_mesh=AsyncMock(
            side_effect=InvalidModelRequestError("Invalid image upload")
        )
    )
    app, _ = _app(monkeypatch, model)
    async with _client(app) as client:
        response = await client.post(
            PATH, data={"model": "model"}, files={"image": IMAGE}
        )
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid image upload"}


@pytest.mark.asyncio
async def test_mesh_truncated_download_is_an_error():
    model = SimpleNamespace(decrease_serve_count=AsyncMock())

    async def truncated():
        yield GLB[:16]

    response = api_module._MeshStreamResponse(
        Request({"type": "http"}), model, truncated()
    )
    await response.read_header()

    assert await anext(response.body_iterator) == GLB[:16]
    with pytest.raises(RuntimeError, match="Mesh output is truncated"):
        await anext(response.body_iterator)
    model.decrease_serve_count.assert_awaited_once()


@pytest.mark.asyncio
async def test_mesh_middleware_cannot_finalize_failed_download():
    request = Request({"type": "http"})

    async def partial_body():
        yield GLB[:16]
        api_module.report_stream_failure(
            request, RuntimeError("truncated"), api_module.FailureOrigin.MODEL_GENERATOR
        )

    response = StreamingResponse(partial_body(), media_type="model/gltf-binary")
    api_module._guard_mesh_stream_failure(request, response)

    assert await anext(response.body_iterator) == GLB[:16]
    with pytest.raises(RuntimeError, match="Mesh download did not complete"):
        await anext(response.body_iterator)


@pytest.mark.asyncio
async def test_mesh_cancellation_waits_for_close_ack_before_releasing_admission():
    close_started = asyncio.Event()
    close_acknowledged = asyncio.Event()

    async def close():
        close_started.set()
        await close_acknowledged.wait()

    model = SimpleNamespace(decrease_serve_count=AsyncMock())
    iterator = SimpleNamespace(aclose=AsyncMock(side_effect=close))
    response = api_module._MeshStreamResponse(
        Request({"type": "http"}), model, iterator
    )
    release = asyncio.create_task(response._release())
    try:
        await asyncio.wait_for(close_started.wait(), timeout=5)
        for _ in range(2):
            release.cancel()
            await asyncio.sleep(0)
            assert not release.done()
            model.decrease_serve_count.assert_not_awaited()
    finally:
        close_acknowledged.set()
        await asyncio.wait_for(
            asyncio.gather(release, return_exceptions=True), timeout=5
        )

    assert release.cancelled()
    await response._release()
    iterator.aclose.assert_awaited_once()
    model.decrease_serve_count.assert_awaited_once()


class _MeshAdapter:
    model_family = SimpleNamespace(to_description=lambda: {"model_type": "3d"})

    def image_to_mesh(self, image, *, progressor, **kwargs):
        progressor.set_progress(0.25)
        if image != b"image":
            raise InvalidModelRequestError("Invalid image upload")
        progressor.set_progress(1.0)
        return (chunk for chunk in (GLB[:8], GLB[8:]))


class _MeshActor(ModelActor):
    def __init__(self):
        super().__init__("", "", _MeshAdapter(), "mesh-rep0", request_limits=1)
        self._model_state = "ready"
        self._reported_progress = 0.0

    async def record_metrics(self, name, op, kwargs):
        pass

    def _set_progress(self, progress):
        self._reported_progress = progress

    async def _get_progressor(self, request_id):
        return SimpleNamespace(set_progress=self._set_progress)

    def get_request_state(self):
        return self._serve_count, self._reported_progress


@pytest.mark.asyncio
async def test_mesh_glb_crosses_actor_process_and_releases_slot(monkeypatch):
    async with await xo.create_actor_pool(
        f"127.0.0.1:{get_next_port()}", n_process=1
    ) as pool:
        actor = await xo.create_actor(
            _MeshActor,
            address=pool.external_address,
            allocate_strategy=xo.allocate_strategy.ProcessIndex(1),
            uid="mesh-actor",
        )
        app, _ = _app(monkeypatch, actor)
        async with _client(app) as client:
            unsupported = await client.post(
                PATH,
                data={"model": "model", "textured": "true"},
                files={"image": IMAGE},
            )
            assert unsupported.status_code == 400
            assert unsupported.json() == {
                "detail": "The selected model does not support textured mesh generation."
            }
            assert await actor.get_request_state() == (0, 0.0)

            invalid = await client.post(
                PATH,
                data={"model": "model", "request_id": "mesh-rpc-failed"},
                files={"image": ("broken.png", b"invalid", "image/png")},
            )
            assert invalid.status_code == 400
            assert await actor.get_request_state() == (0, 0.25)

            response = await client.post(
                PATH,
                data={"model": "model", "request_id": "mesh-rpc"},
                files={"image": IMAGE},
            )
        assert response.status_code == 200
        assert response.content == GLB
        assert await actor.get_request_state() == (0, 1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("during_generation", [True, False])
async def test_mesh_disconnect_cleans_up_at_both_phases(monkeypatch, during_generation):
    started = asyncio.Event()
    disconnected = asyncio.Event()
    closed = asyncio.Event()

    async def generate(**kwargs):
        if during_generation:
            started.set()
            await asyncio.Event().wait()

        async def chunks():
            try:
                yield GLB[:16]
                await asyncio.Event().wait()
            finally:
                closed.set()

        return chunks()

    model = SimpleNamespace(
        image_to_mesh=generate,
        abort_request=AsyncMock(),
        decrease_serve_count=AsyncMock(),
    )
    app, _ = _app(monkeypatch, model)
    request = httpx.Request(
        "POST",
        "http://test" + PATH,
        data={"model": "model", "request_id": "disconnect"},
        files={"image": IMAGE},
    )
    body = await request.aread()
    has_received_body = False
    messages = []

    async def receive():
        nonlocal has_received_body
        if not has_received_body:
            has_received_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)
        if message["type"] == "http.response.body" and message.get("body"):
            started.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "path": PATH,
        "raw_path": PATH.encode(),
        "query_string": b"",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 123),
        "headers": [(name.lower(), value) for name, value in request.headers.raw],
    }
    task = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        disconnected.set()
        await asyncio.wait_for(task, timeout=5)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    if during_generation:
        assert [message["status"] for message in messages if "status" in message] == [
            499
        ]
        model.abort_request.assert_awaited_once_with("disconnect")
        model.decrease_serve_count.assert_not_awaited()
    else:
        model.abort_request.assert_not_awaited()
        assert closed.is_set()
        model.decrease_serve_count.assert_awaited_once()
