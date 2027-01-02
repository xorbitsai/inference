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
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
import xoscar as xo
from fastapi import APIRouter, FastAPI, Request
from starlette.responses import StreamingResponse
from xoscar.utils import get_next_port

from ...core import progress_tracker
from ...core.exceptions import InvalidModelRequestError
from ...core.model import ModelActor
from ...core.progress_tracker import Progressor, ProgressTrackerActor
from ...core.utils import CancelMixin
from ...model import three_d
from .. import restful_api
from ..handlers import meshes as mesh_handler
from ..model_request_logging import ModelRequestLoggingRoute
from ..restful_api import RESTfulAPI
from ..routers import admin, meshes, models
from ..streaming_outcome import FailureOrigin, report_stream_failure

PATH = "/v1/meshes/generations"
IMAGE = ("input.png", b"image", "application/octet-stream")
GLB = struct.pack("<4sII", b"glTF", 2, 24) + b"example\x00data"


class _API(RESTfulAPI):
    def __init__(self):
        CancelMixin.__init__(self)
        self._router = APIRouter(route_class=ModelRequestLoggingRoute)
        self._advanced_auth_service = None
        self._report_error_event = AsyncMock()


def _app(monkeypatch, model, supervisor=None):
    require = AsyncMock(return_value=model)
    monkeypatch.setattr(restful_api, "require_model", require)
    api = _API()
    meshes.register_routes(api)
    app = FastAPI()
    if supervisor is not None:
        api._auth_service = None
        api._supervisor_ref = supervisor
        app.state.api = api
        admin.register_routes(api)
        models.register_routes(api)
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

    response = mesh_handler._MeshStreamResponse(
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
        report_stream_failure(
            request, RuntimeError("truncated"), FailureOrigin.MODEL_GENERATOR
        )

    response = StreamingResponse(partial_body(), media_type="model/gltf-binary")
    mesh_handler._guard_mesh_stream_failure(request, response)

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
    response = mesh_handler._MeshStreamResponse(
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

    def __init__(self):
        self._aborted = threading.Event()

    def image_to_mesh(self, image: bytes, *, progressor: Progressor, **kwargs):
        progressor.set_progress(0.25)
        if image == b"abort":
            if not self._aborted.wait(timeout=10):
                raise TimeoutError("Timed out waiting for mesh abort")
        elif image == b"error":
            raise RuntimeError("Mesh generation failed")
        elif image == b"image":
            progressor.set_progress(1.0)
        else:
            raise InvalidModelRequestError("Invalid image upload")
        return (chunk for chunk in (GLB[:8], GLB[8:]))

    async def abort_request(self, request_id: str) -> None:
        self._aborted.set()


class _MeshActor(ModelActor):
    def __init__(self, supervisor_address: str):
        super().__init__(
            supervisor_address,
            "",
            _MeshAdapter(),  # type: ignore[arg-type]
            "mesh-rep0",
            request_limits=1,
        )
        self._model_state = "ready"

    async def record_metrics(self, name, op, kwargs):
        pass

    def get_serve_count(self) -> int:
        return self._serve_count


@pytest_asyncio.fixture
async def mesh_actor_client(monkeypatch):
    # Advance the tracker's retention clock after observing terminal progress.
    clock = [0.0]
    monkeypatch.setattr(
        progress_tracker,
        "time",
        SimpleNamespace(time=lambda: clock[0], monotonic=time.monotonic),
    )
    async with await xo.create_actor_pool(
        f"127.0.0.1:{get_next_port()}", n_process=1
    ) as pool:
        tracker = await xo.create_actor(
            ProgressTrackerActor,
            to_remove_interval=0.1,
            check_interval=0.01,
            address=pool.external_address,
            uid=ProgressTrackerActor.default_uid(),
        )
        actor = await xo.create_actor(
            _MeshActor,
            pool.external_address,
            address=pool.external_address,
            allocate_strategy=xo.allocate_strategy.ProcessIndex(1),
            uid="mesh-actor",
        )

        async def abort_request(model_uid, request_id, block_duration, **kwargs):
            assert model_uid == "model"
            return {"msg": await actor.abort_request(request_id, block_duration)}

        supervisor = SimpleNamespace(
            get_progress_snapshot=tracker.get_progress_snapshot,
            abort_request=abort_request,
        )
        app, _ = _app(monkeypatch, actor, supervisor=supervisor)
        async with _client(app) as client:
            yield client, actor, clock


async def _wait_for_mesh_progress(
    client: httpx.AsyncClient, request_id: str, expected: tuple[int, float | None]
) -> tuple[int, float | None]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 3
    while True:
        response = await client.get(f"/v1/requests/{request_id}/progress")
        progress = response.status_code, response.json().get("progress")
        if progress == expected or loop.time() >= deadline:
            return progress
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_mesh_actor_releases_slot_and_expires_progress(mesh_actor_client):
    client, actor, clock = mesh_actor_client

    def generate(image: bytes, **fields):
        return client.post(
            PATH,
            data={"model": "model", **fields},
            files={"image": ("mesh.png", image)},
        )

    unsupported = await generate(b"image", textured="true")
    assert unsupported.status_code == 400
    assert unsupported.json() == {
        "detail": "The selected model does not support textured mesh generation."
    }
    unsupported_id = unsupported.headers["x-request-id"]
    assert (
        await client.get(f"/v1/requests/{unsupported_id}/progress")
    ).status_code == 404
    assert await actor.get_serve_count() == 0

    response = await generate(b"image", request_id="mesh-rpc")
    assert response.status_code == 200
    assert response.content == GLB
    assert await actor.get_serve_count() == 0

    request_ids = ["mesh-rpc"]
    for image, status, detail in [
        (b"invalid", 400, "Invalid image upload"),
        (b"error", 500, "Mesh generation failed"),
    ]:
        response = await generate(image)
        assert response.status_code == status
        assert detail in response.json()["detail"]
        assert await actor.get_serve_count() == 0
        request_ids.append(response.headers["x-request-id"])

    request_id = "mesh-409"
    generation = asyncio.create_task(generate(b"abort", request_id=request_id))
    try:
        running = await _wait_for_mesh_progress(client, request_id, (200, 0.25))
        assert running == (200, 0.25)
        assert await actor.get_serve_count() == 1
        abort = await client.post(
            f"/v1/models/model/requests/{request_id}/abort", json={"block_duration": 0}
        )
        assert abort.status_code == 200
        assert abort.json() == {"msg": "DONE"}
        response = await asyncio.wait_for(generation, timeout=5)
    finally:
        if not generation.done():
            generation.cancel()
            await asyncio.gather(generation, return_exceptions=True)

    assert response.status_code == 409
    assert response.json()["detail"] == f"The request has been cancelled: {request_id}"
    assert await actor.get_serve_count() == 0
    request_ids.append(request_id)

    for now, expected in [(0.0, (200, 1.0)), (1.0, (404, None))]:
        clock[0] = now
        observed = {
            rid: await _wait_for_mesh_progress(client, rid, expected)
            for rid in request_ids
        }
        assert observed == dict.fromkeys(request_ids, expected)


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


@pytest.mark.asyncio
@pytest.mark.parametrize("model_uid", ["chat", "org/chat"])
async def test_request_id_with_encoded_slash(monkeypatch, model_uid):
    from urllib.parse import quote

    supervisor = SimpleNamespace(
        get_progress_snapshot=AsyncMock(return_value={"progress": 0.5}),
        abort_request=AsyncMock(return_value={"msg": "DONE"}),
    )
    app, _ = _app(monkeypatch, None, supervisor=supervisor)
    request_id = "job/7#part?%20"
    encoded = quote(request_id, safe="")
    async with _client(app) as client:
        progress = await client.get(f"/v1/requests/{encoded}/progress")
        assert progress.status_code == 200
        assert supervisor.get_progress_snapshot.await_args.args[0] == request_id
        if "/" in model_uid:
            path = f"/v1/model-instances/requests/{encoded}/abort?model_uid=org%2Fchat"
        else:
            path = f"/v1/models/{model_uid}/requests/{encoded}/abort"
        abort = await client.post(path, json={"block_duration": 0})
        assert abort.status_code == 200
        assert supervisor.abort_request.await_args.args[:2] == (model_uid, request_id)
