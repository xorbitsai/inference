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

"""Mesh uploads and streaming 3D generation."""

import asyncio
import logging
import struct
from typing import Any, AsyncIterator, Optional, Tuple

import anyio
from fastapi import HTTPException, Request, Response
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from ...core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ..dependencies import APIHost, get_model
from ..model_request_logging import (
    get_model_request_id,
    note_inference_request_identity,
)
from ..streaming import (
    _close_async_iterator,
    _release_model_stream,
    _run_non_streaming_request,
)
from ..streaming_outcome import (
    FailureOrigin,
    StreamState,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
)

logger = logging.getLogger("xinference.api.restful_api")


class _MeshStreamResponse(StreamingResponse):
    """Stream a GLB after validating its header and advertised length."""

    def __init__(self, request: Request, model: Any, iterator: AsyncIterator[bytes]):
        self._request = request
        self._model = model
        self._iterator = iterator
        self._released = False
        self._prefix = b""
        self._length = 0
        super().__init__(
            self._stream_mesh(),
            media_type="model/gltf-binary",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'attachment; filename="mesh.glb"',
                "X-Accel-Buffering": "no",
            },
        )

    async def read_header(self) -> None:
        try:
            while len(self._prefix) < 12:
                self._prefix += await anext(self._iterator)
        except StopAsyncIteration as e:
            raise RuntimeError("Mesh output has a truncated GLB header") from e
        magic, version, length = struct.unpack_from("<4sII", self._prefix)
        if magic != b"glTF" or version != 2 or length < len(self._prefix):
            raise RuntimeError("Mesh output has an invalid GLB header")
        self._length = length
        self.headers["Content-Length"] = str(length)

    async def _chunks(self) -> AsyncIterator[bytes]:
        size = len(self._prefix)
        yield self._prefix
        async for chunk in self._iterator:
            size += len(chunk)
            if size > self._length:
                raise RuntimeError("Mesh output exceeds its GLB length")
            yield chunk
        if size != self._length:
            raise RuntimeError("Mesh output is truncated")

    async def _release(self) -> None:
        if self._released:
            return
        self._released = True

        async def close() -> None:
            try:
                await _close_async_iterator(self._iterator)
            finally:
                await _release_model_stream(self._model, self._iterator)

        # Keep admission until the actor acknowledges closing its iterator,
        # even if the HTTP task is repeatedly cancelled in the meantime.
        cleanup = asyncio.create_task(close())
        cancellation = None
        with anyio.CancelScope(shield=True):
            while True:
                try:
                    await asyncio.shield(cleanup)
                    break
                except asyncio.CancelledError as exc:
                    cancellation = exc
                    if cleanup.cancelled():
                        raise
        if cancellation is not None:
            raise cancellation

    async def _stream_mesh(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in observe_stream(
                self._chunks(),
                get_stream_outcome_reporter(self._request),
                failure_origin=FailureOrigin.MODEL_GENERATOR,
            ):
                yield chunk
        finally:
            await self._release()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with anyio.create_task_group() as group:

                def disconnect() -> None:
                    report_client_disconnect(self._request)
                    group.cancel_scope.cancel()

                async def send_mesh(message: Message) -> None:
                    try:
                        await send(message)
                    except OSError:
                        disconnect()
                        await anyio.lowlevel.checkpoint()

                async def stream() -> None:
                    await self.stream_response(send_mesh)
                    group.cancel_scope.cancel()

                group.start_soon(stream)
                # Confirm disconnect even on ASGI servers that signal send errors.
                await self.listen_for_disconnect(receive)
                disconnect()
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await _close_async_iterator(self.body_iterator)
                finally:
                    # Closing an unstarted generator does not run its finally.
                    await self._release()
        if self.background is not None:
            await self.background()


def _guard_mesh_stream_failure(request: Request, response: Response) -> Response:
    """Prevent middleware from finishing a failed GLB download successfully."""
    iterator = getattr(response, "body_iterator", None)
    if iterator is None or not response.headers.get("content-type", "").startswith(
        "model/gltf-binary"
    ):
        return response

    async def body():
        async for chunk in iterator:
            yield chunk
        if get_stream_outcome_reporter(request).outcome.state is StreamState.FAILED:
            raise RuntimeError("Mesh download did not complete")

    setattr(response, "body_iterator", body())
    return response


class _MeshRequestTooLarge(MultiPartException):
    pass


def _parse_mesh_integer(
    name: str, value: Any, minimum: int, maximum: int
) -> Optional[int]:
    if value is None:
        return None
    try:
        if isinstance(value, str):
            number = int(value)
            if minimum <= number <= maximum:
                return number
    except ValueError:
        pass
    raise HTTPException(
        status_code=400, detail=f"{name} must be an integer from {minimum} to {maximum}"
    )


async def _read_mesh_generation_form(
    request: Request,
) -> Tuple[str, bytes, Optional[int], Optional[int], Optional[str], bool]:
    from ...model.three_d import MAX_MESH_IMAGE_BYTES, MAX_MESH_INFERENCE_STEPS
    from ...model.utils import MAX_MEDIA_SEED

    max_body_bytes = MAX_MESH_IMAGE_BYTES + 1024 * 1024
    content_type = request.headers.get("content-type", "").split(";", 1)[0]
    if content_type.strip().lower() != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Expected multipart/form-data")
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            size = int(content_length)
        except ValueError:
            size = -1
        if size < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header")
        if size > max_body_bytes:
            raise HTTPException(status_code=413, detail="Mesh request is too large")

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > max_body_bytes:
                raise _MeshRequestTooLarge("Mesh request is too large")
            yield chunk

    try:
        form = await MultiPartParser(
            request.headers, bounded_stream(), max_files=1, max_fields=5
        ).parse()
    except _MeshRequestTooLarge as e:
        raise HTTPException(status_code=413, detail=e.message) from e
    except (MultiPartException, MultipartParseError) as e:
        raise HTTPException(
            status_code=400, detail="Invalid mesh multipart data"
        ) from e
    except ClientDisconnect as e:
        report_client_disconnect(request, e)
        raise HTTPException(status_code=499, detail="Client disconnected") from e

    try:
        values = dict(form)
        if len(values) != len(form.multi_items()) or values.keys() - {
            "model",
            "image",
            "seed",
            "num_inference_steps",
            "request_id",
            "textured",
        }:
            raise HTTPException(status_code=400, detail="Unexpected mesh form fields")
        model_uid = values.get("model")
        if (
            not isinstance(model_uid, str)
            or not model_uid.strip()
            or len(model_uid) > 100
        ):
            raise HTTPException(status_code=400, detail="A valid model UID is required")
        request_id = values.get("request_id")
        if request_id is not None and (
            not isinstance(request_id, str)
            or not request_id
            or len(request_id) > 256
            or any(ord(char) < 32 or ord(char) == 127 for char in request_id)
        ):
            raise HTTPException(status_code=400, detail="Invalid request_id")
        seed = _parse_mesh_integer("seed", values.get("seed"), -1, MAX_MEDIA_SEED)
        steps = _parse_mesh_integer(
            "num_inference_steps",
            values.get("num_inference_steps"),
            1,
            MAX_MESH_INFERENCE_STEPS,
        )
        textured = values.get("textured")
        if textured not in (None, "true", "false"):
            raise HTTPException(
                status_code=400, detail="textured must be true or false"
            )
        image = values.get("image")
        if not isinstance(image, StarletteUploadFile):
            raise HTTPException(status_code=400, detail="An image upload is required")
        image_bytes = await image.read(MAX_MESH_IMAGE_BYTES + 1)
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The image upload is empty")
        if len(image_bytes) > MAX_MESH_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="The image upload is too large")
        return model_uid, image_bytes, seed, steps, request_id, textured == "true"
    finally:
        await form.close()


async def create_mesh(api: APIHost, request: Request) -> Response:
    (
        model_uid,
        image,
        seed,
        steps,
        request_id,
        textured,
    ) = await _read_mesh_generation_form(request)
    request_id = request_id or get_model_request_id(request)
    note_inference_request_identity(
        request, {"model": model_uid, "request_id": request_id}
    )
    api._set_trace_model(model_uid)
    api._set_trace_model_type("3d")
    api._check_model_access(request, model_uid, "3d")
    model = await get_model(api, model_uid)

    stream: Optional[_MeshStreamResponse] = None
    handed_off = False

    async def generate() -> Response:
        nonlocal stream
        iterator = await model.image_to_mesh(
            image=image,
            seed=seed,
            num_inference_steps=steps,
            request_id=request_id,
            **({"textured": True} if textured else {}),
        )
        stream = _MeshStreamResponse(request, model, iterator)
        await stream.read_header()
        return stream

    try:
        api._add_running_task(request_id)
        response = await _run_non_streaming_request(
            request, model, request_id, "mesh generation", generate()
        )
        handed_off = response is stream
        return response
    except InvalidModelRequestError as e:
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except RequestIdConflictError as e:
        raise HTTPException(status_code=409, detail=e.client_message) from e
    except asyncio.CancelledError as e:
        raise HTTPException(
            status_code=409, detail=f"The request has been cancelled: {request_id}"
        ) from e
    except Exception as e:
        e = await api._get_model_last_error(model.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if stream is not None and not handed_off:
            await stream._release()
