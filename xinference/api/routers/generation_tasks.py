"""Resumable UI image and video jobs, independent of the submission connection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Literal, NamedTuple, Optional

import anyio
from fastapi import Depends, HTTPException, Request, Response, Security
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette import responses
from starlette.datastructures import Headers

from ...constants import XINFERENCE_HOME
from ...core.exceptions import ModelNotReadyError, RequestIdConflictError
from .. import model_request_logging as request_log
from ..generation_store import ACTIVE, GenerationStore
from ..schemas.requests import TextToImageRequest, TextToVideoRequest

logger = logging.getLogger(__name__)
PREFIX = "/v1/generation-tasks"


def _failure_reason(exc: Exception) -> str:
    """Keep the media API's client-facing reason, not a worker traceback."""
    if not isinstance(exc, HTTPException):
        return "Generation failed"
    detail = exc.detail
    if isinstance(detail, dict):
        detail = detail.get("message")
    fallback = f"Generation failed (HTTP {exc.status_code})"
    if not isinstance(detail, str):
        return fallback
    # Remote exceptions can include the worker address and PID on every line.
    message = re.sub(r"\[address=[^\]\n]*\]\s*", "", detail).strip()
    if not message:
        return fallback
    if re.search(r"\b(?:CUDA|GPU) out of memory\b", message, re.I):
        return "GPU out of memory"
    # Do not persist raw stack frames, file paths, request bodies or credentials.
    if re.search(
        r"traceback|[\\/]|\b(?:authorization|bearer|password|secret|api[_ -]?key|"
        r"access[_ -]?token|cookie|input_value|prompt)\b\s*['\"]?\s*[:=]|"
        r"\bbearer\s+|\b(?:sk-|hf_)[\w-]+|\b(?:\d{1,3}\.){3}\d{1,3}\b",
        message,
        re.I,
    ):
        return fallback
    return message.splitlines()[0][:512]


class Submission(BaseModel):
    type: Literal["text_to_image", "text_to_video"]
    client_request_id: str = Field(min_length=1, max_length=128)
    model_name: str = Field(min_length=1, max_length=512)
    parameters: Dict[str, Any]


def _parameters(body: Submission) -> dict:
    image = body.type == "text_to_image"
    schema = TextToImageRequest if image else TextToVideoRequest
    try:
        data = schema.parse_obj(body.parameters).dict(exclude_none=True)
        kwargs = json.loads(data.get("kwargs") or "{}")
        if not isinstance(kwargs, dict) or not data["model"].strip():
            raise ValueError()
        for key in ("request_id", "response_format"):
            kwargs.pop(key, None)
        # The UI sends negative_prompt at the top level, while the model
        # accepts it through kwargs. Keep the form field for restoration.
        negative = body.parameters.get("negative_prompt", kwargs.get("negative_prompt"))
        if negative is not None:
            if not isinstance(negative, str):
                raise ValueError()
            name = body.model_name.casefold()
            if image and (
                name.startswith(("ming-image", "ideogram-4.6", "ideogram46"))
                or name in {"iris-3b-turbo", "minimax-h3-image"}
            ):
                data.pop("negative_prompt", None)
                kwargs.pop("negative_prompt", None)
            else:
                data["negative_prompt"] = kwargs["negative_prompt"] = negative
        data.pop("user", None)
        if image:
            data["response_format"] = "b64_json"
        else:
            kwargs["response_format"] = "b64_json"
        data["kwargs"] = json.dumps(kwargs, sort_keys=True, allow_nan=False)
        json.dumps(data, allow_nan=False)
        return data
    except (ValueError, TypeError, RecursionError):
        raise HTTPException(400, "Invalid generation parameters") from None


def _model_request(request: Request, params: dict, request_id: str) -> Request:
    # Use a private ASGI message. No access to receive/send on the original connection.
    scope = dict(request.scope)
    scope["state"] = {"model_request_id": request_id}
    payload = json.dumps(params).encode()

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    return Request(scope, receive)


class Invocation(NamedTuple):
    task: asyncio.Task
    request: Request
    item: dict


class GenerationTasks:
    def __init__(self, api):
        self.api = api
        self.root = Path(XINFERENCE_HOME) / "generations"
        self.store: GenerationStore
        self.start_lock = asyncio.Lock()
        self.ownership = asyncio.Lock()
        self.invocations: Dict[str, Invocation] = {}
        self.closing = False
        self.running: Dict[str, asyncio.Task] = {}
        self.cleaner: Optional[asyncio.Task] = None
        self.admissions: set[asyncio.Task] = set()

    @property
    def ttl(self):
        return getattr(self.api._app.state, "generation_task_retention_seconds", 86400)

    async def start(self):
        async with self.start_lock:
            if self.cleaner is not None:
                return
            self.closing = False
            self.store = await asyncio.to_thread(GenerationStore, self.root)
            await self.reconcile()
            self.cleaner = asyncio.create_task(
                self.maintain(), name="generation-cleanup"
            )

    async def maintain(self):
        while True:
            await asyncio.sleep(60)
            try:
                await self.reconcile()
            except Exception:
                logger.exception("Could not clean up expired generation tasks")

    async def abort(self, request, item):
        abort = _model_request(request, {}, item["request_id"])
        abort.state.generation_abort = True
        return await self.api.abort_request(
            abort, item["model_uid"], item["request_id"]
        )

    async def _stop_on_shutdown(self, invocation: Invocation):
        if invocation.task.done():
            return
        try:
            await self.abort(invocation.request, invocation.item)
        except Exception:
            logger.warning("Could not signal generation during shutdown", exc_info=True)

    async def close(self):
        self.closing = True
        if self.admissions:
            await asyncio.gather(*list(self.admissions), return_exceptions=True)
        pending = list(self.running.values())
        # Signal lock waiters and cooperative engines, but never cancel the
        # local RPC that tells us when a non-interruptible sampler has drained.
        pending.extend(
            asyncio.create_task(self._stop_on_shutdown(invocation))
            for invocation in self.invocations.values()
        )
        if self.cleaner is not None:
            pending.append(self.cleaner)
            self.cleaner.cancel()
        # API-only relaunch keeps the workers. Cancelling their RPCs can
        # abandon native samplers, so retain the durable slot through drain.
        await asyncio.shield(asyncio.gather(*pending, return_exceptions=True))
        self.cleaner = None

    async def reconcile(self):
        # Do not inspect local ownership between INSERT and executor registration.
        async with self.ownership:
            await asyncio.to_thread(self.store.cleanup, self.ttl, set(self.running))

    async def submit(self, request, owner, body, params):
        async with self.ownership:
            return await self._admit(request, owner, body, params)

    async def _admit(self, request, owner, body, params):
        item, created = await asyncio.to_thread(
            self.store.create,
            owner,
            body.client_request_id,
            body.type,
            body.model_name,
            params,
        )
        if created:
            task_id = item["task_id"]
            future = asyncio.create_task(
                self.execute(request, item, owner), name=f"generation-{task_id}"
            )
            self.running[task_id] = future
            future.add_done_callback(lambda _: self.running.pop(task_id, None))
        return item

    async def _record_outcome(self, request, item, status, started, failure_code):
        code = {
            "succeeded": 200,
            "failed": failure_code,
            "cancelled": 499,
            "interrupted": 503,
        }[status]
        model_type = "image" if item["type"] == "text_to_image" else "video"
        if getattr(self.api, "_advanced_auth_service", None):
            request.state.audit_model_id = item["model_uid"]
            request.state.audit_model_type = model_type
            request.state.audit_model_name = item["model_name"]
            self.api._record_admin_audit(
                request,
                "success" if code == 200 else status,
                time.perf_counter() - started,
                status_code=code,
                category="inference",
            )
        await request_log.ModelRequestLoggingRoute._log_response(
            request,
            item["request_id"],
            request.url.path,
            item["model_uid"],
            model_type,
            code,
            started,
            stream=False,
            error=None if code == 200 else {"type": "Generation", "message": status},
        )

    async def _cancellation_status(self, owner, task_id):
        for delay in (0, 0.1, 0.2, 0.4):
            if delay:
                await asyncio.sleep(delay)
            try:
                row = await asyncio.to_thread(self.store.get, owner, task_id)
                return "cancelled" if row["status"] == "cancelling" else "interrupted"
            except sqlite3.Error:
                logger.warning(
                    "Could not read cancellation state for %s", task_id, exc_info=True
                )
        return "interrupted"

    async def execute(self, request, item, owner):
        task_id = item["task_id"]
        status = "failed"
        failure_code = 500
        files = None
        error = None
        started = time.perf_counter()
        model_request = None
        try:
            observer = getattr(self.api._app.state, "generation_task_observer", None)
            observation = None
            context = nullcontext()
            if observer:
                audit = getattr(request.state, "audit_identity", None) or {}
                observation = {**item, "owner": owner, "username": audit.get("user")}
                context = observer(observation)
            async with context as trace_id:
                if trace_id:
                    await asyncio.to_thread(
                        self.store.set_trace, task_id, str(trace_id)
                    )
                params = item["parameters"].copy()
                kwargs = json.loads(params["kwargs"])
                kwargs["request_id"] = item["request_id"]
                params["kwargs"] = json.dumps(kwargs)
                invoke = (
                    self.api.create_images
                    if item["type"] == "text_to_image"
                    else self.api.create_videos
                )
                # CancelMixin tracks the current asyncio task. Isolate inference
                # from the lifetime of the job, especially while saving a file.
                model_request = _model_request(request, params, item["request_id"])
                path = (
                    "/v1/images/generations"
                    if item["type"] == "text_to_image"
                    else "/v1/video/generations"
                )
                model_request.scope.pop("route", None)
                model_request.scope.update(
                    path=path, raw_path=path.encode(), query_string=b""
                )
                model_request.state.audit_identity = getattr(
                    request.state, "audit_identity", {}
                )
                if request_log.XINFERENCE_MODEL_REQUEST_LOG_ENABLED:
                    try:
                        await request_log.ModelRequestLoggingRoute._log_started(
                            model_request, item["request_id"]
                        )
                    except Exception:
                        logger.exception("Failed to log generation start")

                async def check_dispatch():
                    current = await asyncio.to_thread(self.store.get, owner, task_id)
                    if self.closing or current["status"] == "cancelling":
                        raise asyncio.CancelledError()

                # Model lookup can take longer than the worker's abort block.
                model_request.state.before_generation = check_dispatch
                model_request.state.generation_model_name = item["model_name"]
                await check_dispatch()
                # require_model reads this context even when HTTP logging is off.
                token = request_log._set_current_model_request_id(item["request_id"])
                try:
                    invocation = Invocation(
                        asyncio.create_task(invoke(model_request)), model_request, item
                    )
                    self.invocations[task_id] = invocation
                finally:
                    request_log._reset_current_model_request_id(token)
                try:
                    response = await invocation.task
                except HTTPException as exc:
                    # Existing synchronous media routes translate cancellation to 409.
                    if exc.status_code == 409 and (
                        (
                            isinstance(exc.__cause__, RequestIdConflictError)
                            and getattr(exc.__cause__, "aborted", False)
                        )
                        or exc.detail
                        == f"The request has been cancelled: {item['request_id']}"
                    ):
                        raise asyncio.CancelledError() from exc
                    raise
                finally:
                    self.invocations.pop(task_id, None)
                if self.closing:
                    raise asyncio.CancelledError()
                if response.status_code >= 400:
                    raise HTTPException(
                        response.status_code, "Unexpected generation response"
                    )
                files = await asyncio.to_thread(
                    self.store.save_media, task_id, response.body, item["type"]
                )
                status = "succeeded"
                # Only the observer sees the transient response, never the task store.
                if observation is not None and trace_id:
                    observation["response_body"] = response.body
        except asyncio.CancelledError:
            status = (
                "interrupted"
                if self.closing
                else await self._cancellation_status(owner, task_id)
            )
        except Exception as exc:
            logger.warning("Generation %s failed (%s)", task_id, type(exc).__name__)
            if isinstance(exc, HTTPException):
                failure_code = exc.status_code
            error = _failure_reason(exc)
        finally:
            if model_request is not None:
                try:
                    await self._record_outcome(
                        model_request, item, status, started, failure_code
                    )
                except Exception:
                    logger.exception("Failed to log generation outcome")
            # Keep the executor and artifacts until the terminal write commits.
            delay = 0.1
            while True:
                try:
                    await asyncio.to_thread(
                        self.store.finish, task_id, status, self.ttl, files, error
                    )
                    break
                except sqlite3.Error:
                    logger.exception("Could not finalize generation %s", task_id)
                    if self.closing:
                        # Restart reconciliation handles persistent storage failures.
                        break
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 5.0)

    async def progress(self, item):
        if item["status"] in ACTIVE:
            try:
                supervisor = await self.api._get_supervisor_ref()
                snapshot = await asyncio.wait_for(
                    supervisor.get_progress_snapshot(item["request_id"]), timeout=2
                )
                for key in ("progress", "elapsed_seconds", "eta_seconds"):
                    if key in snapshot:
                        item[key] = snapshot[key]
            except Exception:
                # Not every engine reports progress. Only the result sets the final state.
                logger.debug("No progress for %s", item["task_id"])
        return item


class _ArtifactResponse(FileResponse):
    """Keep a single open handle from metadata lookup through the last byte."""

    async def __call__(self, scope, receive, send):
        try:
            file = await anyio.open_file(self.path, "rb")
        except FileNotFoundError:
            return await JSONResponse(
                {"detail": "Artifact not found"}, status_code=404
            )(scope, receive, send)
        async with file:
            stat = await asyncio.to_thread(os.fstat, file.fileno())
            self.set_stat_headers(stat)
            size = stat.st_size
            headers = Headers(scope=scope)
            requested = headers.get("range")
            ranges = []
            # Older Starlette versions only serve whole files.
            if (
                requested
                and hasattr(self, "_parse_range_header")
                and (
                    not headers.get("if-range")
                    or self._should_use_range(headers["if-range"])
                )
            ):
                try:
                    ranges = self._parse_range_header(requested, size)
                except responses.MalformedRangeHeader as exc:
                    return await responses.PlainTextResponse(
                        exc.content, status_code=400
                    )(scope, receive, send)
                except responses.RangeNotSatisfiable:
                    return await Response(
                        status_code=416, headers={"Content-Range": f"bytes */{size}"}
                    )(scope, receive, send)

            status = 206 if ranges else 200
            boundary = None
            if len(ranges) == 1:
                start, end = ranges[0]
                self.headers["content-range"] = f"bytes {start}-{end-1}/{size}"
                self.headers["content-length"] = str(end - start)
            elif len(ranges) > 1:
                boundary = uuid.uuid4().hex
                self.headers["content-type"] = (
                    f"multipart/byteranges; boundary={boundary}"
                )
                del self.headers["content-length"]

            async def chunks():
                for start, end in ranges or [(0, size)]:
                    if boundary:
                        yield (
                            f"--{boundary}\r\nContent-Type: {self.media_type}\r\n"
                            f"Content-Range: bytes {start}-{end-1}/{size}\r\n\r\n"
                        ).encode()
                    await file.seek(start)
                    remaining = end - start
                    while remaining:
                        block = await file.read(min(self.chunk_size, remaining))
                        if not block:
                            raise OSError("Unexpected end of generation artifact")
                        remaining -= len(block)
                        yield block
                    if boundary:
                        yield b"\r\n"
                if boundary:
                    yield f"--{boundary}--\r\n".encode()

            await responses.StreamingResponse(
                chunks(), status_code=status, headers=self.headers
            )(scope, receive, send)


def register_routes(api) -> None:
    router = api._router
    authenticated = api.is_authenticated()
    user_session = (
        Security(api._auth_service, scopes=["models:read"])
        if authenticated
        else Depends(lambda: None)
    )
    # Keep authentication visible to API extensions that add admission
    # dependencies. FastAPI caches this same dependency for owner() below.
    guard = [user_session] if authenticated else []
    jobs = GenerationTasks(api)
    api._app.state.generation_tasks = jobs

    async def owner(request: Request, user=user_session) -> str:
        if getattr(request.state, "authenticated_api_key", None) is not None:
            raise HTTPException(403, "A user session is required")
        if authenticated:
            if (
                not isinstance(user, dict)
                or type(user.get("id")) is not int
                or user["id"] <= 0
            ):
                raise HTTPException(403, "A user session is required")
            identity = f"user:{user['id']}"
        else:
            if request.headers.get("authorization") or request.headers.get("x-api-key"):
                raise HTTPException(403, "A browser session is required")
            try:
                key = uuid.UUID(request.headers.get("X-Generation-Session", ""))
            except ValueError:
                raise HTTPException(403, "A browser session is required") from None
            identity = "browser:" + hashlib.sha256(key.bytes).hexdigest()
        await jobs.start()
        return identity

    @router.post(PREFIX, status_code=202, dependencies=guard)
    async def create_generation_task(
        request: Request, body: Submission, identity: str = Depends(owner)
    ) -> Response:
        params = _parameters(body)
        api._check_model_access(
            request,
            params["model"],
            "image" if body.type == "text_to_image" else "video",
        )
        # A lost admission response can be retried after the model has gone.
        # create() repeats the check under the write transaction for races.
        previous = await asyncio.to_thread(
            jobs.store.replay,
            identity,
            body.client_request_id,
            body.type,
            body.model_name,
            params,
        )
        if previous is not None:
            return JSONResponse(
                previous, status_code=202, headers={"Cache-Control": "no-store"}
            )
        # A stale tab can still reference a UID that has since been reused.
        supervisor = await api._get_supervisor_ref()
        try:
            description = await supervisor.describe_model(params["model"])
        except ModelNotReadyError as exc:
            raise HTTPException(503, "Model is loading, please retry later") from exc
        except ValueError as exc:
            raise HTTPException(404, "Model not found") from exc
        if description.get("model_name") != body.model_name:
            raise HTTPException(
                409, "Model changed. Refresh the page before generating again."
            )
        # Admission must finish even if the client disappears between the INSERT and the reply.
        admission = asyncio.create_task(jobs.submit(request, identity, body, params))
        jobs.admissions.add(admission)
        admission.add_done_callback(jobs.admissions.discard)
        item = await asyncio.shield(admission)
        return JSONResponse(
            item, status_code=202, headers={"Cache-Control": "no-store"}
        )

    @router.get(PREFIX, dependencies=guard)
    async def list_generation_tasks(
        identity: str = Depends(owner),
        cursor: Optional[str] = None,
        check: str = "",
    ) -> Response:
        page = await asyncio.to_thread(jobs.store.recent, identity, cursor, check)
        return JSONResponse(page, headers={"Cache-Control": "no-store"})

    @router.get(PREFIX + "/{task_id}", dependencies=guard)
    async def get_generation_task(
        task_id: str, identity: str = Depends(owner)
    ) -> Response:
        item = await asyncio.to_thread(jobs.store.get, identity, task_id)
        return JSONResponse(
            await jobs.progress(item), headers={"Cache-Control": "no-store"}
        )

    @router.post(PREFIX + "/{task_id}/cancel", dependencies=guard)
    async def cancel_generation_task(
        request: Request, task_id: str, identity: str = Depends(owner)
    ) -> Response:
        item = await asyncio.to_thread(jobs.store.get, identity, task_id)
        if item["status"] == "running" and await asyncio.to_thread(
            jobs.store.cancelling, identity, task_id
        ):
            try:
                response = await jobs.abort(request, item)
            except Exception:
                await asyncio.to_thread(jobs.store.retry_cancel, task_id)
                raise
            if str(json.loads(response.body).get("msg", "")).upper() != "DONE":
                # The engine is still working. Let its actual result settle the row.
                await asyncio.to_thread(jobs.store.abort_unsupported, task_id)
        return JSONResponse(await asyncio.to_thread(jobs.store.get, identity, task_id))

    @router.delete(PREFIX + "/{task_id}", status_code=204, dependencies=guard)
    async def delete_generation_task(
        task_id: str, identity: str = Depends(owner)
    ) -> Response:
        await asyncio.to_thread(jobs.store.delete, identity, task_id)
        return Response(status_code=204)

    @router.get(PREFIX + "/{task_id}/artifacts/{file_id}", dependencies=guard)
    async def get_generation_artifact(
        task_id: str, file_id: str, identity: str = Depends(owner)
    ) -> Response:
        item = await asyncio.to_thread(jobs.store.get, identity, task_id)
        artifact = next((a for a in item["artifacts"] if a["id"] == file_id), None)
        if not artifact:
            raise HTTPException(404, "Artifact not found")
        path = jobs.root / item["task_id"] / artifact["id"]
        return _ArtifactResponse(
            path,
            media_type=artifact["mime_type"],
            filename=f"{task_id}-{file_id}",
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )
