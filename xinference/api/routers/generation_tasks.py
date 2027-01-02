"""Resumable UI image and video jobs, independent of the submission connection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import Depends, HTTPException, Request, Response, Security
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ...constants import (
    XINFERENCE_GENERATION_ABORT_BLOCK_DURATION,
    XINFERENCE_GENERATION_TASK_RETENTION_SECONDS,
    XINFERENCE_HOME,
)
from .. import model_request_logging as request_log
from ..generation_store import ACTIVE, GenerationStore
from ..schemas.requests import TextToImageRequest, TextToVideoRequest

logger = logging.getLogger(__name__)
PREFIX = "/v1/generation-tasks"
# Shutdown must not wait forever on a supervisor RPC that never returns. The
# stop stays tracked and the row is reconciled on the next start.
SHUTDOWN_CONTROL_TIMEOUT = 5.0
# Keep trying to commit a finished result while the app closes, but bound it so
# one stuck database write cannot prevent the process from exiting.
SHUTDOWN_FINALIZE_TIMEOUT = 5.0
# An executor can also block in an observer exit or a log write that has no
# timeout of its own. Abandon it at shutdown and let the next start reconcile.
SHUTDOWN_EXECUTOR_TIMEOUT = 10.0


def _consume_future_exception(future: asyncio.Future) -> None:
    """Mark a future's exception as retrieved; the caller logs the real one."""
    if not future.cancelled():
        future.exception()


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
    # Do not persist raw stack frames, absolute paths, credentials or request
    # bodies. Ordinary validation messages such as "fps/frame_rate" stay usable.
    if re.search(
        r"traceback"
        r"|(?:[A-Za-z]:\\|(?<![\w.])/(?:[\w.-]+/)+)"
        r"|\b(?:authorization|bearer|password|secret|api[_ -]?key|"
        r"access[_ -]?token|cookie|input_value)\b\s*['\"]?\s*[:=]"
        r"|\bprompt\s*=\s*\S"
        r"|\bbearer\s+|\b(?:sk-|hf_)[\w-]+|\b(?:\d{1,3}\.){3}\d{1,3}\b",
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
        # Reject an invalid count like the direct media routes do, instead of
        # admitting a task that can only fail while it holds the active slot.
        from ..handlers.common import _check_media_count

        _check_media_count(data.get("n"), video=not image)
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
                or name in {"iris-3b-turbo", "minimax-h3-image", "dreamlite2-mobile"}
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
    # The submission's headers describe its own body, so request logging would
    # classify the detached call by the wrong size. Advertise the payload.
    scope["headers"] = [
        (key, value)
        for key, value in scope.get("headers", [])
        if key.lower() != b"content-length"
    ] + [(b"content-length", str(len(payload)).encode())]

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    return Request(scope, receive)


class GenerationTasks:
    def __init__(self, api):
        self.api = api
        self.root = Path(XINFERENCE_HOME) / "generations"
        self.store: GenerationStore
        self.start_lock = asyncio.Lock()
        self.ownership = asyncio.Lock()
        self.invocations: Dict[str, asyncio.Task] = {}
        self.closing = False
        self.running: Dict[str, asyncio.Task] = {}
        # request id -> model uid for every admitted, not-yet-final task. The
        # public abort path consults this instead of the history database, so an
        # unrelated model abort never touches (or waits on) the generation store,
        # and an abort is only refused when both the id and the model match.
        self.owned_requests: Dict[str, str] = {}
        self.cleaner: Optional[asyncio.Task] = None
        self.control_tasks: set[asyncio.Task] = set()

    @property
    def ttl(self):
        # An embedding application can override the deployment default on the
        # app state; the environment variable configures everything else.
        return getattr(
            self.api._app.state,
            "generation_task_retention_seconds",
            XINFERENCE_GENERATION_TASK_RETENTION_SECONDS,
        )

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

    async def run_control(self, operation):
        # Once a submit or stop starts changing state, finish it even if the
        # HTTP handler is cancelled while waiting for the database or supervisor.
        task = asyncio.create_task(operation)
        self.control_tasks.add(task)
        task.add_done_callback(self.control_tasks.discard)
        return await asyncio.shield(task)

    async def close(self):
        self.closing = True
        if self.control_tasks:
            # A stop may wait on a supervisor call that never returns. Bound the
            # wait and let the shielded task keep running in the background.
            _, still_running = await asyncio.wait(
                list(self.control_tasks), timeout=SHUTDOWN_CONTROL_TIMEOUT
            )
            if still_running:
                logger.warning(
                    "Leaving %d generation control task(s) running at shutdown",
                    len(still_running),
                )
        pending = list(self.running.values())
        if self.cleaner is not None:
            pending.append(self.cleaner)
            self.cleaner.cancel()
        for invocation in self.invocations.values():
            invocation.cancel()
        # A completed invocation may still be writing files or committing its
        # final state. Those operations can block on an observer exit or a log
        # write with no timeout, so bound the wait and abandon the rest.
        if pending:
            _, abandoned = await asyncio.wait(
                pending, timeout=SHUTDOWN_EXECUTOR_TIMEOUT
            )
            if abandoned:
                for task in abandoned:
                    task.cancel()
                logger.warning(
                    "Abandoning %d generation task(s) at shutdown", len(abandoned)
                )
        self.owned_requests.clear()
        self.cleaner = None

    async def reconcile(self):
        # Do not inspect local ownership between INSERT and executor registration.
        async with self.ownership:
            await asyncio.to_thread(self.store.cleanup, self.ttl, set(self.running))

    async def submit(self, request, owner, body, params):
        async with self.ownership:
            return await self._admit(request, owner, body, params)

    async def _admit(self, request, owner, body, params):
        # Reserve the request id before the commit: a concurrent list poll can see
        # the row while create() is still doing its post-commit filesystem work,
        # and a public abort for it must already know the task owns it.
        request_id = uuid.uuid4().hex
        self.owned_requests[request_id] = params["model"]
        try:
            item, created = await asyncio.to_thread(
                self.store.create,
                owner,
                body.client_request_id,
                body.type,
                body.model_name,
                params,
                request_id,
            )
        except BaseException:
            self.owned_requests.pop(request_id, None)
            raise
        if not created:
            # The submission replayed an existing task, so the reserved id is unused.
            self.owned_requests.pop(request_id, None)
        if created:
            task_id = item["task_id"]
            future = asyncio.create_task(
                self.execute(request, item, owner), name=f"generation-{task_id}"
            )
            self.running[task_id] = future
            future.add_done_callback(lambda _: self.running.pop(task_id, None))
        return item

    async def _record_outcome(self, request, item, status, started):
        code = {"succeeded": 200, "failed": 500, "cancelled": 499, "interrupted": 503}[
            status
        ]
        model_type = "image" if item["type"] == "text_to_image" else "video"
        if getattr(self.api, "_advanced_auth_service", None):
            request.state.audit_model_id = item["model_uid"]
            request.state.audit_model_type = model_type
            request.state.audit_model_name = item["model_name"]
            self.api._record_admin_audit(
                request,
                # Keep the closed audit vocabulary: the Audit Center and all
                # locales render success/error, not task status strings.
                "success" if code == 200 else "error",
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

    async def execute(self, request, item, owner):
        task_id = item["task_id"]
        status = "failed"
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
                current = await asyncio.to_thread(self.store.get, owner, task_id)
                if self.closing or current["status"] == "cancelling":
                    raise asyncio.CancelledError()
                token = request_log._set_current_model_request_id(item["request_id"])
                try:
                    self.invocations[task_id] = asyncio.create_task(
                        invoke(model_request)
                    )
                finally:
                    request_log._reset_current_model_request_id(token)
                try:
                    response = await self.invocations[task_id]
                except HTTPException as exc:
                    # Existing synchronous media routes translate cancellation to
                    # 409, either as "cancel..." or as an aborted request id.
                    detail = str(exc.detail).lower()
                    if exc.status_code == 409 and (
                        "cancel" in detail or "abort" in detail
                    ):
                        raise asyncio.CancelledError() from exc
                    raise
                finally:
                    self.invocations.pop(task_id, None)
                if response.status_code >= 400:
                    raise ValueError("Unexpected generation response")
                files = await asyncio.to_thread(
                    self.store.save_media, task_id, response.body, item["type"]
                )
                status = "succeeded"
                # Only the observer sees the transient response, never the task store.
                if observation is not None and trace_id:
                    observation["response_body"] = response.body
        except asyncio.CancelledError:
            # Shutdown abandons executors. A result whose media is already saved
            # keeps its terminal state; only an unfinished task is interrupted.
            if status != "succeeded":
                try:
                    cancelled = (
                        await asyncio.to_thread(self.store.get, owner, task_id)
                    )["status"] == "cancelling"
                except Exception:
                    # A failed classification read must not record a Stop or a
                    # shutdown as a failed task.
                    logger.warning(
                        "Could not classify cancelled generation %s",
                        task_id,
                        exc_info=True,
                    )
                    cancelled = False
                status = "cancelled" if cancelled else "interrupted"
        except Exception as exc:
            if status == "succeeded":
                # The media is already saved; only observer teardown can raise
                # here, so keep the terminal state instead of persisting
                # "succeeded" with an error.
                logger.exception(
                    "Generation %s finished but its observer failed", task_id
                )
            else:
                # Keep the message and traceback: most of these failures happen
                # after the model call succeeded and the client only sees
                # "Generation failed".
                logger.exception(
                    "Generation %s failed (%s)", task_id, type(exc).__name__
                )
                error = _failure_reason(exc)
        finally:
            if model_request is not None:
                outcome = asyncio.ensure_future(
                    self._record_outcome(model_request, item, status, started)
                )
                shielded = asyncio.shield(outcome)
                # Retrieve the error of both futures without reporting it: the
                # awaited path logs it once below, and an abandoned await needs
                # the callback registered in its own branch.
                outcome.add_done_callback(_consume_future_exception)
                shielded.add_done_callback(_consume_future_exception)
                try:
                    # Logging is best effort: cancellation of an abandoned
                    # executor must not skip the terminal write below.
                    await shielded
                except asyncio.CancelledError:
                    # The executor was abandoned while the outcome write was still
                    # pending, so only a done callback can report a later failure.
                    outcome.add_done_callback(self._log_outcome_error)
                    logger.warning("Outcome logging was interrupted for %s", task_id)
                except Exception:
                    logger.exception("Failed to log generation outcome")
            # Keep the executor and artifacts until the terminal write commits.
            delay = 0.1
            deadline = time.monotonic() + SHUTDOWN_FINALIZE_TIMEOUT
            while True:
                try:
                    await asyncio.to_thread(
                        self.store.finish, task_id, status, self.ttl, files, error
                    )
                    break
                except sqlite3.Error:
                    logger.exception("Could not finalize generation %s", task_id)
                    # A finished result that is dropped here becomes an
                    # undownloadable task, so keep retrying through shutdown.
                    if self.closing and time.monotonic() >= deadline:
                        logger.error("Gave up recording the final state of %s", task_id)
                        break
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 5.0)
            # The request id is no longer owned once its terminal state commits.
            self.owned_requests.pop(item["request_id"], None)

    @staticmethod
    def _log_outcome_error(task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error("Failed to log generation outcome", exc_info=error)

    def owns_request(self, request_id: str, model_uid: str) -> bool:
        return self.owned_requests.get(request_id) == model_uid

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
        item = await jobs.run_control(jobs.submit(request, identity, body, params))
        return JSONResponse(
            item, status_code=202, headers={"Cache-Control": "no-store"}
        )

    @router.get(PREFIX, dependencies=guard)
    async def list_generation_tasks(identity: str = Depends(owner)) -> Response:
        rows = await asyncio.to_thread(jobs.store.recent, identity)
        return JSONResponse({"items": rows}, headers={"Cache-Control": "no-store"})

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
        return await jobs.run_control(stop(request, task_id, identity))

    async def stop(request: Request, task_id: str, identity: str) -> Response:
        item = await asyncio.to_thread(jobs.store.get, identity, task_id)
        if item["status"] == "running" and await asyncio.to_thread(
            jobs.store.cancelling, identity, task_id
        ):
            try:
                abort = _model_request(
                    request,
                    {"block_duration": XINFERENCE_GENERATION_ABORT_BLOCK_DURATION},
                    item["request_id"],
                )
                abort.state.generation_abort = True
                response = await api.abort_request(
                    abort,
                    item["model_uid"],
                    item["request_id"],
                )
            except Exception:
                await asyncio.to_thread(jobs.store.retry_cancel, task_id)
                raise
            if str(json.loads(response.body).get("msg", "")).upper() != "DONE":
                # The engine is still working. Let its actual result settle the row.
                # text-to-video has no request abort, so the task really does run to
                # completion. For text-to-image a NO_OP means the worker has not
                # registered the request yet; the Stop already installed the 300 s
                # cancel tombstone, which turns that late dispatch into a rejection
                # and a `cancelled` outcome, so reporting "abort unsupported" here
                # would contradict the state the row ends in.
                if item["type"] == "text_to_video":
                    await asyncio.to_thread(jobs.store.abort_unsupported, task_id)
                return JSONResponse(
                    await asyncio.to_thread(jobs.store.get, identity, task_id)
                )
            future = jobs.invocations.get(task_id)
            if (
                future is not None
                and not future.done()
                and not getattr(future, "cancelling", lambda: 0)()
            ):
                future.cancel()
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
        if not path.is_file():
            raise HTTPException(404, "Artifact not found")
        return FileResponse(
            path,
            media_type=artifact["mime_type"],
            filename=f"{task_id}-{file_id}",
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )
