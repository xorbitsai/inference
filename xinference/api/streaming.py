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

"""SSE delivery, request cancellation and model stream cleanup."""

import asyncio
import inspect
import json
import logging
import uuid
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional

import anyio
import xoscar as xo
from fastapi import Request, Response
from sse_starlette.sse import EventSourceResponse

from .streaming_outcome import get_stream_outcome_reporter, report_client_disconnect

logger = logging.getLogger("xinference.api.restful_api")


_STREAM_CLEANUP_WAIT_TIMEOUT = 1.0
_pending_stream_cleanups: set[asyncio.Task[None]] = set()


class _SSERequestAbortController:
    """Abort and close an interrupted model stream exactly once."""

    def __init__(
        self,
        model: Any,
        request_id: str,
        request: Request,
        kind: str,
        abort_timeout: Optional[float] = None,
    ):
        self._model = model
        self._request_id = request_id
        self._request = request
        self._kind = kind
        self._abort_timeout = abort_timeout
        self._abort_task: Optional[asyncio.Task] = None
        self._abort_deadline: Optional[float] = None
        self._abort_timed_out = False
        self._body_iterator: Optional[AsyncIterator[Any]] = None
        self._stream_task: Optional[asyncio.Task] = None
        self._completed = False
        self._model_iterator: Any = None
        self._pending_stream_id: Optional[str] = None
        self.disconnect_cleanup_deadline: asyncio.Future[float] = (
            asyncio.get_running_loop().create_future()
        )

    def bind_pending_stream(self, raw_params: Dict[str, Any]) -> None:
        # Track the attempt until the iterator arrives, even for generated IDs.
        # Older actors discard raw_params before invoking the engine.
        self._pending_stream_id = raw_params["_pending_stream_id"] = uuid.uuid4().hex

    def rebind_before_submit(self, model: Any) -> None:
        # Disconnect cleanup and the ownership change run on the same loop.
        # Never transfer to another actor after the abort RPC has started.
        if (
            self._completed
            or self._abort_task is not None
            or self.disconnect_cleanup_deadline.done()
        ):
            raise asyncio.CancelledError
        self._model = model
        self._model_iterator = None
        self._pending_stream_id = None

    def bind_model_iterator(self, iterator: Any) -> None:
        self._pending_stream_id = None
        # ModelActor and PDModelActor advertise the streams they can cancel by UID.
        from xoscar.api import IteratorWrapper

        if (
            isinstance(iterator, IteratorWrapper)
            and getattr(iterator, "_xinference_stream_uid", None) == iterator._uid
        ):
            self._model_iterator = iterator

    def bind_body_iterator(self, body_iterator: AsyncIterator[Any]) -> None:
        self._body_iterator = body_iterator

    def bind_stream_task(self) -> None:
        self._stream_task = asyncio.current_task()

    def mark_completed(self) -> None:
        self._completed = True

    async def abort(self) -> None:
        if self._completed or self._abort_timed_out:
            return
        if self._abort_task is None:

            async def abort_model() -> None:
                model = self._model
                kwargs = {}
                if self._model_iterator is not None:
                    iterator = self._model_iterator
                    # The selected model can forward into a serving generation.
                    # Its iterator identifies the actor that admitted this stream.
                    model = iterator._actor_ref
                    if model is None:
                        model = await xo.actor_ref(
                            address=iterator._actor_addr, uid=iterator._actor_uid
                        )
                    kwargs["stream_uid"] = iterator._uid
                elif self._pending_stream_id is not None:
                    try:
                        await model.abort_request(
                            self._request_id, pending_stream_id=self._pending_stream_id
                        )
                        return
                    except TypeError as exc:
                        # Retained actors predating the handoff queue.
                        if (
                            "unexpected keyword argument 'pending_stream_id'"
                            not in str(exc)
                        ):
                            raise
                await model.abort_request(self._request_id, **kwargs)

            def observe_abort(task: asyncio.Task) -> None:
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception(
                        "Failed to abort disconnected %s request %s",
                        self._kind,
                        self._request_id,
                    )

            if self._abort_timeout is not None:
                self._abort_deadline = (
                    asyncio.get_running_loop().time() + self._abort_timeout
                )
            self._abort_task = asyncio.create_task(abort_model())
            self._abort_task.add_done_callback(observe_abort)
        waiter = asyncio.shield(self._abort_task)
        # Keep the shield alive after timeout/cancellation and consume its copy
        # of any exception; the task's callback owns logging the RPC outcome.
        waiter.add_done_callback(
            lambda future: future.exception() if not future.cancelled() else None
        )
        try:
            # All callers share one deadline, including disconnect cleanup.
            timeout = None
            if self._abort_deadline is not None:
                timeout = max(
                    0.0, self._abort_deadline - asyncio.get_running_loop().time()
                )
            # Unlike wait_for, wait does not cancel the shield at the deadline.
            done, _ = await asyncio.wait([waiter], timeout=timeout)
            if not done:
                if self._abort_timed_out:
                    return
                self._abort_timed_out = True
                raise asyncio.TimeoutError
            await waiter
        except asyncio.CancelledError:
            raise
        except Exception:
            if self._abort_task.done():
                # The done callback retrieves and logs the RPC's exception.
                return
            logger.exception(
                "Failed to abort disconnected %s request %s",
                self._kind,
                self._request_id,
            )

    async def handle_disconnect(self, _message: Dict[str, Any]) -> None:
        if not self.disconnect_cleanup_deadline.done():
            self.disconnect_cleanup_deadline.set_result(
                asyncio.get_running_loop().time() + _STREAM_CLEANUP_WAIT_TIMEOUT
            )
        with anyio.CancelScope(shield=True):
            if not self._completed:
                report_client_disconnect(self._request)
                logger.info(
                    "Disconnected from client (via refresh/close) %s during %s.",
                    self._request.client,
                    self._kind,
                )
                await self.abort()

            # Cancel and join the response's stream task before the disconnect
            # listener returns. EventSourceResponse cancels its AnyIO task
            # group after this callback, which is too late for cleanup code
            # containing cancellation checkpoints.
            stream_task = self._stream_task
            if (
                stream_task is not None
                and stream_task is not asyncio.current_task()
                and not stream_task.done()
            ):
                stream_task.cancel()
                try:
                    await stream_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.debug(
                        "Disconnected %s stream task %s failed during cleanup",
                        self._kind,
                        self._request_id,
                        exc_info=True,
                    )

            # During an ASGI send the generator is suspended at ``yield``, so
            # the response task itself never receives CancelledError. Close it
            # here to run its finally block and release the remote iterator.
            close = getattr(self._body_iterator, "aclose", None)
            if close is not None:
                try:
                    await close()
                except RuntimeError:
                    # The generator may instead be running in __anext__. The
                    # task-group cancellation closes it after this returns.
                    pass
                except Exception:
                    logger.debug(
                        "Failed to close disconnected %s response iterator %s",
                        self._kind,
                        self._request_id,
                        exc_info=True,
                    )


async def _wait_for_disconnect(request: Request) -> None:
    while True:
        if (await request.receive())["type"] == "http.disconnect":
            return


async def _run_non_streaming_request(
    request: Request,
    model: Any,
    request_id: str,
    kind: str,
    operation: Awaitable[Any],
    *,
    abort_controller: Optional[_SSERequestAbortController] = None,
    listener: Optional[asyncio.Task[None]] = None,
) -> Response:
    """Race a model call against disconnect and join owned tasks."""

    generation = asyncio.ensure_future(operation)
    owned_tasks = [generation]
    if listener is None:
        listener = asyncio.create_task(_wait_for_disconnect(request))
        owned_tasks.append(listener)
    if abort_controller is None:
        abort_controller = _SSERequestAbortController(
            model, request_id, request, kind, abort_timeout=5
        )
    interrupted = True
    cancellation: Optional[asyncio.CancelledError] = None

    async def cleanup() -> None:
        with anyio.CancelScope(shield=True):
            try:
                if interrupted:
                    await abort_controller.abort()
            except asyncio.CancelledError:
                logger.exception("Abort cancelled for %s request %s", kind, request_id)
            finally:
                # Non-stream results retain actor-owned serve counts; callers
                # returning a stream must release it if the response is discarded.
                # A caller-supplied listener can span multiple model calls.
                for task in owned_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*owned_tasks, return_exceptions=True)

    try:
        try:
            await asyncio.wait(
                (generation, listener), return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError as exc:
            cancellation = exc
            get_stream_outcome_reporter(request).cancelled(exc)
            raise
        # Prefer generation even when both tasks are ready. Its own
        # cancellation is a result, not cancellation of the handler's wait.
        if generation.done():
            interrupted = False
            result = generation.result()
            return (
                result
                if isinstance(result, Response)
                else Response(result, media_type="application/json")
            )
        listener.result()  # Propagate receive failures without claiming disconnect.
        report_client_disconnect(request)
        logger.info(
            "Disconnected from client (via refresh/close) %s during %s.",
            request.client,
            kind,
        )
        return Response(status_code=499)
    finally:
        cleanup_task = asyncio.create_task(cleanup())
        with anyio.CancelScope(shield=True):
            while True:
                try:
                    await asyncio.shield(cleanup_task)
                    break
                except asyncio.CancelledError as exc:
                    # Repeated handler cancellations must not abandon cleanup.
                    if cancellation is None:
                        cancellation = exc
                        get_stream_outcome_reporter(request).cancelled(exc)
                    if cleanup_task.cancelled():
                        break
        if cancellation is not None:
            raise cancellation


def _observe_sse_disconnect(
    response: EventSourceResponse,
    handler: Callable[[Dict[str, Any]], Awaitable[None]],
) -> None:
    """Attach a disconnect handler across supported sse-starlette versions."""

    # sse-starlette 4 runs the close handler after cancelling the stream's
    # task group. Observe the disconnect in the listener in that case so
    # async generator cleanup can finish before AnyIO cancels its awaits.
    if hasattr(response, "client_close_handler_callable") and not hasattr(
        response, "_run_close_handler"
    ):
        previous_handler = response.client_close_handler_callable

        async def chained_handler(message: Dict[str, Any]) -> None:
            await handler(message)
            if previous_handler is not None:
                await previous_handler(message)

        response.client_close_handler_callable = chained_handler
        return

    listener_name = next(
        (
            name
            for name in ("listen_for_disconnect", "_listen_for_disconnect")
            if hasattr(response, name)
        ),
        None,
    )
    if listener_name is None:
        logger.warning(
            "Cannot abort model requests on SSE disconnects with this sse-starlette version."
        )
        return

    previous_listener = getattr(response, listener_name)

    async def listen_for_disconnect(
        receive: Callable[[], Awaitable[Dict[str, Any]]],
    ) -> None:
        async def receive_and_abort() -> Dict[str, Any]:
            message = await receive()
            if message.get("type") == "http.disconnect":
                await handler(message)
            return message

        await previous_listener(receive_and_abort)

    setattr(response, listener_name, listen_for_disconnect)


def _model_stream_source(iterator):
    from xoscar.api import IteratorWrapper

    if not isinstance(iterator, IteratorWrapper):
        return iterator
    anchor = getattr(iterator, "_xinference_kv_anchor", None)
    if anchor is None:
        return iterator

    async def read():
        try:
            async for chunk in iterator:
                yield chunk
        except (
            OSError,
            EOFError,
            xo.ServerClosed,
            xo.SendMessageFailed,
            xo.ActorNotExist,
        ):
            # Only a confirmed abort of this exact iterator is a clean EOF.
            # The request ID may already be in use by the replacement engine.
            if not await anchor.kv_stream_aborted(iterator._uid):
                raise

    return read()


async def _close_async_iterator(iterator: Any) -> None:
    from xoscar.api import IteratorWrapper

    close = getattr(iterator, "aclose", None)
    if close is None and isinstance(iterator, IteratorWrapper):
        # This await owns cleanup; __del__ would synchronously join a thread
        # on the API event loop and retry even after an explicit destroy.
        iterator._gc_destroy = False
        # Even after a confirmed abort a read fault can leave the owner live.
        close = iterator.destroy
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


async def _cleanup_model_stream(
    *,
    abort_controller: _SSERequestAbortController,
    interrupted: bool,
    observed_iterator: Any,
    model_iterator: Any,
    model: Any,
    request_id: str,
    kind: str,
) -> None:
    """Finish stream cleanup while bounding the wait after disconnect.

    An AnyIO shield does not stop ``Task.cancel()``. Run the cleanup in its own
    task to protect in-flight RPCs. The disconnect deadline also applies when
    the disconnect handler closes a generator suspended in an ASGI send.
    """

    cleanup_task = asyncio.create_task(
        _finish_model_stream_cleanup(
            abort_controller=abort_controller,
            interrupted=interrupted,
            observed_iterator=observed_iterator,
            model_iterator=model_iterator,
            model=model,
            request_id=request_id,
            kind=kind,
        )
    )
    disconnect_deadline = abort_controller.disconnect_cleanup_deadline
    cancellation = None
    with anyio.CancelScope(shield=True):
        try:
            await asyncio.wait(
                (cleanup_task, disconnect_deadline),
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError as exc:
            cancellation = exc

        if not cleanup_task.done():
            loop = asyncio.get_running_loop()
            deadline = (
                disconnect_deadline.result()
                if disconnect_deadline.done()
                else loop.time() + _STREAM_CLEANUP_WAIT_TIMEOUT
            )
            # asyncio.wait leaves the cleanup running when the wait times out.
            while not cleanup_task.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait((cleanup_task,), timeout=remaining)
                    break
                except asyncio.CancelledError as exc:
                    if cancellation is None:
                        cancellation = exc

    if cleanup_task.done():
        cleanup_task.result()
    else:
        # The response can exit now. Retain the task and observe failures until
        # the original cleanup completes.
        _pending_stream_cleanups.add(cleanup_task)

        def cleanup_finished(task: asyncio.Task[None]) -> None:
            _pending_stream_cleanups.discard(task)
            try:
                task.result()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Failed to clean up %s stream %s", kind, request_id)

        cleanup_task.add_done_callback(cleanup_finished)
    if cancellation is not None:
        raise cancellation


async def _finish_model_stream_cleanup(
    *,
    abort_controller: _SSERequestAbortController,
    interrupted: bool,
    observed_iterator: Any,
    model_iterator: Any,
    model: Any,
    request_id: str,
    kind: str,
) -> None:
    from xoscar.api import IteratorWrapper

    with anyio.CancelScope(shield=True):
        if interrupted:
            try:
                await abort_controller.abort()
            except (asyncio.CancelledError, Exception):
                logger.exception(
                    "Failed to abort interrupted %s request %s", kind, request_id
                )

        try:
            if observed_iterator is not None:
                await _close_async_iterator(observed_iterator)
        except (asyncio.CancelledError, Exception):
            logger.debug(
                "Failed to close %s stream %s",
                kind,
                request_id,
                exc_info=True,
            )
        finally:
            if model_iterator is not observed_iterator and isinstance(
                model_iterator, IteratorWrapper
            ):
                try:
                    await _close_async_iterator(model_iterator)
                except (asyncio.CancelledError, Exception):
                    logger.debug(
                        "Failed to destroy %s stream %s",
                        kind,
                        request_id,
                        exc_info=True,
                    )
            if model_iterator is not None and (
                inspect.isasyncgen(model_iterator)
                or inspect.isgenerator(model_iterator)
                or isinstance(model_iterator, IteratorWrapper)
            ):
                try:
                    await _release_model_stream(model, model_iterator)
                except (asyncio.CancelledError, Exception):
                    logger.exception(
                        "Failed to release serve count for %s request %s",
                        kind,
                        request_id,
                    )


async def _release_model_stream(model, iterator) -> None:
    """Release the slot on the actor that actually admitted this iterator."""
    from xoscar.api import IteratorWrapper

    if isinstance(iterator, IteratorWrapper):
        anchor = getattr(iterator, "_xinference_kv_anchor", None)
        if anchor is not None:
            await anchor.decrease_serve_count(kv_lease=iterator._uid)
            return
        model = iterator._actor_ref
        if model is None:
            model = await xo.actor_ref(
                address=iterator._actor_addr, uid=iterator._actor_uid
            )
        lease = getattr(iterator, "_xinference_kv_lease", None)
        if lease is not None:
            await model.decrease_serve_count(kv_lease=lease)
            return
    await model.decrease_serve_count()


async def _iter_openai_sse_bytes(
    byte_stream: AsyncIterator[bytes],
) -> AsyncIterator[Dict[str, Any]]:
    buffer = b""
    async for chunk in byte_stream:
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                logger.warning("Ignoring malformed OpenAI SSE payload")
                continue
            if isinstance(value, dict):
                yield value
    line = buffer.strip()
    if line.startswith(b"data:"):
        payload = line[5:].strip()
        if payload and payload != b"[DONE]":
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                return
            if isinstance(value, dict):
                yield value


async def _iter_model_openai_chunks(iterator: Any) -> AsyncIterator[Dict[str, Any]]:
    async def _items() -> AsyncIterator[Any]:
        if hasattr(iterator, "__aiter__"):
            async for item in iterator:
                yield item
        elif isinstance(iterator, (str, bytes, dict)):
            yield iterator
        else:
            for item in iterator:
                yield item

    async for item in _items():
        if isinstance(item, dict) and "data" not in item:
            yield item
            continue
        payload = item.get("data") if isinstance(item, dict) else item
        if isinstance(payload, bytes):
            payload_bytes = payload
            payload_text = payload.decode("utf-8", errors="replace")
        elif isinstance(payload, str):
            payload_text = payload
            payload_bytes = payload.encode("utf-8")
        else:
            continue

        if any(line.lstrip().startswith("data:") for line in payload_text.splitlines()):

            async def _single_payload() -> AsyncIterator[bytes]:
                yield payload_bytes

            async for value in _iter_openai_sse_bytes(_single_payload()):
                yield value
            continue

        payload_text = payload_text.strip()
        if not payload_text or payload_text == "[DONE]":
            continue
        try:
            value = json.loads(payload_text)
        except json.JSONDecodeError:
            yield {"choices": [{"delta": {"content": payload_text}}]}
            continue
        if isinstance(value, dict):
            yield value
