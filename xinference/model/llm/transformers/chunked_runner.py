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
"""Thread bridge for chunked batching of synchronous processor models.

Multimodal transformer models are used through a synchronous ``chat`` /
``build_direct_chat_result`` entry point, while the chunked prefill scheduler is
asynchronous.  This module owns a small event loop thread that the scheduler and
its requests run on, and exposes blocking/async adapters for the model API so
text-only requests of those models gain continuous batching and chunked prefills
without changing the synchronous behaviour of the images/video path.
"""

import asyncio
import logging
import threading
import uuid
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any, AsyncIterator, Iterator, Optional, cast

logger = logging.getLogger(__name__)

_START_TIMEOUT = 60.0
_STOP_TIMEOUT = 30.0


class ChunkedBatchRunner:
    """Runs the model's chunked scheduler on a dedicated event loop thread."""

    def __init__(self, model, model_uid: str):
        self._model = model
        self._model_uid = model_uid
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"xinference-chunked-{model_uid}",
            daemon=True,
        )
        self._start_lock = threading.Lock()
        # Serialises submission admission with the shutdown snapshot.
        self._lifecycle_lock = threading.Lock()
        self._pending_futures: set[Future] = set()
        # Open async generators whose reads/cleanup must be settled on shutdown.
        self._open_generators: set = set()
        self._started = False
        self._closed = False
        self._thread.start()

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            try:
                self._loop.close()
            except Exception:  # pragma: no cover - defensive
                pass

    def _ensure_started(self) -> None:
        with self._start_lock:
            if self._closed:
                raise RuntimeError("chunked batch runner is closed")
            if self._started:
                return
            scheduler = getattr(self._model, "_batch_scheduler", None)
            if scheduler is None:  # pragma: no cover - defensive
                raise RuntimeError("chunked batch scheduler is not available")
            future = asyncio.run_coroutine_threadsafe(scheduler.start(), self._loop)
            future.result(timeout=_START_TIMEOUT)
            self._started = True

    def _submit(self, coro) -> Future:
        try:
            self._ensure_started()
        except Exception:
            # The submission lost the shutdown race: never leave the coroutine
            # unawaited.
            close_coro = getattr(coro, "close", None)
            if close_coro is not None:
                close_coro()
            raise
        with self._lifecycle_lock:
            if self._closed:
                # The runner is shutting down: fail the submission promptly so
                # the caller cannot block on a future the shutdown snapshot
                # already missed.
                close_coro = getattr(coro, "close", None)
                if close_coro is not None:
                    close_coro()
                raise RuntimeError("chunked batch runner is closed")
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
            self._pending_futures.add(future)
        future.add_done_callback(self._forget_future)
        return future

    def _forget_future(self, future: Future) -> None:
        with self._lifecycle_lock:
            self._pending_futures.discard(future)

    def _register_generator(self, generator) -> None:
        """Track an open stream generator (closed on runner shutdown)."""
        with self._lifecycle_lock:
            if self._closed:
                try:
                    asyncio.run_coroutine_threadsafe(
                        generator.aclose(), self._loop
                    ).result(timeout=_STOP_TIMEOUT)
                except Exception:  # pragma: no cover - defensive
                    pass
                raise RuntimeError("chunked batch runner is closed")
            self._open_generators.add(generator)

    def _unregister_generator(self, generator) -> None:
        with self._lifecycle_lock:
            self._open_generators.discard(generator)

    async def _aclose_generators(self, generators) -> None:
        for generator in generators:
            try:
                await generator.aclose()
            except Exception:  # pragma: no cover - defensive
                pass

    def _abort_runner_request(self, request_id: Optional[str]) -> None:
        """Abort a request on the runner loop from a foreign thread."""
        if not request_id:
            return
        scheduler = getattr(self._model, "_batch_scheduler", None)
        if scheduler is None:
            return
        try:
            self._submit(scheduler.abort_request(request_id)).result(
                timeout=_STOP_TIMEOUT
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to abort runner request %s: %s", request_id, e)

    # ------------------------------------------------------------------
    # synchronous adapters (multimodal ``chat``)
    # ------------------------------------------------------------------
    def run_chat(self, messages, generate_config: Optional[dict] = None):
        """Run ``PytorchChatModel.chat`` from a non-async thread."""
        from .core import PytorchChatModel

        config = generate_config
        request_id: Optional[str] = None
        stream = bool(generate_config and generate_config.get("stream"))
        if stream:
            # The setup timeout must be able to cancel this request even when
            # the caller did not provide an id.
            config = dict(generate_config or {})
            request_id = config.get("request_id") or (
                f"chunked-runner-{uuid.uuid4().hex}"
            )
            config["request_id"] = request_id
        coro = PytorchChatModel.chat(self._model, messages, cast(Any, config))
        future = self._submit(coro)
        if not stream:
            return future.result()
        try:
            agen = future.result(timeout=_START_TIMEOUT)
        except FutureTimeoutError:
            # The caller gives up before the request is admitted: cancel the
            # abandoned request so it never reaches a model forward.
            future.cancel()
            self._abort_runner_request(request_id)
            raise
        self._register_generator(agen)
        return self._sync_iterator(agen)

    def _sync_iterator(self, agen) -> Iterator:
        try:
            while True:
                try:
                    item = self._submit(agen.__anext__()).result()
                except StopAsyncIteration:
                    return
                except FutureTimeoutError:  # pragma: no cover - defensive
                    raise
                except (RuntimeError, FutureCancelledError):
                    if self._closed:
                        # Shutdown settled this read / rejected a late read.
                        return
                    raise
                yield item
        finally:
            self._unregister_generator(agen)
            if not self._closed:
                try:
                    self._submit(agen.aclose()).result(timeout=_STOP_TIMEOUT)
                except Exception:  # pragma: no cover - defensive
                    pass

    # ------------------------------------------------------------------
    # asynchronous adapters (multimodal ``generate``)
    # ------------------------------------------------------------------
    async def run_generate(self, prompt: str, generate_config: Optional[dict] = None):
        from .core import PytorchModel

        config = generate_config
        request_id: Optional[str] = None
        stream = bool(generate_config and generate_config.get("stream"))
        if stream:
            config = dict(generate_config or {})
            request_id = config.get("request_id") or (
                f"chunked-runner-{uuid.uuid4().hex}"
            )
            config["request_id"] = request_id
        coro = PytorchModel.generate(self._model, prompt, config)
        future = asyncio.wrap_future(self._submit(coro))
        if not stream:
            return await future
        try:
            result = await asyncio.wait_for(future, timeout=_START_TIMEOUT)
        except asyncio.TimeoutError:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._abort_runner_request, request_id)
            raise
        self._register_generator(result)
        return self._async_iterator(result)

    async def _async_iterator(self, agen) -> AsyncIterator:
        try:
            while True:
                try:
                    item = await asyncio.wrap_future(self._submit(agen.__anext__()))
                except StopAsyncIteration:
                    return
                except asyncio.CancelledError:
                    if self._closed:
                        return
                    raise
                except RuntimeError:
                    if self._closed:
                        return
                    raise
                yield item
        finally:
            self._unregister_generator(agen)
            if not self._closed:
                try:
                    await asyncio.wrap_future(self._submit(agen.aclose()))
                except Exception:  # pragma: no cover - defensive
                    pass

    # ------------------------------------------------------------------
    # control-plane adapters (abort / stop from another event loop)
    # ------------------------------------------------------------------
    @property
    def closed(self) -> bool:
        return self._closed

    def run_abort(self, request_id: str):
        """Abort a request from outside the runner loop."""
        scheduler = getattr(self._model, "_batch_scheduler", None)
        if scheduler is None or self._closed:
            return None
        return self._submit(scheduler.abort_request(request_id)).result(
            timeout=_STOP_TIMEOUT
        )

    def run_stop_scheduler(self) -> None:
        """Stop the scheduler on its own event loop."""
        scheduler = getattr(self._model, "_batch_scheduler", None)
        if scheduler is None or not self._started:
            return
        self._submit(scheduler.stop()).result(timeout=_STOP_TIMEOUT)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        # Closing admission and taking the shutdown snapshot under the same
        # lock makes the race with ``_submit`` unambiguous: a submission either
        # registers before the snapshot (and is cleaned up below) or observes
        # ``_closed`` and fails with a terminal error.
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending_futures)
            generators = list(self._open_generators)
            self._open_generators.clear()
        with self._start_lock:
            started = self._started
            self._started = False
        # Wake up callers blocked in ``.result()`` first, then let their
        # coroutines unwind on the runner loop before the scheduler drains the
        # remaining request state.
        for future in pending:
            if not future.done():
                future.cancel()
        if pending:
            try:
                asyncio.run_coroutine_threadsafe(
                    asyncio.sleep(0.05), self._loop
                ).result(timeout=_STOP_TIMEOUT)
            except Exception:  # pragma: no cover - defensive
                pass
        if generators:
            # Finalize open streams on the owning loop while it still runs.
            try:
                asyncio.run_coroutine_threadsafe(
                    self._aclose_generators(generators), self._loop
                ).result(timeout=_STOP_TIMEOUT)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Failed to close chunked stream generators: %s", e)
        scheduler = getattr(self._model, "_batch_scheduler", None)
        if started and scheduler is not None:
            try:
                asyncio.run_coroutine_threadsafe(scheduler.stop(), self._loop).result(
                    timeout=_STOP_TIMEOUT
                )
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Failed to stop chunked scheduler: %s", e)
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
        except Exception:  # pragma: no cover - defensive
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=_STOP_TIMEOUT)
