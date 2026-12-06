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
        if self._closed:
            raise RuntimeError("chunked batch runner is closed")
        if self._started:
            return
        with self._start_lock:
            if self._started:
                return
            scheduler = getattr(self._model, "_batch_scheduler", None)
            if scheduler is None:  # pragma: no cover - defensive
                raise RuntimeError("chunked batch scheduler is not available")
            future = asyncio.run_coroutine_threadsafe(scheduler.start(), self._loop)
            future.result(timeout=_START_TIMEOUT)
            self._started = True

    def _submit(self, coro) -> Future:
        self._ensure_started()
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    # ------------------------------------------------------------------
    # synchronous adapters (multimodal ``chat``)
    # ------------------------------------------------------------------
    def run_chat(self, messages, generate_config: Optional[dict] = None):
        """Run ``PytorchChatModel.chat`` from a non-async thread."""
        from .core import PytorchChatModel

        coro = PytorchChatModel.chat(self._model, messages, cast(Any, generate_config))
        stream = bool(generate_config and generate_config.get("stream"))
        if stream:
            agen = self._submit(coro).result(timeout=_START_TIMEOUT)
            return self._sync_iterator(agen)
        return self._submit(coro).result()

    def _sync_iterator(self, agen) -> Iterator:
        loop = self._loop
        try:
            while True:
                try:
                    item = asyncio.run_coroutine_threadsafe(
                        agen.__anext__(), loop
                    ).result()
                except StopAsyncIteration:
                    return
                except FutureTimeoutError:  # pragma: no cover - defensive
                    raise
                yield item
        finally:
            try:
                asyncio.run_coroutine_threadsafe(agen.aclose(), loop).result(
                    timeout=_STOP_TIMEOUT
                )
            except Exception:  # pragma: no cover - defensive
                pass

    # ------------------------------------------------------------------
    # asynchronous adapters (multimodal ``generate``)
    # ------------------------------------------------------------------
    async def run_generate(self, prompt: str, generate_config: Optional[dict] = None):
        from .core import PytorchModel

        coro = PytorchModel.generate(self._model, prompt, generate_config)
        stream = bool(generate_config and generate_config.get("stream"))
        future = asyncio.wrap_future(self._submit(coro))
        result = await future
        if not stream:
            return result
        return self._async_iterator(result)

    async def _async_iterator(self, agen) -> AsyncIterator:
        try:
            while True:
                try:
                    item = await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(agen.__anext__(), self._loop)
                    )
                except StopAsyncIteration:
                    return
                yield item
        finally:
            try:
                await asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(agen.aclose(), self._loop)
                )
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
        with self._start_lock:
            if self._closed:
                return
            self._closed = True
            started = self._started
            self._started = False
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
