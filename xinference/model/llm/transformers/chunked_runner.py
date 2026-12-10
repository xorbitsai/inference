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
import time
import uuid
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any, AsyncIterator, Iterator, Optional, cast

logger = logging.getLogger(__name__)

_START_TIMEOUT = 60.0
_STOP_TIMEOUT = 30.0


class _SyncStreamIterator:
    """Public sync stream handle that owns an inner async generator.

    The wrapper (instead of a bare generator) makes an explicit ``close()``
    before the first read release the generator and its buffered output; a
    never-started generator's own ``finally`` would never run.
    """

    _xinference_sync_stream = True

    def __init__(self, runner: "ChunkedBatchRunner", agen) -> None:
        self._runner = runner
        self._agen = agen
        self._finished = False

    def __iter__(self) -> "Iterator[Any]":
        return self

    def __next__(self) -> Any:
        if self._finished:
            raise StopIteration
        runner = self._runner
        try:
            item = runner._submit(runner._stream_read(self._agen)).result()
        except StopAsyncIteration:
            self._finish()
            raise StopIteration
        except FutureTimeoutError:  # pragma: no cover - defensive
            raise
        except (RuntimeError, FutureCancelledError):
            if runner.closed:
                # Shutdown settled this read / rejected a late read.
                self._finish(wait=False)
                raise StopIteration
            self._finish()
            raise
        except Exception:
            self._finish()
            raise
        return item

    def close(self) -> None:
        self._finish()

    def _finish(self, wait: bool = True) -> None:
        if self._finished:
            return
        self._finished = True
        self._runner._release_generator(self._agen, wait=wait)

    def __del__(self):
        try:
            if not getattr(self, "_finished", True):
                self._finished = True
                self._runner._release_generator(self._agen, wait=False)
        except Exception:  # pragma: no cover - defensive
            pass


class _AsyncStreamIterator:
    """Public async stream handle with non-blocking ``aclose()``.

    ``aclose()`` only hands cleanup to the runner loop (tracked); it never blocks
    the model actor's event loop while the runner is stopping.
    """

    _xinference_async_stream = True

    def __init__(self, runner: "ChunkedBatchRunner", agen) -> None:
        self._runner = runner
        self._agen = agen
        self._finished = False

    def __aiter__(self) -> "AsyncIterator[Any]":
        return self

    async def __anext__(self) -> Any:
        if self._finished:
            raise StopAsyncIteration
        runner = self._runner
        try:
            return await asyncio.wrap_future(
                runner._submit(runner._stream_read(self._agen))
            )
        except StopAsyncIteration:
            self._finish()
            raise
        except asyncio.CancelledError:
            self._finish(wait=False)
            raise
        except RuntimeError:
            if runner.closed:
                # Shutdown settled this read / rejected a late read.
                self._finish(wait=False)
                raise StopAsyncIteration
            self._finish()
            raise
        except Exception:
            self._finish()
            raise

    async def aclose(self) -> None:
        self._finish(wait=False)

    def _finish(self, wait: bool = False) -> None:
        if self._finished:
            return
        self._finished = True
        self._runner._release_generator(self._agen, wait=wait)

    def __del__(self):
        try:
            if not getattr(self, "_finished", True):
                self._finished = True
                self._runner._release_generator(self._agen, wait=False)
        except Exception:  # pragma: no cover - defensive
            pass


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
        # Stream generators stay owned until their ``aclose`` completed; a state
        # of "closing" is included in the shutdown snapshot so a concurrent
        # cleanup cannot lose ownership.
        self._stream_generators: dict[Any, dict] = {}
        # Late registrations (shutdown already started) handed to close().
        self._shutdown_generators: list[Any] = []
        # Stream setup gate: close() waits for setups crossing the shutdown
        # boundary so every generator is either registered or handed to shutdown.
        self._stream_setup_cond = threading.Condition()
        self._stream_setups = 0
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

    # ------------------------------------------------------------------
    # stream lifecycle
    # ------------------------------------------------------------------
    def _begin_stream_setup(self) -> None:
        """Admit a stream setup; shutdown waits for admitted setups to finish."""
        with self._stream_setup_cond:
            if self._closed:
                raise RuntimeError("chunked batch runner is closed")
            self._stream_setups += 1

    def _finish_stream_setup(self) -> None:
        with self._stream_setup_cond:
            self._stream_setups -= 1
            self._stream_setup_cond.notify_all()

    def _register_generator(self, generator) -> None:
        """Track an open stream generator (closed on runner shutdown).

        Must not block while the runner is stopping: a late registration is
        handed to shutdown and fails promptly instead of waiting for the loop.
        """
        with self._lifecycle_lock:
            if self._closed:
                self._shutdown_generators.append(generator)
                raise RuntimeError("chunked batch runner is closed")
            self._stream_generators[generator] = {
                "state": "open",
                "lock": asyncio.Lock(),
            }

    def _generator_entry(self, generator):
        with self._lifecycle_lock:
            return self._stream_generators.get(generator)

    def _generator_lock(self, generator):
        entry = self._generator_entry(generator)
        return None if entry is None else entry.get("lock")

    def _forget_generator(self, generator) -> None:
        with self._lifecycle_lock:
            entry = self._stream_generators.get(generator)
            if entry is not None and entry.get("state") == "closing":
                del self._stream_generators[generator]

    async def _stream_read(self, generator):
        lock = self._generator_lock(generator)
        if lock is None:
            raise RuntimeError("chunked stream is closed")
        async with lock:
            return await generator.__anext__()

    async def _stream_close(self, generator) -> None:
        lock = self._generator_lock(generator)
        if lock is None:
            await generator.aclose()
            return
        async with lock:
            await generator.aclose()

    def _on_stream_closed(self, generator, future: Future) -> None:
        if future.cancelled():
            return
        try:
            future.result()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Stream generator cleanup failed: %s", e)
            return
        self._forget_generator(generator)

    def _release_generator(self, generator, *, wait: bool) -> None:
        """Release a stream generator; ownership is kept until ``aclose`` ends."""
        with self._lifecycle_lock:
            entry = self._stream_generators.get(generator)
            if entry is None:
                return  # shutdown already owns it
            entry["state"] = "closing"
            if self._closed:
                self._shutdown_generators.append(generator)
                return
        try:
            future = self._submit(self._stream_close(generator))
        except Exception:
            # Submitted after the loop stopped closing: hand it to shutdown.
            with self._lifecycle_lock:
                self._shutdown_generators.append(generator)
            return
        # Attach the completion callback before the optional wait: a timeout
        # must not lose the late successful cleanup, or the entry would stay in
        # ``_stream_generators`` until model shutdown.  Failed/cancelled cleanup
        # stays tracked by ``_on_stream_closed``.
        future.add_done_callback(lambda done: self._on_stream_closed(generator, done))
        if wait:
            try:
                future.result(timeout=_STOP_TIMEOUT)
            except Exception as e:
                logger.warning(
                    "Stream generator cleanup did not finish within %ss: %s",
                    _STOP_TIMEOUT,
                    e,
                )

    async def _aclose_generators(self, generators) -> None:
        for generator in generators:
            try:
                await self._stream_close(generator)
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
            self._begin_stream_setup()
        try:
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
        finally:
            if stream:
                self._finish_stream_setup()
        return _SyncStreamIterator(self, agen)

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
            self._begin_stream_setup()
        try:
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
        finally:
            if stream:
                self._finish_stream_setup()
        return _AsyncStreamIterator(self, result)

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
    def _drain_shutdown_generators(self) -> None:
        """Close generators whose late registration lost the shutdown race."""
        deadline = time.monotonic() + _STOP_TIMEOUT
        while time.monotonic() < deadline:
            with self._lifecycle_lock:
                late = list(self._shutdown_generators)
                self._shutdown_generators.clear()
            if not late:
                return
            try:
                asyncio.run_coroutine_threadsafe(
                    self._aclose_generators(late), self._loop
                ).result(timeout=_STOP_TIMEOUT)
            except Exception:  # pragma: no cover - defensive
                return

    def close(self) -> None:
        # 1) Stop admitting new stream setups and wait for setups that already
        #    crossed the boundary: each one registers its generator (closed
        #    below) or hands it to ``_shutdown_generators`` and fails promptly.
        with self._stream_setup_cond:
            if self._closed:
                return
            self._closed = True
        with self._lifecycle_lock:
            pending = list(self._pending_futures)
        # Cancel outstanding submissions before waiting for stream setups: a
        # setup blocked on prompt preparation must not delay shutdown.
        for future in pending:
            if not future.done():
                future.cancel()
        with self._stream_setup_cond:
            while self._stream_setups > 0:
                if not self._stream_setup_cond.wait(timeout=_STOP_TIMEOUT):
                    break
        with self._lifecycle_lock:
            generators = list(self._stream_generators)
            late = list(self._shutdown_generators)
            self._shutdown_generators.clear()
        with self._start_lock:
            started = self._started
            self._started = False
        # 2) Let the cancelled coroutines unwind on the runner loop.
        if pending:
            try:
                asyncio.run_coroutine_threadsafe(
                    asyncio.sleep(0.05), self._loop
                ).result(timeout=_STOP_TIMEOUT)
            except Exception:  # pragma: no cover - defensive
                pass
        # 3) Finalize all stream generators on the owning loop while it runs.
        generators.extend(late)
        if generators:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._aclose_generators(generators), self._loop
                ).result(timeout=_STOP_TIMEOUT)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Failed to close chunked stream generators: %s", e)
        self._drain_shutdown_generators()
        with self._lifecycle_lock:
            self._stream_generators.clear()
            self._shutdown_generators.clear()
        # 4) Stop the scheduler and the loop.
        scheduler = getattr(self._model, "_batch_scheduler", None)
        if started and scheduler is not None:
            try:
                asyncio.run_coroutine_threadsafe(scheduler.stop(), self._loop).result(
                    timeout=_STOP_TIMEOUT
                )
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Failed to stop chunked scheduler: %s", e)
        self._drain_shutdown_generators()
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
        except Exception:  # pragma: no cover - defensive
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=_STOP_TIMEOUT)
