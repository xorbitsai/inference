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

"""Admission scheduler for diffusers image continuous batching.

The scheduler owns the request queue and the worker threads that execute whole
pipeline calls.  Actual step-level batching happens inside the denoiser
coalescer (see :mod:`.fusion`); from the scheduler's point of view each request
simply runs to completion in a worker thread while sharing fused forward passes
with the other in-flight requests.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import queue
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from ..utils import parse_image_size
from .config import ImageBatchingConfig

logger = logging.getLogger(__name__)


class BatchingUnavailableError(RuntimeError):
    """Raised when a request is submitted to an unavailable scheduler."""


class RequestCancelled(Exception):
    """Raised inside a pipeline callback when the request has been aborted."""


@dataclasses.dataclass
class BatchingRequest:
    request_id: str
    prompt: str
    n: int
    size: str
    response_format: str
    generate_kwargs: Dict[str, Any]
    progressor: Any
    future: "asyncio.Future[Any]"
    loop: asyncio.AbstractEventLoop
    submitted_at: float
    cancel_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    width: int = 0
    height: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0
    steps_done: int = 0
    # Younger requests admitted ahead of this one while it was waiting.
    overtaken: int = 0

    @property
    def pixels(self) -> int:
        return max(1, self.width * self.height) * max(1, self.n)

    @property
    def rows(self) -> int:
        """Denoiser rows this request contributes to a fused forward.

        Classifier-free guidance duplicates the latent batch, so a guided
        request needs twice as many activation rows.  When the guidance scale
        is not set we assume the pipeline default enables CFG (conservative).
        """
        guidance = self.generate_kwargs.get("guidance_scale")
        try:
            guided = guidance is None or float(guidance) > 1.0
        except (TypeError, ValueError):
            guided = True
        return max(1, self.n) * (2 if guided else 1)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


class ImageBatchBackend:
    """Execution backend contract implemented by the diffusers engine."""

    max_rows: int = 32

    def prepare(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def run(self, request: BatchingRequest) -> List[Any]:  # pragma: no cover
        raise NotImplementedError

    def format(self, request: BatchingRequest, images: List[Any]) -> Any:
        return images


class DiffusionBatchScheduler:
    def __init__(
        self,
        config: ImageBatchingConfig,
        backend: ImageBatchBackend,
        execution_gate: Optional[Any] = None,
        serial_waiting_provider: Optional[Callable[[], int]] = None,
    ):
        self._config = config
        self._backend = backend
        self._execution_gate = execution_gate
        self._serial_waiting_provider = serial_waiting_provider
        self._started = False
        self._closed = False
        self._failed = False
        self._running_workers = 0
        self._cv = threading.Condition()
        self._waiting: List[BatchingRequest] = []
        self._waiting_ids: set[str] = set()
        self._active: Dict[str, BatchingRequest] = {}
        self._ids: Dict[str, BatchingRequest] = {}
        self._tasks: "queue.Queue[Optional[BatchingRequest]]" = queue.Queue()
        self._finished: List[Any] = []
        self._control_thread: Optional[threading.Thread] = None
        self._worker_threads: List[threading.Thread] = []
        self._gate_held = False
        self._admission_deadline: Optional[float] = None
        self._active_images = 0
        self._active_pixels = 0
        self._active_rows = 0
        self._max_seqs_current = max(1, config.max_num_seqs)
        self._stopping = False
        self.stats = {
            "submitted": 0,
            "completed": 0,
            "cancelled": 0,
            "errors": 0,
            "oom_backoffs": 0,
            "max_active": 0,
            "total_queue_ms": 0.0,
            "total_latency_ms": 0.0,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def started(self) -> bool:
        return self._started and not self._closed and not self._failed

    def start(self) -> None:
        if self._started or self._closed:
            return
        self._backend.prepare()
        # Backends may need fewer concurrent pipelines than requested (for
        # example SDXL gives every copy its own VAE for dtype isolation).
        pool_size = int(
            getattr(self._backend, "pool_size", self._config.max_num_seqs)
            or self._config.max_num_seqs
        )
        self._max_seqs_current = max(1, min(self._config.max_num_seqs, pool_size))
        self._started = True
        self._control_thread = threading.Thread(
            target=self._control_loop,
            name="xinference-image-batch-scheduler",
            daemon=True,
        )
        self._control_thread.start()
        for index in range(self._max_seqs_current):
            thread = threading.Thread(
                target=self._worker_loop,
                name=f"xinference-image-batch-worker-{index}",
                daemon=True,
            )
            thread.start()
            self._worker_threads.append(thread)

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._cv:
            if self._closed:
                return
            self._closed = True
            # Stop admission and settle queued requests; the control thread
            # finalizes them before it exits.
            while self._waiting:
                request = self._pop_waiting_locked(0)
                self._finished.append((request, None, None, True))
            self._cv.notify_all()
        # The control thread owns the execution-gate RLock and releases it in
        # its own thread.  It must also stop dispatching before the workers
        # receive the sentinel, otherwise a request could be enqueued after the
        # only worker already exited.
        if self._control_thread is not None:
            self._control_thread.join(timeout=timeout)
        for _ in self._worker_threads:
            self._tasks.put(None)
        for thread in self._worker_threads:
            thread.join(timeout=timeout)
        workers_alive = any(thread.is_alive() for thread in self._worker_threads)
        with self._cv:
            finished = list(self._finished)
            self._finished = []
            pending = list(self._active.values())
            self._active = {}
            self._ids = {}
            self._waiting = []
            self._waiting_ids = set()
            self._active_images = 0
            self._active_pixels = 0
            self._active_rows = 0
        for request, images, error, cancelled in finished:
            self._resolve(request, result=images, error=error, cancelled=cancelled)
        for request in pending:
            self._resolve(request, cancelled=True)
        self._update_backend_activity()
        self._started = False
        if workers_alive:
            # Closing the backend would uninstall the forward wrapper while a
            # still-running pipeline call is using it.  On teardown it is safer
            # to leave the runtime allocated than to pull it from under a
            # worker; the process is about to exit.
            logger.warning(
                "Image batching workers did not stop within %.1fs; "
                "skipping backend teardown to avoid use-after-close",
                timeout,
            )
        else:
            try:
                self._backend.close()
            except Exception:  # noqa: BLE001
                logger.exception("Failed to close image batching backend")
        if self._gate_held:
            # The RLock must be released by the thread that acquired it (the
            # control thread); releasing it here would raise and mask the real
            # shutdown result.
            logger.warning(
                "Image batching execution gate was still held after shutdown"
            )

    # ------------------------------------------------------------------
    # Submission / cancellation (event-loop thread)
    # ------------------------------------------------------------------
    async def submit(
        self,
        *,
        prompt: str,
        n: int,
        size: str,
        response_format: str,
        generate_kwargs: Dict[str, Any],
        progressor: Any = None,
    ) -> Any:
        if not self.started:
            raise BatchingUnavailableError("image batching scheduler is not running")
        loop = asyncio.get_running_loop()
        request_id = str(
            generate_kwargs.get("request_id") or f"image-batch-{uuid.uuid4().hex}"
        )
        try:
            width, height = parse_image_size(size)
        except Exception:  # noqa: BLE001 - parse errors surface from the pipeline
            width, height = 0, 0
        request = BatchingRequest(
            request_id=request_id,
            prompt=prompt,
            n=n,
            size=size,
            response_format=response_format,
            generate_kwargs=dict(generate_kwargs),
            progressor=progressor,
            future=loop.create_future(),
            loop=loop,
            submitted_at=time.monotonic(),
            width=width,
            height=height,
        )
        with self._cv:
            if not self.started:
                raise BatchingUnavailableError(
                    "image batching scheduler is not running"
                )
            if request_id in self._ids:
                raise ValueError(f"Duplicate image request id: {request_id}")
            self._ids[request_id] = request
            self._waiting.append(request)
            self._waiting_ids.add(request_id)
            self._cv.notify_all()
        self.stats["submitted"] += 1
        try:
            return await request.future
        except asyncio.CancelledError:
            # The await may resume after the ID has already been reused by a
            # retry; only cancel the request this submit actually created.
            self.cancel(request_id, owner=request)
            raise

    def cancel(
        self, request_id: str, *, owner: Optional[BatchingRequest] = None
    ) -> str:
        from ....model.scheduler.core import AbortRequestMessage

        with self._cv:
            request = self._ids.get(request_id)
            if request is None or (owner is not None and request is not owner):
                return AbortRequestMessage.NOT_FOUND.name
            request.cancel_event.set()
            if request_id in self._waiting_ids:
                self._remove_waiting_locked(request)
                self._ids.pop(request_id, None)
                self._finished.append((request, None, None, True))
            self._cv.notify_all()
        return AbortRequestMessage.DONE.name

    def _remove_waiting_locked(self, request: BatchingRequest) -> None:
        self._waiting = [item for item in self._waiting if item is not request]
        self._waiting_ids.discard(request.request_id)

    def _pop_waiting_locked(self, index: int) -> BatchingRequest:
        request = self._waiting.pop(index)
        self._waiting_ids.discard(request.request_id)
        return request

    def _serial_waiting(self) -> bool:
        if self._serial_waiting_provider is None:
            return False
        try:
            return int(self._serial_waiting_provider()) > 0
        except Exception:  # noqa: BLE001 - scheduling hint must not break batching
            return False

    # ------------------------------------------------------------------
    # Control thread
    # ------------------------------------------------------------------
    def _fits_budget(self, request: BatchingRequest) -> bool:
        if (
            self._active_images + request.n > self._config.max_num_images
            or self._active_pixels + request.pixels > self._config.max_num_pixels
            or self._active_rows + request.rows > self._config.max_fused_rows
        ):
            return False
        return True

    def _next_admission_index_locked(self) -> Optional[int]:
        """Reserve the head once its pass count reaches the current concurrency limit.

        Until then, use first-fit. A reserved head can run alone even when it
        exceeds the budget.
        """
        oldest = self._waiting[0]
        if oldest.overtaken >= self._max_seqs_current:
            if self._fits_budget(oldest) or not self._active:
                return 0
            return None
        for index, request in enumerate(self._waiting):
            if self._fits_budget(request):
                return index
        # Nothing fits an empty batch (a single request larger than the
        # budget must still make progress); admit the oldest request.
        return None if self._active else 0

    def _dispatch_locked(self, request: BatchingRequest) -> None:
        request.started_at = time.monotonic()
        self._active[request.request_id] = request
        self._active_images += request.n
        self._active_pixels += request.pixels
        self._active_rows += request.rows
        self.stats["max_active"] = max(self.stats["max_active"], len(self._active))

    def _update_backend_activity(self) -> None:
        setter = getattr(self._backend, "set_active_requests", None)
        if callable(setter):
            try:
                setter(len(self._active))
            except Exception:  # noqa: BLE001 - observability must not fail
                pass

    def _finalize_locked(self) -> List[Any]:
        to_resolve = []
        for request, images, error, cancelled in self._finished:
            if self._active.pop(request.request_id, None) is not None:
                self._active_images = max(0, self._active_images - request.n)
                self._active_pixels = max(0, self._active_pixels - request.pixels)
                self._active_rows = max(0, self._active_rows - request.rows)
            if self._ids.get(request.request_id) is request:
                self._ids.pop(request.request_id, None)
            request.finished_at = time.monotonic()
            if request.started_at:
                self.stats["total_queue_ms"] += (
                    request.started_at - request.submitted_at
                ) * 1000.0
                self.stats["total_latency_ms"] += (
                    request.finished_at - request.submitted_at
                ) * 1000.0
            if cancelled:
                self.stats["cancelled"] += 1
                to_resolve.append((request, None, None, True))
            elif error is not None:
                self.stats["errors"] += 1
                to_resolve.append((request, None, error, False))
            elif request.cancel_event.is_set() and images is None:
                # The worker observed the cancellation before producing
                # output. Completed output wins over an abort that raced with
                # finalisation, so a finished request is never discarded.
                self.stats["cancelled"] += 1
                to_resolve.append((request, None, None, True))
            else:
                self.stats["completed"] += 1
                to_resolve.append((request, images, None, False))
        self._finished = []
        return to_resolve

    def _resolve_all(self, to_resolve: List[Any]) -> None:
        for request, images, error, cancelled in to_resolve:
            self._resolve(request, result=images, error=error, cancelled=cancelled)

    def _control_loop(self) -> None:
        try:
            self._control_loop_inner()
        except BaseException:  # noqa: BLE001 - never leave callers waiting
            logger.exception("Image batching control loop failed")
            self._fail_pending(RuntimeError("image batching control loop failed"))
            # Serial fallback shares the pipeline with workers already inside run().
            if self._gate_held:
                with self._cv:
                    self._cv.wait_for(lambda: not self._running_workers)
        finally:
            if self._gate_held and self._execution_gate is not None:
                self._execution_gate.release()
                self._gate_held = False

    def _fail_pending(self, error: BaseException) -> None:
        with self._cv:
            # Close admission under submit's lock. Leave shutdown responsible
            # for joining workers and closing the backend.
            self._failed = True
            # _ids also covers a request between dequeue and dispatch.
            pending = self._ids
            finished = self._finished
            self._waiting = []
            self._waiting_ids = set()
            self._active = {}
            self._ids = {}
            self._finished = []
        for request, images, exc, cancelled in finished:
            # A cancelled waiter may already have a retry with the same ID.
            if pending.get(request.request_id) is request:
                del pending[request.request_id]
            if images is None and exc is None and request.cancelled:
                cancelled = True
            self._resolve(request, result=images, error=exc, cancelled=cancelled)
        for request in pending.values():
            cancelled = request.cancelled
            request.cancel_event.set()
            self._resolve(request, error=error, cancelled=cancelled)

    def _control_loop_inner(self) -> None:
        while True:
            dispatch: List[BatchingRequest] = []
            acquire_gate = False
            release_gate = False
            with self._cv:
                # Deliver finished outcomes before a later step can fail.
                self._resolve_all(self._finalize_locked())
                self._update_backend_activity()
                if self._closed:
                    # Shutdown must stop admission.  Settle anything that raced
                    # in after the shutdown snapshot, then drain active work
                    # and let the control thread own gate release.
                    if self._waiting:
                        while self._waiting:
                            request = self._pop_waiting_locked(0)
                            self._finished.append((request, None, None, True))
                        self._resolve_all(self._finalize_locked())
                    if not self._active:
                        break
                    self._cv.wait(timeout=0.05)
                    continue
                if self._waiting:
                    serial_waiting = self._serial_waiting()
                    now = time.monotonic()
                    if self._active:
                        # Continuous admission: fill the batch as soon as a
                        # worker becomes free.
                        self._admission_deadline = None
                    elif self._admission_deadline is None:
                        self._admission_deadline = now + self._config.delay_ms / 1000.0
                    if (
                        not serial_waiting
                        and self._admission_deadline is not None
                        and now < self._admission_deadline
                        and len(self._waiting) < self._max_seqs_current
                    ):
                        self._cv.wait(self._admission_deadline - now)
                        continue
                    self._admission_deadline = None
                    if any(req.cancel_event.is_set() for req in self._waiting):
                        remaining = []
                        for req in self._waiting:
                            if req.cancel_event.is_set():
                                self._finished.append((req, None, None, True))
                            else:
                                remaining.append(req)
                        self._waiting = remaining
                        self._waiting_ids = {req.request_id for req in remaining}
                    if not serial_waiting:
                        while (
                            self._waiting and len(self._active) < self._max_seqs_current
                        ):
                            picked_index = self._next_admission_index_locked()
                            if picked_index is None:
                                break
                            for passed in self._waiting[:picked_index]:
                                passed.overtaken += 1
                            request = self._pop_waiting_locked(picked_index)
                            self._dispatch_locked(request)
                            dispatch.append(request)
                    if dispatch:
                        self._update_backend_activity()
                if dispatch and not self._gate_held:
                    acquire_gate = True
                elif not dispatch and not self._active and self._gate_held:
                    release_gate = True
                if not dispatch and not release_gate:
                    self._cv.wait(timeout=0.1)
                    continue
            if acquire_gate and self._execution_gate is not None:
                self._execution_gate.acquire()
                with self._cv:
                    self._gate_held = True
            for request in dispatch:
                self._tasks.put(request)
            if release_gate and self._execution_gate is not None:
                self._execution_gate.release()
                with self._cv:
                    self._gate_held = False
        self._update_backend_activity()
        if self._gate_held and self._execution_gate is not None:
            self._execution_gate.release()
            self._gate_held = False

    # ------------------------------------------------------------------
    # Worker threads
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while True:
            request = self._tasks.get()
            if request is None:
                return
            with self._cv:
                if self._failed:
                    continue
                if request.cancel_event.is_set():
                    self._finished.append((request, None, None, True))
                    self._cv.notify_all()
                    continue
                self._running_workers += 1
            images = None
            error: Optional[BaseException] = None
            try:
                images = self._backend.run(request)
            except RequestCancelled:
                error = None
            except asyncio.CancelledError:
                error = None
            except BaseException as exc:  # noqa: BLE001 - per-request isolation
                error = exc
                message = str(exc).lower()
                if "out of memory" in message:
                    self._handle_oom(exc)
                else:
                    logger.exception(
                        "Image batching request %s failed", request.request_id
                    )
            else:
                if images is not None:
                    try:
                        images = self._backend.format(request, images)
                    except BaseException as exc:  # noqa: BLE001
                        error = exc
            finally:
                with self._cv:
                    self._running_workers -= 1
                    if not self._failed:
                        self._finished.append((request, images, error, False))
                    self._cv.notify_all()

    def _handle_oom(self, exc: BaseException) -> None:
        with self._cv:
            # A failed fused forward delivers the same exception to every waiter.
            if exc.__dict__.get("_image_batching_oom_counted"):
                return
            exc.__dict__["_image_batching_oom_counted"] = True
            if self._max_seqs_current > 1:
                self._max_seqs_current = max(1, self._max_seqs_current // 2)
            self.stats["oom_backoffs"] += 1
            concurrency = self._max_seqs_current
        logger.warning(
            "Image batching ran out of memory (%s); reduced concurrency to %d",
            exc,
            concurrency,
        )
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _resolve(
        self,
        request: BatchingRequest,
        *,
        result: Any = None,
        error: Optional[BaseException] = None,
        cancelled: bool = False,
    ) -> None:
        def _set() -> None:
            if request.future.done():
                return
            if cancelled:
                request.future.cancel()
            elif error is not None:
                request.future.set_exception(error)
            else:
                request.future.set_result(result)

        try:
            request.loop.call_soon_threadsafe(_set)
        except RuntimeError:  # event loop already closed
            pass

    def describe_stats(self) -> Dict[str, Any]:
        stats = dict(self.stats)
        completed = max(1, stats["submitted"])
        stats["avg_queue_ms"] = round(stats["total_queue_ms"] / completed, 2)
        stats["avg_latency_ms"] = round(stats["total_latency_ms"] / completed, 2)
        stats["active"] = len(self._active)
        stats["waiting"] = len(self._waiting)
        stats["max_num_seqs_current"] = self._max_seqs_current
        coordinator_stats = getattr(self._backend, "coordinator_stats", None)
        if coordinator_stats:
            try:
                stats["fusion"] = coordinator_stats
            except Exception:  # noqa: BLE001 - diagnostics only
                pass
        return stats
