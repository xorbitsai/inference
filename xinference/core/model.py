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

import asyncio
import functools
import inspect
import json
import os
import queue
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from contextvars import copy_context
from dataclasses import replace
from types import AsyncGeneratorType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
    cast,
    no_type_check,
)

import sse_starlette.sse
import xoscar as xo
from xoscar.api import IteratorWrapper

from .. import inference_diagnostics
from ..constants import (
    XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
    XINFERENCE_LAUNCH_MODEL_RETRY,
)
from ..utils import dependency_import_guard

if TYPE_CHECKING:
    from .progress_tracker import ProgressTrackerActor
    from .realtime.runtime import RealtimeRuntime
    from .worker import WorkerActor
    from ..model.llm.core import LLM
    from ..model.llm.vllm.core import VLLMModel as VLLMBackend
    from ..model.llm.weight_cache import WeightCachedModel
    import PIL

import logging
import math

logger = logging.getLogger(__name__)

# Chunked-runner stream handles are not native generators but ModelActor must
# route them through the same streaming path (instead of JSON serialization).
_SYNC_STREAM_MARKER = "_xinference_sync_stream"
_ASYNC_STREAM_MARKER = "_xinference_async_stream"


def _encode_stream_chunk(output_type: str, value: Any) -> bytes:
    # Keep JSON encoding and SSE framing in the same thread per token.
    if output_type == "json":
        value = {"data": json.dumps(value, ensure_ascii=False)}
    else:
        assert output_type == "binary", f"Unknown output type '{output_type}'"
    return sse_starlette.sse.ensure_bytes(value, None)


def _is_sync_stream(value: Any) -> bool:
    return inspect.isgenerator(value) or bool(
        getattr(value, _SYNC_STREAM_MARKER, False)
    )


def _is_async_stream(value: Any) -> bool:
    return inspect.isasyncgen(value) or bool(
        getattr(value, _ASYNC_STREAM_MARKER, False)
    )


# Seconds between vLLM scheduler queue gauge updates (ModelActor).
SCHEDULER_METRICS_INTERVAL = 5.0
_ZERO_SCHEDULER_GAUGES: Dict[str, Any] = {
    "waiting": 0,
    "skipped_waiting": 0,
    "running": 0,
    "kv_cache_usage": 0.0,
}

from ..device_utils import empty_cache
from .exceptions import (
    AssistantModelUnavailableError,
    BatchRequestRedirect,
    InvalidModelRequestError,
    ModelNotReadyError,
    PrefillRedirect,
    RequestIdConflictError,
    RequestQueueFullError,
)
from .large_prefill import PrefillRoute, chat_route
from .model_generation import ModelGenerationMixin
from .replica_load import (
    EngineLoad,
    EngineLoadReporter,
    ReplicaLoad,
    RuntimeLoad,
    SerializedReplicaAdmission,
    batch_queue_budget,
    validate_engine_load,
)
from .rpc_context import actor_call, get_current_rpc_metadata, rpc_context
from .utils import CancelMixin, json_dumps, log_async, parse_replica_model_uid

try:
    from torch.cuda import OutOfMemoryError
except ImportError:

    class _OutOfMemoryError(Exception):
        pass

    OutOfMemoryError = _OutOfMemoryError


# !!!!! DO NOT add model_name to this list, using `register_batching_multimodal_models` below instead.
XINFERENCE_BATCHING_ALLOWED_VISION_MODELS = []

XINFERENCE_TEST_OUT_OF_MEMORY_ERROR = bool(
    os.getenv("XINFERENCE_TEST_OUT_OF_MEMORY_ERROR", False)
)
_CHAT_RESERVATION_TTL = 30


def _is_backend(model: Any, module_name: str, class_name: str) -> bool:
    # An instantiated adapter already imported its base classes. Importing a
    # different engine just to rule out an isinstance check can be expensive.
    module = sys.modules.get(f"xinference.model.{module_name}")
    cls = getattr(module, class_name, None)
    return cls is not None and isinstance(model, cls)


class _StreamRead(asyncio.Task):
    """Report a cancelled read before the engine sees the cancellation."""

    def __init__(self, coro, on_cancel: Callable[[float], None]):
        super().__init__(coro)
        self._on_cancel = on_cancel

    def cancel(self, msg=None) -> bool:
        # A chunk may be ready before its caller resumes. Queue cancellation
        # behind any terminal outcome the generator has already submitted.
        self.get_loop().call_soon(self._on_cancel, time.monotonic())
        return super().cancel(msg)


def _queue_stream_stop(finish: Optional[Callable[[bool, float], None]]) -> None:
    """Record a stop now, behind any outcome that is already queued."""
    if finish is not None:
        asyncio.get_running_loop().call_soon(finish, False, time.monotonic())


async def _await_owned_task(
    task: asyncio.Future,
    *,
    close_sync=None,
    cancel_on_cancel: bool = False,
    on_cancel: Optional[Callable[[], None]] = None,
):
    """Cancellation cannot abandon native work that still owns model resources."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if on_cancel is not None:
            on_cancel()
        if cancel_on_cancel:
            # Signal once, then shield acknowledgement from repeated cancellation.
            task.cancel()
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        try:
            result = task.result()
            # A cancelled call can still return a primed native stream. Close
            # it while its admission slot is owned, off the event-loop thread.
            if _is_sync_stream(result):
                close_task = (
                    close_sync(result.close)
                    if close_sync is not None
                    else asyncio.create_task(asyncio.to_thread(result.close))
                )
                await _await_owned_task(close_task)
            elif _is_async_stream(result):
                await _await_owned_task(asyncio.create_task(result.aclose()))
        except BaseException:
            pass  # Consume native errors without replacing client cancellation.
        raise


class _RealtimeFileStream:
    def __init__(
        self,
        raw,
        request_id: Optional[str],
        execution_handle: Optional[str] = None,
    ):
        self.raw = raw
        self.request_id = request_id
        self.execution_handle = execution_handle
        self.entry_task = asyncio.current_task()
        self.finish: Optional[Callable[[bool, float], None]] = None
        self.cancelled = threading.Event()
        self.done = asyncio.get_running_loop().create_future()


class _RequestStream:
    def __init__(self, stream, release: Callable[[], None]):
        self.stream = stream
        self.release = release
        self.execution_handle: Optional[str] = None
        self.entry_task = asyncio.current_task()
        self.finish: Optional[Callable[[bool, float], None]] = None
        self.task: Optional[asyncio.Task] = None
        self.cancelled = False
        self.aborting = 0
        self.done = asyncio.Event()

    async def abort(self, model, request_id: str):
        self.aborting += 1
        self.cancelled = True
        task = self.task
        caller = asyncio.current_task()
        if self.aborting == 1 and task is not None and task is not caller:
            task.cancel()
        try:
            abort = getattr(model, "abort_request", None)
            if abort is not None:
                await abort(request_id)
        finally:
            try:
                if inspect.isasyncgen(self.stream):
                    if task is not caller:
                        if self.stream.ag_running:
                            await self.done.wait()
                        else:
                            await self.stream.aclose()
                elif not self.stream.gi_running:
                    await asyncio.to_thread(self.stream.close)
            finally:
                self.aborting -= 1
                self.release()


def register_batching_multimodal_models(*model_names: str):
    def decorator(cls):
        for name in model_names:
            if name not in XINFERENCE_BATCHING_ALLOWED_VISION_MODELS:
                XINFERENCE_BATCHING_ALLOWED_VISION_MODELS.append(name)
        return cls

    return decorator


def _pending_chat_reservations(
    model: "ModelActor", reservation_id: Optional[str] = None
) -> int:
    reservations = getattr(model, "_chat_reservations", ())
    preflights = getattr(model, "_chat_preflight_reservations", ())
    # A preflight temporarily occupies the same slot as its reservation.
    own_pending = reservation_id in reservations and reservation_id not in preflights
    return len(reservations) - len(preflights) - own_pending


def _has_request_capacity(
    model: "ModelActor", reservation_id: Optional[str] = None
) -> bool:
    return 1 + _count_replica_work(model, reservation_id) <= model._request_limits


def _count_replica_work(
    model: "ModelActor", reservation_id: Optional[str] = None
) -> int:
    realtime = getattr(model, "_realtime_runtime", None)
    realtime_count = (
        realtime.active_count + getattr(realtime, "pending_admissions", 0)
        if realtime is not None
        else 0
    )
    reserved = _pending_chat_reservations(model, reservation_id)
    forwarded = sum(map(len, model.__dict__.get("_kv_forwarded", {}).values()))
    return model._serve_count + realtime_count + reserved + forwarded


def _priority_request_id(kwargs):
    return kwargs.get("_priority_request_id") or kwargs.get("request_id")


def _current_kv_request(model, request_id):
    if request_id is None:
        return None
    kv_requests = getattr(model, "_kv_requests", None)
    if kv_requests is None:
        return None
    return kv_requests.get(request_id)


def _raise_if_kv_request_cancelled(request_id, kv_request):
    if kv_request is not None and kv_request.cancelled:
        raise RequestIdConflictError(f"The request has been aborted: {request_id}")


async def _admit_request(self, kwargs, keep_chat_reservation):
    if self.__dict__.get("_replica_draining", False):
        raise ModelNotReadyError("Model replica is draining")
    reservation_id = kwargs.pop("_chat_reservation_id", None)
    preflight_reservation_id = None
    if reservation_id is not None and not keep_chat_reservation:
        route = self.__dict__.get("_prefill_routes", {}).get(reservation_id)
        if route is not None:
            if route.reserved_at is not None:
                # Stop the destination's local clock at reservation consumption,
                # before any metrics RPC, capacity failure or chat validation.
                handoff = time.monotonic() - route.reserved_at
                route = replace(route, handoff_seconds=handoff)
                gate = getattr(self._model, "_prefill", None)
                stats = getattr(gate, "xl_stats", None)
                if stats is not None:
                    stats["target_arrivals"] += 1
                    stats["handoff_seconds"] += handoff
            kwargs["_prefill_route"] = route
        elif isinstance(reservation_id, str) and reservation_id.startswith("pr-"):
            raise RequestQueueFullError("Expired prefill transfer")
        self.release_chat_reservation(reservation_id)
    elif (
        reservation_id is not None
        and reservation_id in self._chat_reservations
        and reservation_id not in self._chat_preflight_reservations
    ):
        preflight_reservation_id = reservation_id
    if _has_request_capacity(self, preflight_reservation_id):
        if preflight_reservation_id is not None:
            self._chat_preflight_reservations.add(preflight_reservation_id)
        return preflight_reservation_id
    request_id = _priority_request_id(kwargs)
    kv_request = _current_kv_request(self, request_id)
    await self.record_metrics(
        "model_request_total",
        "add",
        {"labels": {**self._metrics_labels, "stream": "unknown"}, "value": 1},
    )
    await self.record_metrics(
        "model_request_errors_total",
        "add",
        {"labels": self._metrics_labels, "value": 1},
    )
    _raise_if_kv_request_cancelled(request_id, kv_request)
    error = (
        RequestQueueFullError
        if self.__dict__.get("_replica_concurrency") is not None
        else RuntimeError
    )
    raise error(
        f"Rate limit reached for the model. Request limit {self._request_limits} for the model: {self.model_uid()}"
    )


async def _forward_kv_request(anchor, target, method, args, kwargs, keep, request):
    """Charge a forwarded call once, from dispatch through stream release."""
    # Unlimited replicas still need the dispatch charge for routing, but
    # the serving actor owns their reservations and admission.
    preflight = None
    if anchor._limited_kv_handoff():
        preflight = await _admit_request(anchor, kwargs, keep)
    slots = anchor.__dict__.setdefault("_kv_forwarded", {})
    leases = slots.setdefault(target.uid, {})
    pending = uuid.uuid4().hex
    leases[pending] = None
    try:
        result = await anchor._call_generation(target, method, args, kwargs, request)
        if isinstance(result, IteratorWrapper):
            # Atomically replace the dispatch charge with the unique Xoscar
            # iterator ID already known to the actor that owns the stream.
            leases[result._uid] = None
            result._xinference_kv_lease = result._uid
        return result
    finally:
        if preflight is not None:
            anchor._chat_preflight_reservations.discard(preflight)
        anchor.release_generation_slot(target.uid, pending)


async def _finalize_stream(
    stream: Any,
    finalize: Callable[[bool], None],
    resolve_prefill: Optional[Callable[[bool], None]] = None,
):
    """Resolve an optional prefill handoff on first read and finalize once."""

    async def async_stream():
        first_read = resolve_prefill
        failed = False
        try:
            yield None
            async for item in stream:
                if first_read is not None:
                    first_read(False)
                    first_read = None
                yield item
        except PrefillRedirect:
            if first_read is not None:
                first_read(True)
            raise
        except Exception:
            failed = True
            raise
        finally:
            try:
                await stream.aclose()
            finally:
                finalize(failed)

    def sync_stream():
        first_read = resolve_prefill
        failed = False
        try:
            yield None
            for item in stream:
                if first_read is not None:
                    first_read(False)
                    first_read = None
                yield item
        except PrefillRedirect:
            if first_read is not None:
                first_read(True)
            raise
        except Exception:
            failed = True
            raise
        finally:
            try:
                stream.close()
            finally:
                finalize(failed)

    # Prime cleanup without advancing generation, so unread streams settle too.
    if _is_async_stream(stream):
        wrapped = async_stream()
        await anext(wrapped)
        return wrapped
    wrapped_sync = sync_stream()
    next(wrapped_sync)
    return wrapped_sync


def request_limit(fn=None, *, keep_chat_reservation=False):
    """
    Used by ModelActor.
    As a decorator, added to a ModelActor method to control
    how many requests are accessing that method at the same time.
    """

    if fn is None:
        return functools.partial(
            request_limit, keep_chat_reservation=keep_chat_reservation
        )
    operation = inspect.unwrap(fn).__name__

    async def serve_request(self, *args, **kwargs):
        request_id = _priority_request_id(kwargs)
        kv_request = _current_kv_request(self, request_id)
        waited_for_reload = False
        if getattr(self, "_model_state", None) == "reloading":
            admission = self.__dict__.get("_reload_admission")
            if admission is None:
                raise ModelNotReadyError("Model is reloading")
            await admission.wait()
            waited_for_reload = True
        _raise_if_kv_request_cancelled(request_id, kv_request)
        if waited_for_reload:
            self._require_ready()
        logger.debug(
            f"Request {fn.__name__}, current serve request count: {self._serve_count}, request limit: {self._request_limits} for the model {self.model_uid()}"
        )
        preflight_reservation_id = await _admit_request(
            self, kwargs, keep_chat_reservation
        )
        self._serve_count += 1
        start_time = time.monotonic()
        ret = None
        _error = False
        redirected = False
        pending_total = False
        released = False
        stream_transferred = False
        stream_uid = ""
        stream_finishes = self.__dict__.setdefault("_stream_finishes", {})
        loop = asyncio.get_running_loop()
        serial = self.__dict__.get("_serialized_replica_admission")

        def release_slot():
            if preflight_reservation_id is not None:
                self._chat_preflight_reservations.discard(preflight_reservation_id)
            self._serve_count = max(0, self._serve_count - 1)
            if "_replica_idle_since" in self.__dict__:
                self._replica_idle_since = time.monotonic()

        async def record_outcome(duration: float, error: bool):
            metrics = [("model_request_duration_seconds", "observe", duration)]
            if error:
                metrics.append(("model_request_errors_total", "add", 1))
            for name, op, value in metrics:
                try:
                    await self.record_metrics(
                        name, op, {"labels": self._metrics_labels, "value": value}
                    )
                except Exception:
                    logger.debug("Failed to record %s", name, exc_info=True)

        async def record_total(stream_label: str, *, background: bool = False):
            try:
                await self.record_metrics(
                    "model_request_total",
                    "add",
                    {
                        "labels": {**self._metrics_labels, "stream": stream_label},
                        "value": 1,
                    },
                )
            except Exception:
                if not background:
                    raise
                logger.debug("Failed to record model_request_total", exc_info=True)

        def resolve_prefill(moved: bool):
            nonlocal pending_total
            if not pending_total:
                return
            pending_total = False
            if moved:
                # The target owns both the request count and the outcome.
                stream_finishes.pop(stream_uid, None)
            else:
                loop.create_task(record_total("true", background=True))

        def finish_stream(failed: bool, end_time: float):
            # The first of end, failure, cancellation and destroy counts.
            if stream_finishes.pop(stream_uid, None) is None:
                return
            if pending_total:
                # Empty, failed, or abandoned before the first item.
                resolve_prefill(False)
            # A slow metrics export must not hold back the end of a stream.
            loop.create_task(record_outcome(end_time - start_time, failed))

        def stream_ended(failed: bool):
            # Sync streams end in a worker thread. The actor loop decides, so an
            # earlier cancellation wins.
            with suppress(RuntimeError):  # The actor loop is closed.
                loop.call_soon_threadsafe(finish_stream, failed, time.monotonic())

        try:
            try:
                await self.record_metrics(
                    "model_serve_count",
                    "set",
                    {"labels": self._metrics_labels, "value": self._serve_count},
                )
                request_id = _priority_request_id(kwargs)
                _raise_if_kv_request_cancelled(
                    request_id, _current_kv_request(self, request_id)
                )
                if serial is None:
                    ret = await fn(self, *args, **kwargs)
                else:
                    self._add_running_task(
                        request_id, kwargs.get("inference_execution_handle")
                    )
                    try:
                        async with serial:
                            ret = await fn(self, *args, **kwargs)
                    finally:
                        if (
                            request_id is not None
                            and self._running_tasks.get(request_id)
                            is asyncio.current_task()
                        ):
                            self._running_tasks.pop(request_id, None)
                if isinstance(ret, IteratorWrapper):
                    stream_uid = ret._uid
                    if stream_uid in self._generators:
                        # Only a source reservation can move on the first read.
                        route = kwargs.get("_prefill_route")
                        pending_total = isinstance(route, PrefillRoute) and bool(
                            route.pair
                        )

                        def first_read(moved: bool):
                            with suppress(RuntimeError):  # The actor loop is closed.
                                loop.call_soon_threadsafe(resolve_prefill, moved)

                        self._generators[stream_uid] = await _finalize_stream(
                            self._generators[stream_uid],
                            stream_ended,
                            first_read if pending_total else None,
                        )
                        stream_finishes[stream_uid] = finish_stream
                    for lease in self.__dict__.get("_realtime_file_streams", ()):
                        if lease.entry_task is asyncio.current_task():
                            lease.finish = finish_stream
                            lease.entry_task = None
                    for state in tuple(
                        self.__dict__.get("_request_streams", {}).values()
                    ):
                        if state.entry_task is asyncio.current_task():
                            state.finish = finish_stream
                            state.stream = self._generators[ret._uid]
                            state.entry_task = None
                            ret._xinference_stream_uid = ret._uid
            except (BatchRequestRedirect, PrefillRedirect):
                redirected = True
                raise
            except Exception:
                _error = True
                raise
            finally:
                duration = time.monotonic() - start_time
                _is_stream = ret is not None and (
                    _is_async_stream(ret)
                    or _is_sync_stream(ret)
                    or isinstance(ret, IteratorWrapper)
                )
                if not _is_stream:
                    release_slot()
                    released = True
                if not redirected and not pending_total:
                    await record_total("true" if _is_stream else "false")
                if not _is_stream:
                    await self.record_metrics(
                        "model_serve_count",
                        "set",
                        {"labels": self._metrics_labels, "value": self._serve_count},
                    )
                    logger.debug(
                        f"After request {fn.__name__}, current serve request count: {self._serve_count} for the model {self.model_uid()}"
                    )
                if not _is_stream and not redirected:
                    await record_outcome(duration, _error)
            stream_transferred = _is_stream
            if isinstance(ret, IteratorWrapper) and getattr(
                self.__dict__.get("_model"), "_kv_handoff", False
            ):
                # Every KV stream belongs to its admitting actor, including
                # the initial generation and streams without a request ID.
                self.__dict__.setdefault("_kv_stream_leases", {})[ret._uid] = None
                ret._xinference_kv_lease = ret._uid
            return ret
        finally:
            if not released and not stream_transferred:
                try:
                    # Metrics can fail after generator registration but before
                    # the API receives the iterator and can clean it up.
                    if isinstance(ret, IteratorWrapper):
                        ret._gc_destroy = False
                        await _await_owned_task(
                            asyncio.create_task(
                                self.__xoscar_destroy_generator__(ret._uid)
                            )
                        )
                    elif _is_async_stream(ret):
                        await _await_owned_task(asyncio.create_task(ret.aclose()))
                    elif _is_sync_stream(ret):
                        await _await_owned_task(
                            asyncio.create_task(asyncio.to_thread(ret.close))
                        )
                finally:
                    release_slot()

    @functools.wraps(fn)
    async def wrapped_func(self, *args, **kwargs):
        remaining = kwargs.pop(
            "_replica_queue_budget", kwargs.pop("_embedding_queue_budget", None)
        )
        if self.__dict__.get("_replica_concurrency") is None:
            return await serve_request(self, *args, **kwargs)

        if remaining is not None and remaining <= 0:
            raise RequestQueueFullError("Timed out waiting for a replica")
        token = batch_queue_budget.set(remaining)
        try:
            return await serve_request(self, *args, **kwargs)
        except BatchRequestRedirect as redirect:
            target, deadline = redirect.args
        finally:
            batch_queue_budget.reset(token)
        kwargs.pop("_chat_reservation_id", None)
        budget_key = (
            "_embedding_queue_budget"
            if operation == "create_embedding"
            else "_replica_queue_budget"
        )
        kwargs[budget_key] = deadline - asyncio.get_running_loop().time()
        return await actor_call(
            target,
            operation,
            *args,
            _rpc_parent_metadata=get_current_rpc_metadata(),
            **kwargs,
        )

    setattr(wrapped_func, "_keep_chat_reservation", keep_chat_reservation)
    return wrapped_func


def oom_check(fn):
    @functools.wraps(fn)
    def _wrapper(self, *args, **kwargs):
        try:
            if XINFERENCE_TEST_OUT_OF_MEMORY_ERROR:
                raise OutOfMemoryError("Test Out of Memory Error")
            return fn(self, *args, **kwargs)
        except OutOfMemoryError as ex:
            assert self._loop is not None
            asyncio.run_coroutine_threadsafe(
                self._handle_oom_error(ex), loop=self._loop
            )

    @functools.wraps(fn)
    async def _async_wrapper(self, *args, **kwargs):
        try:
            if XINFERENCE_TEST_OUT_OF_MEMORY_ERROR:
                raise OutOfMemoryError("Test Out of Memory Error")
            return await fn(self, *args, **kwargs)
        except OutOfMemoryError as ex:
            await self._handle_oom_error(ex)

    assert not inspect.isasyncgen(fn)
    assert not inspect.isgenerator(fn)

    if asyncio.iscoroutinefunction(fn):
        return _async_wrapper
    else:
        return _wrapper


class ModelActor(ModelGenerationMixin, xo.StatelessActor, CancelMixin):
    _replica_model_uid: Optional[str]
    _realtime_runtime: Optional["RealtimeRuntime"]
    _model_state: str
    _publishes_scheduler_metrics = True

    async def _target_supports_execution_handle(self, target) -> bool:
        try:
            supports = getattr(target, "supports_execution_handle", None)
            if not callable(supports):
                logger.warning("Execution handle capability probe unavailable")
                return False
            result = supports()
            if inspect.isawaitable(result):
                result = await xo.wait_for(result, timeout=1.0)
        except asyncio.TimeoutError:
            logger.warning("Execution handle capability probe timed out")
            return False
        except Exception:
            logger.warning("Execution handle capability probe failed", exc_info=True)
            return False
        if result is True:
            return True
        logger.warning("Execution handle capability was not confirmed")
        return False

    async def __pre_destroy__(self):
        await ModelActor._stop_scheduler_metrics(self)
        ModelActor._shutdown_request_priority_executor(self)
        await ModelActor._drain_realtime(self)
        await self.close_model_generations()
        for cache in self.__dict__.get("_generation_caches", {}).values():
            await asyncio.to_thread(cache.stop)
        await ModelActor._close_gpu_caches(self)
        await ModelActor._close_engine_load_reporting(self)

        if hasattr(self._model, "stop") and callable(self._model.stop):
            await asyncio.to_thread(self._model.stop)

        is_vllm = ModelActor.is_vllm_backend(self)
        if is_vllm:
            if self._transfer_ref is not None:
                try:
                    await xo.destroy_actor(self._transfer_ref)
                    del self._transfer_ref
                except Exception as e:
                    logger.debug(
                        f"Destroy transfer actor failed, address: {self.address}, error: {e}"
                    )

        # Free GPU memory on teardown for pytorch-backed models. Pytorch
        # embedding/rerank models are included here: they hold CUDA tensors
        # but define no stop()/close(), so without an explicit del +
        # empty_cache their VRAM is not released until the subpool process
        # exits. That leak leaves the GPU busy and can crash the next model's
        # subpool during CUDA init on relaunch (see issue #5156). The pytorch
        # format guard keeps the torch-free llama.cpp embedding/rerank paths
        # out of the torch-dependent branch below.
        if (
            (
                is_vllm
                or ModelActor.is_sglang_backend(self)
                or _is_backend(self._model, "llm.transformers.core", "PytorchModel")
                or _is_backend(
                    self._model,
                    "llm.transformers.multimodal.minicpmo",
                    "MiniCPMODuplexModel",
                )
            )
            and self._model.model_spec.model_format == "pytorch"
        ) or (
            (
                _is_backend(self._model, "embedding.core", "EmbeddingModel")
                or _is_backend(self._model, "rerank.core", "RerankModel")
            )
            and self._model._model_spec.model_format == "pytorch"
        ):
            with dependency_import_guard("torch"):
                import gc

                import torch  # noqa: F401

            del self._model
            gc.collect()
            empty_cache()

    async def _drain_realtime(self):
        runtime = getattr(self, "_realtime_runtime", None)
        if runtime is not None:
            self._model_state = "draining"
            streams = list(self._realtime_file_streams)
            for stream in streams:
                _queue_stream_stop(stream.finish)
                stream.cancelled.set()
            await runtime.stop()
            if streams:
                await _await_owned_task(asyncio.gather(*(s.done for s in streams)))
            # Serialized adapters retain their file-inference lease until native
            # work ends. Native async adapters instead abort tracked requests
            # in stop(), after the draining state has fenced new admission.
            if self._lock is not None:
                async with self._lock:
                    pass
            else:
                assert getattr(self._model, "realtime_native_async", False)
            self._realtime_runtime = None

    def __init__(
        self,
        supervisor_address: str,
        worker_address: str,
        model: "LLM",
        replica_model_uid: str,
        request_limits: Optional[int] = None,
        xavier_config: Optional[Dict] = None,
        n_worker: Optional[int] = 1,
        shard: Optional[int] = 0,
        driver_info: Optional[dict] = None,  # for model across workers
        model_engine: Optional[str] = None,
        model_python_executable: Optional[str] = None,
        worker_status_token: Optional[str] = None,
        replica_admission: Optional[Dict[str, Any]] = None,
        assistant_setup_id: Optional[str] = None,
    ):
        super().__init__()
        self._generation_python_executable = model_python_executable

        context_env = getattr(model, "_auto_yarn_env", None)
        if context_env:
            # Sharded launches may spawn their pool before the download resolves.
            os.environ.setdefault(context_env, "1")

        self._supervisor_address = supervisor_address
        self._worker_address = worker_address
        self._replica_model_uid = replica_model_uid
        self._assistant_setup_id = assistant_setup_id
        self._model = model
        if _is_backend(model, "llm.core", "LLM"):
            from ..model.llm import _ensure_model_metadata

            _ensure_model_metadata()
        self._model_description = self._model.model_family.to_description()
        self._request_limits = (
            float("inf") if request_limits is None else request_limits
        )
        self._pending_requests: asyncio.Queue = asyncio.Queue()
        self._handle_pending_requests_task = None
        self._lock = (
            None if getattr(self._model, "allow_batch", False) else asyncio.locks.Lock()
        )
        self._worker_ref = None
        self._worker_generation = 0
        self._worker_status_token = worker_status_token
        self._progress_tracker_ref = None
        self._serve_count = 0
        if replica_admission is not None:
            from ..model.batch import BatchMixin

            # Each registered adapter must opt in, including subclasses of supported engines.
            mode = vars(type(model)).get("replica_autoscaling")
            engine = model_engine or type(model).__name__
            self._replica_autoscaling_error = (
                f"Model engine {engine} does not support replica autoscaling"
            )
            if mode == "native":
                if not all(
                    callable(getattr(model, method, None))
                    for method in ("enable_engine_load_reporting", "get_engine_load")
                ):
                    raise ValueError(
                        f"{self._replica_autoscaling_error}: incomplete engine load reporting"
                    )
                self._engine_load_reporter = cast(EngineLoadReporter, model)
            elif mode == "serialized" and not isinstance(model, BatchMixin):
                validate = getattr(model, "validate_serialized_replica_admission", None)
                if validate is not None:
                    validate()
                    # An engine may disable batching while validating replica
                    # admission; make sure requests are still serialized.
                    self._ensure_serialization_lock()
                elif self._lock is None:
                    raise ValueError(self._replica_autoscaling_error)
            elif mode != "batch" or not isinstance(model, BatchMixin):
                raise ValueError(self._replica_autoscaling_error)
            self._replica_concurrency = min(
                self._request_limits, replica_admission["concurrency_per_replica"]
            )
            model_type = self._model_description.get("model_type")
            native_decision = mode == "native" and model_type == "decision"
            if (
                mode == "serialized"
                or native_decision
                or (
                    mode == "native"
                    and self._lock is not None
                    and model_type == "rerank"
                )
            ):
                slots = 1
                if native_decision and self._lock is None:
                    # Leave the default executor available for load probes even
                    # when every admitted HTTP request is waiting for a reply.
                    slots = self._replica_concurrency
                    self._decision_executor = ThreadPoolExecutor(max_workers=slots)
                # Keep waiters movable until a local slot or native engine is available.
                self._serialized_replica_admission = SerializedReplicaAdmission(
                    replica_admission["queue_capacity"],
                    replica_admission["queue_timeout_ms"] / 1000,
                    slots=slots,
                )
            if isinstance(model, BatchMixin):
                self._replica_batch = model
                model.enable_batch_redistribution(
                    replica_admission["queue_capacity"],
                    replica_admission["queue_timeout_ms"] / 1000,
                )
        self._routing_timings = inference_diagnostics.RoutingTimings()
        limit_prefill = getattr(model, "limit_prefill_capacity", None)
        if callable(limit_prefill):
            capacity = getattr(self, "_replica_concurrency", self._request_limits)
            if capacity != float("inf"):
                limit_prefill(int(capacity))
        self._chat_reservations: Dict[str, asyncio.TimerHandle] = {}
        self._chat_preflight_reservations: set[str] = set()
        self._realtime_runtime = None
        self._realtime_file_streams: Set[_RealtimeFileStream] = set()
        self._realtime_start_lock = asyncio.Lock()
        model_type = self._model_description.get("model_type", "unknown")
        if model_type == "video":
            engine_label = model_engine or ""
            format_label = ""
        elif model_type in ("audio", "image", "3d", "world"):
            engine_label = model_engine or ""
            format_label = ""
        else:
            engine_label = model_engine or "unknown"
            format_label = self._model_description.get("model_format", "unknown")
        _base_uid, _rep_id = parse_replica_model_uid(self._replica_model_uid or "")
        self._metrics_labels = {
            "model_type": model_type,
            "model_uid": _base_uid,
            "replica_index": str(_rep_id),
            "model_name": self._model_description.get("model_name", "unknown"),
            "engine": engine_label,
            "worker_address": self._worker_address,
            "format": format_label,
            "quantization": self._model_description.get("quantization", "none"),
            "gpu_index": ",".join(
                str(a) for a in (self._model_description.get("accelerators") or [])
            ),
        }
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._native_stream_next: Dict[str, asyncio.Task] = {}
        self._model_state = "registering"
        # model across workers
        self._n_worker = n_worker
        self._shard = shard
        self._driver_info = driver_info

        if self.is_vllm_backend():
            self._xavier_config = xavier_config
            cast("VLLMBackend", self._model).set_xavier_config(xavier_config)
            gate = getattr(self._model, "_prefill", None)
            if gate is not None and _rep_id >= 0 and supervisor_address:
                from ..model.llm.large_prefill import LargePrefillClient

                gate._large_prefill = LargePrefillClient.for_replica(
                    supervisor_address, replica_model_uid
                )
            self._transfer_ref = None
        elif xavier_config and self.is_sglang_backend():
            from ..model.llm.sglang.core import SGLANGModel

            cast(SGLANGModel, self._model).set_xavier_config(xavier_config)
        elif xavier_config and _is_backend(
            self._model, "llm.trt_llm.core", "TRTLLMModel"
        ):
            from ..model.llm.trt_llm.core import TRTLLMModel

            cast(TRTLLMModel, self._model).set_xavier_config(xavier_config)
        elif xavier_config and _is_backend(self._model, "llm.mlx.core", "MLXModel"):
            from ..model.llm.mlx.core import MLXModel

            cast(MLXModel, self._model).set_xavier_config(xavier_config)

        if "_engine_load_reporter" in self.__dict__:
            self._engine_load_reporter.enable_engine_load_reporting()

    async def __post_create__(self):
        self._loop = asyncio.get_running_loop()

        logger.debug("Starting ModelActor at %s, uid: %s", self.address, self.uid)

        self._handle_pending_requests_task = asyncio.create_task(
            self._handle_pending_requests()
        )
        if self._publishes_scheduler_metrics and (
            callable(getattr(self._model, "scheduler_metrics", None))
            or self.get_prefill_metrics() is not None
        ):
            self._scheduler_metrics_task = asyncio.create_task(
                self._report_scheduler_metrics()
            )

        # Report static request limit gauge
        limit_val = self._request_limits if self._request_limits != float("inf") else -1
        await self.record_metrics(
            "model_request_limit_gauge",
            "set",
            {"labels": self._metrics_labels, "value": limit_val},
        )

    def get_pid(self) -> int:
        import os

        return os.getpid()

    def _require_ready(self):
        """Guard for all inference methods: reject if not in ready state."""
        if self._model_state != "ready":
            if self._model_state in ("registering", "loading", "reloading"):
                raise ModelNotReadyError(
                    f"Model is {self._model_state}, not ready for inference"
                )
            raise RuntimeError(f"Model is in {self._model_state} state")

    def __repr__(self) -> str:
        return f"ModelActor({self._replica_model_uid})"

    def __getattr__(self, attr: str):
        return getattr(self._model, attr)

    def _get_request_stream(self, generator_uid: str):
        for stream in tuple(self.__dict__.get("_request_streams", {}).values()):
            if stream.stream is self._generators.get(generator_uid):
                return stream
        return None

    def _stop_stream_metrics(
        self, generator_uid: str, end_time: Optional[float] = None
    ):
        """Record when the reader gives up a stream."""
        finish = self.__dict__.get("_stream_finishes", {}).get(generator_uid)
        if finish is not None:
            finish(False, time.monotonic() if end_time is None else end_time)

    async def _advance_async_stream(
        self,
        generator_uid: str,
        generator: AsyncGeneratorType,
        stream: Optional[_RequestStream],
    ) -> Any:
        # Check inside the read task, with no scheduling gap before anext.
        # An explicit abort may have started aclose while this read was queued.
        if stream is not None and stream.cancelled and generator.ag_running:
            await stream.done.wait()
        try:
            return await anext(generator)
        except StopAsyncIteration:
            await self.__xoscar_destroy_generator__(generator_uid)
            raise Exception("StopIteration") from None
        except Exception as exc:
            if not isinstance(exc, PrefillRedirect):
                logger.exception("Failed to read generator %s", generator_uid)
            await self.__xoscar_destroy_generator__(generator_uid)
            raise

    async def __xoscar_next__(self, generator_uid: str):
        stream = self._get_request_stream(generator_uid)
        generator = self._generators.get(generator_uid)
        on_cancel = functools.partial(self._stop_stream_metrics, generator_uid)
        if (
            not getattr(self._model, "realtime_native_async", False)
            and self.__dict__.get("_request_priority_scheduler") is None
            and stream is None
        ):
            if inspect.isasyncgen(generator):
                # Bind the read before a concurrent destroy can drop the UID.
                return await _StreamRead(
                    self._advance_async_stream(generator_uid, generator, stream),
                    on_cancel,
                )
            try:
                return await super().__xoscar_next__(generator_uid)
            except asyncio.CancelledError:
                self._stop_stream_metrics(generator_uid)
                raise
        if generator_uid in self._native_stream_next:
            raise RuntimeError("Concurrent reads of one model stream")

        sync = stream is not None and inspect.isgenerator(stream.stream)
        if stream is not None and inspect.isasyncgen(generator):
            advance = self._advance_async_stream(generator_uid, generator, stream)
        else:
            advance = super().__xoscar_next__(generator_uid)
        task = asyncio.create_task(advance) if sync else _StreamRead(advance, on_cancel)
        self._native_stream_next[generator_uid] = task
        try:
            if sync:
                # This waiter is already queued in order with thread results.
                try:
                    return await _await_owned_task(task, on_cancel=on_cancel)
                except asyncio.CancelledError:
                    await _await_owned_task(
                        asyncio.create_task(asyncio.to_thread(stream.stream.close))
                    )
                    raise
            return await task
        finally:
            self._native_stream_next.pop(generator_uid, None)

    async def __xoscar_destroy_generator__(self, generator_uid: str):
        # A concurrent destroy may already be awaiting native close.
        if generator_uid not in self._generators:
            return
        _queue_stream_stop(self.__dict__.get("_stream_finishes", {}).get(generator_uid))
        stream = self._get_request_stream(generator_uid)
        if (
            not getattr(self._model, "realtime_native_async", False)
            and self.__dict__.get("_request_priority_scheduler") is None
            and stream is None
        ):
            return await super().__xoscar_destroy_generator__(generator_uid)
        caller = asyncio.current_task()

        async def close():
            if stream is not None:
                stream.cancelled = True
            pending = self._native_stream_next.get(generator_uid)
            if pending is not None and pending is not caller:
                if stream is None or inspect.isasyncgen(stream.stream):
                    pending.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await pending
            generator = self._generators.pop(generator_uid, None)
            if generator is None:
                return
            try:
                if inspect.isasyncgen(generator):
                    if stream is not None and stream.aborting and generator.ag_running:
                        await stream.done.wait()
                    else:
                        await generator.aclose()
                elif stream is not None and inspect.isgenerator(generator):
                    await asyncio.to_thread(generator.close)
            finally:
                await self._complete_kv_stream(generator_uid)

        await _await_owned_task(asyncio.create_task(close()))

    @rpc_context
    async def decrease_serve_count(self, kv_lease: Optional[str] = None):
        # KV slots are settled at native close. A delayed REST cleanup, with
        # or without a UID, must never consume another stream's capacity.
        if kv_lease is not None:
            self.__dict__.get("_kv_aborted_streams", {}).pop(kv_lease, None)
            return
        if "_kv_stream_leases" in self.__dict__:
            return
        # API stream cleanup can arrive while a cancelled next() is still
        # executing. Do not release its request-limit slot before native drain.
        # This legacy RPC has no request ID, so conservatively join live leases.
        streams = list(self.__dict__.get("_realtime_file_streams", ()))
        if streams:
            await _await_owned_task(asyncio.gather(*(s.done for s in streams)))
        self._serve_count = max(0, self._serve_count - 1)
        if "_replica_idle_since" in self.__dict__:
            self._replica_idle_since = time.monotonic()
        await self._record_serve_count()

    @no_type_check
    async def start_transfer_for_vllm(self, rank_addresses: List[str]):
        from ..model.llm.vllm.core import VLLMModel
        from ..model.llm.vllm.xavier.transfer import TransferActor

        assert isinstance(self._model, VLLMModel)
        rank = self._xavier_config.get("rank")  # type: ignore
        self._transfer_ref = await xo.create_actor(
            TransferActor,
            address=self.address,
            uid=f"{TransferActor.default_uid()}-{rank}",
            rank=rank,
            world_size=self._xavier_config.get("world_size"),  # type: ignore
            rank_address=self._xavier_config.get("rank_address"),  # type: ignore
            store_address=self._xavier_config.get("store_address"),  # type: ignore
            store_port=self._xavier_config.get("store_port"),  # type: ignore
            world_addresses=rank_addresses,
            cache_backend=self._xavier_config.get("cache_backend"),
            # Replicas whose snapshots live in CPU memory keep many objects
            # alive; freeze what initialization created. TP replicas use CPU
            # snapshots even with a GPU budget, which only adds GPU copies.
            freeze_initialization_gc=(
                self._model._is_vllm_v1()
                and (
                    self._xavier_config.get("gpu_cache_bytes") is None
                    or int(
                        (getattr(self._model, "_model_config", None) or {}).get(
                            "tensor_parallel_size"
                        )
                        or 1
                    )
                    > 1
                )
            ),
        )
        await self._model.init_xavier()
        logger.debug(
            f"Init transfer actor: {self._transfer_ref.address}, rank: {rank} done for vllm."  # type: ignore
        )

    async def fence_peer_cache_leases(
        self, seconds: float, owner: Optional[str] = None
    ) -> int:
        """Stop peer replicas from leasing this replica's KV cache.

        Returns how many leases peers still hold on it. A fence installed by
        ``owner`` expires after ``seconds``; ``seconds <= 0`` lifts it only if
        ``owner`` still owns it. Replicas without a shared KV cache hold no
        peer leases.
        """
        transfer = getattr(self, "_transfer_ref", None)
        if transfer is None:
            return 0
        return await transfer.fence_peer_leases_v1(seconds, owner)

    async def _record_completion_metrics(
        self, duration, completion_tokens, prompt_tokens
    ):
        coros = []
        if completion_tokens > 0:
            coros.append(
                self.record_metrics(
                    "output_tokens_total_counter",
                    "add",
                    {
                        "labels": self._metrics_labels,
                        "value": completion_tokens,
                    },
                )
            )
        if prompt_tokens > 0:
            coros.append(
                self.record_metrics(
                    "input_tokens_total_counter",
                    "add",
                    {"labels": self._metrics_labels, "value": prompt_tokens},
                )
            )
        if completion_tokens > 0:
            coros.append(
                self.record_metrics(
                    "generate_tokens_total",
                    "add",
                    {
                        "labels": self._metrics_labels,
                        "value": completion_tokens,
                    },
                )
            )
        await asyncio.gather(*coros)

    def get_worker_binding(self):
        binding = {"protocol": 1, "address": self._worker_address}
        if self.__dict__.get("_serving_generation") is not None or self.__dict__.get(
            "_retiring_generations"
        ):
            binding["generation_routing"] = 1
        return binding

    def rebind_worker(self, expected_address: str, address: str, generation: int):
        """Replace the control-plane binding without touching the model runtime."""
        current = self._worker_generation
        if generation >= current and self._worker_address == address:
            # A process recovered by the new owner is already bound here.
            if generation != current:
                self._worker_ref = None
            self._worker_generation = generation
            return True
        if self._worker_address != expected_address or generation <= current:
            raise RuntimeError("Stale model worker binding")
        self._worker_address = address
        self._worker_generation = generation
        self._worker_ref = None
        self._metrics_labels["worker_address"] = address
        return True

    async def _get_worker_ref(self) -> xo.ActorRefType["WorkerActor"]:
        from .worker import WorkerActor

        while self._worker_ref is None:
            address = self._worker_address
            generation = self._worker_generation
            ref = await xo.actor_ref(address=address, uid=WorkerActor.default_uid())
            if address != self._worker_address or generation != self._worker_generation:
                continue
            self._worker_ref = ref
        return self._worker_ref

    async def _get_progress_tracker_ref(
        self,
    ) -> xo.ActorRefType["ProgressTrackerActor"]:
        from .progress_tracker import ProgressTrackerActor

        if self._progress_tracker_ref is None:
            self._progress_tracker_ref = await xo.actor_ref(
                address=self._supervisor_address, uid=ProgressTrackerActor.default_uid()
            )
        return self._progress_tracker_ref

    async def _get_progressor(self, request_id: Optional[str]):
        from .progress_tracker import Progressor

        progressor = Progressor(
            request_id,
            await self._get_progress_tracker_ref(),
            asyncio.get_running_loop(),
        )
        await progressor.start()
        return progressor

    def is_vllm_backend(self) -> bool:
        return _is_backend(self._model, "llm.vllm.core", "VLLMModel")

    def is_transformers_batching_enabled(self) -> bool:
        return bool(getattr(self._model, "_batch_scheduler", None))

    def is_sglang_backend(self) -> bool:
        return _is_backend(self._model, "llm.sglang.core", "SGLANGModel")

    def check_lora_name(self, lora_name: str) -> None:
        """Let the API reject an unknown LoRA before it queues the request."""
        check = getattr(self._model, "check_lora_name", None)
        if check is not None:
            check(lora_name)

    def get_limit_mm_per_prompt(self) -> Optional[Dict[str, int]]:
        from ..model.llm.vllm.core import VLLMModel

        if not isinstance(self._model, VLLMModel):
            return None
        return self._model.get_limit_mm_per_prompt()

    def get_explicit_limit_mm_per_prompt(self) -> Optional[Dict[str, int]]:
        from ..model.llm.vllm.core import VLLMModel

        if not isinstance(self._model, VLLMModel):
            return None
        return self._model.get_explicit_limit_mm_per_prompt()

    @request_limit(keep_chat_reservation=True)
    @log_async(logger=logger)
    async def preflight_multimodal_request(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ) -> Union[Dict[str, Any], bytes]:
        from ..model.llm.vllm.core import VLLMModel

        self._require_ready()
        try:
            if not isinstance(self._model, VLLMModel):
                raise NotImplementedError(
                    "Multimodal request preflight is only available for vLLM models"
                )
            capture: Optional[dict] = {} if inference_diagnostics.MM_SHADOW else None
            ctx = inference_diagnostics.mm_preflight.set(capture)
            try:
                return await self._call_wrapper_json(
                    self._model.async_preflight_multimodal_request,
                    messages,
                    generate_config,
                )
            finally:
                inference_diagnostics.mm_preflight.reset(ctx)
        except InvalidModelRequestError:
            # This Xinference exception already carries a client-safe message.
            raise
        except Exception as exc:
            return self._safe_model_operation_error(exc, "multimodal_preflight")

    def get_sglang_pd_bootstrap(self) -> dict:
        from ..model.llm.sglang.core import SGLANGModel

        if not isinstance(self._model, SGLANGModel):
            raise ValueError("SGLang P/D bootstrap requires a SGLang replica")
        return self._model.get_pd_bootstrap()

    @rpc_context
    async def release_trt_pd_request(self, request_id: str) -> None:
        from ..model.llm.trt_llm.core import TRTLLMModel

        if not isinstance(self._model, TRTLLMModel):
            raise ValueError("TRT-LLM P/D release requires a TRT-LLM replica")
        await self._model.release_pd_request(request_id)

    def _ensure_serialization_lock(self) -> None:
        """Create the request lock if the engine decided it cannot batch.

        Some engines (for example image diffusion models) only discover whether
        batching is possible while loading the model or during replica
        admission validation.  The actor lock is created optimistically from
        ``allow_batch`` in ``__init__``, so re-check once the engine state is
        final.
        """
        if self._lock is None and not getattr(self._model, "allow_batch", False):
            self._lock = asyncio.locks.Lock()

    def needs_weight_cache_owner(self) -> bool:
        # Resolve with the engine packages and devices of this model pool.
        model = self._get_weight_cached_model()
        model._resolve_weight_cache()
        return model._enable_weight_cache

    async def load(self, weight_owner=None, cache_directory=None):
        self._model_state = "loading"
        if weight_owner is not None:
            from ..model.llm.weight_cache import BorrowedWeightCache

            self._weight_owner = weight_owner
            loop = asyncio.get_running_loop()

            async def acquire(engine, model_path, config):
                if cache_directory is not None:
                    return await weight_owner.borrow(
                        cache_directory, engine, model_path
                    )
                return await weight_owner.prepare(
                    engine, model_path, config, sys.executable, dict(os.environ)
                )

            def borrow(engine, model_path, config):
                # load() runs in a thread. Xoscar RPCs belong to the pool loop.
                future = asyncio.run_coroutine_threadsafe(
                    acquire(engine, model_path, config), loop
                )
                return BorrowedWeightCache(future.result())

            self._model._borrow_weights = borrow
        try:
            # Change process title for model
            import setproctitle

            setproctitle.setproctitle(f"Model: {self._replica_model_uid}")
        except ImportError:
            pass
        # Engines take launch options out of these dicts while they load.
        options = {
            name: dict(value)
            for name in ("_kwargs", "_pytorch_model_config", "_llamacpp_model_config")
            if isinstance(value := getattr(self._model, name, None), dict)
        }
        i = 0
        while True:
            i += 1
            try:
                if hasattr(self._model, "set_loop"):
                    self._model.set_loop(asyncio.get_running_loop())
                await asyncio.to_thread(self._load_with_redirect)
                if hasattr(self._model, "driver_info"):
                    self._driver_info = self._model.driver_info
                break
            except Exception as e:
                if (
                    i < XINFERENCE_LAUNCH_MODEL_RETRY
                    and str(e).find("busy or unavailable") >= 0
                ):
                    await asyncio.sleep(5)
                    logger.warning(
                        "Retry to load model %s: %d times", self._replica_model_uid, i
                    )
                    for name, value in options.items():
                        setattr(self._model, name, dict(value))
                    continue
                raise
        # Batching capability is only known after the engine has loaded.
        self._ensure_serialization_lock()
        logger.info(f"{self} loaded")
        if weight_owner is not None:
            cache = self._model._weight_cache
            if cache is None:
                raise RuntimeError("The model did not attach its managed weight cache")
            return str(cache.directory)

    def _load_with_redirect(self):
        from ..deploy.utils import redirect_streams_to_logger

        with redirect_streams_to_logger():
            self._model.load()

    async def wait_for_load(self) -> bool:
        if hasattr(self._model, "wait_for_load"):
            await asyncio.to_thread(self._model.wait_for_load)
        if self.__dict__.get("_replica_concurrency") is not None:
            if "_engine_load_reporter" in self.__dict__:
                try:
                    load = await asyncio.wait_for(self._read_engine_load(), timeout=1)
                except asyncio.TimeoutError:
                    load = None
                if load is None:
                    raise ValueError(
                        f"{self._replica_autoscaling_error}: engine load is unavailable or invalid"
                    )
            if (
                "_serialized_replica_admission" not in self.__dict__
                and not self._has_redistributable_batch()
            ):
                if "_engine_load_reporter" not in self.__dict__:
                    raise ValueError(
                        f"{self._replica_autoscaling_error}: shared batch queue is inactive"
                    )
                self._request_limits = self._replica_concurrency
            self._replica_idle_since = time.monotonic()
        await self._start_realtime_runtime()
        self._model_state = "ready"
        try:
            return await self.supports_decision()
        except Exception:
            logger.warning(
                "Failed to check decision support for %s", self, exc_info=True
            )
            return False

    async def _start_realtime_runtime(self):
        async with self._realtime_start_lock:
            await self._start_realtime_runtime_unlocked()

    async def _start_realtime_runtime_unlocked(self):
        if self._realtime_runtime is not None:
            return
        capabilities = getattr(self._model, "get_realtime_capabilities", None)
        if capabilities is None or not capabilities().get("tasks"):
            return
        if self._lock is None and not getattr(
            self._model, "realtime_native_async", False
        ):
            raise ValueError("Realtime adapters require serialized inference")
        from urllib.parse import urlsplit

        from .realtime.protocol import RealtimeLimits
        from .realtime.runtime import RealtimeRuntime

        base_uid, _ = parse_replica_model_uid(self._replica_model_uid or "")
        max_sessions = int(
            os.environ.get(
                "XINFERENCE_REALTIME_MAX_SESSIONS",
                str(getattr(self._model, "realtime_max_sessions", 1)),
            )
        )
        if not 1 <= max_sessions <= 128:
            raise ValueError("XINFERENCE_REALTIME_MAX_SESSIONS must be in [1, 128]")
        runtime = RealtimeRuntime(
            self._model,
            base_uid,
            self._replica_model_uid or "",
            limits=RealtimeLimits(max_sessions=max_sessions),
            inference_lock=self._lock,
            admission=lambda: self._model_state == "ready"
            and not self.__dict__.get("_replica_draining")
            and _has_request_capacity(self),
            on_session_finished=(
                self._mark_replica_activity
                if self.__dict__.get("_replica_concurrency") is not None
                else None
            ),
        )
        worker_host = urlsplit(
            self._worker_address
            if "://" in self._worker_address
            else "tcp://" + self._worker_address
        ).hostname
        host = os.environ.get(
            "XINFERENCE_REALTIME_BIND_HOST", worker_host or "127.0.0.1"
        )
        advertised = os.environ.get(
            "XINFERENCE_REALTIME_ADVERTISE_HOST", worker_host or host
        )
        if advertised in ("0.0.0.0", "::"):
            raise ValueError("Configure a routable XINFERENCE_REALTIME_ADVERTISE_HOST")
        await runtime.start(host, advertised)
        self._realtime_runtime = runtime

    def get_realtime_endpoint(self, subject: str, task: str) -> Dict[str, Any]:
        """Connect-time discovery only; never append/poll media over Actor RPC."""
        self._require_ready()
        from .realtime.protocol import RealtimeError

        if self.__dict__.get("_replica_draining"):
            raise RealtimeError("endpoint_unavailable", "Model replica is draining")
        if self._realtime_runtime is None:
            raise RealtimeError(
                "unsupported_task", "Model has no realtime input adapter"
            )
        return self._realtime_runtime.issue_ticket(
            subject,
            task,
            # Reserve before returning to the supervisor. Concurrent handshakes
            # must see each other even on a fixed pool of duplex replicas.
            reserve=task == "full_duplex"
            or self.__dict__.get("_replica_concurrency") is not None,
        )

    def release_realtime_ticket(self, ticket: str) -> bool:
        runtime = self._realtime_runtime
        return runtime is not None and runtime.release_ticket(ticket)

    async def get_runtime_context_length(self) -> Optional[int]:
        """Read the serving generation, without inferring from registry metadata."""
        from ..model.llm.core import LLM

        self._require_ready()
        if not isinstance(self._model, LLM):
            return None
        return await asyncio.to_thread(self._model.get_runtime_context_length)

    async def get_assistant_runtime_context_length(self) -> Optional[int]:
        """Report the live limit from an actor that enforces it in assistant chat."""
        return await self.get_runtime_context_length()

    def get_audio_capabilities(self) -> Dict[str, Any]:
        """Describe the loaded adapter, rather than inferring from its UID."""
        self._require_ready()
        result: Dict[str, Any] = {}
        realtime: Dict[str, Any] = getattr(
            self._model, "get_realtime_capabilities", lambda: {}
        )()
        transcription = realtime.get("tasks", {}).get("audio.transcription")
        if transcription:
            result["asr"] = {"streaming": True, **transcription}
        speech: Dict[str, Any] = getattr(
            self._model, "get_speech_capabilities", lambda: {}
        )()
        if speech:
            result["tts"] = speech
        return result

    def get_realtime_status(self) -> Dict[str, Any]:
        """Low-frequency control-plane observation, not result polling."""
        runtime = self._realtime_runtime
        if runtime is None:
            return {"readiness": False, "active_sessions": 0}
        return {
            "readiness": bool(runtime.endpoint) and not runtime.draining,
            "runtime_generation": runtime.generation,
            "active_sessions": runtime.active_count,
            "completed_sessions": runtime.completed_count,
            "failed_sessions": runtime.failed_count,
            "input_queue_peak": runtime.input_queue_peak,
        }

    def _get_weight_cached_model(self) -> "WeightCachedModel":
        from ..model.llm.weight_cache import WeightCachedModel

        if not isinstance(self._model, WeightCachedModel):
            raise ValueError("Reload with retained weights requires vLLM or SGLang")
        return self._model

    def get_reload_config(self) -> Dict[str, Any]:
        import sys
        from importlib.metadata import PackageNotFoundError, version

        model = self._get_weight_cached_model()
        config = model.get_reload_config()
        if config.get("kv_cache_handoff") and getattr(model, "_kv_generation", None):
            config["kv_handoff_protocol"] = self.kv_protocol_for(config["engine"])
        config["python_executable"] = sys.executable
        config["supports_reload_operation_id"] = True
        try:
            config["engine_version"] = version(config["engine"])
        except PackageNotFoundError:
            config["engine_version"] = None
        return config

    async def validate_reload(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        self._require_ready()
        config = await asyncio.to_thread(
            self._get_weight_cached_model().validate_reload, model_config
        )
        return {key: config[key] for key in model_config}

    def get_reload_status(self) -> Dict[str, Any]:
        return dict(getattr(self, "_reload_status", {}))

    async def reload(
        self,
        model_config: Dict[str, Any],
        drain_timeout: float,
        operation_id: Optional[str] = None,
    ) -> bool:
        from ..model.llm.weight_cache import ModelReloadError

        await self.validate_reload(model_config)
        model = self._get_weight_cached_model()
        self._model_state = "reloading"
        self._reload_admission = asyncio.Event()
        self._reload_status = {
            "status": "reloading",
            "stage": "draining",
            "started_at": time.time(),
            "operation_id": operation_id,
        }
        try:
            deadline = time.monotonic() + drain_timeout
            control = self.__dict__.get("_engine_control_lock")
            while (
                self._serve_count
                or self.__dict__.get("_kv_releasing")
                or (control is not None and control.locked())
            ):
                if time.monotonic() >= deadline:
                    raise ModelReloadError(
                        "Timed out draining requests; the original engine is still running",
                        restored=True,
                    )
                await asyncio.sleep(0.05)
            await asyncio.to_thread(
                model.reload,
                model_config,
                lambda stage: self._reload_status.update(stage=stage),
            )
        except ModelReloadError as exc:
            self._model_state = "ready" if exc.restored else "error"
            self._reload_status.update(
                status="error", stage="error", restored=exc.restored, error=str(exc)
            )
            raise
        except Exception as exc:
            # Validation inside reload happens before engine teardown.
            self._model_state = "ready"
            self._reload_status.update(
                status="error", stage="error", restored=True, error=str(exc)
            )
            raise
        else:
            self._model_state = "ready"
            self._reload_status.update(status="ready", stage="ready")
            return not model._is_hot_patch(model_config)
        finally:
            self._reload_admission.set()

    def need_create_pools(self):
        return getattr(self._model, "need_create_pools", False)

    def set_pool_addresses(self, pool_addresses: List[str]):
        if hasattr(self._model, "set_pool_addresses"):
            self._model.set_pool_addresses(pool_addresses)

    def get_pool_addresses(self) -> Optional[List[str]]:
        if hasattr(self._model, "get_pool_addresses"):
            return self._model.get_pool_addresses()
        return None

    def set_worker_addresses(self, shard: int, worker_addresses: List[str]):
        if hasattr(self._model, "set_worker_addresses"):
            self._model.set_worker_addresses(shard, worker_addresses)

    def model_uid(self):
        return (
            self._model.model_uid
            if hasattr(self._model, "model_uid")
            else (
                self._model._model_uid
                if hasattr(self._model, "_model_uid")
                else None  # return None for UT
            )
        )

    def get_driver_info(self):
        # driver info is used for model across workers,
        # the driver model actor(always the first worker)
        # will hold driver information includes dist store etc.
        return self._driver_info

    async def _close_gpu_caches(self):
        config = getattr(self, "_xavier_config", None)
        if config is None or (
            config.get("gpu_cache_bytes") is None
            and not (config.get("rank_address") or "").startswith("nixl://")
        ):
            return
        from ..model.llm.vllm.core import VLLMModel as LLMVLLMModel

        if isinstance(self._model, LLMVLLMModel) and self._transfer_ref is not None:
            # Release imported CUDA IPC handles while EngineCore still owns the
            # allocations, after any in-flight transfer has completed.
            try:
                await self._transfer_ref.close_gpu_caches_v1()
            except Exception:
                logger.warning(
                    "Failed to close Xavier GPU caches; continuing model cleanup",
                    exc_info=True,
                )

    def _shutdown_request_priority_executor(self):
        scheduler = self.__dict__.get("_request_priority_scheduler")
        if scheduler is not None:
            scheduler.close()
            if not scheduler.idle:
                # Active streams still need this executor for native close/join.
                return
        executor = self.__dict__.pop("_request_priority_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)

    def _run_priority_sync(self, fn, *args, **kwargs) -> asyncio.Future:
        executor = self.__dict__.get("_request_priority_executor")
        if executor is None:
            executor = self._request_priority_executor = ThreadPoolExecutor(
                max_workers=self._model.get_request_priority_capacity()
            )
        call = functools.partial(copy_context().run, fn, *args, **kwargs)
        return asyncio.get_running_loop().run_in_executor(executor, call)

    def _release_request_priority(self, scheduler, capacity):
        scheduler.release(capacity)
        if scheduler.closed:
            ModelActor._shutdown_request_priority_executor(self)

    async def stop(self):
        self._model_state = "stopping"
        ModelActor._shutdown_request_priority_executor(self)
        # WorkerActor calls stop() before destroy_actor(), so teardown alone is
        # too late to protect resources released by the model's stop()/close().
        await ModelActor._drain_realtime(self)
        self._model_state = "stopping"
        await self.close_model_generations()
        await ModelActor._close_gpu_caches(self)
        await ModelActor._close_engine_load_reporting(self)
        if hasattr(self._model, "stop"):
            await asyncio.to_thread(self._model.stop)
        elif hasattr(self._model, "close"):
            await asyncio.to_thread(self._model.close)

    async def _handle_oom_error(self, ex):
        # Reentrancy gate: on the sync batch path the OOM-triggering worker
        # thread does not await this coroutine, so before os._exit(1) actually
        # lands it can raise OOM again and concurrently schedule this handler.
        # Only let the first invocation through to avoid re-entering stop()/del.
        if getattr(self, "_oom_handling", False):
            return
        self._oom_handling = True

        error_message = (
            f"Model actor is out of memory, model id: {self.model_uid()}, error: {ex}"
        )
        logger.exception(error_message)

        async def _report_oom_status():
            worker_ref = await self._get_worker_ref()
            token = self.__dict__.get("_worker_status_token")
            if token is None:
                await worker_ref.update_model_status(
                    self._replica_model_uid, last_error=error_message
                )
            else:
                await worker_ref.report_model_oom(
                    self._replica_model_uid, token, error_message
                )

        try:
            await xo.wait_for(_report_oom_status(), timeout=5)
        except Exception:
            logger.warning("Failed to report OOM status before exit", exc_info=True)

        # Best-effort cleanup. At an OOM site this mostly cannot reclaim already
        # reserved GPU fragments; failures are fine because os._exit(1) below is
        # the real backstop. stop() timeout is 5s (not 30s): keep the exit delay
        # bounded so xoscar's detection and recovery are not slowed down.
        try:
            await asyncio.wait_for(self.stop(), timeout=5)
        except Exception:
            logger.warning(
                "Model stop() failed/timeout during OOM cleanup", exc_info=True
            )
        try:
            del self._model
        except AttributeError:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        # Critical fix: must use os._exit(1), NOT sys.exit(1).
        # sys.exit(1) only raises SystemExit, which xoscar's
        # _ErrorProcessor.__exit__ (backends/pool.py) swallows with an
        # unconditional `return True`. The process then stays alive, its
        # returncode stays None, monitor_sub_pools keeps treating it as alive,
        # and recover_sub_pool never fires. os._exit goes straight to the
        # syscall so xoscar can detect the returncode change and rebuild the
        # sub pool.
        logger.error(
            "Exiting model subprocess via os._exit(1) to trigger pool recovery"
        )
        os._exit(1)

    def _to_generator(
        self,
        output_type: str,
        gen: Any,
        close_on_exit: bool = False,
        diagnostics: Optional[inference_diagnostics.ChatDiagnostics] = None,
    ):
        start_time = time.time()
        time_to_first_token = None
        final_usage = None
        try:
            if close_on_exit:
                yield None  # Enter ownership before returning the stream.
            if XINFERENCE_TEST_OUT_OF_MEMORY_ERROR:
                raise OutOfMemoryError("Test Out of Memory Error")
            for v in gen:
                if diagnostics is not None:
                    diagnostics.observe(v, stream=True)
                if time_to_first_token is None:
                    time_to_first_token = (time.time() - start_time) * 1000
                if output_type == "json":
                    final_usage = v.get("usage", None)
                yield _encode_stream_chunk(output_type, v)
            if diagnostics is not None:
                diagnostics.finish()
        except OutOfMemoryError as ex:
            assert self._loop is not None
            asyncio.run_coroutine_threadsafe(
                self._handle_oom_error(ex), loop=self._loop
            )
        finally:
            if close_on_exit:
                gen.close()
            if self._loop is not None and time_to_first_token is not None:
                coro = self.record_metrics(
                    "time_to_first_token_seconds",
                    "observe",
                    {
                        "labels": {**self._metrics_labels, "stream": "true"},
                        "value": time_to_first_token / 1000,
                    },
                )
                asyncio.run_coroutine_threadsafe(coro, loop=self._loop)
            if self._loop is not None and final_usage is not None:
                coro = self._record_completion_metrics(
                    time.time() - start_time,
                    completion_tokens=final_usage["completion_tokens"],
                    prompt_tokens=final_usage["prompt_tokens"],
                )
                asyncio.run_coroutine_threadsafe(coro, loop=self._loop)

    async def _to_async_gen(
        self,
        output_type: str,
        gen: Any,
        close_on_exit: bool = False,
        diagnostics: Optional[inference_diagnostics.ChatDiagnostics] = None,
    ):
        start_time = time.time()
        time_to_first_token = None
        final_usage = None
        try:
            if close_on_exit:
                yield None  # Enter ownership before returning the stream.
            if XINFERENCE_TEST_OUT_OF_MEMORY_ERROR:
                raise OutOfMemoryError("Test Out of Memory Error")
            async for v in gen:
                if diagnostics is not None:
                    diagnostics.observe(v, stream=True)
                if time_to_first_token is None:
                    time_to_first_token = (time.time() - start_time) * 1000
                final_usage = v.get("usage", None) if isinstance(v, dict) else None
                yield await asyncio.to_thread(_encode_stream_chunk, output_type, v)
            if diagnostics is not None:
                diagnostics.finish()
        except OutOfMemoryError as ex:
            if diagnostics is not None:
                diagnostics.interrupted(ex)
            await self._handle_oom_error(ex)
        except BaseException as exc:
            if diagnostics is not None:
                diagnostics.interrupted(exc)
            raise
        finally:
            if close_on_exit or getattr(self._model, "realtime_native_async", False):
                # Closing an Actor stream while suspended at yield must abort
                # the native request before the API releases its admission slot.
                await _await_owned_task(asyncio.create_task(gen.aclose()))
            coros = []
            if time_to_first_token is not None:
                coros.append(
                    self.record_metrics(
                        "time_to_first_token_seconds",
                        "observe",
                        {
                            "labels": {**self._metrics_labels, "stream": "true"},
                            "value": time_to_first_token / 1000,
                        },
                    )
                )
            if final_usage is not None:
                coros.append(
                    self._record_completion_metrics(
                        time.time() - start_time,
                        completion_tokens=final_usage["completion_tokens"],
                        prompt_tokens=final_usage["prompt_tokens"],
                    )
                )
            try:
                await asyncio.gather(*coros)
            except Exception:
                logger.exception("Failed to record metrics in _to_async_gen finally")

    async def _handle_pending_requests(self):
        logger.info("Start requests handler.")
        while True:
            pending = await self._pending_requests.get()
            gen, stream_out, stop = pending[:3]

            async def _async_wrapper(_gen):
                try:
                    # anext is only available for Python >= 3.10
                    return await _gen.__anext__()  # noqa: F821
                except StopAsyncIteration:
                    return stop
                except Exception as e:
                    return e

            def _wrapper(_gen):
                # Avoid issue: https://github.com/python/cpython/issues/112182
                try:
                    return next(_gen)
                except StopIteration:
                    return stop
                except Exception as e:
                    return e

            if isinstance(pending[3], _RealtimeFileStream):
                # For realtime-enabled adapters, lock ownership was transferred
                # from generator creation to this pending stream, not released.
                lease = pending[3]
                try:
                    while not lease.cancelled.is_set():
                        if inspect.isgenerator(gen):
                            r = await _await_owned_task(
                                asyncio.create_task(asyncio.to_thread(_wrapper, gen))
                            )
                        else:
                            r = await _await_owned_task(
                                asyncio.create_task(_async_wrapper(gen))
                            )
                        if lease.cancelled.is_set():
                            break
                        if r is stop:
                            break
                        stream_out.put_nowait(r)
                        if isinstance(r, Exception):
                            break
                finally:

                    async def close_stream():
                        try:
                            # Close both the metrics/SSE wrapper and the raw
                            # generator under the lease, including native cleanup.
                            if inspect.isgenerator(gen):
                                try:
                                    await asyncio.to_thread(gen.close)
                                finally:
                                    await asyncio.to_thread(lease.raw.close)
                            else:
                                try:
                                    await gen.aclose()
                                finally:
                                    await lease.raw.aclose()
                        finally:
                            stream_out.put_nowait(stop)
                            assert self._lock is not None
                            self._lock.release()
                            self._realtime_file_streams.discard(lease)
                            lease.done.set_result(None)

                    await _await_owned_task(asyncio.create_task(close_stream()))
                continue

            # Set by the consumer when it is closed, so an abandoned stream
            # stops pulling its source instead of draining it.
            cancelled, raw = pending[3], pending[4]
            while not cancelled.is_set():
                try:
                    if inspect.isgenerator(gen):
                        r = await asyncio.to_thread(_wrapper, gen)
                    elif inspect.isasyncgen(gen):
                        r = await _async_wrapper(gen)
                    else:
                        raise Exception(
                            f"The generator {gen} should be a generator or an async generator, "
                            f"but a {type(gen)} is got."
                        )
                    stream_out.put_nowait(r)
                    if r is not stop:
                        continue
                except Exception:
                    logger.exception("stream encountered an error.")
                break
            if cancelled.is_set():
                try:
                    if inspect.isgenerator(gen):
                        try:
                            await asyncio.to_thread(gen.close)
                        finally:
                            await asyncio.to_thread(raw.close)
                    elif inspect.isasyncgen(gen):
                        try:
                            await gen.aclose()
                        finally:
                            await raw.aclose()
                except Exception:
                    logger.exception("Failed to close an abandoned stream.")

    def _queue_realtime_file_stream(self, output_type: str, raw, request_id):
        diagnostics = inference_diagnostics.current_chat.get()
        lease = _RealtimeFileStream(
            raw, request_id, self._request_handles.get(request_id)
        )
        stop = object()
        stream_out: Union[queue.Queue, asyncio.Queue]
        if _is_sync_stream(raw):
            gen = self._to_generator(output_type, raw, diagnostics=diagnostics)
            stream_out = queue.Queue()

            def outputs():
                try:
                    while True:
                        item = stream_out.get()
                        if item is stop:
                            return
                        if isinstance(item, Exception):
                            raise item
                        yield item
                finally:
                    lease.cancelled.set()

            result = outputs()
        else:
            gen = self._to_async_gen(output_type, raw, diagnostics=diagnostics)
            stream_out = asyncio.Queue()

            async def async_outputs():
                try:
                    while True:
                        item = await stream_out.get()
                        if item is stop:
                            return
                        if isinstance(item, Exception):
                            raise item
                        yield item
                finally:
                    lease.cancelled.set()

            result = async_outputs()
        self._realtime_file_streams.add(lease)
        self._pending_requests.put_nowait((gen, stream_out, stop, lease))
        return result

    async def _call_wrapper_json(self, fn: Callable, *args, **kwargs):
        return await self._call_wrapper("json", fn, *args, **kwargs)

    @staticmethod
    def _safe_model_operation_error(exc: Exception, operation: str) -> bytes:
        from ..model.llm.context_length import (
            MODEL_OPERATION_ERROR_KEY,
            MODEL_OPERATION_ERROR_VERSION,
            build_model_operation_error,
        )

        logger.warning(
            "Model operation %s failed; returning a safe actor response.",
            operation,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        try:
            payload = build_model_operation_error(exc, operation)
        except Exception:
            logger.exception("Failed to classify the model operation error safely")
            payload = {
                MODEL_OPERATION_ERROR_KEY: {
                    "version": MODEL_OPERATION_ERROR_VERSION,
                    "operation": operation,
                    "kind": "internal_error",
                    "message": "The requested model operation failed.",
                }
            }
        return json_dumps(payload)

    async def _call_wrapper_binary(self, fn: Callable, *args, **kwargs):
        return await self._call_wrapper("binary", fn, *args, **kwargs)

    @oom_check
    async def _call_wrapper(self, output_type: str, fn: Callable, *args, **kwargs):
        from ..request_priority import PriorityScheduler

        priority = kwargs.pop("_request_priority", None)
        capacity = kwargs.pop("_request_priority_capacity", None)
        request_id = kwargs.pop("_priority_request_id", None) or kwargs.get(
            "request_id"
        )
        execution_handle = kwargs.pop("inference_execution_handle", None)
        streams = self.__dict__.setdefault("_request_streams", {})
        task = None if request_id is None else self._running_tasks.get(request_id)
        if (
            request_id is not None
            and (task is None or task.done())
            and (
                request_id in streams
                or any(
                    lease.request_id == request_id
                    for lease in self._realtime_file_streams
                )
            )
        ):
            raise RequestIdConflictError(f"Duplicate request id: {request_id}")
        if (
            "_serialized_replica_admission" not in self.__dict__
            or task is not asyncio.current_task()
        ):
            self._add_running_task(request_id, execution_handle)
        if priority is None:
            result = await self._call_wrapper_inner(output_type, fn, *args, **kwargs)
            return await self._track_stream(result, request_id)

        scheduler = self.__dict__.get("_request_priority_scheduler")
        if scheduler is None:
            scheduler = self._request_priority_scheduler = PriorityScheduler(
                self._model.get_request_priority_capacity()
            )
        await scheduler.acquire(priority, capacity)
        transferred = False
        try:
            self._require_ready()
            result = await self._call_wrapper_inner(
                output_type, fn, *args, _priority_managed=True, **kwargs
            )
            if _is_sync_stream(result) or _is_async_stream(result):
                stream = self._priority_stream(result, scheduler, request_id, capacity)
                # Enter the finally block before handing ownership to xoscar,
                # including streams closed before their first client read.
                await stream.__anext__()
                transferred = True
                return await self._track_stream(stream, request_id)
            return result
        finally:
            if not transferred:
                self._release_request_priority(scheduler, capacity)

    async def _track_stream(self, iterator, request_id: Optional[str]):
        if (
            request_id is None
            or not (_is_sync_stream(iterator) or _is_async_stream(iterator))
            or any(
                lease.request_id == request_id
                for lease in self.__dict__.get("_realtime_file_streams", ())
            )
        ):
            return iterator
        streams = self.__dict__["_request_streams"]
        entry_task = asyncio.current_task()
        exhausted = object()

        def release():
            if (
                state.done.is_set()
                and not state.aborting
                and streams.get(request_id) is state
            ):
                if self._running_tasks.get(request_id) is entry_task:
                    self._running_tasks.pop(request_id, None)
                streams.pop(request_id, None)

        state = _RequestStream(iterator, release)
        request_handles = getattr(self, "_request_handles", None)
        execution_handles = getattr(self, "_execution_handles", None)
        handle = (
            request_handles.get(request_id) if request_handles is not None else None
        )
        record = (
            execution_handles.get(handle)
            if execution_handles is not None and handle is not None
            else None
        )
        if (
            isinstance(record, tuple)
            and record == (request_id, entry_task)
            and entry_task is asyncio.current_task()
        ):
            state.execution_handle = handle

        def sync_stream():
            try:
                yield None  # Prime cleanup without advancing inference.
                for item in iterator:
                    if state.cancelled:
                        return
                    yield item
            finally:
                try:
                    iterator.close()
                finally:
                    state.done.set()
                    release()

        async def async_stream():
            try:
                yield None
                while not state.cancelled:
                    state.task = asyncio.current_task()
                    try:
                        item = await anext(iterator, exhausted)
                    except asyncio.CancelledError:
                        # An explicit abort is EOF; consumer cancellation propagates.
                        if not state.aborting:
                            raise
                        return
                    finally:
                        state.task = None
                    if item is exhausted or state.cancelled:
                        return
                    yield item
            finally:
                try:
                    await iterator.aclose()
                finally:
                    state.done.set()
                    release()

        if _is_async_stream(iterator):
            state.stream = async_stream()
            await state.stream.__anext__()
        else:
            state.stream = sync_stream()
            next(state.stream)
        streams[request_id] = state
        return state.stream

    async def _priority_stream(self, iterator, scheduler, request_id, capacity=None):
        exhausted = object()
        completed = False
        try:
            yield None  # Ownership handshake, consumed by _call_wrapper.
            if _is_async_stream(iterator):
                async for item in iterator:
                    yield item
            else:
                while True:
                    item = await _await_owned_task(
                        self._run_priority_sync(next, iterator, exhausted)
                    )
                    if item is exhausted:
                        break
                    yield item
            completed = True
        finally:
            try:
                abort = getattr(self._model, "abort_request", None)
                if not completed and abort is not None:
                    await _await_owned_task(asyncio.create_task(abort(request_id)))
            finally:
                try:
                    if inspect.isasyncgen(iterator):
                        await _await_owned_task(asyncio.create_task(iterator.aclose()))
                    else:
                        await _await_owned_task(self._run_priority_sync(iterator.close))
                finally:
                    self._release_request_priority(scheduler, capacity)

    async def _call_wrapper_inner(
        self, output_type: str, fn: Callable, *args, **kwargs
    ):
        priority_managed = kwargs.pop("_priority_managed", False)
        cancel_async_on_abort = kwargs.pop("_cancel_async_on_abort", False)
        autoscaled = self.__dict__.get("_replica_concurrency") is not None
        wait_for_sync_on_cancel = (
            kwargs.pop("_wait_for_sync_on_cancel", False)
            or priority_managed
            or (getattr(self, "_realtime_runtime", None) is not None)
            or autoscaled
        )

        diagnostics = inference_diagnostics.current_chat.get()

        async def _invoke():
            if diagnostics is not None:
                diagnostics.fields["actor_wait_ms"] = diagnostics.elapsed_ms()
            if inspect.iscoroutinefunction(fn):
                if autoscaled:
                    return await _await_owned_task(
                        asyncio.create_task(fn(*args, **kwargs)),
                        cancel_on_cancel=cancel_async_on_abort
                        or self._has_redistributable_batch()
                        or getattr(
                            self._model, "_cancel_async_request_on_abort", False
                        ),
                    )
                config = args[1] if len(args) > 1 else kwargs.get("generate_config")
                if (
                    priority_managed
                    and self._model.allow_batch
                    and not (config or {}).get("stream")
                ):
                    # Preserve native ownership until removal; engines with
                    # cancellation-owned cleanup also need the cancel signal.
                    return await _await_owned_task(
                        asyncio.create_task(fn(*args, **kwargs)),
                        cancel_on_cancel=getattr(
                            self._model, "_cancel_async_request_on_abort", False
                        ),
                    )
                return await fn(*args, **kwargs)
            if not wait_for_sync_on_cancel:
                return await asyncio.to_thread(fn, *args, **kwargs)

            if priority_managed:
                # Admitted calls must not wait in a smaller shared executor's
                # FIFO before reaching the engine's own execution capacity.
                thread_task = self._run_priority_sync(fn, *args, **kwargs)
            elif (executor := self.__dict__.get("_decision_executor")) is not None:
                call = functools.partial(copy_context().run, fn, *args, **kwargs)
                thread_task = asyncio.get_running_loop().run_in_executor(executor, call)
            else:
                # Keep subprocess work owned until cancellation has reaped it.
                thread_task = asyncio.create_task(
                    asyncio.to_thread(fn, *args, **kwargs)
                )
            return await _await_owned_task(
                thread_task,
                close_sync=self._run_priority_sync if priority_managed else None,
            )

        if self._lock is not None and (
            getattr(self, "_realtime_runtime", None) is not None
            or (autoscaled and not priority_managed)
        ):
            await self._lock.acquire()
            transferred = False
            try:
                self._require_ready()
                ret = await _invoke()
                if _is_sync_stream(ret) or _is_async_stream(ret):
                    result = self._queue_realtime_file_stream(
                        output_type, ret, kwargs.get("request_id")
                    )
                    transferred = True
                    return result
            finally:
                if not transferred:
                    self._lock.release()
        elif self._lock is None or priority_managed:
            ret = await _invoke()
            close_on_exit = (
                priority_managed or autoscaled or kwargs.get("request_id") is not None
            )

            if _is_sync_stream(ret):
                gen = self._to_generator(
                    output_type,
                    ret,
                    close_on_exit=close_on_exit,
                    diagnostics=diagnostics,
                )
                if close_on_exit:
                    next(gen)
                return gen
            if _is_async_stream(ret):
                gen = self._to_async_gen(
                    output_type,
                    ret,
                    close_on_exit=close_on_exit,
                    diagnostics=diagnostics,
                )
                if close_on_exit:
                    await gen.__anext__()
                return gen
        else:
            async with self._lock:
                ret = await _invoke()

                stream_out: Union[queue.Queue, asyncio.Queue]

                if _is_sync_stream(ret):
                    gen = self._to_generator(output_type, ret, diagnostics=diagnostics)
                    stream_out = queue.Queue()
                    stop = object()
                    cancelled = threading.Event()
                    self._pending_requests.put_nowait(
                        (gen, stream_out, stop, cancelled, ret)
                    )

                    def _stream_out_generator():
                        try:
                            yield None
                            while True:
                                o = stream_out.get()
                                if o is stop:
                                    break
                                elif isinstance(o, Exception):
                                    raise o
                                else:
                                    yield o
                        finally:
                            cancelled.set()

                    out = _stream_out_generator()
                    next(out)
                    return out

                if _is_async_stream(ret):
                    gen = self._to_async_gen(output_type, ret, diagnostics=diagnostics)
                    stream_out = asyncio.Queue()
                    stop = object()
                    cancelled = threading.Event()
                    self._pending_requests.put_nowait(
                        (gen, stream_out, stop, cancelled, ret)
                    )

                    async def _stream_out_async_gen():
                        try:
                            yield None
                            while True:
                                o = await stream_out.get()
                                if o is stop:
                                    break
                                elif isinstance(o, Exception):
                                    raise o
                                else:
                                    yield o
                        finally:
                            cancelled.set()

                    out = _stream_out_async_gen()
                    await out.__anext__()
                    return out

        if output_type == "json":
            result = await asyncio.to_thread(json_dumps, ret)
            if diagnostics is not None:
                diagnostics.observe(ret, stream=False)
                diagnostics.finish()
            return result
        else:
            assert output_type == "binary", f"Unknown output type '{output_type}'"
            return ret

    def _validate_cache_salt(self, args, kwargs) -> None:
        from ..cache_isolation import validate_cache_salt

        config = args[0] if args else kwargs.get("generate_config")
        if (
            isinstance(config, dict)
            and validate_cache_salt(config.get("cache_salt")) is not None
        ):
            if not getattr(self._model, "supports_cache_salt", False):
                raise ValueError("cache_salt is not supported by this model engine")

    def _warn_ignored_params(self, args, kwargs) -> None:
        warn = getattr(self._model, "warn_ignored_params", None)
        if warn is not None:
            config = dict((args[0] if args else kwargs.get("generate_config")) or {})
            # The completions schema drops response_format, so check the raw value.
            raw_params = kwargs.get("raw_params") or {}
            config.setdefault("response_format", raw_params.get("response_format"))
            warn(config)

    def _get_async_request_id(self, args: tuple, kwargs: dict) -> str:
        if "request_id" in kwargs:
            return str(kwargs["request_id"])
        if "_priority_request_id" in kwargs:
            return str(kwargs["_priority_request_id"])
        from ..model.llm.trt_llm.core import TRTLLMModel

        if isinstance(self._model, TRTLLMModel):
            # REST keeps TRT's public ID in the generation config. Promote it
            # before _call_wrapper registers the actor task for explicit abort.
            config = args[0] if args else kwargs.get("generate_config")
            if isinstance(config, dict) and config.get("request_id") is not None:
                return str(config["request_id"])
        return str(uuid.uuid1())

    def _prepare_request_priority(self, args, kwargs, *, priority_hint=None):
        from ..model.llm.core import LLM
        from ..request_priority import (
            INTERACTIVE_CHAT_PRIORITY,
            is_interactive_priority_hint,
            validate_request_priority,
        )

        if not isinstance(self._model, LLM):
            return args, kwargs
        config = args[0] if args else kwargs.get("generate_config")
        priority = validate_request_priority((config or {}).get("priority", 0))
        use_shared_queue = (
            not self._model.supports_native_request_priority
            and self._model.supports_request_priority_fallback
        )
        use_hint = (
            "priority" not in (config or {})
            and is_interactive_priority_hint(priority_hint)
            and self._model.supports_chat_priority()
        )
        if not use_shared_queue and not use_hint:
            return args, kwargs
        config = dict(config or {})
        if use_hint:
            priority = INTERACTIVE_CHAT_PRIORITY
        if use_shared_queue:
            config.pop("priority", None)
            kwargs["_request_priority"] = priority
            kwargs["_request_priority_capacity"] = (
                self._model.get_request_priority_capacity(config)
            )
            kwargs["_priority_request_id"] = str(
                kwargs.get("request_id") or config.get("request_id") or uuid.uuid4().hex
            )
        else:
            config["priority"] = priority
        if args:
            args = (config, *args[1:])
        else:
            kwargs["generate_config"] = config
        return args, kwargs

    @request_limit
    @xo.generator
    @log_async(logger=logger, own_result=True)
    async def generate(self, prompt: str, *args, **kwargs):
        self._require_ready()
        self._validate_cache_salt(args, kwargs)
        self._warn_ignored_params(args, kwargs)
        args, kwargs = self._prepare_request_priority(args, kwargs)
        start_time = time.time()
        # Directly delegate to model, let model decide how to handle (batching or not)
        kwargs.pop("raw_params", None)
        if hasattr(self._model, "generate"):
            request_id = kwargs.pop("request_id", None)
            if request_id is not None and getattr(
                self._model, "_batch_scheduler", None
            ):
                # Batched Transformers models read request IDs from the generation
                # config. Keep the actor-only keyword away from the model method,
                # whose signature does not accept arbitrary keyword arguments.
                generate_config = args[0] if args else kwargs.get("generate_config")
                generate_config = dict(generate_config or {})
                generate_config["request_id"] = str(request_id)
                if args:
                    args = (generate_config, *args[1:])
                else:
                    kwargs["generate_config"] = generate_config
            response = await self._call_wrapper_json(
                self._model.generate, prompt, *args, **kwargs
            )
            await self._record_non_stream_completion_metrics(response, start_time)
            return response
        if hasattr(self._model, "async_generate"):
            kwargs["request_id"] = self._get_async_request_id(args, kwargs)
            response = await self._call_wrapper_json(
                self._model.async_generate,
                prompt,
                *args,
                **kwargs,
            )
            await self._record_non_stream_completion_metrics(response, start_time)
            return response
        raise AttributeError(f"Model {self._model.model_spec} is not for generate.")

    @request_limit
    @xo.generator
    @log_async(
        logger=logger,
        own_result=True,
        is_expected_exception=lambda exc, *_args, **_kwargs: isinstance(
            exc, PrefillRedirect
        ),
    )
    async def chat(self, messages: List[Dict], *args, **kwargs):
        from ..request_priority import CHAT_PRIORITY_HINT

        self._require_ready()
        expected_setup_id = kwargs.pop("_expected_assistant_setup_id", None)
        minimum_context = kwargs.pop("_minimum_context_window", None)
        if (
            expected_setup_id is not None
            and self._assistant_setup_id != expected_setup_id
        ):
            raise AssistantModelUnavailableError(
                "The running model does not belong to this assistant setup."
            )
        if minimum_context is not None:
            from .assistant_settings import assistant_context_issue

            # The request-limit decorator has admitted this chat. Reload
            # must wait for its serving slot before replacing the engine.
            try:
                capacity = await asyncio.wait_for(
                    self.get_runtime_context_length(), timeout=3
                )
            except Exception:
                capacity = None
            issue = assistant_context_issue(capacity, minimum_context)
            request_id = _priority_request_id(kwargs)
            _raise_if_kv_request_cancelled(
                request_id, _current_kv_request(self, request_id)
            )
            if issue:
                raise AssistantModelUnavailableError(issue)
        self._validate_cache_salt(args, kwargs)
        self._warn_ignored_params(args, kwargs)
        raw_params = kwargs.get("raw_params")
        args, kwargs = self._prepare_request_priority(
            args,
            kwargs,
            priority_hint=(
                raw_params.get(CHAT_PRIORITY_HINT)
                if isinstance(raw_params, dict)
                else None
            ),
        )
        start_time = time.time()
        response = None
        route = kwargs.pop("_prefill_route", None)
        route_ctx = chat_route.set(route)
        handle_ctx = inference_diagnostics.mm_handle.set(
            raw_params.get("_mm_shadow_handle")
            if isinstance(raw_params, dict)
            else None
        )
        token = inference_diagnostics.current_chat.set(
            inference_diagnostics.start_chat(
                kwargs.get("request_id") or kwargs.get("_priority_request_id"),
                self._metrics_labels,
                args[0] if args else kwargs.get("generate_config"),
            )
        )
        try:
            diagnostics = inference_diagnostics.current_chat.get()
            if diagnostics is not None:
                if (
                    isinstance(route, PrefillRoute)
                    and route.handoff_seconds is not None
                ):
                    diagnostics.fields["xl_handoff_ms"] = round(
                        route.handoff_seconds * 1000, 3
                    )
                diagnostics.routing = self._routing_timings
                diagnostics.concurrency = self._serve_count
            # Directly delegate to model, let model decide how to handle (batching or not)
            kwargs.pop("raw_params", None)
            if hasattr(self._model, "chat"):
                request_id = kwargs.pop("request_id", None)
                if request_id is not None and getattr(
                    self._model, "_batch_scheduler", None
                ):
                    # Match generate(): batching reads IDs from a copied config.
                    generate_config = args[0] if args else kwargs.get("generate_config")
                    generate_config = dict(generate_config or {})
                    generate_config["request_id"] = str(request_id)
                    if args:
                        args = (generate_config, *args[1:])
                    else:
                        kwargs["generate_config"] = generate_config
                response = await self._call_wrapper_json(
                    self._model.chat, messages, *args, **kwargs
                )
                return response
            if hasattr(self._model, "async_chat"):
                kwargs["request_id"] = self._get_async_request_id(args, kwargs)
                response = await self._call_wrapper_json(
                    self._model.async_chat, messages, *args, **kwargs
                )
                return response
            raise AttributeError(f"Model {self._model.model_spec} is not for chat.")
        except BaseException as exc:
            if diagnostics is not None:
                diagnostics.interrupted(exc)
            raise
        finally:
            chat_route.reset(route_ctx)
            inference_diagnostics.mm_handle.reset(handle_ctx)
            inference_diagnostics.current_chat.reset(token)
            await self._record_non_stream_completion_metrics(response, start_time)

    async def _record_non_stream_completion_metrics(
        self, response: Any, start_time: float
    ) -> None:
        # For the non stream result.
        record = None
        if isinstance(response, Generator) or isinstance(response, AsyncGenerator):
            record = response
        elif isinstance(response, bytes):
            record = json.loads(response)
        if record and isinstance(record, dict):
            usage = record.get("usage")
            # Some backends may not have a valid usage, we just skip them.
            if isinstance(usage, dict):
                completion_tokens = usage.get("completion_tokens")
                prompt_tokens = usage.get("prompt_tokens")
                if completion_tokens is not None and prompt_tokens is not None:
                    await self._record_completion_metrics(
                        time.time() - start_time,
                        completion_tokens,
                        prompt_tokens,
                    )
            await self.record_metrics(
                "time_to_first_token_seconds",
                "observe",
                {
                    "labels": {**self._metrics_labels, "stream": "false"},
                    "value": time.time() - start_time,
                },
            )

    @log_async(logger=logger)
    async def abort_request(
        self,
        request_id: str,
        block_duration: float = XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
        stream_uid: Optional[str] = None,
        pending_stream_id: Optional[str] = None,
        execution_handle: Optional[str] = None,
    ) -> str:
        from ..model.scheduler.core import AbortRequestMessage

        request = self.__dict__.get("_kv_requests", {}).get(request_id)
        request_target_matches = (
            execution_handle is not None
            and request is not None
            and request.target is not None
            and getattr(request, "execution_handle", None) == execution_handle
        )
        generation_fanout_only = False
        if (
            execution_handle is not None
            and request is not None
            and request.target is not None
        ):
            generation_fanout_only = not request_target_matches
            if (
                request_target_matches
                and not await self._target_supports_execution_handle(request.target)
            ):
                return AbortRequestMessage.NO_OP.name
        if execution_handle is not None and (
            not isinstance(execution_handle, str) or not execution_handle
        ):
            return AbortRequestMessage.NO_OP.name
        if execution_handle is not None and not generation_fanout_only:
            realtime_stream = next(
                (
                    stream
                    for stream in self.__dict__.get("_realtime_file_streams", ())
                    if stream.request_id == request_id
                ),
                None,
            )
            if realtime_stream is not None:
                if realtime_stream.execution_handle != execution_handle:
                    if not request_target_matches:
                        generation_fanout_only = True
            else:
                stream = self.__dict__.get("_request_streams", {}).get(request_id)
                if stream is not None:
                    stream_handle_valid = (
                        getattr(stream, "execution_handle", None) == execution_handle
                        and not stream.done.is_set()
                    )
                    if not stream_handle_valid:
                        if request_target_matches:
                            if stream_uid is not None:
                                generation_fanout_only = True
                        elif (
                            getattr(stream, "execution_handle", None)
                            != execution_handle
                        ):
                            generation_fanout_only = True
                        else:
                            return AbortRequestMessage.NO_OP.name
                elif request is None:
                    has_generation_refs = bool(
                        self.__dict__.get("_serving_generation")
                        or self.__dict__.get("_retiring_generations")
                    )
                    if stream_uid or not has_generation_refs:
                        ordinary_handle_valid = self._is_execution_handle_valid(
                            request_id, execution_handle
                        )
                        if not ordinary_handle_valid:
                            return AbortRequestMessage.NO_OP.name
                elif getattr(request, "execution_handle", None) != execution_handle:
                    generation_fanout_only = True

        local_stream = (
            self.__dict__.get("_request_streams", {}).get(request_id)
            if isinstance(self.__dict__.get("_request_streams", {}), dict)
            else None
        )
        local_realtime_stream = next(
            (
                stream
                for stream in (self.__dict__.get("_realtime_file_streams", ()) or ())
                if stream is not None
                and getattr(stream, "request_id", None) == request_id
                and getattr(stream, "execution_handle", None) == execution_handle
                and not stream.done.done()
            ),
            None,
        )
        local_stream_live = (
            local_stream is not None
            and getattr(local_stream, "done", None) is not None
            and not local_stream.done.is_set()
            and getattr(local_stream, "execution_handle", None) == execution_handle
        )
        local_owner_match = (
            execution_handle is not None
            and bool(execution_handle)
            and (
                local_stream_live
                or local_realtime_stream is not None
                or (
                    request is not None
                    and getattr(request, "target", Ellipsis) is None
                    and request.execution_handle is not None
                    and request.execution_handle == execution_handle
                )
                or (
                    not (
                        local_stream is not None
                        and getattr(local_stream, "execution_handle", None)
                        != execution_handle
                    )
                    and not any(
                        stream is not None
                        and getattr(stream, "request_id", None) == request_id
                        and getattr(stream, "execution_handle", None)
                        != execution_handle
                        for stream in (
                            self.__dict__.get("_realtime_file_streams", ()) or ()
                        )
                    )
                    and isinstance(self.__dict__.get("_request_handles"), dict)
                    and self._is_execution_handle_valid(request_id, execution_handle)
                )
            )
        )
        foreign_owner_preregistered = (
            execution_handle is not None
            and request is not None
            and request.target is None
            and getattr(request, "lease", None) is None
            and getattr(request, "execution_handle", None)
            not in (None, execution_handle)
        )
        if (
            local_owner_match
            and request is not None
            and (
                (request.target is not None and not request_target_matches)
                or foreign_owner_preregistered
            )
        ):
            request = None
            generation_fanout_only = False

        if generation_fanout_only and stream_uid is not None:
            return AbortRequestMessage.NO_OP.name

        def remember_abort():
            # Retain only the exact iterator UID until REST cleanup. Bound
            # the history in case the API process itself disappears.
            if (
                request is not None
                and request.lease is not None
                and pending_stream_id is None
                and stream_uid is None
                and self.__dict__.get("_kv_slot_owner") is None
            ):
                aborted = self.__dict__.setdefault("_kv_aborted_streams", OrderedDict())
                aborted[request.lease] = None
                if len(aborted) > 65536:
                    aborted.popitem(last=False)

        if (
            not generation_fanout_only
            and pending_stream_id is not None
            and getattr(self._model, "_kv_handoff", False)
        ):
            # REST has not bound an iterator yet. A late disconnect must not
            # cancel a newer attempt or start an abort window for its ID.
            if request is None or request.pending_stream_id != pending_stream_id:
                return AbortRequestMessage.NO_OP.name
            request.cancelled = True
        if not generation_fanout_only and stream_uid is not None:
            stream = self.__dict__.get("_request_streams", {}).get(request_id)
            if stream is None or self._get_request_stream(stream_uid) is not stream:
                # A disconnected SSE response may outlive an explicit abort and
                # a replacement with the same ID. Never cancel that replacement.
                return AbortRequestMessage.NO_OP.name

        if (
            local_owner_match
            and stream_uid is None
            and pending_stream_id is None
            and request is not None
            and getattr(request, "execution_handle", None) == execution_handle
            and request.target is None
            and request.lease is None
        ):
            running_task = self.__dict__.get("_running_tasks", {}).get(request_id)
            has_live_local_state = (
                local_stream_live
                or local_realtime_stream is not None
                or (
                    isinstance(self.__dict__.get("_request_handles"), dict)
                    and running_task is not None
                    and not running_task.done()
                    and running_task.get_name() != self._CANCEL_TASK_NAME
                    and self._is_execution_handle_valid(request_id, execution_handle)
                )
            )
            if not has_live_local_state:
                if getattr(request, "cancelled", False):
                    return AbortRequestMessage.NO_OP.name
                request.cancelled = True
                self._block_kv_request(request_id, block_duration)
                return AbortRequestMessage.DONE.name
            request.cancelled = True

        if (
            not generation_fanout_only
            and stream_uid is None
            and execution_handle is None
            and (
                request_id in self.__dict__.get("_kv_blocked", {})
                or (
                    block_duration > 0
                    and getattr(self.__dict__.get("_model"), "_kv_handoff", False)
                )
            )
        ):
            self._block_kv_request(request_id, block_duration)

        if (
            request is not None
            and request.target is not None
            and request.lease is None
            and not generation_fanout_only
        ):
            request.cancelled = True

        if (
            not generation_fanout_only
            and request is not None
            and request.target is not None
        ):
            result = await request.target.abort_request(
                request_id,
                block_duration,
                pending_stream_id=pending_stream_id,
                **(
                    {"execution_handle": execution_handle}
                    if execution_handle is not None
                    else {}
                ),
            )
            if result == AbortRequestMessage.DONE.name:
                if execution_handle is not None:
                    self._block_kv_request(request_id, block_duration)
                if request.lease is None:
                    request.cancelled = True
                remember_abort()
                self._finish_kv_request(request)
            return result

        # Take the time before the engine and other generations clean up.
        stream_cancelled = False
        initial = None
        if not generation_fanout_only:
            initial = self.__dict__.get("_request_streams", {}).get(request_id)
            if initial is not None:
                _queue_stream_stop(initial.finish)
            for stream in self.__dict__.get("_realtime_file_streams", ()):
                if stream.request_id == request_id:
                    _queue_stream_stop(stream.finish)
                    stream.cancelled.set()
                    stream_cancelled = True

        generation_result = AbortRequestMessage.NO_OP.name
        active_error = None
        active = self.__dict__.get("_serving_generation")
        # A UID-scoped disconnect has already matched this actor's iterator.
        # Only a request-ID abort should fan out to other generations.
        if generation_fanout_only:
            generations = [
                ref
                for ref in (active, *self.__dict__.get("_retiring_generations", ()))
                if ref is not None
            ]
        elif local_owner_match or stream_uid is not None or request is not None:
            generations = []
        else:
            generations = [
                ref
                for ref in (active, *self.__dict__.get("_retiring_generations", ()))
                if ref is not None
            ]
        for ref in generations:
            if (
                execution_handle is not None
                and not await self._target_supports_execution_handle(ref)
            ):
                continue
            try:
                if execution_handle is not None:
                    value = await ref.abort_request(
                        request_id, block_duration, execution_handle=execution_handle
                    )
                else:
                    value = await ref.abort_request(request_id, block_duration)
                if (
                    value == AbortRequestMessage.DONE.name
                    or generation_result == AbortRequestMessage.NO_OP.name
                ):
                    generation_result = value
            except Exception as error:
                if ref == active:
                    active_error = error
                logger.debug("Generation could not abort request", exc_info=True)
        if generation_fanout_only:
            if (
                execution_handle is not None
                and generation_result == AbortRequestMessage.DONE.name
            ):
                self._block_kv_request(request_id, block_duration)
            if (
                active_error is not None
                and generation_result == AbortRequestMessage.NO_OP.name
            ):
                raise active_error
            return generation_result
        if (
            not local_owner_match
            and generations
            and (not self._serve_count or execution_handle is not None)
        ):
            if (
                execution_handle is not None
                and generation_result == AbortRequestMessage.DONE.name
            ):
                self._block_kv_request(request_id, block_duration)
            if (
                active_error is not None
                and generation_result == AbortRequestMessage.NO_OP.name
            ):
                raise active_error
            return generation_result

        stream = self.__dict__.get("_request_streams", {}).get(request_id)
        if stream is not None:
            # A different stream may have become active during fan-out.
            if stream is not initial:
                _queue_stream_stop(stream.finish)
            # The entry task may now be serving SSE; cancel only the owned read.
            task = self._running_tasks.get(request_id)
            if task is not None and task.get_name() != self._CANCEL_TASK_NAME:
                self._running_tasks.pop(request_id, None)
            self._cancel_running_task(
                request_id, 0 if foreign_owner_preregistered else block_duration
            )
            await stream.abort(self._model, request_id)
            if execution_handle is not None:
                self._block_kv_request(request_id, block_duration)
            self._finish_kv_request(request)
            if request is not None:
                request.cancelled = True
                if request.lease is not None:
                    # The native stream is closed. Leave the exhausted
                    # iterator in place for a client that still reads EOF.
                    remember_abort()
                    await self._complete_kv_stream(request.lease)
            return AbortRequestMessage.DONE.name

        # Always cancel the running task first
        task = self._running_tasks.get(request_id)
        cancelled = stream_cancelled or (
            task is not None
            and not task.done()
            and task.get_name() != self._CANCEL_TASK_NAME
        )
        if not (
            execution_handle is not None
            and request is not None
            and request.target is None
            and request.lease is not None
            and getattr(request, "execution_handle", None) == execution_handle
            and not cancelled
        ):
            self._cancel_running_task(
                request_id, 0 if foreign_owner_preregistered else block_duration
            )

        # If model has abort_request method, delegate to it
        if hasattr(self._model, "abort_request"):
            result = await self._model.abort_request(request_id)
            if generation_result == AbortRequestMessage.DONE.name:
                return generation_result
            if (
                result == AbortRequestMessage.DONE.name
                and isinstance(execution_handle, str)
                and execution_handle
            ):
                self._block_kv_request(request_id, block_duration)
                return result
            if (
                result is not None
                and (
                    not cancelled
                    or result
                    not in (
                        AbortRequestMessage.NO_OP.name,
                        AbortRequestMessage.NOT_FOUND.name,
                    )
                )
                and (
                    result != AbortRequestMessage.NO_OP.name
                    or generation_result == AbortRequestMessage.NO_OP.name
                )
                and (result != AbortRequestMessage.NO_OP.name or active_error is None)
            ):
                return result

        if cancelled or stream_cancelled:
            if isinstance(execution_handle, str) and execution_handle:
                self._block_kv_request(request_id, block_duration)
            return AbortRequestMessage.DONE.name

        # Otherwise return NO_OP for legacy models or when model doesn't handle abort
        if (
            active_error is not None
            and generation_result == AbortRequestMessage.NO_OP.name
        ):
            raise active_error
        return generation_result

    @log_async(logger=logger)
    @request_limit
    async def create_embedding(self, input: Union[str, List[str]], *args, **kwargs):
        self._require_ready()
        kwargs.pop("request_id", None)
        kwargs.pop("_batch_queue_budget", None)
        if hasattr(self._model, "create_embedding"):
            # Check this request alone: inside the shared batch one bad input
            # would fail every request queued with it.
            validate_input = getattr(self._model, "validate_input", None)
            if validate_input is not None:
                validate_input(
                    input,
                    truncate_prompt_tokens=kwargs.get("truncate_prompt_tokens"),
                )
            return await self._call_wrapper_json(
                self._model.create_embedding, input, *args, **kwargs
            )

        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating embedding."
        )

    @request_limit
    @log_async(logger=logger, ignore_kwargs=["audio"])
    async def create_audio_embedding(self, audio: bytes, *args, **kwargs):
        self._require_ready()
        kwargs.pop("request_id", None)
        if hasattr(self._model, "create_embedding"):
            return await self._call_wrapper_json(
                self._model.create_embedding, audio, *args, **kwargs
            )

        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating audio embeddings."
        )

    @request_limit
    @log_async(logger=logger)
    async def convert_ids_to_tokens(
        self, input: Union[List, List[List]], *args, **kwargs
    ):
        kwargs.pop("request_id", None)
        if hasattr(self._model, "convert_ids_to_tokens"):
            return await self._call_wrapper_json(
                self._model.convert_ids_to_tokens, input, *args, **kwargs
            )

        raise AttributeError(f"Model {self._model.model_spec} can convert token id.")

    @request_limit
    @log_async(logger=logger)
    async def count_tokens(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ):
        self._require_ready()
        try:
            return await self._call_wrapper_json(
                getattr(self._model, "async_count_tokens", self._model.count_tokens),
                messages,
                generate_config,
            )
        except Exception as exc:
            return self._safe_model_operation_error(exc, "token_count")

    def get_inference_capabilities(self) -> frozenset[str]:
        self._require_ready()
        return frozenset(self._model.get_inference_capabilities())

    @log_async(logger=logger)
    async def get_reasoning_capabilities(self):
        self._require_ready()
        if not hasattr(self._model, "get_reasoning_capabilities"):
            return {"supports_thinking_budget": False}
        return await self._call_wrapper_json(self._model.get_reasoning_capabilities)

    @rpc_context
    async def engine_control(self, operation: str, options: dict) -> dict:
        from .engine_control import control_replica

        self._require_ready()
        target = self.__dict__.get("_serving_generation")
        if target is not None:
            result = await target.engine_control(operation, options)
        else:
            result = await control_replica(self, operation, options)
        if self.__dict__.get("_serving_generation") is not target:
            return dict(
                success=False,
                error="Serving generation changed during control. Outcome unknown",
            )
        return result

    def supports_agent_cache_lifecycle(self) -> bool:
        self._require_ready()
        supports = getattr(self._model, "supports_agent_cache_lifecycle", None)
        return supports is not None and supports() is True

    @rpc_context
    def supports_execution_handle(self) -> bool:
        return True

    @rpc_context
    def supports_chat_priority(self) -> bool:
        self._require_ready()
        supports = getattr(self._model, "supports_chat_priority", None)
        return supports is not None and supports() is True

    @request_limit(keep_chat_reservation=True)
    @log_async(logger=logger)
    async def prepare_reasoning_request(self, generate_config: Dict):
        self._require_ready()
        try:
            return await self._call_wrapper_json(
                self._model.prepare_reasoning_request, generate_config
            )
        except (ValueError, NotImplementedError) as exc:
            return json_dumps(
                {
                    "error": {
                        "status": 501 if isinstance(exc, NotImplementedError) else 400,
                        "message": str(exc),
                    }
                }
            )

    @request_limit
    @log_async(logger=logger)
    async def prepare_anthropic_request(
        self, messages: List[Dict], generate_config: Dict
    ):
        self._require_ready()
        try:
            return await self._call_wrapper_json(
                getattr(
                    self._model,
                    "async_prepare_anthropic_request",
                    self._model.prepare_anthropic_request,
                ),
                messages,
                generate_config,
            )
        except Exception as exc:
            return self._safe_model_operation_error(exc, "anthropic_prepare")

    @log_async(logger=logger)
    async def get_anthropic_capabilities(self):
        self._require_ready()
        if not hasattr(self._model, "get_anthropic_capabilities"):
            return None

        def _describe():
            from dataclasses import asdict, is_dataclass

            capabilities = self._model.get_anthropic_capabilities()
            description = (
                asdict(capabilities) if is_dataclass(capabilities) else capabilities
            )
            if isinstance(description, dict):
                context_edits = description.get("supported_context_edits")
                if isinstance(context_edits, (set, frozenset)):
                    description["supported_context_edits"] = sorted(context_edits)
            return description

        return await self._call_wrapper_json(_describe)

    async def supports_decision(self) -> bool:
        self._require_ready()
        supports = getattr(self._model, "supports_decision", None)
        return supports is not None and supports()

    @request_limit
    async def decision(self, payload: Dict, request_id: str) -> bytes:
        self._require_ready()
        run = getattr(self._model, "async_decision", None)
        if run is None:
            raise NotImplementedError("This model engine does not support decision")
        return await self._call_wrapper_json(
            run, payload, request_id=request_id, _cancel_async_on_abort=True
        )

    @request_limit
    @log_async(logger=logger)
    async def rerank(
        self,
        documents: List[str],
        query: str,
        top_n: Optional[int],
        max_chunks_per_doc: Optional[int],
        return_documents: Optional[bool],
        return_len: Optional[bool],
        *args,
        **kwargs,
    ):
        self._require_ready()
        kwargs.pop("request_id", None)
        if hasattr(self._model, "rerank"):
            return await self._call_wrapper_json(
                self._model.rerank,
                documents,
                query,
                top_n,
                max_chunks_per_doc,
                return_documents,
                return_len,
                *args,
                **kwargs,
            )
        raise AttributeError(f"Model {self._model.model_spec} is not for reranking.")

    @request_limit
    @log_async(logger=logger, ignore_kwargs=["audio"])
    async def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        **kwargs,
    ):
        self._require_ready()
        kwargs.pop("request_id", None)
        if hasattr(self._model, "transcriptions"):
            return await self._call_wrapper_json(
                getattr(
                    self._model, "async_transcriptions", self._model.transcriptions
                ),
                audio,
                language,
                prompt,
                response_format,
                temperature,
                timestamp_granularities,
                **kwargs,
            )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating transcriptions."
        )

    @request_limit
    @log_async(logger=logger, ignore_kwargs=["audio"])
    async def translations(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        **kwargs,
    ):
        self._require_ready()
        kwargs.pop("request_id", None)
        if hasattr(self._model, "translations"):
            return await self._call_wrapper_json(
                getattr(self._model, "async_translations", self._model.translations),
                audio,
                language,
                prompt,
                response_format,
                temperature,
                timestamp_granularities,
            )
        # A client asking an adapter without a translation method is a request
        # error, like the models that raise InvalidModelRequestError themselves.
        raise InvalidModelRequestError(
            f"Model {self.model_uid()} does not support translations."
        )

    @request_limit
    @xo.generator
    @log_async(logger=logger, ignore_kwargs=["prompt_speech"])
    async def speech(
        self,
        input: str,
        voice: str,
        response_format: str = "mp3",
        speed: float = 1.0,
        stream: bool = False,
        **kwargs,
    ):
        self._require_ready()
        request_id = kwargs.pop("request_id", None)
        call_id = kwargs.pop("_speech_call_id", None)
        if request_id and getattr(self._model, "realtime_native_async", False):
            # Register the disconnect alias on the same RPC task. The wrapper
            # still checks the public ID for duplicates and explicit aborts.
            if call_id is not None and not stream:
                self._add_running_task(call_id)
            kwargs["_priority_request_id"] = request_id
        if hasattr(self._model, "speech"):
            from ..model.utils import resolve_media_seed

            if "seed" in kwargs:
                try:
                    seed = resolve_media_seed(kwargs["seed"])
                except ValueError as e:
                    raise InvalidModelRequestError(str(e)) from e
                if seed is None:
                    kwargs.pop("seed")
                else:
                    kwargs["seed"] = seed

            speech = getattr(self._model, "async_speech", self._model.speech)
            parameters = inspect.signature(speech).parameters
            accepts_kwargs = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
            if "seed" not in parameters and not accepts_kwargs:
                kwargs.pop("seed", None)
            return await self._call_wrapper_binary(
                speech,
                input,
                voice,
                response_format,
                speed,
                stream,
                **kwargs,
            )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating speech."
        )

    @staticmethod
    def _validate_image_request_seeds(seed: Any, n: int) -> None:
        # Scalar ranges differ by engine. Check only per-image lists here,
        # before the adapter can merge server defaults into the request.
        if isinstance(seed, (list, tuple)):
            from ..model.image.utils import validate_image_seed_list

            try:
                validate_image_seed_list(seed, n)
            except ValueError as exc:
                raise InvalidModelRequestError(str(exc)) from exc

    @request_limit
    @log_async(logger=logger)
    async def text_to_image(
        self,
        prompt: str,
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        *args,
        **kwargs,
    ):
        self._require_ready()
        self._validate_image_request_seeds(kwargs.get("seed"), n)
        if hasattr(self._model, "text_to_image"):
            # Get progressor (don't pop request_id, let _call_wrapper handle cancellation)
            request_id = kwargs.get("request_id")
            progressor = kwargs["progressor"] = await self._get_progressor(request_id)  # type: ignore
            with progressor:
                return await self._call_wrapper_json(
                    self._model.text_to_image,
                    prompt,
                    n,
                    size,
                    response_format,
                    *args,
                    **kwargs,
                )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating image."
        )

    @request_limit
    @log_async(logger=logger)
    async def txt2img(
        self,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "txt2img"):
            kwargs.pop("_sdapi_lora_specs", None)
            if "<lora:" in (kwargs.get("prompt") or ""):
                worker = await self._get_worker_ref()
                specs = await worker.list_model_registrations("image", detailed=True)
                kwargs["_sdapi_lora_specs"] = [
                    spec for spec in specs if spec.get("model_family") == "lora"
                ]
            progressor = kwargs["progressor"] = await self._get_progressor(
                kwargs.get("request_id")
            )
            with progressor:
                return await self._call_wrapper_json(
                    self._model.txt2img,
                    **kwargs,
                )
        raise AttributeError(f"Model {self._model.model_spec} is not for txt2img.")

    @request_limit
    @log_async(
        logger=logger,
        ignore_kwargs=["image"],
    )
    async def image_to_image(
        self,
        image: "PIL.Image",
        prompt: str,
        negative_prompt: Optional[str] = None,
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        *args,
        **kwargs,
    ):
        self._require_ready()
        self._validate_image_request_seeds(kwargs.get("seed"), n)
        kwargs["negative_prompt"] = negative_prompt
        if hasattr(self._model, "image_to_image"):
            progressor = kwargs["progressor"] = await self._get_progressor(
                kwargs.pop("request_id", None)
            )
            with progressor:
                return await self._call_wrapper_json(
                    self._model.image_to_image,
                    image,
                    prompt,
                    n,
                    size,
                    response_format,
                    *args,
                    **kwargs,
                )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating image."
        )

    @request_limit
    @log_async(logger=logger)
    async def img2img(
        self,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "img2img"):
            kwargs.pop("_sdapi_lora_specs", None)
            if "<lora:" in (kwargs.get("prompt") or ""):
                worker = await self._get_worker_ref()
                specs = await worker.list_model_registrations("image", detailed=True)
                kwargs["_sdapi_lora_specs"] = [
                    spec for spec in specs if spec.get("model_family") == "lora"
                ]
            progressor = kwargs["progressor"] = await self._get_progressor(
                kwargs.get("request_id")
            )
            with progressor:
                return await self._call_wrapper_json(
                    self._model.img2img,
                    **kwargs,
                )
        raise AttributeError(f"Model {self._model.model_spec} is not for img2img.")

    @request_limit
    @log_async(
        logger=logger,
        ignore_kwargs=["image"],
    )
    async def inpainting(
        self,
        image: "PIL.Image",
        mask_image: "PIL.Image",
        prompt: str,
        negative_prompt: str,
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        *args,
        **kwargs,
    ):
        self._require_ready()
        self._validate_image_request_seeds(kwargs.get("seed"), n)
        kwargs["negative_prompt"] = negative_prompt
        if hasattr(self._model, "inpainting"):
            progressor = kwargs["progressor"] = await self._get_progressor(
                kwargs.pop("request_id", None)
            )
            with progressor:
                return await self._call_wrapper_json(
                    self._model.inpainting,
                    image,
                    mask_image,
                    prompt,
                    n,
                    size,
                    response_format,
                    *args,
                    **kwargs,
                )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating image."
        )

    @request_limit
    @log_async(
        logger=logger,
        ignore_kwargs=["image"],
    )
    async def ocr(
        self,
        image: "PIL.Image",
        *args,
        **kwargs,
    ):
        self._require_ready()
        # A disconnect targets this call, even when the public request ID
        # is absent or shared by all pages of a document.
        self._add_running_task(kwargs.pop("_ocr_call_id", None))
        if hasattr(self._model, "async_ocr"):
            kwargs["_cancel_async_on_abort"] = True
            return await self._call_wrapper_json(
                self._model.async_ocr, image, *args, **kwargs
            )
        if hasattr(self._model, "ocr"):
            # Synchronous adapters still own the image and model until they exit.
            kwargs["_wait_for_sync_on_cancel"] = True
            return await self._call_wrapper_json(
                self._model.ocr,
                image,
                *args,
                **kwargs,
            )
        raise AttributeError(f"Model {self._model.model_spec} is not for ocr.")

    @request_limit
    @log_async(logger=logger, ignore_kwargs=["file_bytes"])
    async def docanalyze(
        self,
        file_bytes: bytes,
        file_name: str,
        *args,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "docanalyze"):
            return await self._call_wrapper_json(
                self._model.docanalyze,
                file_bytes,
                file_name,
                *args,
                **kwargs,
            )
        raise AttributeError(f"Model {self._model.model_spec} is not for docanalyze.")

    @rpc_context
    @request_limit
    async def decide(self, payload: dict, *, request_id: Optional[str] = None) -> bytes:
        from ..model.decision.runtime import DecisionModel
        from .exceptions import InvalidModelRequestError

        self._require_ready()
        if not isinstance(self._model, DecisionModel):
            raise InvalidModelRequestError(
                "The requested model does not support decision inference."
            )
        return await self._call_wrapper_json(
            getattr(self._model, "async_decide", self._model.decide),
            payload,
            _priority_request_id=request_id,
            _wait_for_sync_on_cancel=True,
        )

    @request_limit
    @log_async(logger=logger, ignore_kwargs=["image"])
    async def infer(
        self,
        *args,
        **kwargs,
    ):
        self._require_ready()
        kwargs.pop("request_id", None)
        if hasattr(self._model, "infer"):
            return await self._call_wrapper_json(
                self._model.infer,
                *args,
                **kwargs,
            )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for flexible infer."
        )

    @request_limit
    @log_async(logger=logger)
    async def text_to_video(
        self,
        prompt: str,
        n: int = 1,
        *args,
        **kwargs,
    ):
        self._require_ready()
        progressor = kwargs["progressor"] = await self._get_progressor(
            kwargs.pop("request_id", None)
        )
        with progressor:
            if hasattr(self._model, "text_to_video"):
                return await self._call_wrapper_json(
                    self._model.text_to_video,
                    prompt,
                    n,
                    *args,
                    **kwargs,
                )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating video."
        )

    @request_limit
    @log_async(logger=logger, ignore_kwargs=["video"])
    async def image_to_video(
        self,
        image: "PIL.Image",
        prompt: str,
        negative_prompt: Optional[str] = None,
        n: int = 1,
        *args,
        **kwargs,
    ):
        self._require_ready()
        kwargs["negative_prompt"] = negative_prompt
        progressor = kwargs["progressor"] = await self._get_progressor(
            kwargs.pop("request_id", None)
        )
        with progressor:
            if hasattr(self._model, "image_to_video"):
                return await self._call_wrapper_json(
                    self._model.image_to_video,
                    image,
                    prompt,
                    n,
                    *args,
                    **kwargs,
                )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating video from image."
        )

    @request_limit
    @log_async(logger=logger)
    async def flf_to_video(
        self,
        first_frame: "PIL.Image.Image",
        last_frame: "PIL.Image.Image",
        prompt: str,
        negative_prompt: Optional[str] = None,
        n: int = 1,
        *args,
        **kwargs,
    ):
        self._require_ready()
        kwargs["negative_prompt"] = negative_prompt
        progressor = kwargs["progressor"] = await self._get_progressor(
            kwargs.pop("request_id", None)
        )
        with progressor:
            if hasattr(self._model, "firstlastframe_to_video"):
                return await self._call_wrapper_json(
                    self._model.firstlastframe_to_video,
                    first_frame,
                    last_frame,
                    prompt,
                    n,
                    *args,
                    **kwargs,
                )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for creating video from first-last-frame."
        )

    @request_limit
    @xo.generator
    @log_async(logger=logger, ignore_kwargs=["image"])
    async def image_to_mesh(
        self,
        *,
        image: bytes,
        seed: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        request_id: Optional[str] = None,
        textured: bool = False,
    ):
        self._require_ready()
        generate = getattr(self._model, "image_to_mesh", None)
        if generate is None:
            raise InvalidModelRequestError(
                "The selected model does not support image-to-mesh generation."
            )
        if textured and not getattr(
            getattr(self._model, "model_family", None), "supports_mesh_texture", False
        ):
            raise InvalidModelRequestError(
                "The selected model does not support textured mesh generation."
            )
        if request_id and hasattr(self._model, "register_request"):
            self._model.register_request(request_id)
        try:
            progressor = await self._get_progressor(request_id)
            with progressor:
                return await self._call_wrapper_binary(
                    generate,
                    image,
                    seed=seed,
                    num_inference_steps=num_inference_steps,
                    progressor=progressor,
                    request_id=request_id,
                    _wait_for_sync_on_cancel=True,
                    **({"textured": True} if textured else {}),
                )
        finally:
            if request_id and hasattr(self._model, "unregister_request"):
                self._model.unregister_request(request_id)

    @request_limit
    @log_async(logger=logger, ignore_kwargs=["image", "video"])
    async def world_generate(
        self,
        prompt: str,
        image: Optional[str] = None,
        video: Optional[str] = None,
        generation_config: Optional[Dict[str, Any]] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        *args,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "world_generate"):
            request_id = kwargs.get("request_id")
            if request_id and hasattr(self._model, "register_request"):
                self._model.register_request(request_id)
            try:
                progressor = kwargs["progressor"] = await self._get_progressor(
                    request_id
                )
                with progressor:
                    return await self._call_wrapper_json(
                        self._model.world_generate,
                        prompt,
                        image,
                        video,
                        generation_config,
                        model_kwargs,
                        *args,
                        _wait_for_sync_on_cancel=True,
                        **kwargs,
                    )
            finally:
                if request_id and hasattr(self._model, "unregister_request"):
                    self._model.unregister_request(request_id)
        raise AttributeError(
            f"Model {self._model.model_spec} is not for world generation."
        )

    async def record_metrics(self, name, op, kwargs):
        worker_ref = await self._get_worker_ref()
        await worker_ref.record_metrics(name, op, kwargs)

    async def _report_scheduler_metrics(self) -> None:
        """Publish the replica's scheduler gauges from its stable public actor."""
        while True:
            await asyncio.sleep(SCHEDULER_METRICS_INTERVAL)
            try:
                await self._export_scheduler_metrics()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug(
                    "Failed to report scheduler metrics for %s", self, exc_info=True
                )

    def get_scheduler_metrics(self) -> Optional[Tuple[int, List[Dict[str, Any]]]]:
        """Read the local engine, including its own in-flight request count."""
        if self._model_state != "ready":
            return None
        read = getattr(self._model, "scheduler_metrics", None)
        samples = read() if callable(read) else []
        prefill = ModelActor.get_prefill_metrics(self)
        if prefill is not None:
            # Keep XL counters out of the per-request routing probe payload.
            if ModelActor.is_vllm_backend(self):
                gate = getattr(self._model, "_prefill", None)
                if gate is not None:
                    prefill = {**prefill, **gate.xl_metrics()}
            # A single admission queue spans all engine cores.
            samples = [*samples, {"engine_index": -1, "fresh": True, **prefill}]
        return self._serve_count, samples

    def get_prefill_metrics(self) -> Optional[Dict[str, float]]:
        read = getattr(self._model, "prefill_metrics", None)
        values = read() if callable(read) else None
        return values if isinstance(values, dict) else None

    def _runtime_prefill_load(self) -> Optional[dict]:
        # Keep diagnostics JSON-safe even for third-party reporters.
        try:
            metrics = self.get_prefill_metrics()
            if not metrics:
                return None
            return {
                key: value
                for key in (
                    "pending_prefill_tokens",
                    "prefill_tokens_per_second",
                    "waiting_long_prefills",
                    "oldest_prefill_wait_seconds",
                )
                if (value := metrics.get(key)) is not None
                and type(value) in (int, float)
                and math.isfinite(value)
                and value >= 0
            } or None
        except Exception:
            logger.debug("Prefill load unavailable for %s", self, exc_info=True)
            return None

    async def get_runtime_load(self) -> Optional[dict]:
        """Read the serving engine without enabling autoscaling or reserving work."""
        if self._model_state != "ready":
            return None
        target = self.__dict__.get("_serving_generation")
        if target is not None:
            snapshot = await target.get_runtime_load()
            if snapshot is None:
                return None
        else:
            native = None
            read = getattr(self._model, "runtime_load", None)
            if callable(read):
                try:
                    sample = read()
                    if inspect.isawaitable(sample):
                        sample = await sample
                    if isinstance(sample, RuntimeLoad):
                        native = sample.as_dict()
                except Exception:
                    logger.debug("Native load unavailable for %s", self, exc_info=True)
            snapshot = {
                "engine": self._metrics_labels["engine"],
                "native": native,
                "prefill": self._runtime_prefill_load(),
            }
        if (
            self._model_state != "ready"
            or self.__dict__.get("_serving_generation") is not target
        ):
            return None
        # The anchor counts reservations and forwarded requests, including
        # streams still draining on an older generation. Do not add them twice.
        return {
            **snapshot,
            "in_flight": _count_replica_work(self),
            "request_limit": (
                None if self._request_limits == float("inf") else self._request_limits
            ),
        }

    async def _export_scheduler_metrics(self) -> None:
        if not self._publishes_scheduler_metrics or self._model_state != "ready":
            return

        target = self.__dict__.get("_serving_generation")
        if target is None:
            snapshot = self.get_scheduler_metrics()
        else:
            try:
                snapshot = await xo.wait_for(
                    target.get_scheduler_metrics(), timeout=SCHEDULER_METRICS_INTERVAL
                )
            except AttributeError:
                # A replacement running an older Xinference can serve requests
                # without supporting scheduler metrics.
                snapshot = (0, [])
            if self.__dict__.get("_serving_generation") != target:
                return
        if snapshot is None:
            return
        serve_count, samples = snapshot
        if target is not None:
            # The public actor still handles peer probes after replacement.
            # Its cumulative count survives changes of serving generation.
            gate = getattr(self._model, "_prefill", None)
            if gate is not None and getattr(gate, "_large_prefill", None) is not None:
                replica = next((s for s in samples if s["engine_index"] == -1), None)
                if replica is None:
                    replica = {"engine_index": -1, "fresh": True}
                    samples.append(replica)
                replica["xl_prefill_blocked_actor"] = gate.xl_stats["blocked_actor"]

        # Only the public actor writes these series. Its index inventory
        # survives replacement pool exits, and its sequential writes prevent
        # a delayed report from overwriting a newer round.
        reported: Dict[int, Any] = self.__dict__.setdefault(
            "_scheduler_metrics_series", {}
        )
        current = {sample["engine_index"] for sample in samples}
        for index in reported.keys() - current:
            await self._set_scheduler_gauges(index, _ZERO_SCHEDULER_GAUGES)
            reported.pop(index)
        for sample in samples:
            index = sample["engine_index"]
            generation = (target, sample.get("generation"))
            replaced = index in reported and reported[index] != generation
            if sample["fresh"]:
                values = sample
                if replaced and index == -1:
                    # An older generation can omit cumulative prefill gauges.
                    from .metrics import PREFILL_GAUGES

                    values = {**dict.fromkeys(PREFILL_GAUGES, 0), **sample}
            elif not serve_count or replaced:
                values = _ZERO_SCHEDULER_GAUGES
            else:
                # Preserve the serving engine's last sample while it is busy.
                continue
            # Record the index before the first write in case stop cancels it.
            reported[index] = generation
            await self._set_scheduler_gauges(index, values)

    async def _set_scheduler_gauges(self, index: int, values: Dict[str, Any]) -> None:
        replica_model_uid = self._replica_model_uid
        if replica_model_uid is None:
            return
        worker = await self._get_worker_ref()
        if index == -1 and values is _ZERO_SCHEDULER_GAUGES:
            from .metrics import PREFILL_GAUGES

            values = {key: 0 for key in PREFILL_GAUGES}
        labels = {
            **self._metrics_labels,
            "engine_index": "replica" if index == -1 else str(index),
        }
        await worker.record_vllm_scheduler_gauges(
            replica_model_uid, self.address, os.getpid(), labels, values
        )

    async def _stop_scheduler_metrics(self) -> None:
        task = self.__dict__.get("_scheduler_metrics_task")
        if task is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        reported = self.__dict__.pop("_scheduler_metrics_series", {})
        for index in reported:
            try:
                await self._set_scheduler_gauges(index, _ZERO_SCHEDULER_GAUGES)
            except Exception:
                logger.debug("Failed to zero scheduler metrics", exc_info=True)

    async def get_pending_requests_count(self):
        return self._pending_requests.qsize()

    def _has_redistributable_batch(self) -> bool:
        batch = self.__dict__.get("_replica_batch")
        return batch is not None and batch.supports_batch_redistribution()

    def _mark_replica_activity(self) -> None:
        self._replica_idle_since = time.monotonic()

    async def _close_engine_load_reporting(self) -> None:
        executor = self.__dict__.pop("_decision_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)
        reporter = self.__dict__.get("_engine_load_reporter")
        close = getattr(reporter, "close_engine_load_reporting", None)
        if close is not None:
            await close()

    async def _read_engine_load(self) -> Optional[EngineLoad]:
        reporter = self.__dict__.get("_engine_load_reporter")
        if reporter is None:
            return EngineLoad()
        try:
            snapshot = reporter.get_engine_load()
            if inspect.isawaitable(snapshot):
                snapshot = await snapshot
            if snapshot is None:
                return None
            validate_engine_load(snapshot)
            return snapshot
        except Exception:
            logger.debug("Could not read engine load for %s", self, exc_info=True)
            return None

    def _can_report_replica_load(self) -> bool:
        return (
            self._model_state == "ready"
            and not self.__dict__.get("_replica_draining")
            and self.__dict__.get("_replica_concurrency") is not None
        )

    async def get_replica_load(self) -> Optional[ReplicaLoad]:
        if not self._can_report_replica_load():
            return None
        engine = await self._read_engine_load()
        if not self._can_report_replica_load():
            return None
        serial = self.__dict__.get("_serialized_replica_admission")
        if serial is not None:
            queued = serial.queue.qsize()
            oldest_wait = serial.queue.oldest_wait()
            if engine is None:
                if not queued:
                    return None
                return ReplicaLoad(
                    queued, oldest_wait, 0, engine_running=int(serial.running)
                )
            running = max(serial.running, engine.running)
            return ReplicaLoad(
                queued,
                oldest_wait,
                (
                    max(0, serial.slots - running)
                    if _count_replica_work(self) < self._request_limits
                    else 0
                ),
                engine.waiting,
                engine.backlog_seconds,
                running,
            )
        queued, oldest_wait = (
            self._replica_batch.batch_queue_load()
            if self._has_redistributable_batch()
            else (0, 0.0)
        )
        if engine is None and not queued:
            return None
        if engine is None:
            return ReplicaLoad(queued, oldest_wait, 0)
        spare = self._replica_concurrency - _count_replica_work(self)
        runtime = self.__dict__.get("_realtime_runtime")
        if runtime is not None:
            spare = min(
                spare,
                runtime.limits.max_sessions
                - runtime.active_count
                - getattr(runtime, "pending_admissions", 0),
            )
        return ReplicaLoad(
            queued,
            oldest_wait,
            max(0, spare),
            *engine,
        )

    async def get_embedding_load(self):
        load = await self.get_replica_load()
        return tuple(load) if load is not None else None

    def redistribute_replica_requests(self, target, limit: int) -> int:
        if not self._can_report_replica_load():
            return 0
        serial = self.__dict__.get("_serialized_replica_admission")
        if serial is not None:
            moved = serial.queue.redirect(target, limit, 0.01)
        elif self._has_redistributable_batch():
            moved = self._replica_batch.redirect_batch_waiters(target, limit)
        else:
            return 0
        if moved:
            logger.debug(
                "Redistributed %d queued requests from %s to %s",
                moved,
                self,
                target,
            )
        return moved

    def redistribute_embedding_requests(self, target, limit: int) -> int:
        return self.redistribute_replica_requests(target, limit)

    async def scale_in_registration(self) -> str:
        """Identify this actor even if the pool address and UID are reused."""
        if "_scale_in_registration" not in self.__dict__:
            self._scale_in_registration = uuid.uuid4().hex
        return self._scale_in_registration

    async def begin_replica_drain(
        self, idle_seconds: float, ticket: Optional[Tuple[str, int]] = None
    ) -> bool:
        if ticket is not None:
            registration, sequence = ticket
            if (
                registration != await self.scale_in_registration()
                or sequence <= self.__dict__.get("_scale_in_sequence", 0)
                or sequence <= self.__dict__.get("_scale_in_fenced", 0)
            ):
                return False
            # Even a refused attempt is consumed. A delayed retry cannot
            # start draining once the replica happens to become idle.
            self._scale_in_sequence = sequence
        if not self._replica_is_idle(idle_seconds):
            streams = self.__dict__.get("_request_streams", {})
            native_next = self.__dict__.get("_native_stream_next", {})
            if streams or native_next:
                logger.debug(
                    "Replica %s cannot drain while it owns request streams %s and native stream reads %s",
                    self._replica_model_uid,
                    tuple(streams),
                    tuple(native_next),
                )
            return False
        engine = await self._read_engine_load()
        if engine is None or engine.waiting or engine.running:
            return False
        if ticket is not None and (
            self._scale_in_sequence != ticket[1]
            or self.__dict__.get("_scale_in_fenced", 0) >= ticket[1]
        ):
            return False
        if not self._replica_is_idle(idle_seconds):
            return False
        self._scale_in_ticket = ticket
        self._replica_draining = True
        return True

    async def begin_embedding_drain(self, idle_seconds: float) -> bool:
        return await self.begin_replica_drain(idle_seconds)

    async def preserve_replica_prefix_cache(
        self,
        lease: str,
        ticket: Optional[Tuple[str, int]] = None,
        cache: Optional[xo.ActorRefType] = None,
    ) -> None:
        if (
            not self.__dict__.get("_replica_draining")
            or ticket != self.__dict__.get("_scale_in_ticket")
            or (
                ticket is not None
                and self.__dict__.get("_scale_in_fenced", 0) >= ticket[1]
            )
            or self.__dict__.get("_scale_in_export") is not None
            or self.__dict__.get("_scale_in_lease") is not None
        ):
            raise RuntimeError(
                "Replica must be draining under this request before handing off its KV cache"
            )
        preserve = getattr(self._model, "preserve_replica_prefix_cache", None)
        if preserve is None:
            raise RuntimeError("Replica engine does not support KV cache handoff")
        if ticket is not None and cache is not None:
            # Remember this export even if its reply is lost. The Worker
            # owns release from preparation through rollback or process exit.
            self._scale_in_lease = (cache, lease)
        settled = asyncio.Event()
        self._scale_in_export: Optional[asyncio.Event] = settled
        try:
            await preserve(lease)
        finally:
            self._scale_in_export = None
            settled.set()

    async def settle_scale_in_drain(self, ticket: Tuple[str, int]) -> bool:
        """Fence the attempt and wait for export, keeping admission closed."""
        registration, sequence = ticket
        if registration != await self.scale_in_registration():
            return False
        # Fence delayed begin/export calls even when begin has not arrived.
        # Only a matching rollback can clear the retained lease and ticket.
        self._scale_in_fenced = max(self.__dict__.get("_scale_in_fenced", 0), sequence)
        current = self.__dict__.get("_scale_in_ticket")
        if current != ticket:
            return current is None
        settled = self.__dict__.get("_scale_in_export")
        if settled is not None:
            # Keep admission closed until the exporter stops using the lease.
            await settled.wait()
        return self._scale_in_ticket in (None, ticket)

    async def resume_scale_in_drain(self, ticket: Tuple[str, int]) -> bool:
        """Reopen only after the Worker rechecked the captured process group."""
        if (
            self.__dict__.get("_scale_in_registration") != ticket[0]
            or self.__dict__.get("_scale_in_fenced") != ticket[1]
            or self.__dict__.get("_scale_in_export") is not None
        ):
            return False
        current = self.__dict__.get("_scale_in_ticket")
        if current != ticket:
            return current is None
        self.__dict__.pop("_scale_in_lease", None)
        self._scale_in_ticket = None
        self.cancel_replica_drain()
        return True

    def _replica_is_idle(self, idle_seconds: float) -> bool:
        return (
            self._can_report_replica_load()
            and not _count_replica_work(self)
            and not self.__dict__.get("_request_streams")
            and not self.__dict__.get("_native_stream_next")
            and not self.__dict__.get("_realtime_file_streams")
            and (
                not self._has_redistributable_batch()
                or not self._replica_batch.batch_queue_load()[0]
            )
            and time.monotonic() - self._replica_idle_since >= idle_seconds
        )

    def cancel_replica_drain(self) -> None:
        if self.__dict__.get("_scale_in_ticket") is not None:
            return
        self._replica_draining = False
        self._mark_replica_activity()

    def cancel_embedding_drain(self) -> None:
        self.cancel_replica_drain()

    def _can_accept_chat_request(self) -> bool:
        if (
            self._model_state != "ready"
            or self.__dict__.get("_replica_draining")
            or self.__dict__.get("_kv_reload_gate") is not None
            or not _has_request_capacity(self)
        ):
            return False
        if (
            self.__dict__.get("_serving_generation") is not None
            and self._limited_kv_handoff()
        ):
            capacity = self._kv_capacity
            return capacity is None or _count_replica_work(self) < capacity
        get_capacity = getattr(self._model, "get_max_concurrent_requests", None)
        capacity = get_capacity() if get_capacity is not None else None
        reserved = _pending_chat_reservations(self)
        return capacity is None or self._serve_count + reserved < capacity

    async def can_accept_chat_request(self) -> bool:
        return self._can_accept_chat_request()

    def get_large_prefill_capacity(self) -> Optional[int]:
        """Return spare slots, or None if this replica cannot report capacity."""
        gate = getattr(self._model, "_prefill", None)
        if gate is None or getattr(gate, "_large_prefill", None) is None:
            return None
        if (
            not self._can_accept_chat_request()
            or self.__dict__.get("_serving_generation") is not None
        ):
            gate.xl_stats["blocked_actor"] += 1
            return 0
        slots = gate.large_prefill_capacity()
        capacity = cast("VLLMBackend", self._model).get_max_concurrent_requests()
        limit = (
            min(self._request_limits, capacity) if capacity else self._request_limits
        )
        # Keep one slot for regular arrivals between measurements.
        available = int(max(0, min(slots, limit - _count_replica_work(self) - 1)))
        if slots and not available:
            gate.xl_stats["blocked_actor"] += 1
        return available

    async def get_chat_prefill_load(
        self, *, include_timings: bool = False
    ) -> tuple[
        Optional[int], Optional[Dict[str, float]], Optional[tuple[float, float]]
    ]:
        # Only cache-aware routing needs a timing snapshot. Keep simple
        # load probes independent of timing collection.
        if include_timings:
            load, timings = await self.get_chat_routing_cost()
        else:
            load, timings = await self.get_chat_routing_load(), None
        return load, self.get_prefill_metrics(), timings

    async def get_chat_routing_load(self) -> Optional[int]:
        if not self._can_accept_chat_request():
            return None
        return _count_replica_work(self)

    async def get_chat_routing_cost(
        self,
    ) -> tuple[Optional[int], Optional[tuple[float, float]]]:
        return await self.get_chat_routing_load(), self._routing_timings.snapshot()

    async def get_chat_routing_tokens(
        self, messages: List[Dict], config: Dict
    ) -> Optional[List[int]]:
        self._require_ready()
        render = getattr(self._model, "get_chat_routing_tokens", None)
        if render is not None:
            return await render(messages, config)
        return None

    async def reserve_reroutable_chat(
        self, pair: tuple, prefix: str, reservation_id: str
    ) -> bool:
        if not await self.reserve_chat_request(reservation_id):
            return False
        self.__dict__.setdefault("_prefill_routes", {})[reservation_id] = PrefillRoute(
            pair, prefix, reservation_id
        )
        return True

    async def reserve_prefill_transfer(
        self, reservation_id: str, deadline: float
    ) -> bool:
        # Recheck pressure in the same loop turn as the actual reservation.
        if not self.get_large_prefill_capacity():
            return False
        gate = cast("VLLMBackend", self._model)._prefill
        if (
            gate is None
            or gate._large_prefill is None
            or gate._large_prefill.reselect is None
        ):
            return False
        remaining = min(deadline - time.time(), gate.policy.timeout_ms / 1000)
        if remaining <= 0 or not await self.reserve_chat_request(reservation_id):
            return False
        reserved_at = time.monotonic()
        self.__dict__.setdefault("_prefill_routes", {})[reservation_id] = PrefillRoute(
            deadline=reserved_at + remaining, reserved_at=reserved_at
        )
        return True

    async def reserve_chat_request(self, reservation_id: str) -> bool:
        if reservation_id in self._chat_reservations:
            return True
        if not self._can_accept_chat_request():
            return False
        # A timed-out RPC or a disconnected REST process can lose the reply.
        self._chat_reservations[reservation_id] = asyncio.get_running_loop().call_later(
            _CHAT_RESERVATION_TTL, self.release_chat_reservation, reservation_id
        )
        return True

    def release_chat_reservation(self, reservation_id: str) -> None:
        self.__dict__.get("_prefill_routes", {}).pop(reservation_id, None)
        timer = self._chat_reservations.pop(reservation_id, None)
        if timer is not None:
            self._chat_preflight_reservations.discard(reservation_id)
            timer.cancel()
            if "_replica_idle_since" in self.__dict__:
                self._mark_replica_activity()

    @log_async(logger=logger)
    async def free_model_cache(self, request_id: str):
        """Free the seq kvcache reference count of the vLLM model."""
        from ..model.llm.vllm.core import VLLMChatModel as LLMVLLMChatModel
        from ..model.llm.vllm.core import VLLMModel as LLMVLLMModel

        if isinstance(self._model, LLMVLLMModel) or isinstance(
            self._model, LLMVLLMChatModel
        ):
            # self._model.free_seq_cache(request_id)
            engine = self._model._engine
            inner_engine = getattr(engine, "engine", None)
            scheduler = getattr(engine, "scheduler", None) or getattr(
                inner_engine, "scheduler", None
            )
            if scheduler:
                scheduler[0].free_seq_cache(request_id)

    @log_async(logger=logger)
    async def set_unpin_handler(
        self, model_uid: str, request_id: str, pd_model_actor_address: str
    ):
        """Set the unpin handle of the vLLM model."""
        from ..model.llm.vllm.core import VLLMChatModel as LLMVLLMChatModel
        from ..model.llm.vllm.core import VLLMModel as LLMVLLMModel

        if isinstance(self._model, LLMVLLMModel) or isinstance(
            self._model, LLMVLLMChatModel
        ):
            # For XavierEngine, need to access internal engine's scheduler
            # XavierEngine.engine -> XavierInternalEngine.scheduler
            engine = self._model._engine
            inner_engine = getattr(engine, "engine", None)
            scheduler = getattr(engine, "scheduler", None) or getattr(
                inner_engine, "scheduler", None
            )
            if scheduler:
                await scheduler[0].set_unpin_handler(
                    model_uid, request_id, pd_model_actor_address
                )
                logger.debug(
                    f"[PDModelActor] Set unpin handle for request {request_id} with pd model actor {pd_model_actor_address}"
                )

    @request_limit
    @log_async(logger=logger)
    async def controlnet_module_list(
        self,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "controlnet_module_list"):
            return await self._call_wrapper_json(
                self._model.controlnet_module_list,
                **kwargs,
            )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for controlnet_module_list."
        )

    @request_limit
    @log_async(logger=logger)
    async def controlnet_control_types(
        self,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "controlnet_control_types"):
            return await self._call_wrapper_json(
                self._model.controlnet_control_types,
                **kwargs,
            )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for controlnet_control_types."
        )

    @request_limit
    @log_async(logger=logger)
    async def controlnet_detect(
        self,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "controlnet_detect"):
            return await self._call_wrapper_json(
                self._model.controlnet_detect,
                **kwargs,
            )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for controlnet_detect."
        )

    @request_limit
    @log_async(logger=logger)
    async def controlnet_model_list(
        self,
        **kwargs,
    ):
        self._require_ready()
        if hasattr(self._model, "controlnet_model_list"):
            return await self._call_wrapper_json(
                self._model.controlnet_model_list,
                **kwargs,
            )
        raise AttributeError(
            f"Model {self._model.model_spec} is not for controlnet_model_list."
        )


class ModelGenerationActor(ModelActor):
    """A fresh interpreter loads the model wrapper from its installed package."""

    _publishes_scheduler_metrics = False

    def __init__(self, snapshot, supervisor_address, worker_address):
        from .model_generation import build_generation_model

        super().__init__(
            supervisor_address,
            worker_address,
            build_generation_model(snapshot),
            xavier_config=snapshot.get("xavier_config"),
            replica_model_uid=snapshot["model_uid"],
            model_engine=snapshot.get("model_engine", snapshot["engine"]),
            request_limits=snapshot["request_limits"],
            model_python_executable=snapshot.get("model_python_executable"),
            assistant_setup_id=snapshot.get("assistant_setup_id"),
        )
