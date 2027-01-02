# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Keep one public actor address while replacing its serving process.

An inference request, including its iterator, belongs to exactly one generation.
For a shared KV pool the two schedulers own disjoint writable blocks.
"""

import asyncio
import copy
import importlib
import inspect
import json
import logging
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

import xoscar as xo
from xoscar.api import IteratorWrapper

from .exceptions import RequestIdConflictError

logger = logging.getLogger(__name__)

_FORWARDED_RETIREMENT_ERROR = (
    "Retirement wait did not reach the original model actor; "
    "restart the model with a supporting Xinference version"
)

# These messages operate on the stable address, rather than on the serving
# generation. In particular, iterator messages and serving-slot releases from
# streams accepted before cutover must still reach their original actor.
LOCAL_METHODS = {
    "abort_request",
    "get_worker_binding",
    "rebind_worker",
    "rebind_model_generations",
    "get_reload_status",
    "begin_generation_reload",
    "commit_model_generation",
    "replace_kv_generation",
    "wait_for_generation_retirement",
    "model_generation_protocol",
    "create_generation_cache",
    "discard_generation_cache",
    "generation_serve_count",
    "decrease_serve_count",
    "kv_stream_aborted",
    "release_generation_slot",
    "get_pid",
    "get_pool_addresses",
    "stop",
    "close_model_generations",
    "fail_generation_reload",
    "handle_generation_pool_exit",
    "get_scheduler_metrics",
}


def _generation_key(ref):
    return "initial" if ref is None else ref.uid


@dataclass(eq=False)
class _KVRequest:
    request_id: str
    pending_stream_id: Optional[str]
    target: Any
    cancelled: bool = False
    lease: Optional[str] = None
    execution_handle: Optional[str] = None


def _check_generation_capacity(model, caches, config, reused):
    """Leave the serving engine its configured budget before starting a peer.

    This deliberately refuses unknown driver ownership and tight budgets. It
    never allocates a reservation buffer that could itself starve live requests.
    """
    import psutil

    from ..model.llm.weight_cache import _gpu_memory_snapshot

    def tree(pid):
        return {
            pid,
            *(child.pid for child in psutil.Process(pid).children(recursive=True)),
        }

    cache = model._weight_cache
    cache_pids = tree(cache.process.pid)
    engine_pids = tree(os.getpid()) - cache_pids
    for owned in caches:
        if owned.process is not None:
            engine_pids -= tree(owned.process.pid)
    original = model._reload_config
    handoff = getattr(model, "_kv_handoff", False)
    engine = model._weight_cache_engine
    fraction_field = (
        "gpu_memory_utilization" if engine == "vllm" else "mem_fraction_static"
    )
    default_fraction = 0.9
    margin = 1024**3
    checked = 0
    for index, (total, free, processes) in _gpu_memory_snapshot().items():
        owners = cache_pids | engine_pids
        if not cache_pids.intersection(processes):
            continue
        if (
            not 0 <= free <= total
            or not engine_pids.intersection(processes)
            or any(
                processes[pid] is None or not 0 <= processes[pid] <= total
                for pid in owners.intersection(processes)
            )
        ):
            raise ValueError(
                "Cannot safely account for the serving engine's GPU memory"
            )
        weights = sum(processes[pid] for pid in cache_pids.intersection(processes))
        current = weights + sum(
            processes[pid] for pid in engine_pids.intersection(processes)
        )
        if weights <= 0 or current <= weights:
            raise ValueError(
                "Cannot safely account for the serving engine's GPU memory"
            )

        def budget(settings):
            fraction = float(settings.get(fraction_field) or default_fraction)
            # Explicit KV allocations can exceed the fractional budget. Leave
            # space for retained weights plus execution/context allocations.
            kv_bytes = (
                int(settings.get("kv_cache_memory_bytes") or 0)
                if engine == "vllm"
                else 0
            )
            return max(int(total * fraction), kv_bytes + weights + margin)

        if handoff:
            # Free memory already excludes the live runtime, weights and pool.
            # Only the original actor's PID tree owns the fixed KV allocation.
            # Estimate one more runtime from the serving ranks. vLLM still
            # enforces its own memory fraction at device initialization.
            fraction = float(config.get(fraction_field) or default_fraction)
            # vLLM checks the fraction separately, after initializing CUDA
            # and NCCL. Use the serving rank's measured startup requirements.
            # The daemon's total footprint is an upper bound
            # on the IPC weights credited by vLLM.
            startup = math.ceil(total * fraction) - weights if engine == "vllm" else 0
            records = [
                model._kv_generation / f"{pid}.startup"
                for pid in engine_pids.intersection(processes)
            ]
            measurements = [
                json.loads(record.read_text()) for record in records if record.exists()
            ]
            if len(measurements) != 1:
                raise ValueError(f"Cannot identify the serving KV rank on GPU {index}")
            measured, kv_bytes = measurements[0]
            startup = max(startup, measured)
            if free + kv_bytes < startup:
                raise ValueError(
                    f"Insufficient GPU memory on GPU {index} for vLLM startup "
                    f"with gpu_memory_utilization={fraction}. "
                    f"Need {(startup - kv_bytes) / 1024**3:.2f} GiB free, "
                    f"have {free / 1024**3:.2f} GiB. Free GPU memory or launch "
                    "with a lower gpu_memory_utilization before upgrading."
                )
            execution = current - weights
            if getattr(model, "_kv_pool", None) is not None:
                execution -= kv_bytes
            if execution <= 0:
                raise ValueError("Cannot safely account for the serving KV runtime")
            required = max(execution, margin) + margin
        else:
            reserve = max(0, budget(original) - current)
            candidate = budget(config)
            if reused:
                candidate -= weights
            else:
                # Preload can temporarily hold another copy while transferring
                # weights. Keep that allowance outside the old engine's budget.
                candidate = max(candidate, 2 * weights)
            required = candidate + reserve + margin
        if free < required:
            raise ValueError(
                f"Insufficient GPU memory for uninterrupted replacement on GPU {index}: "
                f"{free / 1024**3:.2f} GiB free, at least {required / 1024**3:.2f} GiB required "
                "while preserving the serving engine's memory budget. "
                "Use a smaller target memory budget or a GPU with more free memory."
            )
        checked += 1
    ranks = int(
        cache.config.get("tensor_parallel_size", cache.config.get("tp_size", 1))
    )
    # SGLang may have resolved a native KV layout after starting a TP x PP
    # weight daemon. The weights still span every stage in that case.
    if handoff or engine == "sglang":
        ranks *= int(
            cache.config.get("pipeline_parallel_size", cache.config.get("pp_size", 1))
        )
    if checked != ranks:
        raise ValueError(
            "Cannot safely account for every serving GPU. Expose driver process "
            "memory accounting before replacing the model; the current engine remains serving."
        )


def _generation_probe_timeout(model) -> float:
    if (
        getattr(model, "_kv_handoff", False)
        and getattr(model, "_weight_cache_engine", None) == "sglang"
    ):
        from ..model.llm.sglang.kv_handoff import health_timeout

        # Allow for aiohttp's whole-second rounding and actor RPC overhead.
        return health_timeout() + 2
    return 1


class ModelGenerationMixin:
    if TYPE_CHECKING:
        uid: bytes
        address: str
        _serve_count: int
        _n_worker: Optional[int]
        _request_limits: float
        _metrics_labels: Dict[str, str]

        def _get_weight_cached_model(self) -> Any: ...

        def _require_ready(self) -> None: ...

        async def validate_reload(self, config: Dict[str, Any]) -> Dict[str, Any]: ...

        async def record_metrics(self, *args: Any) -> None: ...

    async def _drain_engine_controls(self):
        # Control calls do not consume an inference slot. Their native work
        # may still own the scheduler after the calling RPC was cancelled.
        lock = self.__dict__.get("_engine_control_lock")
        if lock is not None:
            async with lock:
                pass

    async def close_model_generations(self):
        await self._drain_engine_controls()
        tasks = tuple(self.__dict__.get("_generation_retirement_tasks", ()))
        for name in ("_kv_release_task", "_kv_metrics_task"):
            task = self.__dict__.pop(name, None)
            if task is not None:
                tasks += (task,)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for ref in [
            self.__dict__.get("_serving_generation"),
            *self.__dict__.get("_retiring_generations", []),
        ]:
            if ref is not None:
                try:
                    await ref.stop()
                except Exception:
                    pass

    kv_handoff_protocol = 5
    sglang_kv_handoff_protocol = 1
    _kv_pending_replies = 0

    @classmethod
    def kv_protocol_for(cls, engine: str) -> int:
        return (
            cls.sglang_kv_handoff_protocol
            if engine == "sglang"
            else cls.kv_handoff_protocol
        )

    def model_generation_protocol(self) -> int:
        return 1

    def _block_kv_request(self, request_id: str, block_duration: float) -> None:
        # Retain the abort window at the stable actor across a cutover.
        blocked = self.__dict__.setdefault("_kv_blocked", {})
        timer = blocked.pop(request_id, None)
        if timer is not None:
            timer.cancel()
        if block_duration > 0:
            blocked[request_id] = asyncio.get_running_loop().call_later(
                block_duration, blocked.pop, request_id, None
            )

    async def __on_receive__(self, message):
        method, call_method, args, kwargs = message
        if self.__dict__.get("_kv_slot_owner") is not None and method in (
            "__xoscar_next__",
            "__xoscar_destroy_generator__",
            "abort_request",
        ):
            # Native close can release the last slot inside a nested task.
            # Keep the private pool until the outer RPC returns to Xoscar.
            self._kv_pending_replies += 1
            try:
                return await super().__on_receive__(message)
            finally:
                self._kv_pending_replies -= 1
        if not method.startswith("_") and method not in LOCAL_METHODS:
            inference = method in ("chat", "generate")
            request_id = None
            if inference and isinstance(kwargs, dict):
                request_id = kwargs.get("_priority_request_id") or kwargs.get(
                    "request_id"
                )
            if request_id is not None and request_id in self.__dict__.get(
                "_kv_blocked", {}
            ):
                raise RequestIdConflictError(
                    f"The request has been aborted: {request_id}"
                )
            target = self.__dict__.get("_serving_generation")
            handoff = getattr(self.__dict__.get("_model"), "_kv_handoff", False)
            execution_handle = (
                kwargs.get("inference_execution_handle")
                if isinstance(kwargs, dict)
                else None
            )
            if (
                target is None
                and not handoff
                and not (request_id is not None and execution_handle is not None)
            ):
                return await super().__on_receive__(message)
            if target is not None and call_method != 0:
                raise ValueError(
                    "Batched actor calls are unsupported during model replacement"
                )
            key = _generation_key(target)
            request = None
            result = None
            if request_id is not None and (handoff or execution_handle is not None):
                # Reserve before the first await, even with unlimited slots. The
                # stable actor sees both generations, the admitting actor owns
                # the native stream and verifies disconnects again on delivery.
                requests = self.__dict__.get("_kv_requests", {})
                if request_id in requests:
                    raise RequestIdConflictError(f"Duplicate request id: {request_id}")
                from .utils import _check_execution_handle_conflict

                _check_execution_handle_conflict(self, request_id, execution_handle)
                requests = self.__dict__.setdefault("_kv_requests", {})
                raw = kwargs.get("raw_params")
                token = raw.get("_pending_stream_id") if isinstance(raw, dict) else None
                request = requests[request_id] = _KVRequest(
                    request_id,
                    token,
                    target,
                    execution_handle=execution_handle,
                )
            pending_calls = self.__dict__.setdefault("_generation_pending_calls", {})
            pending_calls[key] = pending_calls.get(key, 0) + 1
            try:
                if target is not None and handoff:
                    if method == "reload":
                        # Wait outside shielded dispatch even with no request
                        # limit so disconnects can cancel parser admission.
                        gate = self._kv_reload_gate = asyncio.Event()
                        try:
                            return await target.reload(*args, **kwargs)
                        finally:
                            self.__dict__.pop("_kv_reload_gate", None)
                            gate.set()
                    # Reservations and active slots stay on the stable actor,
                    # including during dispatch and iterator reply transit.
                    limited = self._limited_kv_handoff()
                    if limited and method in (
                        "reserve_chat_request",
                        "release_chat_reservation",
                    ):
                        return await super().__on_receive__(message)
                    keep = getattr(
                        getattr(type(self), method, None),
                        "_keep_chat_reservation",
                        None,
                    )
                    if keep is not None:
                        gate = self.__dict__.get("_kv_reload_gate")
                        if gate is not None:
                            await gate.wait()
                            if request is not None and request.cancelled:
                                raise RequestIdConflictError(
                                    f"The request has been aborted: {request_id}"
                                )
                        if limited or inference:
                            from .model import _forward_kv_request

                            result = await _forward_kv_request(
                                self, target, method, args, kwargs or {}, keep, request
                            )
                            return result
                # Keep the pending-call reservation, but let the anchor's
                # engine_control verify the generation after forwarding.
                if target is None or method == "engine_control":
                    reply = await super().__on_receive__(message)
                    if request is not None and request.cancelled:
                        # A matching abort can also arrive while the local
                        # actor is still registering the stream.
                        if isinstance(reply, IteratorWrapper):
                            from .model import _await_owned_task

                            await _await_owned_task(
                                asyncio.create_task(self._discard_kv_iterator(reply))
                            )
                        raise RequestIdConflictError(
                            f"The request has been aborted: {request_id}"
                        )
                    result = reply
                else:
                    result = await self._call_generation(
                        target, method, args, kwargs, request
                    )
                if handoff and method in (
                    "get_chat_routing_load",
                    "get_chat_routing_cost",
                    "get_chat_prefill_load",
                ):
                    # Keep the serving engine's timings and prefill metrics.
                    # Each forwarded slot is already charged at the anchor.
                    load = result[0] if isinstance(result, tuple) else result
                    if target is not None and load is not None:
                        from .model import _count_replica_work

                        if limited and not self._can_accept_chat_request():
                            load = None
                        else:
                            forwarded = self.__dict__.get("_kv_forwarded", {})
                            current = len(forwarded.get(key, {}))
                            load = _count_replica_work(self) + max(0, load - current)
                    # A disconnected stream can still be reclaiming KV.
                    if load == 0 and (
                        self.__dict__.get("_retiring_generations")
                        or self.__dict__.get("_kv_forwarded")
                        or self.__dict__.get("_kv_releasing")
                    ):
                        load = 1
                    return (load, *result[1:]) if isinstance(result, tuple) else load
                return result
            finally:
                if request is not None:
                    if isinstance(result, IteratorWrapper):
                        # The iterator already came from a resolved actor. Avoid
                        # resolving the same UID again on the first SSE read.
                        owner = target if target is not None else self.ref()
                        if (result._actor_addr, result._actor_uid) == (
                            owner.address,
                            owner.uid,
                        ):
                            result._actor_ref = owner
                    if handoff and isinstance(result, IteratorWrapper):
                        if target is None:
                            leases = self.__dict__.setdefault("_kv_stream_leases", {})
                        else:
                            slots = self.__dict__.setdefault("_kv_forwarded", {})
                            leases = slots.setdefault(key, {})
                        if self.__dict__.get("_kv_slot_owner") is None:
                            result._xinference_kv_anchor = self.ref()
                        leases[result._uid] = request
                        request.lease = result._uid
                        result._xinference_kv_lease = result._uid
                    else:
                        self._finish_kv_request(request)
                pending_calls[key] -= 1
                if not pending_calls[key]:
                    pending_calls.pop(key)
        return await super().__on_receive__(message)

    async def _discard_kv_iterator(self, iterator, target=None):
        iterator._gc_destroy = False
        if target is None:
            await self.__xoscar_destroy_generator__(iterator._uid)
        else:
            await iterator.destroy()

    async def _call_generation(self, target, method, args, kwargs, request):
        if kwargs is None:
            kwargs = {}
        call_kwargs = kwargs
        if "inference_execution_handle" in kwargs:
            call_kwargs = dict(kwargs)
            supports = getattr(target, "supports_execution_handle", None)
            supported = False
            if callable(supports):
                try:
                    result = await xo.wait_for(supports(), timeout=1.0)
                    supported = result is True
                except Exception:
                    supported = False
            if not supported:
                call_kwargs.pop("inference_execution_handle", None)
                logger.warning(
                    "inference_execution_handle unsupported; removed from generation kwargs"
                )
        call = getattr(target, method)(*args, **call_kwargs)
        if request is None:
            return await call
        from .model import _await_owned_task

        if request.pending_stream_id is None:
            result = await call
        else:
            # Cancelling a remote call can drop a reply that already owns an
            # iterator. Keep the dispatch slot until we can settle that UID.
            task = asyncio.ensure_future(call)

            async def discard():
                try:
                    iterator = await task
                except (Exception, asyncio.CancelledError):
                    return
                if isinstance(iterator, IteratorWrapper):
                    await self._discard_kv_iterator(iterator, target)

            try:
                result = await asyncio.shield(task)
            except asyncio.CancelledError:
                await _await_owned_task(asyncio.create_task(discard()))
                raise
        if request.cancelled:
            if isinstance(result, IteratorWrapper):
                await _await_owned_task(
                    asyncio.create_task(self._discard_kv_iterator(result, target))
                )
            raise RequestIdConflictError(
                f"The request has been aborted: {request.request_id}"
            )
        return result

    def _limited_kv_handoff(self) -> bool:
        return getattr(
            self.__dict__.get("_model"), "_kv_handoff", False
        ) and self._request_limits != float("inf")

    def _finish_kv_request(self, request: Optional[_KVRequest]) -> None:
        # An acknowledged abort permits ID reuse before the old REST cleanup.
        requests = self.__dict__.get("_kv_requests", {})
        if request is not None and requests.get(request.request_id) is request:
            del requests[request.request_id]

    def kv_stream_aborted(self, uid: str) -> bool:
        return uid in self.__dict__.get("_kv_aborted_streams", {})

    async def __xoscar_destroy_generator__(self, generator_uid: str):
        await super().__xoscar_destroy_generator__(generator_uid)  # type: ignore[misc]
        await self._complete_kv_stream(generator_uid)

    async def _complete_kv_stream(self, uid: str) -> None:
        # Forget the exact attempt and free local capacity before any await.
        # Retirement still waits until the anchor confirms the same UID.
        leases = self.__dict__.get("_kv_stream_leases", {})
        if uid not in leases:
            return
        self._finish_kv_request(leases.pop(uid))
        self._serve_count -= 1
        if self.__dict__.get("_kv_slot_owner") is not None:
            from .model import _await_owned_task

            self.__dict__.setdefault("_kv_releasing", set()).add(uid)
            await _await_owned_task(asyncio.create_task(self._release_kv_slot(uid)))
        # The metrics RPC must never hold the terminal iterator reply open.
        if "_replica_idle_since" in self.__dict__:
            self._replica_idle_since = time.monotonic()
        task = self.__dict__.get("_kv_metrics_task")
        if task is None or task.done():
            self._kv_metrics_task = asyncio.create_task(self._report_kv_serve_count())

    async def _report_kv_serve_count(self) -> None:
        # Coalesce concurrent closes while the Worker is slow or restarting.
        try:
            while True:
                count = self._serve_count
                await self._record_serve_count()
                if count == self._serve_count:
                    return
        except Exception:
            logger.debug("Failed to report KV stream completion", exc_info=True)

    async def _record_serve_count(self) -> None:
        await self.record_metrics(
            "model_serve_count",
            "set",
            {"labels": self._metrics_labels, "value": self._serve_count},
        )

    def release_generation_slot(self, key: bytes, *leases: str) -> None:
        slots = self.__dict__.get("_kv_forwarded", {})
        if key in slots:
            for lease in leases:
                self._finish_kv_request(slots[key].pop(lease, None))
            if not slots[key]:
                slots.pop(key)

    def _drop_generation_slots(self, key) -> None:
        for request in self.__dict__.get("_kv_forwarded", {}).pop(key, {}).values():
            self._finish_kv_request(request)

    async def _confirm_kv_releases(self, *leases: str) -> bool:
        owner = self.__dict__["_kv_slot_owner"]
        try:
            await xo.wait_for(
                owner.release_generation_slot(self.uid, *leases), timeout=1
            )
        except (
            OSError,
            EOFError,
            asyncio.TimeoutError,
            xo.ServerClosed,
            xo.SendMessageFailed,
        ):
            return False
        self.__dict__.get("_kv_releasing", set()).difference_update(leases)
        return True

    async def _release_kv_slot(self, *leases: str) -> None:
        # A lost reply and a lost request are indistinguishable. Replay the
        # same lease, never a decrement against the whole generation.
        if await self._confirm_kv_releases(*leases):
            return
        await asyncio.sleep(0.05)
        if await self._confirm_kv_releases(*leases):
            return
        # Bound the wait at EOF. One task per generation reconciles
        # outstanding releases on reconnect, including after cutover.
        task = self.__dict__.get("_kv_release_task")
        if task is None or task.done():
            self._kv_release_task = asyncio.create_task(self._reconcile_kv_releases())

    async def _reconcile_kv_releases(self) -> None:
        pending = self.__dict__.setdefault("_kv_releasing", set())
        delay = 0.25
        while pending:
            await asyncio.sleep(delay)
            if pending and not await self._confirm_kv_releases(*pending):
                delay = min(delay * 2, 5)

    async def begin_generation_reload(
        self, operation_id: str, drain_timeout: float = 300
    ) -> None:
        self._reload_status = {
            "operation_id": operation_id,
            "started_at": time.time(),
            "status": "reloading",
            "stage": (
                "draining" if self.__dict__.get("_retiring_generations") else "loading"
            ),
            "weights_reused": False,
        }
        try:
            failed = self.__dict__.get("_generation_retirement_failures", set())
            for previous in self.__dict__.get("_retiring_generations", ()):
                if _generation_key(previous) in failed:
                    self._start_generation_retirement(previous)
            # Serialize replacements, including retirement, without blocking
            # requests to the healthy serving generation. Cancelling the next
            # upgrade must not cancel cleanup of the previous one.
            tasks = tuple(self.__dict__.get("_generation_retirement_tasks", ()))
            if tasks:
                await asyncio.wait_for(
                    asyncio.shield(asyncio.gather(*tasks, return_exceptions=True)),
                    drain_timeout,
                )
            if self.__dict__.get("_retiring_generations"):
                raise RuntimeError(
                    "Previous engine cleanup failed; the current engine is still serving"
                )
            self._reload_status["stage"] = "loading"
        except BaseException as error:
            self.fail_generation_reload(
                operation_id,
                (
                    "Timed out waiting for previous engine retirement"
                    if isinstance(error, asyncio.TimeoutError)
                    else str(error)
                ),
            )
            raise

    def fail_generation_reload(
        self, operation_id: str, error: str, restored: bool = True
    ):
        status = self.__dict__.get("_reload_status", {})
        if (
            status.get("operation_id") == operation_id
            and status.get("status") == "reloading"
        ):
            status.update(status="error", stage="error", error=error, restored=restored)

    def generation_serve_count(self) -> int:
        count = self._serve_count + len(self.__dict__.get("_kv_releasing", ()))
        return max(count, self._kv_pending_replies)

    async def export_model_generation(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        from importlib.metadata import version

        model = self._get_weight_cached_model()
        self._require_ready()
        if patch:
            await self.validate_reload(patch)
        if not model._enable_weight_cache or model._weight_cache is None:
            raise ValueError(
                "Seamless engine replacement requires enable_weight_cache=true"
            )
        if self._n_worker != 1:
            raise ValueError("Seamless engine replacement requires one worker")
        config = copy.deepcopy(model._reload_config)
        config.update(copy.deepcopy(patch))
        handoff = getattr(model, "_kv_handoff", False)
        if handoff:
            cache = await asyncio.to_thread(model._weight_cache.export)
        else:
            cache = model._weight_cache.export()
        snapshot = {
            "module": type(model).__module__,
            "class": type(model).__name__,
            "model_uid": model.raw_model_uid,
            "generation_uid": self.uid,
            "assistant_setup_id": self.__dict__.get("_assistant_setup_id"),
            "model_python_executable": self.__dict__.get(
                "_generation_python_executable"
            ),
            "model_family": model.model_family.dict(),
            "model_path": model.model_path,
            "config": config,
            **(
                dict(
                    kv_source=model._kv_generation.name,
                    kv_handoff_protocol=self.kv_protocol_for(
                        model._weight_cache_engine
                    ),
                )
                if handoff
                else {}
            ),
            "engine": model._weight_cache_engine,
            "model_engine": self._metrics_labels["engine"],
            "engine_version": version(model._weight_cache_engine),
            "torch_version": version("torch"),
            "cache": cache,
            "python_executable": sys.executable,
            "runtime_env": {
                key: os.environ[key]
                for key in (
                    "PATH",
                    "LD_LIBRARY_PATH",
                    "FLASHINFER_NINJA_PATH",
                    "VIRTUAL_ENV",
                    "CONDA_PREFIX",
                    "CONDA_DEFAULT_ENV",
                    "PYTHONPATH",
                    "PYTHONHOME",
                    "PYTHONSAFEPATH",
                )
                if key in os.environ
            },
            "request_limits": (
                None if self._request_limits == float("inf") else self._request_limits
            ),
            "env": {
                key: os.environ[key]
                for key in (
                    "CUDA_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES",
                    "ROCR_VISIBLE_DEVICES",
                )
                if key in os.environ
            },
        }

        if handoff and getattr(model, "_xavier_config", None) is not None:
            # Keep the original rank address. Its TransferActor owns the
            # snapshot store (including LMCache) across all generations.
            snapshot["xavier_config"] = copy.deepcopy(model._xavier_config)
            backend = snapshot["xavier_config"].get("cache_backend", {})
            options = backend.pop("config", {})
            if "read_timeout" in options:
                backend["config"] = {"read_timeout": options["read_timeout"]}
        _require_kv_source(snapshot)
        return snapshot

    async def create_generation_cache(self, snapshot, python_executable, environment):
        from ..model.llm.weight_cache import (
            HOT_RELOAD_FIELDS,
            RELOAD_FIELDS,
            WeightCacheDaemon,
        )
        from .lifecycle import finish_before_cancelling

        # Start from the daemon's engine-only config. The wrapper snapshot also
        # contains Xinference options (for example enable_thinking) that an
        # upstream preload CLI must never receive.
        config = copy.deepcopy(snapshot["cache"]["config"])
        config.update(
            {
                key: value
                for key, value in snapshot["config"].items()
                if key in RELOAD_FIELDS[snapshot["engine"]]
                and key not in HOT_RELOAD_FIELDS
            }
        )
        owner = self.__dict__.get("_weight_owner")
        if owner is not None:
            # The anchor only routes requests. Importing a candidate lease
            # here would overwrite the serving SGLang socket environment.
            return await owner.prepare(
                snapshot["engine"],
                snapshot["model_path"],
                config,
                python_executable,
                environment,
            )

        cache = WeightCacheDaemon(snapshot["engine"], snapshot["model_path"], config)
        try:
            await finish_before_cancelling(
                asyncio.to_thread(
                    cache.start,
                    python_executable=python_executable,
                    environment=environment,
                )
            )
        except BaseException:
            await asyncio.to_thread(cache.stop)
            raise
        caches = self.__dict__.setdefault("_generation_caches", {})
        caches[str(cache.directory)] = cache
        return cache.export()

    async def check_generation_capacity(self, config, reused):
        await asyncio.to_thread(
            _check_generation_capacity,
            self._get_weight_cached_model(),
            tuple(self.__dict__.get("_generation_caches", {}).values()),
            config,
            reused,
        )

    async def discard_generation_cache(self, directory):
        # A lost reply may leave a published engine using this directory.
        if directory not in self.__dict__.get("_generation_cache_leases", {}).values():
            await self._close_generation_cache(directory)

    async def _close_generation_cache(self, directory):
        owner = self.__dict__.get("_weight_owner")
        initial = getattr(self.__dict__.get("_model"), "_weight_cache", None)
        is_initial = initial is not None and str(initial.directory) == directory
        if owner is not None:
            await owner.discard(directory)
        else:
            caches = self.__dict__.get("_generation_caches", {})
            cache = initial if is_initial else caches.get(directory)
            if cache is not None:
                await asyncio.to_thread(cache.stop)
                caches.pop(directory, None)
        if is_initial:
            self._model._weight_cache = None

    async def kv_overlap_operation(self, operation, payload=None):
        model = self._get_weight_cached_model()
        if not getattr(model, "_kv_handoff", False):
            raise RuntimeError("KV handoff is disabled")
        if operation == "identity":
            return model._kv_generation.name
        if getattr(model, "_weight_cache_engine", None) == "sglang":
            from ..model.llm.sglang.kv_handoff import operate

            return await operate(model, operation, payload)
        core = model._engine.engine_core
        call = core.call_utility_async
        if operation == "lend":
            from ..model.llm.vllm.utils import VLLM_ENGINE_DEAD_ERRORS
            from ..model.llm.weight_cache import ModelReloadError

            # vLLM notifies the output queue on EngineCore death, but the
            # utility future can remain pending. A slow live fence must finish.
            resources = getattr(core, "resources", None)
            pending = asyncio.ensure_future(
                call("xinference_kv_overlap", operation, payload)
            )
            try:
                while not pending.done():
                    if getattr(resources, "engine_dead", False) is True:
                        raise ModelReloadError(
                            "Serving EngineCore died during KV handoff"
                        )
                    await asyncio.wait({pending}, timeout=0.1)
                result = pending.result()
            except VLLM_ENGINE_DEAD_ERRORS:
                # EngineCore can exit before the utility reply arrives.
                raise ModelReloadError(
                    "Serving EngineCore died during KV handoff"
                ) from None
            finally:
                if not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
            if "fence_error" in result:
                raise ModelReloadError(
                    f"KV rank synchronization failed, serving engine is terminating: {result['fence_error']}"
                )
            model._kv_return_pending = "return_key" in result
            return result
        result = await call("xinference_kv_overlap", operation, payload)
        if operation != "reclaim":
            return result
        deadline = time.monotonic() + 30
        while result is False:
            if time.monotonic() >= deadline:
                raise TimeoutError("KV peer still holds a writer lease")
            await asyncio.sleep(0.1)
            result = await call("xinference_kv_overlap", operation, payload)
        if result:
            import shutil

            path = model._kv_generation.parent / uuid.UUID(hex=result).hex
            if path.exists():
                await asyncio.to_thread(shutil.rmtree, path)

    async def replace_kv_generation(
        self, target, operation_id, cache_directory, expected_uid
    ):
        previous = self.__dict__.get("_serving_generation")
        current = self if previous is None else previous
        status = self._reload_status
        if (
            current.uid != expected_uid
            or status.get("operation_id") != operation_id
            or status.get("status") != "reloading"
            or not getattr(self._model, "_kv_handoff", False)
        ):
            raise RuntimeError("Serving generation changed before KV handoff")
        # The unpublished peer has already warmed up against the null block.
        # Requests keep going to the original engine until the atomic commit.
        sglang = getattr(self._model, "_weight_cache_engine", None) == "sglang"
        stage = "prepare"
        try:
            await target.generation_ready()
            successor = await target.kv_overlap_operation("identity")
            stage = "lend"
            offer = await current.kv_overlap_operation("lend", successor)
            stage = "accept"
            count = await target.kv_overlap_operation("accept", offer)
            if count != offer["blocks"]:
                raise RuntimeError("Incomplete KV overlap import")
            await self.commit_model_generation(
                target, operation_id, True, cache_directory, expected_uid
            )
            self._reload_status.update(
                kv_cache_reused_blocks=count, kv_cache_ranks=self._model._device_count
            )
        except BaseException as exc:
            if stage == "prepare" and not sglang:
                raise
            if self.__dict__.get("_serving_generation") != target:
                restored = getattr(exc, "restored", None)
                source_error = None
                if restored is None and (
                    sglang or (stage == "lend" and previous is not None)
                ):
                    # SGLang's HTTP engine can die independently of the actor
                    # at any point before publication, even after a valid offer.
                    try:
                        await xo.wait_for(
                            current.generation_ready(),
                            timeout=_generation_probe_timeout(self._model),
                        )
                    except Exception:
                        restored = False
                        if sglang and isinstance(exc, Exception):
                            from ..model.llm.weight_cache import ModelReloadError

                            source_error = ModelReloadError(
                                f"Serving SGLang engine failed health check during KV handoff: {exc}",
                                restored=False,
                            )
                if restored is False:
                    self.fail_generation_reload(
                        operation_id, str(source_error or exc), restored=False
                    )
                try:
                    # The Worker reclaims the partition after removing the
                    # unpublished pool, even if graceful shutdown fails.
                    await target.retire_generation_engine()
                except Exception:
                    logger.exception("KV peer requires forced shutdown")
                if source_error is not None:
                    raise source_error from exc
            raise

    async def commit_model_generation(
        self,
        target,
        operation_id,
        weights_reused,
        cache_directory,
        expected_generation_uid=None,
    ):
        if (
            self.__dict__.get("_reload_status", {}).get("operation_id") == operation_id
            and self.__dict__.get("_serving_generation") == target
        ):
            return True
        limited = self._limited_kv_handoff()
        if getattr(self._model, "_kv_handoff", False):
            capacity = await target.generation_ready(self.ref())
        else:
            await target.generation_ready()
        # No await between choosing the old generation and publishing the new
        # one. Requests already admitted retain their original actor/iterator.
        previous = self.__dict__.get("_serving_generation")
        current_uid = self.uid if previous is None else previous.uid
        if (
            expected_generation_uid is not None
            and current_uid != expected_generation_uid
        ):
            raise RuntimeError(
                "Serving generation changed during replacement; retry the upgrade"
            )
        leases = self.__dict__.setdefault("_generation_cache_leases", {})
        if previous is None:
            leases["initial"] = str(self._model._weight_cache.directory)
            if getattr(self._model, "_kv_handoff", False):
                # This process is also the permanent route and IPC owner.
                self._model._kv_retired = True
        leases[_generation_key(target)] = cache_directory
        self.__dict__.setdefault("_generation_operation_ids", {})[
            _generation_key(target)
        ] = operation_id
        self._serving_generation = target
        if limited:
            self._kv_capacity = capacity
        self.__dict__.setdefault("_retiring_generations", []).append(previous)
        reload_status = self.__dict__.get("_reload_status", {})
        self._reload_status = {
            "operation_id": operation_id,
            "started_at": (
                reload_status.get("started_at", time.time())
                if reload_status.get("operation_id") == operation_id
                else time.time()
            ),
            "status": "ready",
            "stage": "ready",
            "weights_reused": weights_reused,
        }
        self._start_generation_retirement(previous)
        return True

    def _start_generation_retirement(self, previous):
        key = _generation_key(previous)
        task = asyncio.create_task(self.retire_model_generation(previous))
        tasks = self.__dict__.setdefault("_generation_retirement_tasks", set())
        self.__dict__.setdefault("_generation_retire_tasks", {})[key] = task
        tasks.add(task)
        task.add_done_callback(tasks.discard)

        def completed(done):
            retire_tasks = self.__dict__.get("_generation_retire_tasks", {})
            if retire_tasks.get(key) is done:
                retire_tasks.pop(key)

        task.add_done_callback(completed)

    async def wait_for_generation_retirement(
        self, expected_address: str, expected_uid: bytes, check_only: bool = False
    ) -> Optional[bool]:
        """Report readiness for a probe, or wait for retirement before launch."""
        # Older anchors may forward this new RPC to their serving generation.
        # Only the original actor owns the retirement tasks we must wait for.
        if (self.address, self.uid) != (expected_address, expected_uid):
            raise RuntimeError(_FORWARDED_RETIREMENT_ERROR)
        tasks = tuple(self.__dict__.get("_generation_retirement_tasks", ()))
        if check_only:
            # Failed cleanup is retried by begin_generation_reload, not by preflight.
            return not tasks and not self.__dict__.get("_retiring_generations")
        if tasks:
            # Replacement requests may finish without a deadline. Cancelling
            # the rollout must not cancel their generation's cleanup.
            await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
        if self.__dict__.get("_retiring_generations"):
            raise RuntimeError(
                "Previous engine cleanup failed; the current engine is still serving"
            )
        return None

    async def handle_generation_pool_exit(self, address):
        """A failed candidate must not trigger recovery of a healthy engine."""
        failed = self.__dict__.setdefault("_failed_generation_addresses", set())
        current = self.__dict__.get("_serving_generation")
        retiring = self.__dict__.get("_retiring_generations", [])
        tasks = self.__dict__.get("_generation_retire_tasks", {})
        started = self.__dict__.setdefault("_generation_retirement_started", set())
        if current is not None and current.address == address:
            self._drop_generation_slots(_generation_key(current))
            failed.add(_generation_key(current))
            for previous in reversed(retiring):
                key = _generation_key(previous)
                if key in started or key in failed:
                    continue
                try:
                    if (
                        getattr(self._model, "_kv_handoff", False)
                        or self.__dict__.get("_weight_owner") is not None
                    ):
                        # An actor with a live iterator can already have lost
                        # its native engine. Only restore a healthy predecessor.
                        capacity = await xo.wait_for(
                            (
                                self.generation_ready()
                                if previous is None
                                else previous.generation_ready()
                            ),
                            timeout=_generation_probe_timeout(self._model),
                        )
                    count = (
                        self._serve_count
                        if previous is None
                        else await xo.wait_for(
                            previous.generation_serve_count(), timeout=1
                        )
                    )
                except Exception:
                    # The active engine is already dead. An unreachable old
                    # engine cannot prevent normal recovery of this model.
                    logger.warning("Cannot restore previous generation", exc_info=True)
                    continue
                pending_calls = self.__dict__.get("_generation_pending_calls", {}).get(
                    key, 0
                )
                if self.__dict__.get("_serving_generation") != current:
                    return "retiring"
                if (
                    (count or pending_calls)
                    and previous in retiring
                    and key not in started
                    and key not in failed
                ):
                    if key in tasks:
                        tasks[key].cancel()
                    retiring.remove(previous)
                    self._serving_generation = previous
                    if self._limited_kv_handoff():
                        self._kv_capacity = capacity
                    if previous is None and getattr(self._model, "_kv_handoff", False):
                        self._model._kv_retired = False
                    retiring.append(current)
                    self._start_generation_retirement(current)
                    serving_operation = self.__dict__.get(
                        "_generation_operation_ids", {}
                    ).get(_generation_key(current))
                    if self._reload_status.get("operation_id") == serving_operation:
                        self._reload_status.update(
                            status="error",
                            stage="error",
                            restored=True,
                            error="Replacement engine exited; the previous engine is still serving",
                        )
                    return "restored"
            # No previous serving requests can be preserved. The normal Worker
            # recovery path recreates the model with its committed environment.
            return (
                "recover"
                if self.__dict__.get("_serving_generation") == current
                else "retiring"
            )
        for previous in retiring:
            if previous is not None and previous.address == address:
                key = _generation_key(previous)
                self._drop_generation_slots(key)
                failed.add(key)
                if key in tasks:
                    tasks[key].cancel()
                self._start_generation_retirement(previous)
                return "retiring"
        return "unpublished"

    async def retire_model_generation(self, previous):
        retiring = self.__dict__.get("_retiring_generations", [])
        key = _generation_key(previous)
        try:
            while True:
                if key in self.__dict__.get("_failed_generation_addresses", ()):
                    break
                count = (
                    self._serve_count
                    if previous is None
                    else await previous.generation_serve_count()
                )
                # Forwarding can suspend during serialization before the
                # target admits a request. Both sides must be idle, with no
                # await between this final check and marking retirement.
                pending_calls = self.__dict__.get("_generation_pending_calls", {}).get(
                    key, 0
                )
                if not count and not pending_calls:
                    break
                await asyncio.sleep(0.05)
            self.__dict__.setdefault("_generation_retirement_started", set()).add(key)
            if key not in self.__dict__.get("_failed_generation_addresses", ()):
                if previous is None:
                    await self.retire_generation_engine()
                else:
                    await previous.retire_generation_engine()
            if getattr(self._model, "_kv_handoff", False):
                serving = self.__dict__.get("_serving_generation")
                survivor = self if serving is None else serving
                await survivor.kv_overlap_operation("reclaim")
            leases = self.__dict__.get("_generation_cache_leases", {})
            directory = leases.get(key)
            if directory and directory not in [
                value for owner, value in leases.items() if owner != key
            ]:
                await self._close_generation_cache(directory)
            leases.pop(key, None)
            if previous is not None:
                while True:
                    try:
                        worker = await self._get_worker_ref()
                        await worker.retire_model_generation_pool(
                            self._replica_model_uid, previous.address
                        )
                        break
                    except Exception:
                        self._worker_ref = None
                        await asyncio.sleep(1)
            self._drop_generation_slots(key)
            if previous in retiring:
                retiring.remove(previous)
            self.__dict__.get("_generation_retirement_started", set()).discard(key)
            self.__dict__.get("_failed_generation_addresses", set()).discard(key)
            self.__dict__.get("_generation_operation_ids", {}).pop(key, None)
            self.__dict__.get("_generation_retirement_failures", set()).discard(key)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Cleanup failure cannot revoke a serving generation. The owner
            # retains the pool for explicit termination and later retry.
            self.__dict__.setdefault("_generation_retirement_failures", set()).add(key)
            logger.exception("Failed to retire model generation")

    async def generation_ready(self, slot_owner=None):
        if slot_owner is not None:
            self._kv_slot_owner = slot_owner
        self._require_ready()
        model = self._get_weight_cached_model()
        if getattr(model, "_kv_handoff", False):
            await asyncio.to_thread(model._weight_cache.client_config)
            if getattr(model, "_weight_cache_engine", None) == "sglang":
                await model.check_kv_health()
            else:
                await model._engine.check_health()
            capacity = getattr(model, "get_max_concurrent_requests", None)
            return capacity() if capacity is not None else None
        model._weight_cache.client_config()
        engine = getattr(model, "_engine", None)
        check = getattr(engine, "check_health", None) or getattr(
            engine, "get_server_info", None
        )
        if check is not None:
            if inspect.iscoroutinefunction(check):
                await check()
            else:
                await asyncio.to_thread(check)
        return True

    async def retire_generation_engine(self):
        await self._drain_engine_controls()
        if getattr(self._model, "_kv_return_pending", False):
            # The actor has drained. Ask the scheduler before shutdown, which
            # can force-kill EngineCore while it waits for the MP workers.
            try:
                await asyncio.wait_for(self.kv_overlap_operation("retire"), timeout=2)
            except Exception:
                logger.warning("Could not return retired KV prefixes", exc_info=True)
        await asyncio.to_thread(self._model._stop_engine)
        if getattr(self._model, "_kv_generation", None) is not None:
            # The survivor removes the records only after fencing every rank.
            self._model._kv_generation = None

    async def rebind_model_generations(self, expected_address, address, generation):
        refs = [
            self.__dict__.get("_serving_generation"),
            *self.__dict__.get("_retiring_generations", []),
        ]
        for ref in refs:
            if ref is not None and _generation_key(ref) not in self.__dict__.get(
                "_failed_generation_addresses", ()
            ):
                await ref.rebind_worker(expected_address, address, generation)


def _require_kv_source(snapshot: Dict[str, Any]) -> None:
    # The serving actor, Worker and replacement can run different releases.
    # Refuse weights-only vLLM snapshots at each process boundary.
    if snapshot["engine"] == "vllm" and not snapshot.get("kv_source"):
        raise ValueError("vLLM engine replacement requires a shared GPU KV pool")


def build_generation_model(snapshot):
    from ..model.llm import _ensure_model_metadata
    from ..model.llm.llm_family import LLMFamilyV2
    from ..model.llm.weight_cache import BorrowedWeightCache

    engine = snapshot["engine"]
    if snapshot["module"] != f"xinference.model.llm.{engine}.core" or engine not in {
        "vllm",
        "sglang",
    }:
        raise ValueError("Unsupported model generation class")
    _require_kv_source(snapshot)
    _ensure_model_metadata()
    cls = getattr(importlib.import_module(snapshot["module"]), snapshot["class"])
    family = LLMFamilyV2.parse_obj(snapshot["model_family"])
    model = cls(
        snapshot["model_uid"],
        family,
        snapshot["model_path"],
        {**snapshot["config"], "enable_weight_cache": True},
    )
    model._weight_cache = BorrowedWeightCache(snapshot["cache"])
    if "kv_source" in snapshot:
        model._kv_handoff = True
        model._kv_source = snapshot["kv_source"]
        model._kv_target = snapshot["kv_target"]
    return model


async def probe_environment(executable: str, engine: str, env: Dict[str, str]):
    protocol = (
        "getattr(g,'sglang_kv_handoff_protocol',0) if "
        "m.entry_points(group='sglang.srt.plugins',name='xinference_kv_handoff') else 0"
        if engine == "sglang"
        else "getattr(g,'kv_handoff_protocol',0)"
    )
    script = (
        "import importlib.metadata as m, json; "
        "from xinference.core.model_generation import ModelGenerationMixin as g; "
        f"v={{p:m.version(p) for p in ['xinference','xoscar','torch',{engine!r}]}}; "
        f"v['kv_handoff_protocol']={protocol}; "
        "v['generation_protocol']=g.model_generation_protocol(None); print(json.dumps(v))"
    )
    if env.get("PYTHONSAFEPATH"):
        # A manually selected interpreter may predate the Worker. Check the
        # effective flag before importing anything from the target environment.
        script = (
            "import sys\n"
            "if not getattr(sys.flags, 'safe_path', False):\n"
            "    sys.exit('Switching model environments requires Python 3.11 or "
            "later with PYTHONSAFEPATH enabled')\n" + script
        )
    process = await asyncio.create_subprocess_exec(
        executable,
        "-c",
        script,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), 30)
    except BaseException:
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise
    if process.returncode:
        raise ValueError(
            "Replacement environment is unavailable: "
            + stderr.decode(errors="replace")[-2000:]
        )
    from packaging.version import Version

    versions = json.loads(stdout.decode().strip().splitlines()[-1])
    if (
        Version(versions["xoscar"]) < Version("0.12.1")
        or versions["generation_protocol"] != 1
    ):
        raise ValueError(
            "Replacement environment requires Xoscar >= 0.12.1 and a compatible Xinference generation protocol"
        )
    return versions


async def _remove_unpublished_generation_pool(
    worker: Any, model_uid: str, address: str
) -> None:
    import psutil

    from .weight_cache import weight_owners
    from .worker import _stop_reload_children

    owner = weight_owners(worker).get(model_uid)
    parent = None
    children: list[Any] = []
    process = worker._main_pool.sub_processes.get(address)
    if process is not None and process.pid is not None:
        try:
            parent = psutil.Process(process.pid)
            # Cleanup can run before concurrent Worker termination snapshots
            # its pools. Preserve identities before removing their only parent.
            parent.suspend()
            children = parent.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        # Keep the parent registered while its native children stop. A
        # concurrent termination can then capture the same owned identities.
        if children:
            await asyncio.to_thread(_stop_reload_children, children)
        if owner is not None and parent is not None:
            # A failed candidate can already map the weights before it has
            # published its PID. Retain the parent as well as any late ranks.
            owner.remember(address, [parent, *children])
        try:
            await worker._main_pool.remove_sub_pool(address, force=True)
        except KeyError:
            worker._model_uid_to_subpool_addresses.get(model_uid, set()).discard(
                address
            )
        except Exception:
            logger.exception("Failed to remove unpublished generation pool")
        else:
            worker._model_uid_to_subpool_addresses.get(model_uid, set()).discard(
                address
            )
    finally:
        if parent is not None:
            try:
                parent.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass


async def _require_generation_protocol(anchor: Any) -> None:
    try:
        if await anchor.model_generation_protocol() != 1:
            raise ValueError("Model does not support seamless replacement")
    except AttributeError as error:
        raise ValueError(
            "The model was started without seamless replacement support; restart it once with a supporting Xinference version"
        ) from error


async def _prepare_generation_environment(
    worker: Any,
    model_uid: str,
    snapshot: Dict[str, Any],
    python_executable: Optional[str],
) -> tuple[str, Dict[str, str], bool]:
    _require_kv_source(snapshot)
    env = dict(os.environ)
    env.update(worker._model_uid_to_launch_args[model_uid].get("envs") or {})
    env.update(snapshot["env"])
    env["XINFERENCE_MODEL_UID"] = model_uid
    executable = python_executable or snapshot["python_executable"]
    if python_executable is not None or executable != sys.executable:
        from .utils import build_subpool_envs_for_python

        env = build_subpool_envs_for_python(env, executable)
    else:
        env["PATH"] = os.pathsep.join(
            [os.path.dirname(executable), env.get("PATH", "")]
        )
    if python_executable is None:
        env.update(snapshot.get("runtime_env", {}))
    versions = await probe_environment(executable, snapshot["engine"], env)
    reused = (
        versions[snapshot["engine"]] == snapshot["engine_version"]
        and versions["torch"] == snapshot["torch_version"]
    )
    if "kv_source" in snapshot:
        engine = snapshot["engine"]
        protocol = ModelGenerationMixin.kv_protocol_for(engine)
        if (
            not reused
            or snapshot.get("kv_handoff_protocol") != protocol
            or versions.get("kv_handoff_protocol") != protocol
        ):
            label = "SGLang" if engine == "sglang" else "vLLM"
            raise ValueError(
                f"KV handoff requires matching {label}, Torch and Xinference KV protocol versions "
                f"(source {label} {snapshot['engine_version']}, Torch {snapshot['torch_version']}, "
                f"KV protocol {snapshot.get('kv_handoff_protocol', 'missing')}, "
                f"worker KV protocol {protocol}, target {label} {versions[engine]}, "
                f"Torch {versions['torch']}, KV protocol {versions.get('kv_handoff_protocol', 'missing')})"
            )
    return executable, env, reused


async def preflight_model_generation(
    worker: Any,
    model_uid: str,
    python_executable: Optional[str],
    *,
    patch: Optional[Dict[str, Any]] = None,
) -> None:
    """Check the serving generation without reserving any replacement resources."""
    from .worker_relaunch import validate_relaunch_options

    validate_relaunch_options(python_executable)
    anchor = worker._model_uid_to_model[model_uid]
    await _require_generation_protocol(anchor)
    snapshot = await anchor.export_model_generation({})
    _, _, reused = await _prepare_generation_environment(
        worker, model_uid, snapshot, python_executable
    )
    if patch is None:
        return
    # Only the anchor knows if an earlier generation is still draining. Older
    # anchors may lack the probe, forward it or return None. Launch still
    # checks capacity after draining.
    try:
        retired = await anchor.wait_for_generation_retirement(
            anchor.address, anchor.uid, check_only=True
        )
    except AttributeError as exc:
        if "wait_for_generation_retirement" not in str(exc):
            raise
        return
    except TypeError as exc:
        if "unexpected keyword argument 'check_only'" not in str(exc):
            raise
        return
    except RuntimeError as exc:
        if _FORWARDED_RETIREMENT_ERROR not in str(exc):
            raise
        return
    if retired is True:
        await anchor.check_generation_capacity({**snapshot["config"], **patch}, reused)


async def replace_model_generation(
    worker,
    model_uid,
    patch,
    python_executable=None,
    operation_id=None,
    drain_timeout=300,
):
    """Prepare privately and publish once at the stable model actor."""
    from .lifecycle import finish_before_cancelling
    from .model import ModelGenerationActor
    from .worker_relaunch import validate_relaunch_options

    validate_relaunch_options(python_executable)
    anchor = worker._model_uid_to_model[model_uid]
    owner = worker.__dict__.get("_weight_cache_owners", {}).get(model_uid)
    if operation_id is not None:
        current = await anchor.get_reload_status()
        if (
            current.get("operation_id") == operation_id
            and current.get("status") == "ready"
        ):
            return current.get("weights_reused", False)
    await _require_generation_protocol(anchor)
    operation_id = operation_id or uuid.uuid4().hex
    await anchor.begin_generation_reload(operation_id, drain_timeout)
    cache_directory: Optional[str] = None
    address: Optional[str] = None
    committed = False
    commit_started = False
    try:
        # Retirement may restore another generation while begin waits. Read
        # its configuration only after that wait, and compare at publication.
        snapshot = await anchor.export_model_generation(patch)
        executable, env, reused = await _prepare_generation_environment(
            worker, model_uid, snapshot, python_executable
        )
        if owner is not None and (
            owner.directory != snapshot["cache"]["directory"]
            or not await owner.reusable(model_uid)
        ):
            raise RuntimeError("Serving weight cache is no longer available")
        source_generation_uid = snapshot["generation_uid"]
        if python_executable is not None:
            snapshot["model_python_executable"] = python_executable
        handoff = "kv_source" in snapshot
        if handoff:
            # Know the candidate's identity even if its actor dies during load.
            snapshot["kv_target"] = uuid.uuid4().hex
            await anchor.kv_overlap_operation("reclaim")
        await anchor.check_generation_capacity(snapshot["config"], reused)
        if not reused:
            # Upstream checks include engine/kernel versions. A different
            # environment gets its own cache; never relax the IPC fingerprint.
            async def prepare_cache():
                nonlocal cache_directory
                snapshot["cache"] = await anchor.create_generation_cache(
                    snapshot, executable, env
                )
                cache_directory = snapshot["cache"]["directory"]

            # Record the exact directory before cancellation can run rollback.
            await finish_before_cancelling(prepare_cache())
        cache = snapshot["cache"]
        if snapshot["engine"] == "sglang":
            env["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"] = os.path.join(
                cache["directory"], "{device_uuid}.sock"
            )
            env["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"] = os.path.join(
                cache["directory"], "{device_uuid}.ready"
            )
        # Device ownership remains with the public model. In particular, this
        # path never invokes orphan reclamation or releases its reservations.
        address = await worker._append_sub_pool_protected(
            # Xoscar already inherits the parent environment. Repeating it in
            # every retained pool grows its bounded startup configuration and
            # can prevent another replacement after Worker handoff.
            env={
                key: value for key, value in env.items() if os.environ.get(key) != value
            },
            start_python=executable,
            model_uid=model_uid,
        )
        worker._model_uid_to_subpool_addresses.setdefault(model_uid, set()).add(address)
        candidate = await xo.create_actor(
            ModelGenerationActor,
            address=address,
            uid=f"{model_uid}-generation-{operation_id}",
            snapshot=snapshot,
            supervisor_address=worker._supervisor_address,
            worker_address=worker.address,
        )
        await candidate.load()
        await candidate.wait_for_load()
        if owner is not None:
            process = worker._main_pool.sub_processes[address]
            await asyncio.to_thread(owner.track, process, address)
        if worker._model_uid_to_model.get(model_uid) is not anchor:
            raise RuntimeError("Model ownership changed before replacement")

        # Commit is idempotent at the stable actor. Cancellation of the caller
        # must not tear down an engine whose route has already been published.
        def confirm():
            nonlocal committed
            committed = True
            if (
                owner is not None
                and worker._model_uid_to_model.get(model_uid) is anchor
                and worker._weight_cache_owners.get(model_uid) is owner
            ):
                # Persist the interpreter and configuration with the matching
                # weights even when the caller is cancelled after publication.
                args = worker._model_uid_to_launch_args[model_uid]
                args.update(patch)
                if python_executable is not None:
                    args["model_python_executable"] = python_executable
                owner.directory = cache["directory"]
                worker._persist_launch_args()

        async def publish():
            if handoff:
                await anchor.replace_kv_generation(
                    candidate,
                    operation_id,
                    cache["directory"],
                    source_generation_uid,
                )
            else:
                await anchor.commit_model_generation(
                    candidate,
                    operation_id,
                    reused,
                    cache["directory"],
                    source_generation_uid,
                )
            confirm()

        commit_started = True
        await finish_before_cancelling(publish())
        await worker._ensure_subpool_monitor()
        return reused
    except BaseException as exc:
        try:
            await anchor.fail_generation_reload(operation_id, str(exc))
        except Exception:
            pass
        raise
    finally:
        source_failed = False
        if not committed and commit_started:
            try:
                status = await anchor.get_reload_status()
                source_failed = (
                    status.get("operation_id") == operation_id
                    and status.get("restored") is False
                )
                if (
                    status.get("operation_id") == operation_id
                    and status.get("status") == "ready"
                ):
                    confirm()
            except Exception:
                # A lost commit response must never tear down a possibly
                # published engine. Ownership stays with the public actor.
                committed = True
                logger.exception(
                    "Cannot confirm generation commit; retaining candidate"
                )
        if not committed:
            if address is not None:
                await _remove_unpublished_generation_pool(worker, model_uid, address)
                if owner is not None:
                    await asyncio.to_thread(owner.reap, address)
                # A fatal fence stops the source before it lends any blocks.
                # Never send another utility RPC to the failed EngineCore.
                if handoff and not source_failed:
                    try:
                        await anchor.kv_overlap_operation(
                            "reclaim", snapshot["kv_target"]
                        )
                    except Exception:
                        logger.exception("Failed to reclaim unpublished KV generation")
            if cache_directory is not None:
                try:
                    await anchor.discard_generation_cache(cache_directory)
                except Exception:
                    logger.exception("Failed to discard unpublished generation cache")
