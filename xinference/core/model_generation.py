# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Keep one public actor address while replacing its serving process.

An inference request, including its iterator, belongs to exactly one generation.
The routing decision never waits for engine construction or request draining.
"""

import asyncio
import copy
import importlib
import inspect
import json
import logging
import os
import sys
import time
import uuid
from typing import TYPE_CHECKING, Any, Dict, Optional

import xoscar as xo

logger = logging.getLogger(__name__)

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
    "wait_for_generation_retirement",
    "model_generation_protocol",
    "create_generation_cache",
    "discard_generation_cache",
    "generation_serve_count",
    "decrease_serve_count",
    "get_pid",
    "get_pool_addresses",
    "stop",
    "close_model_generations",
    "fail_generation_reload",
    "handle_generation_pool_exit",
    # Scheduler gauge ownership belongs to each actor, not the serving one.
    "release_scheduler_metrics",
    "acquire_scheduler_metrics",
}


def _generation_key(ref):
    return "initial" if ref is None else ref.uid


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
    if checked != ranks:
        raise ValueError(
            "Cannot safely account for every serving GPU. Expose driver process "
            "memory accounting before replacing the model; the current engine remains serving."
        )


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

    async def close_model_generations(self):
        tasks = tuple(self.__dict__.get("_generation_retirement_tasks", ()))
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

    def model_generation_protocol(self) -> int:
        return 1

    async def __on_receive__(self, message):
        method, call_method, args, kwargs = message
        target = self.__dict__.get("_serving_generation")
        if (
            target is not None
            and not method.startswith("_")
            and method not in LOCAL_METHODS
        ):
            if call_method != 0:
                raise ValueError(
                    "Batched actor calls are unsupported during model replacement"
                )
            key = _generation_key(target)
            pending_calls = self.__dict__.setdefault("_generation_pending_calls", {})
            pending_calls[key] = pending_calls.get(key, 0) + 1
            try:
                return await getattr(target, method)(*args, **kwargs)
            finally:
                pending_calls[key] -= 1
                if not pending_calls[key]:
                    pending_calls.pop(key)
        return await super().__on_receive__(message)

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

    def fail_generation_reload(self, operation_id: str, error: str):
        status = self.__dict__.get("_reload_status", {})
        if (
            status.get("operation_id") == operation_id
            and status.get("status") != "ready"
        ):
            status.update(status="error", stage="error", error=error, restored=True)

    def generation_serve_count(self) -> int:
        return self._serve_count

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
        return {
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
            "engine": model._weight_cache_engine,
            "model_engine": self._metrics_labels["engine"],
            "engine_version": version(model._weight_cache_engine),
            "torch_version": version("torch"),
            "cache": model._weight_cache.export(),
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
        cache = self.__dict__.get("_generation_caches", {}).pop(directory, None)
        if cache is not None:
            await asyncio.to_thread(cache.stop)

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
        leases[_generation_key(target)] = cache_directory
        self.__dict__.setdefault("_generation_operation_ids", {})[
            _generation_key(target)
        ] = operation_id
        self._serving_generation = target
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
        transfer = self._start_scheduler_metrics_transfer(previous, target)
        self._start_generation_retirement(previous)
        await asyncio.shield(transfer)
        return True

    def _start_scheduler_metrics_transfer(self, previous, target):
        """Hand the replica's scheduler gauges to the serving generation.

        Both generations publish under the same replica labels; only the
        serving one may write them. Retirement waits for the hand-off, so a
        retired generation cannot clear the new generation's values.
        """
        task = asyncio.create_task(
            self._transfer_scheduler_metrics(
                previous, target, self.__dict__.get("_scheduler_metrics_transfer")
            )
        )
        self._scheduler_metrics_transfer = task
        return task

    async def _transfer_scheduler_metrics(self, previous, target, earlier):
        if earlier is not None:
            await asyncio.gather(asyncio.shield(earlier), return_exceptions=True)
        indices = []
        try:
            if previous is None:
                release = getattr(self, "release_scheduler_metrics", None)
                if release is not None:
                    indices = await release()
            else:
                # A generation that already exited cannot write either.
                indices = await xo.wait_for(
                    previous.release_scheduler_metrics(), timeout=5
                )
        except Exception:
            logger.debug("Could not release scheduler metrics", exc_info=True)
        try:
            if target is None:
                acquire = getattr(self, "acquire_scheduler_metrics", None)
                if acquire is not None:
                    await acquire(indices)
            else:
                await target.acquire_scheduler_metrics(indices)
        except Exception:
            logger.debug("Could not hand over scheduler metrics", exc_info=True)

    async def _wait_scheduler_metrics_transfer(self):
        transfer = self.__dict__.get("_scheduler_metrics_transfer")
        if transfer is not None:
            await asyncio.gather(asyncio.shield(transfer), return_exceptions=True)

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
    ) -> None:
        """Keep later replicas from preparing until this replacement frees memory."""
        # Older anchors may forward this new RPC to their serving generation.
        # Only the original actor owns the retirement tasks we must wait for.
        if (self.address, self.uid) != (expected_address, expected_uid):
            raise RuntimeError(
                "Retirement wait did not reach the original model actor; "
                "restart the model with a supporting Xinference version"
            )
        if check_only:
            return
        tasks = tuple(self.__dict__.get("_generation_retirement_tasks", ()))
        if tasks:
            # Replacement requests may finish without a deadline. Cancelling
            # the rollout must not cancel their generation's cleanup.
            await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
        if self.__dict__.get("_retiring_generations"):
            raise RuntimeError(
                "Previous engine cleanup failed; the current engine is still serving"
            )

    async def handle_generation_pool_exit(self, address):
        """A failed candidate must not trigger recovery of a healthy engine."""
        failed = self.__dict__.setdefault("_failed_generation_addresses", set())
        current = self.__dict__.get("_serving_generation")
        retiring = self.__dict__.get("_retiring_generations", [])
        tasks = self.__dict__.get("_generation_retire_tasks", {})
        started = self.__dict__.get("_generation_retirement_started", set())
        if current is not None and current.address == address:
            failed.add(_generation_key(current))
            for previous in reversed(retiring):
                key = _generation_key(previous)
                if key in started or key in failed:
                    continue
                try:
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
                if (count or pending_calls) and key not in started:
                    if key in tasks:
                        tasks[key].cancel()
                    retiring.remove(previous)
                    self._serving_generation = previous
                    retiring.append(current)
                    self._start_scheduler_metrics_transfer(current, previous)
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
            return "recover"
        for previous in retiring:
            if previous is not None and previous.address == address:
                key = _generation_key(previous)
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
            # The retired generation must stop writing the replica's gauges
            # before its engine and pool go away.
            await self._wait_scheduler_metrics_transfer()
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
                    await asyncio.to_thread(self._model._stop_engine)
                else:
                    await previous.retire_generation_engine()
            leases = self.__dict__.get("_generation_cache_leases", {})
            directory = leases.get(key)
            if directory and directory not in [
                value for owner, value in leases.items() if owner != key
            ]:
                caches = self.__dict__.get("_generation_caches", {})
                cache = caches.get(directory)
                if (
                    cache is None
                    and self._model._weight_cache is not None
                    and str(self._model._weight_cache.directory) == directory
                ):
                    cache = self._model._weight_cache
                if cache is not None:
                    await asyncio.to_thread(cache.stop)
                    caches.pop(directory, None)
                    if cache is self._model._weight_cache:
                        self._model._weight_cache = None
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

    async def generation_ready(self):
        self._require_ready()
        model = self._get_weight_cached_model()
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
        await asyncio.to_thread(self._model._stop_engine)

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
    return model


async def probe_environment(executable: str, engine: str, env: Dict[str, str]):
    script = (
        "import importlib.metadata as m, json; "
        "from xinference.core.model_generation import ModelGenerationMixin as g; "
        f"v={{p:m.version(p) for p in ['xinference','xoscar','torch',{engine!r}]}}; "
        "v['generation_protocol']=g.model_generation_protocol(None); print(json.dumps(v))"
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

    from .worker import _stop_reload_children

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


async def replace_model_generation(
    worker,
    model_uid,
    patch,
    python_executable=None,
    operation_id=None,
    drain_timeout=300,
):
    """Prepare privately, publish once, and never stop a serving engine first."""
    from .model import ModelGenerationActor
    from .worker_relaunch import validate_relaunch_options

    validate_relaunch_options(python_executable)
    anchor = worker._model_uid_to_model[model_uid]
    if operation_id is not None:
        current = await anchor.get_reload_status()
        if (
            current.get("operation_id") == operation_id
            and current.get("status") == "ready"
        ):
            return current.get("weights_reused", False)
    try:
        if await anchor.model_generation_protocol() != 1:
            raise ValueError("Model does not support seamless replacement")
    except AttributeError as error:
        raise ValueError(
            "The model was started without seamless replacement support; restart it once with a supporting Xinference version"
        ) from error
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
        source_generation_uid = snapshot["generation_uid"]
        if python_executable is not None:
            snapshot["model_python_executable"] = python_executable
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
        await anchor.check_generation_capacity(snapshot["config"], reused)
        if not reused:
            # Upstream checks include engine/kernel versions. A different
            # environment gets its own cache; never relax the IPC fingerprint.
            snapshot["cache"] = await anchor.create_generation_cache(
                snapshot, executable, env
            )
            cache_directory = snapshot["cache"]["directory"]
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
        if worker._model_uid_to_model.get(model_uid) is not anchor:
            raise RuntimeError("Model ownership changed before replacement")
        # Commit is idempotent at the stable actor. Cancellation of the caller
        # must not tear down an engine whose route has already been published.
        from .lifecycle import finish_before_cancelling

        async def publish():
            nonlocal committed
            await anchor.commit_model_generation(
                candidate,
                operation_id,
                reused,
                cache["directory"],
                source_generation_uid,
            )
            committed = True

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
        if not committed and commit_started:
            try:
                status = await anchor.get_reload_status()
                committed = (
                    status.get("operation_id") == operation_id
                    and status.get("status") == "ready"
                )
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
            if cache_directory is not None:
                try:
                    await anchor.discard_generation_cache(cache_directory)
                except Exception:
                    logger.exception("Failed to discard unpublished generation cache")
