# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Model-wide reload policy over independently retained replica generations."""

import asyncio
import copy
import logging
import time
import uuid
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from .exceptions import ModelReloadInProgress
from .utils import parse_replica_model_uid

logger = logging.getLogger(__name__)

# Uncertain placement must not hold a rollout indefinitely. This is separate
# from drain_timeout, which also applies to parser-only updates.
UNKNOWN_PLACEMENT_RETIREMENT_TIMEOUT = 300


def normalize_reload_config(
    config: Dict[str, Any], *, worker_protocol: Optional[int] = None
) -> Dict[str, Any]:
    """Retained actors and Workers can predate the current KV protocol."""
    from .model_generation import ModelGenerationMixin

    if config.get("engine") != "vllm" and not config.get("kv_cache_handoff"):
        return config
    protocol = ModelGenerationMixin.kv_protocol_for(config["engine"])
    # A downgraded Worker can forward a newer actor's protocol unchanged.
    # Stamp the executor's own version at the Worker and consume it only
    # at the Supervisor, before exposing capabilities or starting a rollout.
    config = config.copy()
    if worker_protocol is None:
        worker_protocol = config.pop("worker_kv_handoff_protocol", None)
    else:
        config["worker_kv_handoff_protocol"] = worker_protocol
    if (
        not config.get("kv_cache_handoff")
        or worker_protocol != protocol
        or config.get("kv_handoff_protocol") != worker_protocol
    ):
        config["enabled"] = False
        config.pop("kv_cache_handoff", None)
        if worker_protocol != protocol:
            config["kv_handoff_disabled_reason"] = "worker_protocol"
    return config


async def _reload_gpu_indices(worker: Any, replica_uid: str) -> Optional[Set[int]]:
    try:
        allocation = await worker.get_gpu_allocation_status()
        # Launch args retain gpu_idx=None for automatic placement. Both kinds
        # of reservation record the actual worker-local device indices here.
        devices = {
            int(index)
            for index, uids in allocation["models"].items()
            if replica_uid in uids
        }
        devices.update(
            int(index)
            for index, entries in allocation["user_specified"].items()
            if any(uid == replica_uid for uid, _ in entries)
        )
        return devices or None
    except Exception:
        logger.debug(
            "Cannot determine GPU placement for %s", replica_uid, exc_info=True
        )
        return None


async def _preflight_replica_replacements(
    targets: List[Tuple[str, Any]],
    capacity_patches: List[Optional[Dict[str, Any]]],
    replacing: List[bool],
    replicas: List[Dict[str, Any]],
    python_executable: Optional[str],
) -> None:
    # Each probe launches Python. Check independent Workers concurrently
    # without starting a process per colocated replica at the same time.
    locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def probe(index: int) -> Optional[str]:
        uid, worker = targets[index]
        async with locks[worker.address]:
            try:
                # None requests only the environment probe. An empty patch still
                # checks memory for an interpreter-only replacement.
                await worker.preflight_model_reload(
                    uid, python_executable, patch=capacity_patches[index]
                )
            except asyncio.TimeoutError:
                return "Replica reload preflight timed out"
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
                if "preflight_model_reload" in reason and (
                    isinstance(exc, AttributeError)
                    or (
                        isinstance(exc, TypeError)
                        and "unexpected keyword argument 'patch'" in reason
                    )
                ):
                    return "Upgrade the Worker to support replica environment and GPU memory checks"
                return reason
        return None

    indices = [i for i, replace in enumerate(replacing) if replace]
    errors = await asyncio.gather(*(probe(i) for i in indices))
    for i, error in zip(indices, errors):
        if error:
            replicas[i].update(status="error", stage="error", error=error)


async def _wait_for_retirement(model_ref: Any, check_only: bool = False) -> None:
    try:
        await model_ref.wait_for_generation_retirement(
            model_ref.address, model_ref.uid, check_only=check_only
        )
    except (AttributeError, TypeError) as exc:
        raise RuntimeError(
            "The model was started without retirement-wait "
            "support; restart it with a supporting Xinference "
            "version before reloading multiple replicas"
        ) from exc


def _common_values(configs: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        key: copy.deepcopy(value)
        for key, value in configs[0].items()
        if all(key in config and config[key] == value for config in configs[1:])
    }


def _update_progress(status: Dict[str, Any], active: bool = False) -> None:
    replicas = status["replicas"]
    completed = sum(replica["status"] == "ready" for replica in replicas)
    status["completed_replicas"] = completed
    status["replica_count"] = len(replicas)
    status["weights_reused"] = (
        not status.get("outcome_unknown", False)
        and completed == len(replicas)
        and all(replica.get("weights_reused") is True for replica in replicas)
    )
    for metric in ("kv_cache_reused_blocks", "kv_cache_ranks"):
        if (
            not status.get("outcome_unknown")
            and replicas
            and all(metric in r and r["status"] == "ready" for r in replicas)
        ):
            status[metric] = sum(r[metric] for r in replicas)
        else:
            status.pop(metric, None)
    failed = next((r for r in replicas if r["status"] == "error"), None)
    if failed is not None and status["status"] != "cancelled":
        error = failed.get("error", "Reload failed")
        status.update(
            stage="error",
            error=(
                f"Replica {failed['replica_uid']}: {error}"
                if len(replicas) > 1
                else error
            ),
        )
        if not active:
            status["status"] = "error"
        if "restored" in failed:
            # A restored failed replica does not undo already committed replicas.
            status["restored"] = (
                not status.get("outcome_unknown", False)
                and completed == 0
                and failed["restored"]
            )
    if status["status"] == "error":
        for replica in replicas:
            if replica["status"] == "queued":
                replica.update(status="skipped", stage="skipped")
    status["partial"] = status["status"] in (
        "error",
        "cancelled",
    ) and 0 < completed < len(replicas)


class ModelReloadMixin:
    _model_uid_to_replica_info: Dict[str, Any]
    _replica_model_uid_to_worker: Dict[str, Any]
    _model_reload_status: Dict[str, Dict[str, Any]]
    _model_reload_tasks: Dict[str, asyncio.Task]
    _autostart_store_lock: asyncio.Lock
    _launch_history_store: Any

    if TYPE_CHECKING:

        def _iter_active_replica_model_uids(self, model_uid: str) -> List[str]: ...

        def _get_model_replica_lock(self, model_uid: str) -> asyncio.Lock: ...

        def _invalidate_list_models_debounce_cache(self) -> None: ...

    def _get_reload_targets(self, model_uid: str) -> List[Tuple[str, Any]]:
        if model_uid not in self._model_uid_to_replica_info:
            raise ValueError(f"Model not found: {model_uid}")
        if model_uid in getattr(self, "_pd_model_mapping", {}):
            raise ValueError("Parameter reload does not support P/D models")
        targets = []
        for replica_uid in self._iter_active_replica_model_uids(model_uid):
            workers = self._replica_model_uid_to_worker.get(replica_uid)
            if not isinstance(workers, (list, tuple)):
                workers = [workers]
            if len(workers) != 1 or workers[0] is None:
                raise ValueError("Parameter reload requires one worker per replica")
            targets.append((replica_uid, workers[0]))
        if not targets:
            raise ValueError(f"No active replicas for model: {model_uid}")
        return targets

    def _check_model_reload_idle(self, model_uid: str) -> None:
        if model_uid in self._model_reload_tasks:
            raise ModelReloadInProgress("This model already has a reload in progress")

    async def get_model_reload_config(self, model_uid: str) -> Dict[str, Any]:
        targets = self._get_reload_targets(model_uid)
        configs = await asyncio.gather(
            *(worker.get_model_reload_config(uid) for uid, worker in targets)
        )
        configs = [normalize_reload_config(config) for config in configs]
        if len(configs) == 1:
            return configs[0]
        result = _common_values(configs)
        if any(
            c.get("kv_handoff_disabled_reason") == "worker_protocol" for c in configs
        ):
            result["kv_handoff_disabled_reason"] = "worker_protocol"
        parameters = _common_values([config["parameters"] for config in configs])
        shared = _common_values([config["model_config"] for config in configs])
        # The UI edits image count only. Other modality limits remain per replica.
        for key, kind in parameters.items():
            if kind == "image_limits":
                values = [
                    config["model_config"].get(key, {}).get("image")
                    for config in configs
                ]
                if values[0] is not None and all(
                    value == values[0] for value in values
                ):
                    shared[key] = {"image": values[0]}
        result.update(
            engine=configs[0]["engine"],
            enabled=all(config["enabled"] for config in configs),
            parameters=parameters,
            model_config={
                key: value for key, value in shared.items() if key in parameters
            },
            mixed_parameters=[
                key
                for key in parameters
                if key not in shared
                and any(key in config["model_config"] for config in configs)
            ],
            hot_parameters=[
                key
                for key in parameters
                if all(key in config.get("hot_parameters", []) for config in configs)
            ],
            replicas=[
                {
                    "replica_uid": uid,
                    **{
                        key: copy.deepcopy(config[key])
                        for key in (
                            "enabled",
                            "engine",
                            "engine_version",
                            "model_config",
                        )
                        if key in config
                    },
                }
                for (uid, _), config in zip(targets, configs)
            ],
        )
        return result

    async def get_model_reload_status(self, model_uid: str) -> Dict[str, Any]:
        targets = self._get_reload_targets(model_uid)
        observed = await asyncio.gather(
            *(worker.get_model_reload_status(uid) for uid, worker in targets),
            return_exceptions=True,
        )
        status = self._model_reload_status.get(model_uid)
        if status is None:
            # Reconstruct what retained ModelActors actually report after a
            # Supervisor loses its operation cache. They cannot establish the
            # original target set or the final model-wide persistence commit.
            latest = max(
                (
                    value
                    for value in observed
                    if isinstance(value, dict)
                    and (
                        value.get("operation_id")
                        or value.get("status") in ("reloading", "ready", "error")
                    )
                ),
                key=lambda value: value.get("started_at", 0),
                default={},
            )
            if not latest:
                return {"status": "idle"}
            status = {
                "status": "idle",
                **latest,
                "replicas": [],
                "outcome_unknown": True,
            }
            for (uid, _), value in zip(targets, observed):
                if (
                    isinstance(value, dict)
                    and value
                    and value.get("operation_id") == latest.get("operation_id")
                ):
                    status["replicas"].append({"replica_uid": uid, **value})
            status["status"] = "reloading"
            if not latest.get("operation_id"):
                status.update(
                    status="error",
                    stage="error",
                    error="Cannot reconstruct a reload operation from legacy replica statuses",
                )
            self._model_reload_status[model_uid] = status
        if "replicas" not in status:
            # Retained statuses from a previous Supervisor used the flat schema.
            status["replicas"] = [{"replica_uid": targets[0][0], **status}]
        rows = {row["replica_uid"]: row for row in status["replicas"]}
        for (uid, _), value in zip(targets, observed):
            member = rows.get(uid)
            if member is None or not isinstance(value, dict):
                continue
            if value.get("operation_id") not in (None, status.get("operation_id")):
                continue
            if member["status"] == "queued" and model_uid in self._model_reload_tasks:
                continue
            # An actor that never received this reload may still report a
            # previous, untagged result after a failed or cancelled preflight.
            if (
                member["status"] in ("error", "skipped", "cancelled")
                and "started_at" not in member
                and not value.get("operation_id")
            ):
                continue
            member.update(value)
        if status["status"] == "reloading":
            current = next(
                (r for r in status["replicas"] if r["status"] == "reloading"), None
            )
            if current is not None:
                status["stage"] = current.get("stage", status.get("stage", "loading"))
            elif model_uid not in self._model_reload_tasks:
                if status.get("outcome_unknown"):
                    status.update(
                        status="error",
                        stage="error",
                        error="Reload result cannot be confirmed after Supervisor restart. Check current replica settings before retrying.",
                    )
                elif all(r["status"] == "ready" for r in status["replicas"]):
                    status.update(status="ready", stage="ready")
                else:
                    status.update(
                        status="error",
                        stage="error",
                        error="Reload interrupted before all replicas completed",
                    )
        _update_progress(status, active=model_uid in self._model_reload_tasks)
        return copy.deepcopy(status)

    async def restore_model_reload_config(
        self, replica_uid: str, config: Dict[str, Any], observed: Dict[str, Any]
    ) -> None:
        model_uid, _ = parse_replica_model_uid(replica_uid)
        status = self._model_reload_status.get(model_uid, {})
        if status.get("operation_id") not in (None, observed.get("operation_id")):
            return
        async with self._autostart_store_lock:
            if self._model_reload_status.get(model_uid, {}).get("operation_id") not in (
                None,
                observed.get("operation_id"),
            ):
                return
            replicas = status.get("replicas", [])
            if len(self._get_reload_targets(model_uid)) > 1:
                row = next(
                    (r for r in replicas if r["replica_uid"] == replica_uid), None
                )
                if row is not None:
                    row.update(observed)
                    _update_progress(
                        status, active=model_uid in self._model_reload_tasks
                    )
                # One rollback must never overwrite the model-wide desired
                # configuration or other replicas' committed execution limits.
                return
            await asyncio.to_thread(
                self._launch_history_store.update_autostart_launch_config,
                model_uid,
                config,
            )
            status.update(observed)
            row = next((r for r in replicas if r["replica_uid"] == replica_uid), None)
            if row is not None:
                row.update(observed)
                _update_progress(status, active=model_uid in self._model_reload_tasks)

    async def reload_model(
        self,
        model_uid: str,
        config: Dict[str, Any],
        drain_timeout: float = 300,
        python_executable: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._check_model_reload_idle(model_uid)
        async with self._get_model_replica_lock(model_uid):
            state = getattr(self, "_replica_autoscalers", {}).get(model_uid)
            if state is not None and state.model_type.lower() == "llm":
                raise ValueError("Model reload requires a fixed-replica LLM deployment")
            self._check_model_reload_idle(model_uid)
            check_replica_drain = getattr(
                self, "_check_manual_replica_drain_idle", None
            )
            if check_replica_drain is not None:
                check_replica_drain(model_uid)
            targets = self._get_reload_targets(model_uid)
            from ..model.llm.weight_cache import HOT_RELOAD_FIELDS

            patches = []
            for uid, worker in targets:
                if (
                    python_executable is not None
                    or not set(config) <= HOT_RELOAD_FIELDS.keys()
                ):
                    metadata = normalize_reload_config(
                        await worker.get_model_reload_config(uid)
                    )
                    if (
                        metadata.get("engine") == "vllm"
                        or metadata.get("kv_handoff_protocol") is not None
                        or metadata.get("kv_handoff_disabled_reason")
                    ) and not metadata["enabled"]:
                        raise ValueError(
                            f"Replica {uid} has no retained GPU weights or compatible shared GPU KV pool. "
                            "Check the Worker version and relaunch the model if needed."
                        )
                    if python_executable is not None and not metadata["enabled"]:
                        raise ValueError(f"Replica {uid} has no retained GPU weights")
                # All members are validated before any engine is changed.
                normalized = (
                    await worker.validate_model_reload(uid, config) if config else {}
                )
                patches.append(config if normalized is None else normalized)
            replacing = [
                python_executable is not None
                or not set(patch) <= HOT_RELOAD_FIELDS.keys()
                for patch in patches
            ]
            # For each replacement, record earlier retirements it depends on.
            # The value is True only when placement is unknown and needs a bound.
            retirement_waits: List[Dict[int, bool]] = [{} for _ in targets]
            model_refs = []
            if len(targets) > 1 and any(replacing):
                model_refs = [await worker.get_model(uid) for uid, worker in targets]
                devices = [
                    await _reload_gpu_indices(worker, uid) for uid, worker in targets
                ]
                for index, (_, worker) in enumerate(targets):
                    if not replacing[index]:
                        continue
                    for previous in range(index):
                        if not replacing[previous]:
                            continue
                        previous_worker = targets[previous][1]
                        previous_devices = devices[previous]
                        current_devices = devices[index]
                        shared_process = (
                            model_refs[previous].address
                            and model_refs[previous].address
                            == model_refs[index].address
                        )
                        same_worker = worker.address == previous_worker.address
                        if shared_process:
                            retirement_waits[index][previous] = False
                        elif (
                            worker.address
                            and previous_worker.address
                            and not same_worker
                        ):
                            continue
                        elif (
                            same_worker
                            and worker.address
                            and previous_devices
                            and current_devices
                        ):
                            if previous_devices & current_devices:
                                retirement_waits[index][previous] = False
                        else:
                            retirement_waits[index][previous] = True
                # Probe the original actors before any cutover. A forwarded RPC
                # cannot establish support, even if its serving generation is new.
                for previous in sorted(
                    {i for waits in retirement_waits for i in waits}
                ):
                    await _wait_for_retirement(model_refs[previous], check_only=True)
            status: Dict[str, Any] = {
                "operation_id": str(uuid.uuid4()),
                "model_uid": model_uid,
                "status": "reloading",
                "stage": "queued",
                "started_at": time.time(),
                "weights_reused": False,
                "completed_replicas": 0,
                "replica_count": len(targets),
                "replicas": [
                    {"replica_uid": uid, "status": "queued", "stage": "queued"}
                    for uid, _ in targets
                ],
            }
            self._model_reload_status[model_uid] = status
            info = self._model_uid_to_replica_info.get(model_uid)
            if info is not None and hasattr(info, "invalidate_load"):
                info.invalidate_load()

            async def run() -> None:
                from ..model.llm.weight_cache import IMAGE_LIMIT_FIELDS

                row = status["replicas"][0]
                retired: Set[int] = set()

                def has_failed_replica() -> bool:
                    return any(
                        member["status"] == "error" for member in status["replicas"]
                    )

                try:
                    if len(targets) > 1 and any(replacing):
                        if self._get_reload_targets(model_uid) != targets:
                            raise ValueError("Model placement changed during reload")
                        # Dependent replicas get their capacity check at launch,
                        # after their predecessors release the shared resources.
                        capacity_patches = [
                            None if waits else patch
                            for patch, waits in zip(patches, retirement_waits)
                        ]
                        await _preflight_replica_replacements(
                            targets,
                            capacity_patches,
                            replacing,
                            status["replicas"],
                            python_executable,
                        )
                        if has_failed_replica():
                            return
                    for index, ((uid, worker), patch, row) in enumerate(
                        zip(targets, patches, status["replicas"])
                    ):
                        if self._get_reload_targets(model_uid) != targets:
                            raise ValueError("Model placement changed during reload")
                        if has_failed_replica():
                            break
                        for previous, bounded in retirement_waits[index].items():
                            if previous in retired:
                                continue
                            status["stage"] = "draining"
                            wait = _wait_for_retirement(model_refs[previous])
                            if bounded:
                                try:
                                    await asyncio.wait_for(
                                        wait, UNKNOWN_PLACEMENT_RETIREMENT_TIMEOUT
                                    )
                                except asyncio.TimeoutError as exc:
                                    raise RuntimeError(
                                        "Timed out waiting for engine retirement with "
                                        "unknown GPU placement; current replicas keep "
                                        "serving. Check replica settings and retry reload."
                                    ) from exc
                            else:
                                await wait
                            retired.add(previous)
                            # A committed replica can roll back during the wait.
                            if has_failed_replica():
                                break
                        if self._get_reload_targets(model_uid) != targets:
                            raise ValueError("Model placement changed during reload")
                        if has_failed_replica():
                            break
                        row.update(
                            status="reloading",
                            started_at=time.time(),
                            stage="loading" if replacing[index] else "draining",
                        )
                        status.update(stage=row["stage"], current_replica=uid)
                        result = await worker.reload_model(
                            uid,
                            patch,
                            drain_timeout,
                            python_executable=python_executable,
                            operation_id=status["operation_id"],
                        )
                        if isinstance(result, dict):
                            row.update(result)
                        else:
                            row["weights_reused"] = result is True
                        if row["status"] == "error":
                            break
                        row.update(
                            status="ready", stage="ready", finished_at=time.time()
                        )
                        _update_progress(status, active=True)
                        if self._get_reload_targets(model_uid) != targets:
                            raise ValueError("Model placement changed during reload")
                    if all(
                        member["status"] == "ready" for member in status["replicas"]
                    ):
                        async with self._autostart_store_lock:
                            if all(
                                member["status"] == "ready"
                                for member in status["replicas"]
                            ):
                                committed = (
                                    patches[0]
                                    if len(targets) == 1
                                    else copy.deepcopy(config)
                                )
                                if len(targets) > 1:
                                    for field in IMAGE_LIMIT_FIELDS.values():
                                        if field in config:
                                            # Preserve common runtime defaults even
                                            # when the launch omitted the limits.
                                            committed[field] = {
                                                **_common_values(
                                                    [patch[field] for patch in patches]
                                                ),
                                                **config[field],
                                            }
                                await asyncio.to_thread(
                                    self._launch_history_store.update_autostart_launch_config,
                                    model_uid,
                                    {
                                        **committed,
                                        **(
                                            {
                                                "model_python_executable": python_executable
                                            }
                                            if python_executable is not None
                                            else {}
                                        ),
                                    },
                                )
                                if all(
                                    member["status"] == "ready"
                                    for member in status["replicas"]
                                ):
                                    status.update(status="ready", stage="ready")
                except asyncio.CancelledError:
                    status.update(status="cancelled", stage="cancelled")
                    for member in status["replicas"]:
                        if member["status"] in ("queued", "reloading"):
                            member.update(status="cancelled", stage="cancelled")
                    raise
                except Exception as exc:
                    if row["status"] == "reloading":
                        row.update(status="error", stage="error", error=str(exc))
                        if hasattr(exc, "restored"):
                            row["restored"] = exc.restored
                        try:
                            observed = await targets[status["replicas"].index(row)][
                                1
                            ].get_model_reload_status(row["replica_uid"])
                            if observed.get("operation_id") in (
                                None,
                                status["operation_id"],
                            ):
                                if "restored" in observed:
                                    row["restored"] = observed["restored"]
                        except Exception:
                            pass
                    else:
                        # Errors before cutover or during persistence do not
                        # undo a committed replica or imply an untouched one was attempted.
                        status.update(status="error", stage="error", error=str(exc))
                    _update_progress(status, active=True)
                    logger.exception(
                        "Reload of %s failed at %s", model_uid, row["replica_uid"]
                    )
                finally:
                    status["finished_at"] = time.time()
                    if (
                        self._model_reload_tasks.get(model_uid)
                        is asyncio.current_task()
                    ):
                        self._model_reload_tasks.pop(model_uid, None)
                    _update_progress(status)
                    self._invalidate_list_models_debounce_cache()

            self._model_reload_tasks[model_uid] = asyncio.create_task(run())
            return copy.deepcopy(status)
