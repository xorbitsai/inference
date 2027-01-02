"""Target management calls at physical replicas, independently of inference routing."""

import asyncio
import logging
import re

import xoscar as xo

from .lifecycle import finish_before_cancelling
from .rpc_context import actor_call
from .utils import build_replica_model_uid
from .worker_registry import call_worker_route

logger = logging.getLogger(__name__)

_OPERATIONS = {"engine_capabilities", "flush_cache", "start_profile", "stop_profile"}


class EngineControlError(ValueError):
    """An expected control rejection with a message safe for API clients."""


def _validate(operation, options):
    if operation not in _OPERATIONS:
        raise ValueError("Unknown engine control")
    if operation == "start_profile":
        if "output_dir" in options and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", options["output_dir"]
        ):
            raise ValueError("output_dir must be a single directory name")
        if "activities" in options and not options["activities"]:
            raise ValueError("activities cannot be empty")
    if options.get("scope") == "all" and (
        options.get("cache_type", "prefix") != "prefix"
        or options.get("replica_id") is not None
        or options.get("role", "all") != "all"
    ):
        raise ValueError("Shared cache reset requires all replicas and a prefix cache")


async def dispatch(owner, model_uid: str, operation: str, options: dict):
    _validate(operation, options)
    options = options.copy()
    selected = options.pop("replica_id", None)
    role = options.pop("role", "all")
    topology = owner._model_uid_to_replica_info.get(model_uid)
    if topology is None:
        return None
    roles = owner._pd_roles.get(model_uid, {}).copy()
    ids = sorted(topology.active_replica_ids)
    targets = [
        i
        for i in ids
        if (selected is None or i == selected)
        and (role == "all" or roles.get(i) == role)
    ]
    if not targets:
        return None
    cache = owner._xavier_cache_mapping.get(model_uid)
    tracker = owner._block_tracker_mapping.get(model_uid)
    shared = cache is not None or tracker is not None
    include_shared = options.pop("scope", "local") == "all" and shared
    if include_shared and (tracker is not None or roles):
        raise ValueError(
            "Distributed Xavier history or P/D cannot be cleared globally. Use scope=local"
        )

    def driver(index):
        uid = build_replica_model_uid(model_uid, index)
        worker = owner._replica_model_uid_to_worker.get(uid)
        # Multi-worker engines coordinate their ranks from the driver.
        if isinstance(worker, (list, tuple)):
            return worker[0] if worker else None
        return worker

    # Pin identities before the first await. Even the shared cache probe
    # can overlap a replica restart or a worker ownership change.
    instances = {i: owner._replica_instances.get((model_uid, i)) for i in targets}
    drivers = {i: driver(i) for i in targets}

    def routable(index):
        return (
            driver(index) is drivers[index]
            and owner._pd_roles.get(model_uid, {}).get(index) == roles.get(index)
            and owner._replica_is_routable(
                model_uid,
                index,
                topology,
                instances[index],
                allow_draining=operation in ("stop_profile", "engine_capabilities"),
            )
        )

    def same_pool():
        return (
            owner._xavier_cache_mapping.get(model_uid) is cache
            and owner._block_tracker_mapping.get(model_uid) is tracker
            and sorted(topology.active_replica_ids) == ids
            and all(routable(i) for i in ids)
        )

    # Probe the actual store before touching any local cache. A mixed-version
    # cluster or an external backend may not implement safe invalidation.
    can_flush_shared = False
    if (
        (include_shared or operation == "engine_capabilities")
        and cache is not None
        and tracker is None
        and not roles
    ):
        try:
            can_flush_shared = (
                await xo.wait_for(cache.supports_shared_flush(), 5) is True
            )
        except Exception:
            logger.debug("Cannot probe Xavier cache for %s", model_uid, exc_info=True)
    if include_shared and not can_flush_shared:
        raise ValueError("Shared flush requires a native single-pool Xavier store")

    stale_pool = include_shared and not same_pool()

    async def one(index):
        uid = build_replica_model_uid(model_uid, index)
        row = dict(replica_id=index, role=roles.get(index, "standalone"), success=False)
        worker = drivers[index]
        if worker is None:
            return dict(row, error="Replica has no worker")
        if stale_pool or not routable(index):
            return dict(row, error="Replica is draining or has changed")
        try:
            model = await call_worker_route(
                owner, uid, worker, "get_model", model_uid=uid
            )
            if not routable(index):
                return dict(row, error="Replica is draining or has changed")
            # Actor cancellation itself can block on the worker. Bound the
            # whole fan-out even if a peer never acknowledges cancellation.
            result = await xo.wait_for(
                actor_call(model, "engine_control", operation, options), timeout=120
            )
            row.update(result)
        except asyncio.TimeoutError:
            row["error"] = "Control timed out. Outcome unknown"
        except Exception:
            logger.exception("Engine control %s failed for %s", operation, uid)
            row["error"] = "Replica unavailable or control failed"
        return row

    rows = await asyncio.gather(*(one(i) for i in targets))
    for row in rows:
        if row["success"] and not routable(row["replica_id"]):
            row.update(
                success=False, error="Replica changed during control. Outcome unknown"
            )
    ok = all(row["success"] for row in rows)
    report = dict(
        model_uid=model_uid,
        operation=operation,
        success=ok,
        replicas=rows,
        xavier=shared,
    )
    if operation == "engine_capabilities":
        report["shared_flush"] = (
            can_flush_shared
            and owner._xavier_cache_mapping.get(model_uid) is cache
            and owner._block_tracker_mapping.get(model_uid) is None
            and not owner._pd_roles.get(model_uid)
        )
    if operation == "flush_cache" and shared:
        report["shared_cache"] = "preserved"
        if include_shared and ok:
            if not same_pool():
                report.update(success=False, error="Model topology changed")
            else:
                try:
                    count = await xo.wait_for(cache.flush_shared_cache(), timeout=10)
                    if same_pool():
                        report.update(shared_cache="cleared", shared_pages=count)
                    else:
                        report.update(
                            success=False,
                            shared_cache="unknown",
                            error="Model topology changed during shared reset",
                        )
                except (ValueError, RuntimeError):
                    logger.warning(
                        "Shared cache reset rejected for %s", model_uid, exc_info=True
                    )
                    report.update(
                        success=False, error="Xavier cache unavailable or in use"
                    )
                except Exception:
                    logger.exception("Shared cache reset failed for %s", model_uid)
                    report.update(
                        success=False,
                        shared_cache="unknown",
                        error="Shared cache reset failed",
                    )
    return report


async def control_replica(actor, operation: str, options: dict) -> dict:
    """Serialize mutations in the model process, including concurrent API servers."""
    _validate(operation, options)
    adapter = getattr(actor._model, "engine_controls", None)
    if adapter is None:
        return dict(success=False, error="Engine controls are unavailable")
    control = adapter()
    row = dict(engine=control.name)
    if operation == "engine_capabilities":
        return dict(row, success=True, **control.capabilities())
    lock = actor.__dict__.setdefault("_engine_control_lock", asyncio.Lock())
    if lock.locked():
        return dict(row, success=False, error="Another engine control is in progress")
    async with lock:
        try:
            data = await finish_before_cancelling(control.run(operation, options))
            return dict(row, success=True, **data)
        except EngineControlError as exc:
            return dict(row, success=False, error=str(exc))
        except Exception:
            logger.exception("%s failed on %s", operation, control.name)
            return dict(
                row,
                success=False,
                error="Engine rejected the operation. Check worker logs",
            )
