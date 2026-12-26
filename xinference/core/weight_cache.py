# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""The lifetime of retained weights follows a replica, including engine recovery."""

import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import uuid
from contextlib import nullcontext, suppress
from contextvars import Context
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import xoscar as xo

from .lifecycle import WorkerPhase, finish_before_cancelling

logger = logging.getLogger(__name__)


def _start_ticks(pid: int) -> int:
    if sys.platform != "linux":
        import psutil

        return int(psutil.Process(pid).create_time() * 1_000_000)
    # Linux /proc/<pid>/stat field 22 is relative to boot. Converting it to
    # wall time can make a still-live rank look like a reused PID after clock
    # adjustments. The comm field may contain spaces and ')'.
    stat = Path(f"/proc/{pid}/stat").read_bytes()
    return int(stat.rsplit(b")", 1)[1].split()[19])


@dataclass
class WeightCacheBinding:
    """Live Worker state. Never persist process handles in model launch args."""

    ref: Any
    devices: Tuple[str, ...]
    directory: Optional[str] = None
    gpu_uuids: Optional[Tuple[str, ...]] = None
    cleanup_pending: bool = False
    # Shared with all watcher processes, including overlapping generations.
    registry: Optional[Path] = None
    # Native ranks can outlive a killed model pool. Snapshot their identities
    # before they are reparented. The owner is a sibling, never in this tree.
    children: Dict[str, Dict[int, int]] = field(default_factory=dict)

    async def reusable(self, uid: str, *, recovery: bool = False) -> bool:
        if self.directory is None or self.ref is None:
            return False
        try:
            if (
                self.gpu_uuids is not None
                and self.gpu_uuids
                != await asyncio.to_thread(_gpu_identity, self.devices)
            ):
                return False
            return await xo.wait_for(
                self.ref.available(self.directory, recovery), timeout=10
            )
        except Exception:
            logger.warning("Weight cache unavailable for %s", uid, exc_info=True)
            return False

    def track(self, handle, address: str) -> None:
        import psutil

        if handle.pid is None or handle.returncode is not None:
            raise psutil.NoSuchProcess(handle.pid)
        process = psutil.Process(handle.pid)
        # A failed remove_sub_pool can leave the importer itself running.
        self.remember(address, [process, *process.children(recursive=True)])

    def remember(self, address, children):
        self.children.setdefault(address, {}).update(self._identities(children))

    @staticmethod
    def _identities(children) -> Dict[int, int]:
        import psutil

        identities = {}
        for child in children:
            try:
                started = _start_ticks(child.pid)
                if child.is_running():
                    identities[child.pid] = started
            except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
                continue

        return identities

    def exporters_alive(self) -> bool:
        import fcntl

        import psutil

        assert self.registry is not None
        with (self.registry / "watchers").open("ab") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            # A watcher may itself have been killed. Check the last known
            # ranks as well, without signalling a potentially reused PID.
            snapshot = self.registry / "pids"
            identities = json.loads(snapshot.read_bytes()) if snapshot.exists() else {}
        for key, started in identities.items():
            pid = int(key)
            try:
                if (
                    _start_ticks(pid) == started
                    and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
                ):
                    return True
            except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
                continue
        return False

    def reap(self, address: str) -> None:
        import psutil

        from .worker import _stop_reload_children

        survivors = []
        for pid, created in list(self.children.get(address, {}).items()):
            try:
                process = psutil.Process(pid)
                if _start_ticks(pid) == created:
                    survivors.append(process)
            except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
                continue
        if survivors and not _stop_reload_children(
            survivors, wait_for_exit=not self.cleanup_pending
        ):
            # The stop helper also discovers ranks forked after the snapshot.
            self.remember(address, survivors)
            raise RuntimeError(
                "Could not confirm exit of the previous weight borrowers"
            )
        self.children.pop(address, None)


def weight_owners(worker) -> Dict[str, WeightCacheBinding]:
    # The field is optional in older Worker snapshots.
    return worker.__dict__.get("_weight_cache_owners", {})


def owner_pids(worker, uid=None):
    pools = getattr(getattr(worker, "_main_pool", None), "sub_processes", {})
    return {
        process.pid
        for key, owner in weight_owners(worker).items()
        if (uid is None or key == uid)
        and owner.ref is not None
        and (process := pools.get(owner.ref.address)) is not None
        and process.pid is not None
    }


def _gpu_identity(devices):
    # Preserve physical ordering across Worker handoff. Loader-specific
    # checks still apply on systems without NVML, including ROCm.
    try:
        import pynvml

        from ..device_utils import nvml_device_handle

        pynvml.nvmlInit()
        try:
            return tuple(
                pynvml.nvmlDeviceGetUUID(nvml_device_handle(int(index)))
                for index in devices
            )
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def _checkpoint_identity(model_path):
    # Upstream validates the engine layout. Also detect a local checkpoint
    # updated in place, without rereading the weight bytes on recovery.
    root = Path(model_path).resolve()
    files = (
        sorted(
            p
            for p in root.iterdir()
            if p.suffix in {".json", ".safetensors", ".bin", ".pt", ".pth"}
        )
        if root.is_dir()
        else [root]
    )
    identity = []
    for path in files:
        stat = path.stat()
        identity.append(
            (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        )
    return tuple(identity)


class WeightCacheActor(xo.Actor):
    """One isolated, transferable subpool per retained replica.

    The upstream ranks own GPU storage. The parent watcher stays attached to
    this process when Xoscar transfers it to a replacement Worker.
    """

    def __init__(self, registry: Path):
        super().__init__()
        self._registry = registry
        self._caches: Dict[str, Tuple[Any, tuple]] = {}

    async def prepare(self, engine, model_path, config, executable, environment):
        from ..model.llm.weight_cache import WeightCacheDaemon

        identity = await asyncio.to_thread(_checkpoint_identity, model_path)
        cache = WeightCacheDaemon(engine, model_path, config)
        environment = dict(
            environment, _XINFERENCE_WEIGHT_REGISTRY=str(self._registry / "watchers")
        )
        try:
            await finish_before_cancelling(
                asyncio.to_thread(
                    cache.start, python_executable=executable, environment=environment
                )
            )
            descriptor = await asyncio.to_thread(cache.export)
            # Snapshot before the engine can borrow, not after load() returns.
            await asyncio.to_thread(self._register_exporters)
        except BaseException:
            await asyncio.to_thread(cache.stop)
            raise
        self._caches[descriptor["directory"]] = (cache, identity)
        return descriptor

    def _register_exporters(self):
        import psutil

        identities = WeightCacheBinding._identities(
            psutil.Process().children(recursive=True)
        )
        # An interrupted replacement must leave the previous snapshot intact.
        pending = self._registry / "pids.tmp"
        pending.write_bytes(json.dumps(identities).encode())
        pending.replace(self._registry / "pids")

    async def _matching_cache(self, directory):
        entry = self._caches.get(directory)
        if entry is not None:
            cache, identity = entry
            if (
                await asyncio.to_thread(_checkpoint_identity, cache.model_path)
                == identity
            ):
                return cache
        return None

    async def borrow(self, directory, engine, model_path):
        cache = await self._matching_cache(directory)
        if (
            cache is None
            or cache.engine != engine
            or os.path.realpath(cache.model_path) != os.path.realpath(model_path)
        ):
            raise ValueError("The retained weights do not match this replica")
        return await asyncio.to_thread(cache.export)

    async def available(self, directory, recovery=False):
        # A crash during a cross-version switch can leave two live groups.
        # Never guess which one the Worker has committed.
        if recovery and len(self._caches) != 1:
            return False
        try:
            cache = await self._matching_cache(directory)
            if cache is None:
                return False
            await asyncio.to_thread(cache.client_config)
        except (RuntimeError, OSError):
            return False
        return True

    async def discard(self, directory):
        entry = self._caches.get(directory)
        if entry is not None:
            cache, _ = entry
            await finish_before_cancelling(asyncio.to_thread(cache.stop))
            del self._caches[directory]

    async def __pre_destroy__(self):
        for directory in list(self._caches):
            try:
                await self.discard(directory)
            except Exception:
                logger.exception("Failed to stop weight cache %s", directory)


async def start_owner(worker, uid, devices, env, executable):
    address = await worker._append_sub_pool_protected(
        env=env, start_python=executable, model_uid=uid
    )
    registry = None
    try:
        registry = Path(tempfile.mkdtemp(prefix="xinf-exporters-"))
        ref = await xo.create_actor(
            WeightCacheActor,
            registry,
            address=address,
            uid=f"weights-{uuid.uuid4().hex}",
        )
        owner = WeightCacheBinding(
            ref,
            tuple(devices),
            registry=registry,
            gpu_uuids=await asyncio.to_thread(_gpu_identity, devices),
        )
        worker._weight_cache_owners[uid] = owner
        return owner
    except BaseException:
        if registry is not None:
            shutil.rmtree(registry, ignore_errors=True)
        await worker._main_pool.remove_sub_pool(address, force=True)
        raise


async def stop_owner(worker, uid, owner: WeightCacheBinding, *, retain=False) -> bool:
    owners = weight_owners(worker)
    if owners.get(uid) is not owner:
        return False
    # A stuck rank must not prevent reaping unrelated generations.
    results = await asyncio.gather(
        *(asyncio.to_thread(owner.reap, addr) for addr in list(owner.children)),
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result
    if owners.get(uid) is not owner:
        return False
    pool = worker._main_pool
    address = owner.ref.address if owner.ref is not None else None
    if owner.registry is not None and address not in pool.sub_processes:
        # Allow normal watcher shutdown to finish during cold recovery.
        # A slow exporter keeps the reservation until a later cleanup attempt.
        deadline = asyncio.get_running_loop().time() + (
            0 if owner.cleanup_pending else 1
        )
        while await asyncio.to_thread(owner.exporters_alive):
            if asyncio.get_running_loop().time() >= deadline:
                raise RuntimeError("Weight exporters are still running")
            await asyncio.sleep(0.05)
    if retain:
        return True
    if address is not None and (process := pool.sub_processes.get(address)) is not None:
        import psutil

        # Xoscar drops its handle before waiting for exit. A lost reply or a
        # timeout must not make a still-live exporter look safe to release.
        with suppress(psutil.NoSuchProcess):
            await asyncio.to_thread(owner.track, process, address)
        try:
            await xo.wait_for(xo.destroy_actor(owner.ref), timeout=10)
        except Exception:
            logger.warning("Force stopping weight cache for %s", uid, exc_info=True)
        try:
            if pool.sub_processes.get(address) is process:
                await asyncio.wait_for(
                    pool.remove_sub_pool(address, force=True), timeout=10
                )
        finally:
            if pool.sub_processes.get(address) is not process:
                owner.ref = None
        await asyncio.to_thread(owner.reap, address)
        # A dead owner may still have a pool handle before the exit
        # notification. Reaping that pool cannot see reparented exporters.
        if owner.registry is not None and await asyncio.to_thread(
            owner.exporters_alive
        ):
            raise RuntimeError("Weight exporters are still running")
    if owners.get(uid) is owner:
        if owner.registry is not None:
            shutil.rmtree(owner.registry, ignore_errors=True)
        del owners[uid]
        return True
    return False


def schedule_weight_cleanup(worker, uid, owner: WeightCacheBinding, delay=1) -> None:
    """Only an actual cleanup attempt participates in Worker drain.

    The timer belongs to this event loop. Only the binding crosses a handoff.
    """

    async def retry():
        fence = getattr(worker, "_control_fence", None)
        try:
            # A controller can change while the timer is pending.
            async with fence.command(fence.capture_event()) if fence else nullcontext():
                if await stop_owner(worker, uid, owner):
                    worker._release_virtual_env_usage(uid)
                    worker.release_devices(uid)
        except Exception:
            if delay >= 30:
                logger.warning(
                    "GPU cleanup still pending for %s on %s, retrying in %ss",
                    uid,
                    owner.devices,
                    delay,
                    exc_info=True,
                )
            schedule_weight_cleanup(worker, uid, owner, min(30, delay * 2))

    def start():
        if weight_owners(worker).get(uid) is not owner:
            return
        lifecycle = worker._lifecycle
        if lifecycle.phase == WorkerPhase.ACTIVE:
            lifecycle.start_background(retry())
        elif lifecycle.phase == WorkerPhase.DRAINING:
            # On rollback this Worker resumes. On commit only the target
            # schedules retries from its copy of the binding.
            schedule_weight_cleanup(worker, uid, owner, delay)

    asyncio.get_running_loop().call_later(delay, start, context=Context())


async def cleanup_weights(worker, uid, owner, *, retain=False) -> bool:
    if owner is None:
        return True
    if owner.cleanup_pending:
        return False
    try:
        done = await stop_owner(worker, uid, owner, retain=retain)
    except Exception:
        logger.exception(
            "Deferring GPU release until weight borrowers exit for %s", uid
        )
        if weight_owners(worker).get(uid) is not owner:
            raise
        if not owner.cleanup_pending:
            owner.cleanup_pending = True
            owner.directory = None
            schedule_weight_cleanup(worker, uid, owner)
        return False
    if not done:
        # A concurrent cleanup or relaunch owns the UID's registration now.
        raise RuntimeError(f"Weight cache ownership changed for {uid}")
    return True
