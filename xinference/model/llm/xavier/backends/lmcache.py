# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Optional LMCache storage with bounded Xavier staging and leased read copies.

LMCache owns its DRAM pool, disk I/O and eviction. Xavier retains only partial
exports and in-flight reads, independently of recyclable engine GPU pages.
"""

import asyncio
import ctypes
import hashlib
import logging
import math
import os
import re
import shutil
import sys
import threading
import time
import weakref
from collections import Counter, OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

import torch
from packaging.version import Version

from ..contract import fingerprint_metadata
from ..profiling import profile_stage
from .numa import HostPlacement, keep_from_children, stop_numa_balancing
from .torch.request_transfer import (
    HostBytes,
    copy_host_ranges,
    gather_host_rows,
    host_bytes_address,
)
from .torch.snapshot import KVSnapshotStore, _PackedKVBlock

logger = logging.getLogger(__name__)

_L1_CHUNK_BYTES = 64 << 20  # LazyMemoryAllocator.PIN_CHUNK_SIZE
_MIN_PRIVATE_L1_BYTES = 1 << 30
_REMOTE_DELETE_BATCH = 256

# Restored pages are copied out of LMCache in chunks of about this size, by up
# to this many threads. One thread copies at about 1.5 GB/s into fresh memory,
# most of it page faults, so a long prefix took seconds while the scheduler
# waited for it.
_COPY_CHUNK_BYTES = 64 << 20
_COPY_THREADS = 8
# Bytes of LMCache L1 pages a restore may borrow instead of copying out. Off by
# default: a borrowed page stays read-locked, so LMCache cannot evict it, until
# its last reader is done.
_BORROW_BYTES_ENV = "XAVIER_LMCACHE_BORROW_BYTES"
# Bound per-window staging across all TP/PP ranks, even on a large host.
_SHARD_WINDOW_BYTES = 4 << 30


class _ReadHold:
    """Read locks kept on LMCache pages that restored pages view in place.

    The pages stay valid while the locks are held: LMCache never moves an L1
    object, and neither evicts nor deletes a read-locked one. Releasing the
    locks may free the pages at once (L2 hits are temporary L1 objects), so
    the hold is released only after every staged view of it is gone.
    """

    def __init__(
        self,
        release: Callable[[], None],
        keys: Set[int],
        nbytes: int,
        deadline: float,
    ):
        self._release = release
        self.pending = set(keys)
        self.readers = 0
        self.nbytes = nbytes
        self.deadline = deadline
        self.released = False

    def drop(self, key: int) -> None:
        self.pending.discard(key)
        if not self.pending and not self.readers:
            self.release()

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.pending.clear()
        try:
            self._release()
        except Exception:
            logger.warning("Failed to release borrowed LMCache pages", exc_info=True)


def _host_page(address: int, nbytes: int) -> torch.Tensor:
    """A tensor over host memory that the caller keeps alive."""
    return torch.frombuffer(
        (ctypes.c_uint8 * nbytes).from_address(address), dtype=torch.uint8
    )


def check_lmcache_available() -> None:
    if sys.platform != "linux":
        raise RuntimeError("The Xavier LMCache backend requires Linux")
    try:
        installed = Version(version("lmcache"))
    except PackageNotFoundError as error:
        raise RuntimeError(
            "Install lmcache>=0.5.6,<0.6 in the Xavier storage actor environment"
        ) from error
    if not Version("0.5.6") <= installed < Version("0.6"):
        raise RuntimeError("The Xavier LMCache backend requires lmcache>=0.5.6,<0.6")
    try:
        from lmcache.v1.distributed.storage_manager import StorageManager  # noqa: F401
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "Xavier LMCache requires a compatible LMCache storage manager build. "
            f"Import failed: {type(error).__name__}: {error}"
        ) from error


def check_lmcache_scale_in_available() -> None:
    check_lmcache_available()
    from lmcache.v1.distributed.storage_manager import StorageManager

    if not all(
        hasattr(StorageManager, attr) for attr in ("l1_managers", "l2_adapters")
    ):
        raise RuntimeError("Replica cache handoff requires LMCache 0.5.9 or newer")


class ScaleInReservation(NamedTuple):
    renew: Callable[[], None]
    release: Callable[[], None]


class _FilesystemHandoffGuard:
    """Fence filesystem deletes for objects reserved by a scale-in handoff."""

    def __init__(self, adapter):
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            _object_key_to_string,
        )

        self._key_string = _object_key_to_string
        self._delete = adapter.delete
        self._client = adapter._client
        self._lock = threading.Lock()
        self._holds: Counter[str] = Counter()
        self._deleting: Counter[str] = Counter()
        self._pending: dict[int, list[str]] = {}
        adapter.delete = self.delete
        adapter._client = self

    def __getattr__(self, name):
        return getattr(self._client, name)

    def protect_eviction_selection(self, policy):
        get_actions = policy.get_eviction_actions

        def actions(ratio, key_eligible_filter=None, cache_salt=None):
            def eligible(key):
                with self._lock:
                    pinned = self._key_string(key) in self._holds
                return not pinned and (
                    key_eligible_filter is None or key_eligible_filter(key)
                )

            return get_actions(
                ratio, key_eligible_filter=eligible, cache_salt=cache_salt
            )

        policy.get_eviction_actions = actions

    @staticmethod
    def _drop(counts, keys):
        for key in keys:
            counts[key] -= 1
            if not counts[key]:
                del counts[key]

    def hold(self, objects):
        keys = [self._key_string(key) for key in objects]
        with self._lock:
            if any(key in self._deleting for key in keys):
                return None
            self._holds.update(keys)

        def release():
            with self._lock:
                self._drop(self._holds, keys)

        return release

    def delete(self, objects):
        with self._lock:
            selected = [(obj, self._key_string(obj)) for obj in objects]
            allowed = [(obj, key) for obj, key in selected if key not in self._holds]
            keys = [key for _, key in allowed]
            self._deleting.update(keys)
        try:
            self._delete([obj for obj, _ in allowed])
        finally:
            with self._lock:
                self._drop(self._deleting, keys)

    def submit_batch_delete(self, keys):
        # The adapter's synchronous delete may time out while the native
        # request is still queued. Hold its fence through actual completion.
        with self._lock:
            future = self._client.submit_batch_delete(keys)
            self._pending[int(future)] = keys
            self._deleting.update(keys)
            return future

    def drain_completions(self):
        with self._lock:
            completions = self._client.drain_completions()
            for future, *_ in completions:
                self._drop(self._deleting, self._pending.pop(int(future), ()))
            return completions


def _remote_adapter_config(config: dict) -> Any:
    """Load only the selected adapter in the storage actor's environment."""
    backend = config["l2_backend"]
    setup = dict(config[f"{backend}_config"])
    try:
        if backend == "mooncake":
            requirement = "LMCache built with BUILD_MOONCAKE=1 and the Mooncake SDK"
            from lmcache.lmcache_mooncake import LMCacheMooncakeClient  # noqa: F401
            from lmcache.v1.distributed.l2_adapters.mooncake_store_l2_adapter import (
                MooncakeStoreL2AdapterConfig,
            )

            return MooncakeStoreL2AdapterConfig(setup_config=setup)
        if backend == "s3":
            requirement = "awscrt and boto3 for AWS credential resolution"
            import boto3  # noqa: F401
            from lmcache.v1.distributed.l2_adapters.s3_l2_adapter import (
                S3L2AdapterConfig,
            )

            return S3L2AdapterConfig.from_dict(setup)
        if backend == "redis":
            requirement = "LMCache with the native lmcache_redis extension"
            from lmcache.lmcache_redis import LMCacheRedisClient  # noqa: F401
            from lmcache.v1.distributed.l2_adapters.resp_l2_adapter import (
                RESPL2AdapterConfig,
            )

            _check_auth_endpoint("RESP", setup, ("host", "port"))
            return RESPL2AdapterConfig.from_dict(setup)
        if backend == "valkey":
            requirement = "valkey-glide-sync>=2.3.0"
            import glide_sync  # noqa: F401
            from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import (
                ValkeyL2AdapterConfig,
            )

            _check_auth_endpoint("VALKEY", setup, ("startup_nodes",))
            # Unlike the native connectors, Glide takes credentials only in
            # the adapter config. Never copy them back into the launch data.
            setup["username"] = os.environ.get("LMCACHE_VALKEY_USERNAME", "")
            setup["password"] = os.environ.get("LMCACHE_VALKEY_PASSWORD", "")
            # Older LMCache releases pass the password as Glide's username.
            if setup["password"] and Version(version("lmcache")) < Version("0.5.8"):
                raise RuntimeError(
                    "Valkey authentication requires LMCache >=0.5.8,<0.6"
                )
            return ValkeyL2AdapterConfig.from_dict(setup)
        if backend == "aerospike":
            requirement = (
                "LMCache built with BUILD_AEROSPIKE=1 and the Aerospike C client"
            )
            from lmcache.lmcache_aerospike import LMCacheAerospikeClient  # noqa: F401
            from lmcache.v1.distributed.l2_adapters.aerospike_l2_adapter import (
                AerospikeL2AdapterConfig,
            )

            _check_auth_endpoint("AEROSPIKE", setup, ("hosts",))
            return AerospikeL2AdapterConfig.from_dict(setup)
    except (ImportError, OSError) as error:
        raise RuntimeError(
            f"Xavier LMCache {backend} storage requires {requirement}. "
            f"Import failed: {type(error).__name__}: {error}"
        ) from error
    raise ValueError(f"Unsupported Xavier LMCache remote L2 backend: {backend}")


def _check_auth_endpoint(prefix: str, setup: dict, fields: Tuple[str, ...]) -> None:
    # The launch request selects a destination. Only send storage-host
    # credentials to the endpoint configured alongside them by the operator.
    username = os.environ.get(f"LMCACHE_{prefix}_USERNAME")
    password = os.environ.get(f"LMCACHE_{prefix}_PASSWORD")
    if not username and not password:
        return
    if not password or (prefix == "AEROSPIKE" and not username):
        raise ValueError(f"Incomplete LMCACHE_{prefix} credentials")
    for field in fields:
        variable = f"LMCACHE_{prefix}_{field.upper()}"
        if os.environ.get(variable) != str(setup[field]):
            raise ValueError(
                f"Authenticated {prefix} requires {field} to match {variable}"
            )


class _NativePresenceProbe:
    """Preserve the success flag that LMCache's lookup bitmap discards."""

    def __init__(self, adapter: Any) -> None:
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            _object_key_to_string,
        )

        self._key_string = _object_key_to_string
        self._lock = threading.Lock()
        self._pending: Optional[Tuple[int, Future]] = None
        self._expired: OrderedDict[int, None] = OrderedDict()
        self._client = adapter._client
        adapter._client = self

    def __getattr__(self, name):
        return getattr(self._client, name)

    def missing(self, objects: List[Any], timeout: float) -> Set[Any]:
        keys = [self._key_string(obj) for obj in objects]
        with self._lock:
            if self._pending is not None:
                return set()
            result: Future = Future()
            fid = int(self._client.submit_batch_exists(keys))
            self._pending = fid, result
        try:
            found = result.result(timeout=timeout)
        except TimeoutError:
            with self._lock:
                if self._pending is not None and self._pending[1] is result:
                    self._pending = None
                    # Suppress late replies without retaining lost IDs forever.
                    # LMCache ignores unknown IDs if even older replies arrive.
                    self._expired[fid] = None
                    if len(self._expired) > 64:
                        self._expired.popitem(last=False)
            raise
        if found is None or len(found) != len(objects):
            return set()
        return {obj for obj, exists in zip(objects, found) if exists is False}

    def drain_completions(self):
        # Only LMCache's demux thread drains the native client. Return every
        # normal completion to it, consuming just our own EXISTS request.
        completions = self._client.drain_completions()
        with self._lock:
            if self._pending is None and not self._expired:
                return completions
            remaining = []
            for entry in completions:
                fid, ok, error, found = entry
                fid = int(fid)
                if self._pending is not None and self._pending[0] == fid:
                    _, result = self._pending
                    self._pending = None
                    result.set_result(found if ok and not error else None)
                elif fid in self._expired:
                    del self._expired[fid]
                else:
                    remaining.append(entry)
            return remaining


class _RemoteDeleteListener:
    """Track one batch at a time, on the eviction worker or after it drains."""

    def __init__(self, backend: str, adapter: Any) -> None:
        self._lock = threading.Lock()
        self._pending: Set[Any] = set()
        self._backend = backend
        # The adapter already holds a reference to this listener.
        self._adapter = weakref.proxy(adapter)
        self._native = (
            _NativePresenceProbe(adapter) if backend in ("redis", "aerospike") else None
        )

    def on_l2_keys_stored(self, keys, sizes) -> None:
        pass

    def on_l2_keys_accessed(self, keys) -> None:
        pass

    def on_l2_keys_deleted(self, keys) -> None:
        with self._lock:
            self._pending.difference_update(keys)

    def _missing(self, keys: List[Any], timeout: float) -> Set[Any]:
        # A failed lookup also looks like a miss in the public L2 bitmap.
        # Check only connectors that distinguish absence from a failed RPC.
        if self._native is not None:
            return self._native.missing(keys, timeout)
        if self._backend == "valkey":
            adapter = self._adapter
            probes = {
                adapter._pool.submit_exists(adapter._wire_key(key)): key for key in keys
            }
            done, pending = wait(probes, timeout=timeout)
            for future in pending:
                future.cancel()
            return {
                probes[f]
                for f in done
                if not f.cancelled() and f.exception() is None and f.result() is False
            }
        return set()

    def delete(self, objects: List[Any], deadline: float) -> Set[Any]:
        # delete() returns None even on a partial failure. Native connectors
        # notify from their completion thread before unblocking the caller.
        with self._lock:
            self._pending = set(objects)
        adapter = self._adapter
        adapter.delete(objects)
        with self._lock:
            deleted = set(objects) - self._pending
            pending = list(self._pending)
        remaining = deadline - time.monotonic()
        if pending and remaining > 0:
            try:
                missing = self._missing(pending, remaining)
            except Exception:
                logger.warning("LMCache existence check failed", exc_info=True)
                return deleted
            if missing:
                # Server-side expiry bypasses the adapter's size bookkeeping.
                expired = list(missing)
                with adapter._lock:
                    sizes = [adapter._key_sizes.pop(obj, 0) for obj in expired]
                adapter._notify_keys_deleted(expired, sizes)
                deleted.update(missing)
        return deleted


class _LMCacheStorage:
    """The version-specific LMCache API is confined to this adapter."""

    read_headroom_bytes = 0
    _s3_adapter: Optional[Any] = None

    def __init__(
        self, config: dict, namespace: str, page_bytes: int, alignment: int = 1
    ):
        check_lmcache_available()
        from lmcache.v1.distributed.api import (
            GroupedObjectKeys,
            MemoryLayoutDesc,
            ObjectKey,
            PrefetchTaskSpec,
        )
        from lmcache.v1.distributed.config import (
            EvictionConfig,
            L1ManagerConfig,
            L1MemoryManagerConfig,
            StorageManagerConfig,
        )
        from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
        from lmcache.v1.distributed.storage_manager import StorageManager

        try:
            # LMCache 0.5.7 requires the reserving L1 manager to finish a write.
            from lmcache.v1.distributed.storage_manager import l1_owners_of
        except ImportError:
            l1_owners_of = None
        self._l1_owners_of = l1_owners_of
        self._key_type = ObjectKey
        self._group_type = GroupedObjectKeys
        self._spec_type = PrefetchTaskSpec
        self._layout_type = MemoryLayoutDesc
        self._namespace = namespace
        self._layout = MemoryLayoutDesc([torch.Size([page_bytes])], [torch.uint8])
        self._page_bytes = page_bytes
        # Pages of a chunk start every page_bytes. They can be viewed as the
        # page's layer dtypes only if that keeps each dtype aligned.
        self._alignment = alignment
        self._closed = threading.Event()
        self._disk_path = None
        self._filesystem_guard: Optional[_FilesystemHandoffGuard] = None
        self._remote_keys: Optional[OrderedDict[int, int]] = None
        self._remote_deletes: Optional[_RemoteDeleteListener] = None
        self._remote_pins: Counter[int] = Counter()
        self._remote_lock = threading.Lock()
        self._delete_future: Optional[Future] = None
        self._delete_executor: Optional[ThreadPoolExecutor] = None
        self._copy_executor: Optional[ThreadPoolExecutor] = None
        self._pending_scale_in_lookup: Optional[asyncio.Task] = None
        self._evicting_remote: Optional[int] = None
        self._read_timeout = config["read_timeout"]
        self.borrow_bytes = 0
        self._borrowed_bytes = 0
        self._borrow_lock = threading.Lock()
        self._placement: Optional[HostPlacement] = None
        # Keep pack workers and the shared receive buffer on the same node
        # even when a later borrow has no clear NUMA placement.
        self.read_cpus: Optional[FrozenSet[int]] = None
        if config.get("l2_backend", "filesystem") == "filesystem":
            try:
                from lmcache.lmcache_fs import LMCacheFSClient  # noqa: F401
                from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
                    FSNativeL2AdapterConfig,
                )
            except (ImportError, OSError) as error:
                raise RuntimeError(
                    "Xavier LMCache filesystem storage requires the native FS extension. "
                    f"Import failed: {type(error).__name__}: {error}"
                ) from error
            self._disk_path = Path(config["disk_path"]) / namespace
            adapter = FSNativeL2AdapterConfig(
                base_path=str(self._disk_path),
                max_capacity_gb=config["disk_bytes"] / (1 << 30),
            )
            adapter.eviction_config = EvictionConfig("LRU")
        else:
            adapter = _remote_adapter_config(config)
            self._remote_keys = OrderedDict()
            allocation = (page_bytes + 4095) // 4096 * 4096
            self._remote_capacity = (
                config["cpu_bytes"] + config["storage_bytes"]
            ) // allocation
        prefetch_policy = "default"
        if not config.get("_retain_prefetched_pages", True):
            # Tensor-parallel imports keep their own pinned copies. Reclaim
            # L2 read buffers as each batch finishes so later shards have room.
            # Before skip_l1 was added, default already released those buffers.
            try:
                from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
                    get_registered_prefetch_policies,
                )
            except ImportError:
                pass
            else:
                if "skip_l1" in get_registered_prefetch_policies():
                    prefetch_policy = "skip_l1"
        # LMCache's eager allocator gets page-locked memory from the driver, as a
        # shared mapping. Memory compaction tries to move each of those pages and
        # fails, which unmaps them for a moment and halves the speed of reading
        # them. It skips locked pages of a private mapping, which is what the
        # lazy allocator uses. That one needs a device to lock pages for, and
        # rounds its size up without reporting it, so give it a whole number of
        # chunks. A small pool is not worth the rounding.
        l1_bytes = config["cpu_bytes"]
        private = l1_bytes >= _MIN_PRIVATE_L1_BYTES and torch.cuda.is_available()
        if private:
            l1_bytes -= l1_bytes % _L1_CHUNK_BYTES
        self.manager = StorageManager(
            StorageManagerConfig(
                l1_manager_config=L1ManagerConfig(
                    L1MemoryManagerConfig(
                        size_in_bytes=l1_bytes,
                        use_lazy=private,
                        init_size_in_bytes=l1_bytes,
                        shm_name="",
                    )
                ),
                eviction_config=EvictionConfig("LRU"),
                l2_adapter_config=L2AdaptersConfig([adapter]),
                prefetch_policy=prefetch_policy,
            )
        )
        self._settle_l1_memory()
        if self._disk_path is not None and config.get("_protect_scale_in"):
            ((_, filesystem),) = self.manager.l2_adapters()
            self._filesystem_guard = _FilesystemHandoffGuard(filesystem)
            eviction = self.manager._l2_eviction_controller
            with eviction._states_lock:
                (state,) = eviction._adapter_states
                self._filesystem_guard.protect_eviction_selection(state.eviction_policy)
        if self._remote_keys is not None:
            backend = config["l2_backend"]
            if backend != "mooncake":
                ((_, remote),) = self.manager.l2_adapters()
                self._remote_deletes = _RemoteDeleteListener(backend, remote)
                self.manager.register_l2_listener(self._remote_deletes)
                if backend == "s3":
                    self._s3_adapter = remote
            self._delete_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="xavier-lmcache-evict"
            )

    def _settle_l1_memory(self) -> None:
        try:
            if hasattr(self.manager, "l1_managers"):
                memories = [
                    manager.get_l1_memory_desc()
                    for manager in self.manager.l1_managers()
                ]
            else:  # LMCache 0.5.6
                memories = [self.manager.l1_memory_desc]
        except (AttributeError, NotImplementedError):
            return
        for memory in memories:
            if memory is not None:
                stop_numa_balancing(memory.ptr, memory.size)
                keep_from_children(memory.ptr, memory.size)

    def _s3_disabled(self) -> bool:
        return (
            self._s3_adapter is not None
            and self._s3_adapter.report_status()["connection_disabled"]
        )

    def _remove_remote(self, keys: List[int]) -> None:
        """Delete only this actor's namespaced objects, never the shared pool."""
        assert self._remote_keys is not None
        deadline = time.monotonic() + self._read_timeout
        # The full manager status can issue INFO to every Valkey cluster node.
        controllers = self.manager._store_controllers.values()
        while any(
            state["pending_keys_count"]
            or state.get("queued_keys_count", 0)
            or state["in_flight_task_count"]
            for state in (controller.report_status() for controller in controllers)
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError("LMCache writes did not drain before cleanup")
            time.sleep(0.05)
        for _, adapter in self.manager.l2_adapters():
            if self._remote_deletes is None:
                # Preserve Mooncake's best-effort deletion. It manages eviction
                # itself and cannot distinguish absence from per-key errors.
                adapter.delete([self._key(key) for key in keys])
                with self._remote_lock:
                    for key in keys:
                        self._remote_keys.pop(key, None)
                continue
            # S3 and Valkey submit one request per object. Bound the number
            # of outstanding requests even when closing a large deployment.
            for start in range(0, len(keys), _REMOTE_DELETE_BATCH):
                if time.monotonic() >= deadline or self._s3_disabled():
                    return
                batch = keys[start : start + _REMOTE_DELETE_BATCH]
                with self._remote_lock:
                    owners = {
                        self._key(key, self._remote_keys[key]): key
                        for key in batch
                        if key in self._remote_keys
                    }
                objects = list(owners)
                # A store can be between the queue and the in-flight counter.
                # Retire its L1 source without forcing a lock, so a late PUT
                # cannot recreate the object after DELETE.
                if self.manager.delete_l1_keys(objects)[1]:
                    # Give a finishing write one retry. A longer-lived lock
                    # must not prevent cleanup of unrelated objects or batches.
                    time.sleep(max(0.0, min(0.05, deadline - time.monotonic())))
                    if self.manager.delete_l1_keys(objects)[1]:
                        objects = [
                            obj
                            for obj in objects
                            if not self.manager.delete_l1_keys([obj])[1]
                        ]
                if not objects:
                    continue
                # A synchronous delete can overrun the budget. Never start
                # another batch or probe with a fresh timeout.
                if time.monotonic() >= deadline:
                    return
                deleted = self._remote_deletes.delete(objects, deadline)
                with self._remote_lock:
                    for obj in deleted:
                        self._remote_keys.pop(owners[obj], None)

    def _pin_remote(self, keys: List[int]) -> bool:
        if self._remote_keys is not None:
            with self._remote_lock:
                if self._evicting_remote in keys:
                    return False
                self._remote_pins.update(keys)
        return True

    def _unpin_remote(self, keys: List[int]) -> None:
        if self._remote_keys is not None:
            with self._remote_lock:
                for key in keys:
                    self._remote_pins[key] -= 1
                    if not self._remote_pins[key]:
                        del self._remote_pins[key]

    def _admit_remote(self, key: int, size: int, *, l1_only: bool) -> Tuple[bool, bool]:
        """Return admission and whether this call created an ownership record."""
        if self._remote_keys is None:
            return True, False
        with self._remote_lock:
            if key == self._evicting_remote:
                return False, False
            if l1_only:
                return True, False
            new = key not in self._remote_keys
            if not new:
                self._remote_keys.move_to_end(key)
            elif len(self._remote_keys) >= self._remote_capacity:
                if self._delete_future is None or self._delete_future.done():
                    if self._delete_future is not None:
                        try:
                            self._delete_future.result()
                        except Exception:
                            logger.warning(
                                "Remote LMCache eviction failed", exc_info=True
                            )
                    victim = next(
                        (
                            candidate
                            for candidate in self._remote_keys
                            if candidate not in self._remote_pins
                        ),
                        None,
                    )
                    if victim is None:
                        return False, False
                    self._evicting_remote = victim
                    assert self._delete_executor is not None
                    self._delete_future = self._delete_executor.submit(
                        self._evict_remote, victim
                    )
                # Keep both remote ownership tracking and pending deletions bounded.
                return False, False
            else:
                self._remote_keys[key] = size
            # Until reserve_write locks L1, an eviction later in this batch
            # could mistake a not-yet-submitted write for an expired object.
            self._remote_pins[key] += 1
            return True, new

    def _evict_remote(self, key: int) -> None:
        try:
            self._remove_remote([key])
        finally:
            with self._remote_lock:
                # A skipped delete still consumes capacity. Try other victims
                # before retrying it.
                if self._remote_keys is not None and key in self._remote_keys:
                    self._remote_keys.move_to_end(key)
                self._evicting_remote = None

    def _key(self, key: int, page_bytes: Optional[int] = None):
        # LMCache groups asynchronous stores by (model_name, kv_rank).
        # Native connectors such as Redis require one size per batch, even
        # when the caller published the different pools in separate calls.
        namespace = self._namespace
        if (
            self._remote_deletes is not None
            and page_bytes is not None
            and page_bytes != self._page_bytes
        ):
            namespace = f"{namespace}-{page_bytes}"
        digest = hashlib.sha256(str(key).encode("ascii")).digest()
        return self._key_type(chunk_hash=digest, model_name=namespace, kv_rank=0)

    async def lock_scale_in_pages(
        self, keys: List[int], *, probe_only: bool = False
    ) -> Optional[Tuple[Set[int], ScaleInReservation]]:
        """Lock the resident subset using only filesystem and CPU metadata."""
        from lmcache.v1.distributed.error import L1Error

        if self._pending_scale_in_lookup and not self._pending_scale_in_lookup.done():
            raise RuntimeError("An earlier LMCache lookup is still being released")
        l1s = getattr(self.manager, "l1_managers", None)
        l2s = getattr(self.manager, "l2_adapters", None)
        if l1s is None or l2s is None:
            raise RuntimeError("Replica cache handoff requires LMCache 0.5.9 or newer")
        (l1,) = l1s()
        ((_, l2),) = l2s()
        objects = [self._key(key) for key in keys]
        release_filesystem = None
        if self._disk_path is not None:
            if self._filesystem_guard is None:
                raise RuntimeError("LMCache filesystem handoff retention is disabled")
            release_filesystem = self._filesystem_guard.hold(objects)
            if release_filesystem is None:
                return None
        if not self._pin_remote(keys):
            return None
        held_l1: list[Any] = []
        held_l2: list[Any] = []

        def renew():
            if not held_l1:
                return
            # Each native read acquisition refreshes the L1 TTL. Acquire
            # before releasing so eviction never sees a zero reader count.
            refreshed = [
                key
                for key, (status, _) in l1.reserve_read(held_l1).items()
                if status == L1Error.SUCCESS
            ]
            if refreshed:
                l1.finish_read(refreshed)
            if len(refreshed) != len(held_l1):
                raise RuntimeError("LMCache lost a reserved CPU page during scale-in")

        def release():
            try:
                if held_l2:
                    l2.submit_unlock(held_l2)
            finally:
                try:
                    if held_l1:
                        l1.finish_read(held_l1)
                finally:
                    if release_filesystem is not None:
                        release_filesystem()
                    self._unpin_remote(keys)

        async def poll(task_id):
            while not self._closed.is_set():
                result = l2.query_lookup_and_lock_result(task_id)
                if result is not None:
                    return [objects[index] for index in result.get_indices_list()]
                await asyncio.sleep(0.01)
            return []

        async def release_late(lookup):
            locked = await lookup
            if locked and not self._closed.is_set():
                l2.submit_unlock(locked)

        try:
            # Prefer the protected disk copy. Pinning duplicate L1 pages can
            # leave survivors no staging space to read disk-only prefixes.
            task_id = l2.submit_lookup_and_lock_task(objects, {0: self._layout})
            lookup = asyncio.create_task(poll(task_id))
            try:
                held_l2 = await asyncio.wait_for(asyncio.shield(lookup), timeout=4)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                self._pending_scale_in_lookup = asyncio.create_task(
                    release_late(lookup)
                )
                raise
            disk = set(held_l2)
            missing = [key for key in objects if key not in disk]
            if probe_only:
                # Releasing a read lock can consume a temporary CPU page.
                # Inspect only committed metadata until final reservation.
                present = disk.union(
                    key for key in missing if l1.get_object_state(key) is not None
                )
            else:
                held_l1 = [
                    key
                    for key, (status, _) in l1.reserve_read(missing).items()
                    if status == L1Error.SUCCESS
                ]
                present = disk.union(held_l1)
            found = {key for key, obj in zip(keys, objects) if obj in present}
        except BaseException:
            release()
            raise
        return found, ScaleInReservation(renew, release)

    def finish_write(self, reserved: Dict) -> None:
        """Admit objects returned by ``reserve_write`` on every supported LMCache."""
        keys = list(reserved)
        if self._l1_owners_of is None:
            self.manager.finish_write(keys)
        else:
            self.manager.finish_write(keys, self._l1_owners_of(reserved))

    def abort_write(self, reserved: Dict) -> None:
        """Discard objects returned by ``reserve_write`` that were not written.

        Their write locks would otherwise keep the keys from being reserved
        again until the reservation expires.
        """
        keys = list(reserved)
        owners = (
            self._l1_owners_of(reserved) if self._l1_owners_of is not None else None
        )
        abort = getattr(self.manager, "abort_write", None)
        if abort is not None and owners is not None:
            abort(keys, owners)  # LMCache 0.5.9 and later.
            return
        # Earlier versions discard through the L1 manager that reserved them.
        managers = getattr(self.manager, "_l1_managers_by_id", None) or {}
        if owners is None:
            if len(managers) != 1:
                raise RuntimeError("Cannot find the L1 manager of a reservation")
            owners = dict.fromkeys(keys, next(iter(managers)))
        try:
            from lmcache.v1.distributed import storage_manager

            tag = getattr(storage_manager, "_L1_WRITE_TAG", "storage_manager")
        except ImportError:
            tag = "storage_manager"
        grouped: Dict[Any, List] = {}
        for key in keys:
            grouped.setdefault(owners[key], []).append(key)
        for owner, group in grouped.items():
            managers[owner].finish_write_and_delete(group, tag=tag)

    def store(self, key: int, page: torch.Tensor) -> bool:
        return bool(self.store_pages([(key, [page])]))

    def _page_layout(self, page_bytes: int):
        if page_bytes == self._page_bytes:
            return self._layout
        return self._layout_type([torch.Size([page_bytes])], [torch.uint8])

    def store_pages(
        self,
        pages: List[Tuple[int, List[HostBytes]]],
        *,
        page_bytes: Optional[int] = None,
    ) -> List[int]:
        """Write pages, each given as host parts that fill it back to back.

        Returns the keys LMCache admitted. All pages are reserved and finished
        with one call each, and their bytes are copied in one call that gives
        the GIL up once: a reservation, torch copy and finish per page held
        long-prefix stores to about 100 MB/s in the busy actor process.
        """
        size = self._page_bytes if page_bytes is None else page_bytes
        for _, parts in pages:
            # Validate before reserving: a page must never be admitted with
            # bytes that were not written.
            if sum(host_bytes_address(part)[1] for part in parts) != size:
                raise ValueError("Xavier LMCache page differs from its KV schema")
        # A tripped LMCache S3 adapter permanently skips all PUTs. Keep the
        # bounded list of earlier objects for shutdown, outside L1 admission.
        l1_only = self._s3_disabled()
        admitted = []
        try:
            for key, parts in pages:
                ok, new_remote_key = self._admit_remote(key, size, l1_only=l1_only)
                if ok:
                    admitted.append((key, self._key(key, size), parts, new_remote_key))
            if not admitted:
                return []
            reserved = self.manager.reserve_write(
                [object_key for _, object_key, _, _ in admitted],
                self._page_layout(size),
            )
        finally:
            if self._remote_keys is not None and not l1_only:
                self._unpin_remote([key for key, *_ in admitted])
        stored: List[int] = []
        written = {}
        try:
            ranges: List[Tuple[int, int, int]] = []
            filled = {}
            for key, object_key, parts, _ in admitted:
                obj = reserved.get(object_key)
                if obj is None:
                    continue
                ranges.extend(self._page_ranges(obj, parts, size))
                filled[object_key] = (key, obj)
            copy_host_ranges(ranges)
            for object_key, (key, obj) in filled.items():
                written[object_key] = obj
                stored.append(key)
        finally:
            if written:
                self.finish_write(written)
            unwritten = {k: v for k, v in reserved.items() if k not in written}
            if unwritten:
                # A copy failed: release the reservations it left behind.
                try:
                    self.abort_write(unwritten)
                except Exception:
                    logger.warning(
                        "Failed to release Xavier LMCache reservations",
                        exc_info=True,
                    )
            # Drop ownership records this call created for pages it did not
            # write: LMCache refused them or a copy failed.
            if self._remote_keys is not None:
                done = set(stored)
                dropped = [
                    key
                    for key, _, _, new_remote_key in admitted
                    if new_remote_key and key not in done
                ]
                if dropped:
                    with self._remote_lock:
                        for key in dropped:
                            self._remote_keys.pop(key, None)
        return stored

    def _page_ranges(
        self, obj, parts: List[HostBytes], page_bytes: int
    ) -> List[Tuple[int, int, int]]:
        """The copies that fill ``obj``. Objects without an address are filled here."""
        try:
            address, size = obj.data_ptr, obj.get_size()
        except (AttributeError, NotImplementedError):
            address = None
        if address is not None and size == page_bytes:
            ranges = []
            for part in parts:
                source, nbytes = host_bytes_address(part)
                ranges.append((address, source, nbytes))
                address += nbytes
            return ranges
        # Objects without a host address are filled through their tensor.
        page = torch.cat(
            [torch.as_tensor(part).reshape(-1).view(torch.uint8) for part in parts]
        )
        obj.tensor.view(torch.uint8).reshape(-1).copy_(page)
        return []

    def load(
        self,
        keys: List[int],
        *,
        page_bytes: Optional[int] = None,
        holds: Optional[List[_ReadHold]] = None,
    ) -> Tuple[Dict[int, torch.Tensor], Set[int], int, int]:
        """Read pages out of LMCache.

        With ``holds``, pages may instead be views of LMCache's own memory:
        their read locks are then kept, and a ``_ReadHold`` appended to
        ``holds`` releases them. The caller owns that hold from the moment it
        is appended, even if this call raises afterwards.
        """
        # L2 can hold a lookup lock before the page even exists in L1.
        if not self._pin_remote(keys):
            return {}, set(), 0, 0
        try:
            return self._load_pages(keys, page_bytes, holds)
        finally:
            self._unpin_remote(keys)

    def _load_pages(
        self,
        keys: List[int],
        page_bytes: Optional[int],
        holds: Optional[List[_ReadHold]],
    ) -> Tuple[Dict[int, torch.Tensor], Set[int], int, int]:
        object_keys = [self._key(key, page_bytes) for key in keys]
        size = self._page_bytes if page_bytes is None else page_bytes
        spec = self._spec_type(
            [self._group_type(object_keys, 0, self._page_layout(size))],
            fetching_policy="full",
        )
        handle = self.manager.submit_prefetch_task(spec)
        result = None
        try:
            with profile_stage("lmcache_prefetch", pages=len(keys)):
                while not self._closed.is_set():
                    if self.manager.wait_prefetch_status(handle, 0.1):
                        result = self.manager.query_prefetch_status(handle)
                        if result is not None:
                            break
        finally:
            if result is None:
                abandon = getattr(self.manager, "abandon_prefetch_task", None)
                if abandon is not None:  # LMCache 0.5.9+
                    owners = abandon(handle)
                    if owners:
                        self.manager.finish_read_prefetched(
                            list(owners), l1_owners=owners
                        )
        if result is None:
            return {}, set(), 0, 0
        indices = result.hit_cells[0].get_indices_list()
        hits = [object_keys[i] for i in indices]
        pages = {}
        if hits:
            # The context releases successful locks on failure. On normal exit
            # release them explicitly, after copying out of LMCache ownership.
            disk_hits = (
                [object_keys[i] for i in result.l2_hit_cells[0].get_indices_list()]
                if self.read_headroom_bytes and result.l2_hit_count
                else []
            )
            borrowed = False
            with profile_stage("lmcache_read", pages=len(hits)):
                with self.manager.read_prefetched_results(hits) as objects:
                    if objects is not None:
                        views = (
                            self._borrow(objects, size) if holds is not None else None
                        )
                        if views is not None and holds is not None:
                            pages = {keys[i]: page for i, page in zip(indices, views)}
                            # The outer load pin expires on return, but these
                            # views still hold their L1 read locks.
                            borrowed_keys = list(pages)
                            self._pin_remote(borrowed_keys)

                            def release() -> None:
                                try:
                                    self._finish_read(
                                        hits, disk_hits, len(views) * size
                                    )
                                finally:
                                    self._unpin_remote(borrowed_keys)

                            holds.append(
                                _ReadHold(
                                    release,
                                    set(pages),
                                    len(views) * size,
                                    time.monotonic() + self._read_timeout,
                                )
                            )
                            borrowed = True
                        else:
                            with profile_stage("lmcache_copy_out", pages=len(hits)):
                                copies = self._copy_out(objects, size)
                            pages = {keys[i]: page for i, page in zip(indices, copies)}
                if objects is not None and not borrowed:
                    self._finish_read(hits, disk_hits)
        found = result.found_cells
        absent = (
            set(keys) - {keys[i] for i in found[0].get_indices_list()}
            if found is not None
            else set()
        )
        if self._remote_keys is not None:
            with self._remote_lock:
                # Mooncake has always reclaimed server-evicted pages on a
                # miss. The other adapters require a confirmed deletion.
                if self._remote_deletes is None:
                    for key in absent:
                        self._remote_keys.pop(key, None)
                for key in pages:
                    if key in self._remote_keys:
                        self._remote_keys.move_to_end(key)
        return pages, absent, result.l1_hit_count, result.l2_hit_count

    def enable_borrowing(self, borrow_bytes: int) -> None:
        """Lend up to this many bytes of L1 pages instead of copying them out."""
        self.borrow_bytes = borrow_bytes
        with profile_stage("lmcache_numa_scan"):
            self._placement = HostPlacement()

    def _borrow(self, objects, page_bytes: int) -> Optional[List[torch.Tensor]]:
        """Views of read-locked LMCache pages, or None to copy them out."""
        try:
            addresses = [obj.data_ptr for obj in objects]
            exact = all(obj.get_size() == page_bytes for obj in objects)
        except (AttributeError, NotImplementedError):
            return None
        nbytes = len(objects) * page_bytes
        if not objects or not exact or page_bytes % self._alignment:
            return None
        with self._borrow_lock:
            if self._borrowed_bytes + nbytes > self.borrow_bytes:
                return None
            if self._placement is not None:
                self.read_cpus = (
                    self._placement.cpus_near(addresses[0])
                    or self.read_cpus
                    or self._placement.pack_fallback(addresses[0])
                )
            self._borrowed_bytes += nbytes
        return [_host_page(address, page_bytes) for address in addresses]

    def _finish_read(
        self, hits: List[Any], disk_hits: List[Any], borrowed_bytes: int = 0
    ) -> None:
        try:
            self.manager.finish_read_prefetched(hits)
        finally:
            if borrowed_bytes:
                with self._borrow_lock:
                    self._borrowed_bytes -= borrowed_bytes
        if disk_hits:
            # LMCache can retain L2 loads until its next eviction tick. Leave
            # room for the next page batch, releasing only our disk hits after
            # the read. Never force locks.
            try:
                used, total = self.manager.get_l1_usage()
                if total - used < self.read_headroom_bytes:
                    self.manager.delete_l1_keys(disk_hits)
            except Exception:
                logger.debug(
                    "Failed to release LMCache L1 pages after copy-out",
                    exc_info=True,
                )

    def _copy_out(
        self, objects, page_bytes: Optional[int] = None
    ) -> List[torch.Tensor]:
        """Owned copies of LMCache pages, in order.

        Chunks of pages are gathered from the locked objects' addresses in
        parallel; pages of a chunk share its storage, so the caller must charge
        a chunk in full while any of its pages is alive. A torch call per page
        made long restores take tens of seconds in the busy actor process
        (see ``gather_host_rows``).
        """
        size = self._page_bytes if page_bytes is None else page_bytes
        try:
            addresses = [obj.data_ptr for obj in objects]
            exact = all(obj.get_size() == size for obj in objects)
        except (AttributeError, NotImplementedError):
            exact = False
        if not objects or not exact or size % self._alignment:
            return self._copy_out_pages(objects)
        per_chunk = max(1, _COPY_CHUNK_BYTES // size)
        parts = [
            addresses[start : start + per_chunk]
            for start in range(0, len(addresses), per_chunk)
        ]

        def copy(part: List[int]) -> torch.Tensor:
            chunk = torch.empty((len(part), size), dtype=torch.uint8)
            gather_host_rows(part, size, chunk.view(-1))
            return chunk

        if len(parts) == 1:
            chunks = [copy(parts[0])]
        else:
            if self._copy_executor is None:
                self._copy_executor = ThreadPoolExecutor(
                    max_workers=min(_COPY_THREADS, os.cpu_count() or 1),
                    thread_name_prefix="xavier-lmcache-copy",
                )
            executor = self._copy_executor
            try:
                copies = [executor.submit(copy, part) for part in parts]
            except BaseException:
                # Submission can fail after queuing work. Drain running
                # copies before their source read locks can be released.
                executor.shutdown(wait=True, cancel_futures=True)
                self._copy_executor = None
                raise
            # A failed copy must not release the read locks for its peers.
            wait(copies)
            chunks = [future.result() for future in copies]
        return [page for chunk in chunks for page in chunk.unbind()]

    @staticmethod
    def _copy_out_pages(objects) -> List[torch.Tensor]:
        return [obj.tensor.view(torch.uint8).reshape(-1).clone() for obj in objects]

    def stop(self) -> None:
        self._closed.set()

    def close(self) -> None:
        if self._copy_executor is not None:
            self._copy_executor.shutdown(wait=True)
        try:
            if self._delete_executor is not None:
                assert self._remote_keys is not None
                self._delete_executor.shutdown(wait=True)
                try:
                    self._remove_remote(list(self._remote_keys))
                    if self._remote_keys:
                        logger.warning(
                            "LMCache could not confirm deletion of %d remote objects",
                            len(self._remote_keys),
                        )
                except Exception:
                    logger.warning(
                        "Remote LMCache cleanup failed, objects may remain in storage",
                        exc_info=True,
                    )
                # Detach through LMCache's public lifecycle API. Controllers may
                # otherwise retain the native client until cyclic GC runs.
                for descriptor, _ in self.manager.l2_adapters():
                    try:
                        self.manager.delete_l2_adapter(
                            descriptor.index, timeout=self._read_timeout
                        )
                    except Exception:
                        logger.warning(
                            "Remote LMCache adapter drain failed", exc_info=True
                        )
        finally:
            self.manager.close()
        # The directory is private to this deployment/storage instance and cannot be
        # rediscovered after relaunch. Remove only that owned cache directory.
        if self._disk_path is not None and self._disk_path.exists():
            shutil.rmtree(self._disk_path)


class LMCacheSnapshotBackend(KVSnapshotStore):
    def __init__(
        self,
        capacity: int,
        config: dict,
        namespace: str,
        schema: Optional[Dict[str, Tuple[tuple, torch.dtype]]],
    ):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", namespace) or not schema:
            raise ValueError(
                "Xavier LMCache requires a deployment namespace and KV schema"
            )
        self._schema = dict(sorted(schema.items()))
        self._page_bytes = sum(
            math.prod(shape) * dtype.itemsize for shape, dtype in self._schema.values()
        )
        if self._page_bytes <= 0:
            raise ValueError("Xavier LMCache requires nonempty KV pages")
        allocation_bytes = (self._page_bytes + 4095) // 4096 * 4096
        storage_bytes = (
            config["disk_bytes"]
            if config.get("l2_backend", "filesystem") == "filesystem"
            else config["storage_bytes"]
        )
        if min(config["cpu_bytes"], storage_bytes) < allocation_bytes:
            raise ValueError("Xavier LMCache budgets cannot hold one aligned KV page")
        # Staging/leased copies are transient and have their own bounded budget.
        super().__init__(min(capacity, config["cpu_bytes"] // allocation_bytes))
        self._config = dict(config)
        self._known: OrderedDict[int, object] = OrderedDict()
        self._scale_in_protected: Counter[int] = Counter()
        self._directory_capacity = (
            config["cpu_bytes"] + storage_bytes
        ) // allocation_bytes
        # Pages reserved, written and finished together on publication.
        self._store_batch = max(1, _COPY_CHUNK_BYTES // self._page_bytes)
        identity = fingerprint_metadata(
            {
                name: [list(shape), str(dtype)]
                for name, (shape, dtype) in self._schema.items()
            }
        )
        # Eager LMCache L1 allocation pins cpu_bytes of host memory here.
        with profile_stage("lmcache_init", cpu_bytes=config["cpu_bytes"]):
            self._storage = _LMCacheStorage(
                config,
                namespace + "-" + identity[:16],
                self._page_bytes,
                max(dtype.itemsize for _, dtype in self._schema.values()),
            )
        if (
            self._schema.keys() == {"page"}
            and config.get("l2_backend", "filesystem") == "filesystem"
        ):
            # Match read_page_snapshots' bounded batch size.
            self._storage.read_headroom_bytes = (
                max(1, self.capacity // 8) * allocation_bytes
            )
        # Staged pages that view LMCache memory, by the read locks they need.
        self._page_holds: Dict[int, _ReadHold] = {}
        borrow_bytes = int(os.environ.get(_BORROW_BYTES_ENV, "0") or 0)
        if borrow_bytes > 0:
            self._storage.enable_borrowing(borrow_bytes)
        # Pages that ``publish_async`` is copying into LMCache.
        self._storing: Set[int] = set()
        self._store_executor = ThreadPoolExecutor(
            1, thread_name_prefix="xavier-lmcache-store"
        )
        self._pending: Optional[asyncio.Task] = None
        self._prefetch_idle = asyncio.Event()
        self._prefetch_idle.set()
        self._closing = False
        self._counts = dict(
            stored_pages=0, l1_hits=0, l2_hits=0, misses=0, timeouts=0, read_seconds=0.0
        )

    def shard_read_window(self, requested: int) -> int:
        """Size the two in-flight windows of a local TP/PP snapshot read."""
        # Charge the merged schema, including every rank. The borrowing
        # limit counts payload bytes, whereas L1 charges aligned allocations.
        # If even two pages cannot be borrowed, use the ordinary copy path.
        window_bytes = _SHARD_WINDOW_BYTES
        borrow_bytes = getattr(self._storage, "borrow_bytes", 0)
        if borrow_bytes >= 2 * self._page_bytes:
            window_bytes = min(window_bytes, borrow_bytes // 2)
        # Each additional window costs every rank a reservation and a read
        # RPC. Use up to half of L1 for the current and next window together.
        pages = max(1, min(self.capacity // 4, window_bytes // self._page_bytes))
        allocation_bytes = (self._page_bytes + 4095) // 4096 * 4096
        if self._config.get("l2_backend", "filesystem") == "filesystem":
            self._storage.read_headroom_bytes = pages * allocation_bytes
        # Do not add barriers to a short read that already fits the fast path.
        # Leave one window free for writes and other in-flight reads.
        if (
            pages < requested <= self.capacity // 2
            and requested * self._page_bytes <= min(borrow_bytes, _SHARD_WINDOW_BYTES)
        ):
            try:
                used, total = self._storage.manager.get_l1_usage()
            except Exception:
                # Memory statistics are optional on older LMCache managers.
                return pages
            if total - used >= (requested + pages) * allocation_bytes:
                return requested
        return pages

    def _siblings(self, key: int) -> Set[int]:
        """The resident keys that share ``key``'s host allocation."""
        slab = self._block_slabs.get(key)
        return self._packed_slabs[slab] if slab is not None else {key}

    def _discard_resident(self, key: int) -> None:
        """Drop ``key`` and every page that shares its copy-out chunk."""
        slab = self._block_slabs.get(key)
        victims = {key}
        if slab is not None:
            victims = self._packed_slabs.pop(slab)
            self._reserved_slots -= self._packed_slab_slots.pop(slab)
        for victim in victims:
            self.blocks.pop(victim, None)
            self.logical_dtypes.pop(victim, None)
            self.ready.discard(victim)
            self._block_slabs.pop(victim, None)
        self._drop_holds(victims)

    def _drop_holds(self, keys) -> None:
        """Release LMCache read locks no staged page needs any more."""
        for key in keys:
            hold = self._page_holds.pop(key, None)
            if hold is not None:
                hold.drop(key)

    @contextmanager
    def hold_pack_sources(self, reads) -> Iterator[None]:
        """Keep raw L1 addresses valid even if the client loses its RPC."""
        holds = {
            self._page_holds[key]
            for read in reads
            for key in read.keys
            if key in self._page_holds
        }
        for hold in holds:
            hold.readers += 1
        try:
            yield
        finally:
            for hold in holds:
                hold.readers -= 1
                if not hold.pending and not hold.readers:
                    hold.release()

    def _expire_holds(self) -> None:
        """Give back borrowed pages held past the read timeout.

        A page that is still leased stays: its reader is copying from it. Its
        LMCache read lock outlives this timeout by far (300 s by default).
        """
        now = time.monotonic()
        expired = {
            key for key, hold in self._page_holds.items() if hold.deadline <= now
        }
        if not expired:
            return
        pinned = set().union(*self.leases.values())
        for key in expired - pinned:
            if key in self._page_holds:
                self._discard_resident(key)
        if expired & pinned:
            logger.warning(
                "Xavier LMCache pages are still leased past the read timeout: %s",
                len(expired & pinned),
            )

    def _retain_chunks(self, pages: Dict[int, torch.Tensor]) -> None:
        """Charge each shared copy-out chunk in full while any page is resident.

        Pages copied out together share one allocation. Like a retained packed
        slab, a chunk is charged for all of its rows and evicted as a whole, so
        a lease on one page cannot keep memory alive that admission no longer
        counts.
        """
        chunks: Dict[int, Tuple[int, Set[int]]] = {}
        for key, page in pages.items():
            storage = page.untyped_storage()
            if storage.nbytes() > self._page_bytes and key in self.blocks:
                _, keys = chunks.setdefault(
                    storage.data_ptr(), (storage.nbytes(), set())
                )
                keys.add(key)
        for slab, (nbytes, keys) in chunks.items():
            slots = -(-nbytes // self._page_bytes)
            self._packed_slabs[slab] = keys
            self._packed_slab_slots[slab] = slots
            self._reserved_slots += slots
            for key in keys:
                self._block_slabs[key] = slab

    def can_stage(self, keys: Set[int]) -> bool:
        requested = keys | set().union(*self.leases.values())
        slots = len(requested)
        for slab, members in self._packed_slabs.items():
            overlap = len(members & requested)
            if overlap:
                # Staging will pin the requested keys and their whole chunks.
                slots += self._packed_slab_slots[slab] - overlap
        return slots <= self.capacity

    def _evict_one(self, pinned):
        previous, self.evicted = self.evicted, set()
        try:
            evicted = super()._evict_one(pinned)
        finally:
            victims, self.evicted = self.evicted, previous | self.evicted
        self._drop_holds(victims)
        # Eviction of a transient read copy does not evict the LMCache object.
        # Look up the few victims: walking every known page, once per victim,
        # would hold up the actor's event loop for seconds.
        self.evicted = {key for key in self.evicted if key not in self._known}
        return evicted

    def ready_keys(self, keys: List[int]) -> List[int]:
        ready = []
        for key in dict.fromkeys(keys):
            if key in self._known:
                ready.append(key)
                self._known.move_to_end(key)
        return ready

    def page_publication(self, key: int) -> Optional[object]:
        """Opaque identity for diagnostics, without touching eviction order."""
        return self._known.get(key)

    async def scale_in_presence(self, keys: List[int]) -> List[bool]:
        publications = {key: self._known[key] for key in keys if key in self._known}
        if not publications:
            return [False] * len(keys)
        locked = await self._storage.lock_scale_in_pages(
            list(publications), probe_only=True
        )
        if locked is None:
            raise RuntimeError("LMCache eviction is still in progress")
        found, reservation = locked
        reservation.release()
        for key in publications.keys() - found:
            # An eviction must not invalidate a concurrent republication.
            if self._known.get(key) is publications[key]:
                del self._known[key]
                self.evicted.add(key)
        return [key in self._known for key in keys]

    async def reserve_scale_in(self, keys: List[int]) -> Optional[ScaleInReservation]:
        locked = await self._storage.lock_scale_in_pages(keys)
        if locked is None:
            return None
        found, reservation = locked
        if len(found) != len(keys) or any(key not in self._known for key in keys):
            reservation.release()
            return None
        self._scale_in_protected.update(keys)

        def release_pages():
            try:
                reservation.release()
            finally:
                self._scale_in_protected.subtract(keys)
                for key in keys:
                    if not self._scale_in_protected[key]:
                        del self._scale_in_protected[key]

        return ScaleInReservation(reservation.renew, release_pages)

    def stage_packed_blocks(self, keys, packed, layers, *, retain_storage=False):
        # A transient page must release its allocation independently on publish.
        super().stage_packed_blocks(keys, packed, layers, retain_storage=False)

    def _page_parts(self, key: int) -> List[HostBytes]:
        """The page's layers as contiguous host bytes, in schema order.

        Packed blocks give their layers as NumPy views: a torch view per layer
        and page gives up the GIL as a copy does (see ``store_pages``).
        """
        block = self.blocks[key]
        parts: List[HostBytes] = []
        for layer, (shape, dtype) in self._schema.items():
            if self.logical_dtypes[key][layer] != dtype:
                raise ValueError("Xavier LMCache payload differs from its KV schema")
            packed = (
                block.packed_layer(layer) if isinstance(block, _PackedKVBlock) else None
            )
            if packed is not None:
                if tuple(packed[0]) != tuple(shape):
                    raise ValueError(
                        "Xavier LMCache payload differs from its KV schema"
                    )
                parts.append(packed[2])
                continue
            tensor = block[layer]
            if tuple(tensor.shape) != tuple(shape):
                raise ValueError("Xavier LMCache payload differs from its KV schema")
            parts.append(tensor if tensor.is_contiguous() else tensor.contiguous())
        return parts

    def publish(self, keys: List[int], layers: Set[str]) -> List[int]:
        if layers != self._schema.keys():
            raise ValueError("Xavier LMCache publication differs from its KV schema")
        accepted = self.ready_keys(keys)
        published = [
            key for key in super().publish(keys, layers) if key not in self._storing
        ]
        with profile_stage("lmcache_publish", pages=len(published)):
            stored: List[int] = []
            try:
                for batch in self._store_batches(published):
                    stored.extend(self._storage.store_pages(batch))
            finally:
                self._record_stored(stored)
            return self._finish_publish(accepted, published, stored)

    async def publish_async(self, keys: List[int], layers: Set[str]) -> List[int]:
        """``publish`` that copies into LMCache off the event loop.

        The blocks are readable from here on. Another call that is already
        storing a block reports it, so this one leaves it out. So are borrowed
        pages: LMCache has them, and a release would free their memory while
        the store waits.
        """
        if layers != self._schema.keys():
            raise ValueError("Xavier LMCache publication differs from its KV schema")
        if self._closing:
            return []
        accepted = self.ready_keys(keys)
        published = [
            key
            for key in super().publish(keys, layers)
            if key not in self._storing and key not in self._page_holds
        ]
        if not published:
            return accepted
        stored: List[int] = []
        # The parts keep the bytes alive if a block is dropped meanwhile.
        batches = list(self._store_batches(published))
        self._storing.update(published)

        def store():
            for batch in batches:
                if self._closing:
                    return
                stored.extend(self._storage.store_pages(batch))

        try:
            with profile_stage("lmcache_publish", pages=len(published)):
                await asyncio.get_running_loop().run_in_executor(
                    self._store_executor, store
                )
        except Exception:
            # The staged rows are fine. Report what was stored; a later publish
            # retries the rest.
            logger.warning(
                "Xavier LMCache stored %s of %s pages",
                len(stored),
                len(published),
                exc_info=True,
            )
        finally:
            self._storing.difference_update(published)
            self._record_stored(stored)
        if self._closing:
            return []  # Do not announce blocks of a store that is going away.
        return self._finish_publish(accepted, published, stored)

    def _store_batches(self, published: List[int]):
        pages = [(key, self._page_parts(key)) for key in published]
        # L2 can evict an object without updating our directory. Let
        # LMCache admit complete new payloads even for known keys.
        for start in range(0, len(pages), self._store_batch):
            yield pages[start : start + self._store_batch]

    def _record_stored(self, stored: List[int]) -> None:
        for key in stored:
            self._counts["stored_pages"] += 1
            self._known[key] = object()
            self._known.move_to_end(key)
        # Dropping the staged copy during the store did not evict the page.
        self.evicted.difference_update(stored)

    def _finish_publish(
        self, accepted: List[int], published: List[int], stored: List[int]
    ) -> List[int]:
        accepted = list(dict.fromkeys(accepted + stored))
        pinned = set().union(*self.leases.values())
        # Store every page first: dropping one may drop its chunk siblings.
        for key in published:
            if key in self.blocks and not self._siblings(key) & pinned:
                self._discard_resident(key)
        # Bound the optimistic directory independently of LMCache's actual
        # residency. A stale candidate becomes a miss during prefetch/reserve.
        while len(self._known) > self._directory_capacity:
            victim = next(
                (
                    k
                    for k in self._known
                    if k not in self._scale_in_protected
                    and not any(k in v for v in self.leases.values())
                ),
                None,
            )
            if victim is None:
                break
            del self._known[victim]
            self.evicted.add(victim)
        return [key for key in accepted if key in self._known]

    def can_warm_prefix(self) -> bool:
        """Skip speculative reads when demand reads own staging or bypass L1."""
        return (
            self._config.get("_retain_prefetched_pages", True)
            and not self._closing
            and not self.leases
            and self._pending is None
            and self._prefetch_idle.is_set()
        )

    async def prefetch(self, keys: List[int]) -> bool:
        if self._closing:
            return False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._config["read_timeout"]
        admitted = False
        try:
            # Include admission behind a healthy reader in the same timeout.
            # Only an abandoned I/O job should make a later read fail fast.
            while not self._prefetch_idle.is_set():
                await asyncio.wait_for(
                    self._prefetch_idle.wait(), max(0, deadline - loop.time())
                )
            # Claim and publish in the caller's task so it can reserve its read
            # lease before another consumer recycles the staged pages.
            self._prefetch_idle.clear()
            admitted = True
            return await self._prefetch(keys, deadline)
        except asyncio.TimeoutError:
            self._counts["timeouts"] += 1
            return False
        finally:
            if admitted:
                self._prefetch_idle.set()

    async def _prefetch(self, keys: List[int], deadline: float) -> bool:
        self._expire_holds()
        if self._closing or not self.can_stage(set(keys)):
            return False
        missing = [key for key in dict.fromkeys(keys) if key not in self.ready]
        if not missing:
            return True
        publications = {key: self._known[key] for key in missing if key in self._known}
        if len(publications) != len(missing):
            return False
        # Bound abandoned or timed-out I/O to one job per actor. The job still
        # consumes the LMCache result and releases locks after caller cancellation.
        if self._pending is not None and not self._pending.done():
            return False
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError
        started = time.monotonic()
        # Read locks of borrowed pages. Until the pages are staged below, any
        # exit from this call must release them; staged pages release them
        # once they leave the store.
        holds: List[_ReadHold] = []
        load = (
            asyncio.to_thread(self._storage.load, missing, holds=holds)
            if self._storage_borrows()
            else asyncio.to_thread(self._storage.load, missing)
        )
        task = self._pending = asyncio.create_task(load)

        def release_holds(_=None):
            for hold in holds:
                hold.release()

        def completed(future):
            if self._pending is future:
                self._pending = None
            if not future.cancelled():
                future.exception()

        task.add_done_callback(completed)
        # Keep the pages that are already here while the others load: a finished
        # store or another request's release would drop them.
        pin = f"_prefetch-ready:{id(holds)}"
        self.leases[pin] = set(keys) & self.ready
        try:
            pages, absent, l1_hits, l2_hits = await asyncio.wait_for(
                asyncio.shield(task), remaining
            )
        except BaseException as error:
            self.leases.pop(pin)
            # Nobody will stage what an abandoned read returns.
            task.add_done_callback(release_holds)
            if isinstance(error, asyncio.TimeoutError) or not isinstance(
                error, Exception
            ):
                raise
            logger.warning(
                "Xavier LMCache prefetch failed; recomputing locally", exc_info=True
            )
            return False
        finally:
            self._counts["read_seconds"] += time.monotonic() - started
        try:
            if self._closing:
                return False
            return self._stage_restored(
                keys, missing, publications, pages, absent, l1_hits, l2_hits, holds
            )
        finally:
            self.leases.pop(pin)
            # A hold now waits only for its pages that were staged; the store
            # owns those. Release the rest, or all of it if none was staged.
            for hold in holds:
                hold.pending = {
                    key for key in hold.pending if self._page_holds.get(key) is hold
                }
                if not hold.pending:
                    hold.release()

    def read_cpus(self) -> Optional[FrozenSet[int]]:
        """CPUs that should copy staged pages, or None for any."""
        return getattr(self._storage, "read_cpus", None)

    def _storage_borrows(self) -> bool:
        return getattr(self._storage, "borrow_bytes", 0) > 0

    def _stage_restored(
        self, keys, missing, publications, pages, absent, l1_hits, l2_hits, holds
    ) -> bool:
        self._counts["l1_hits"] += l1_hits
        self._counts["l2_hits"] += l2_hits
        self._counts["misses"] += len(missing) - len(pages)
        for key in absent:
            # A miss can only invalidate the publication it was reading.
            if self._known.get(key) is publications[key]:
                del self._known[key]
                self.evicted.add(key)
        if len(pages) != len(missing) or not self.can_stage(set(keys)):
            return False
        if any(
            page.dtype != torch.uint8
            or page.ndim != 1
            or page.numel() != self._page_bytes
            or page.device.type != "cpu"
            or not page.is_contiguous()
            for page in pages.values()
        ):
            raise ValueError("Invalid Xavier LMCache page")
        ready_during_read = pages.keys() & self.ready
        if ready_during_read:
            # Preserve pages published during the read. Detach the remaining
            # rows of those chunks so unused rows don't count against capacity.
            shared = {
                pages[key].untyped_storage().data_ptr() for key in ready_during_read
            }
            pages = {
                key: (
                    page.clone()
                    if page.untyped_storage().data_ptr() in shared
                    else page
                )
                for key, page in pages.items()
                if key not in ready_during_read
            }
        reservation = f"_prefetch:{len(self.leases)}:{time.monotonic_ns()}"
        self.leases[reservation] = set(keys)
        try:
            # Replace any partial exports for the restoring keys. Mixing
            # their old layers with views of a new chunk retains two buffers
            # for those pages, but admission charges storage by the chunk.
            for key in pages.keys() & self.blocks.keys():
                self._discard_resident(key)
            # Each page is already an owned copy out of LMCache. Stage views of
            # it without copying again, one call per layer: the lease pins every
            # key, so layer-major staging cannot evict a partially staged page.
            order = list(pages)
            offset = 0
            for layer, (shape, dtype) in self._schema.items():
                nbytes = math.prod(shape) * dtype.itemsize
                carrier = torch.float16 if dtype == torch.bfloat16 else dtype
                super().stage_owned(
                    layer,
                    order,
                    [
                        pages[key][offset : offset + nbytes].view(carrier).view(shape)
                        for key in order
                    ],
                    dtype,
                )
                offset += nbytes
            self._retain_chunks(pages)
            for hold in holds:
                for key in hold.pending & self.blocks.keys():
                    if key in pages:
                        self._page_holds[key] = hold
            super().publish(order, set(self._schema))
        except BaseException:
            for key in pages:
                self._discard_resident(key)
            raise
        finally:
            self.leases.pop(reservation)
        return set(keys).issubset(self.ready)

    def release(self, lease: str) -> None:
        super().release(lease)
        self._expire_holds()
        self._discard_unleased(self.ready)

    def discard_unleased_borrows(self, keys: List[int]) -> None:
        """Reclaim unpinned L1 pages from this reservation only."""
        if self._page_holds:
            self._discard_unleased(self._page_holds.keys() & keys)

    def _discard_unleased(self, keys: Set[int]) -> None:
        pinned = set().union(*self.leases.values())
        for key in keys - pinned:
            if key in self.ready and not self._siblings(key) & pinned:
                self._discard_resident(key)

    def get_stats(self) -> dict:
        return {
            **self._counts,
            "backend": "lmcache",
            "l2_backend": self._config.get("l2_backend", "filesystem"),
            "pages": len(self._known),
            "resident_pages": len(self.ready),
            "directory_capacity": self._directory_capacity,
            "capacity": self.capacity,
        }

    async def close(self) -> None:
        self._closing = True
        self._storage.stop()
        try:
            # The I/O task can finish before the prefetch coroutine has
            # released its borrowed pages. Drain both before unmapping L1.
            await self._prefetch_idle.wait()
            if self._pending is not None:
                await asyncio.shield(self._pending)
        finally:
            try:
                # LMCache must not close under views of its memory.
                for key in list(self._page_holds):
                    self._discard_resident(key)
            finally:
                # A store in progress writes into LMCache memory.
                await asyncio.to_thread(self._store_executor.shutdown)
                await asyncio.to_thread(self._storage.close)
