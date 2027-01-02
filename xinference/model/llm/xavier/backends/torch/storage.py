# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Supervisor-owned shared pages using native CPU or LMCache storage."""

import asyncio
import hashlib
import logging
import time
import uuid
from collections import OrderedDict
from typing import TYPE_CHECKING, Optional, Union

import torch
import xoscar as xo
from async_timeout import timeout

from ...... import inference_diagnostics
from ......core import agent_telemetry
from ...cache_lifecycle import (
    CACHE_SESSION_TTL,
    MAX_SESSION_PREFIX_KEYS,
    SessionPrefixPolicy,
)
from ...contract import KVCacheContract, fingerprint_metadata
from ..bytes.pools import PoolPageStore
from ..config import normalize_cache_backend
from .backend import SnapshotBackend, create_snapshot_backend, read_page_snapshots

if TYPE_CHECKING:
    from .pool_storage import LMCachePoolPageStore


class _WarmupStats:
    """Actor-lifetime counters. Keep only publication identities, never pages."""

    def __init__(self):
        self.actor_id = uuid.uuid4().hex
        self.sequence = 0
        self._exported: dict[str, int] = {}
        self.pending: OrderedDict[int, tuple[object, float, int]] = OrderedDict()
        self.totals = dict(
            attempts=0,
            skipped=0,
            errors=0,
            requested_pages=0,
            read_pages=0,
            read_bytes=0,
            read_us=0,
            reread_pages=0,
        )

    def emit(self):
        self.sequence += 1
        if agent_telemetry.is_otel_initialized():
            agent_telemetry.warmup_delta(
                {k: v - self._exported.get(k, 0) for k, v in self.totals.items()}
            )
            self._exported = self.totals.copy()
        if inference_diagnostics.ENABLED:
            inference_diagnostics.record(
                "cache_warmup",
                actor_id=self.actor_id,
                sequence=self.sequence,
                **self.totals,
            )

    def skip(self):
        self.totals["skipped"] += 1
        self.emit()

    def completed(self, store, keys, publications, pages, started, page_bytes):
        now = time.monotonic()
        self.totals["attempts"] += 1
        self.totals["requested_pages"] += len(keys)
        self.totals["read_us"] += round((now - started) * 1_000_000)
        if pages is None:
            self.totals["errors"] += 1
        else:
            for key, publication, page in zip(keys, publications, pages):
                if page is None:
                    continue
                self.totals["read_pages"] += 1
                self.totals["read_bytes"] += page_bytes
                if (
                    publication is not None
                    and store.page_publication(key) is publication
                ):
                    self.pending[key] = (
                        publication,
                        now + CACHE_SESSION_TTL,
                        self.sequence + 1,
                    )
                    self.pending.move_to_end(key)
                    if len(self.pending) > MAX_SESSION_PREFIX_KEYS:
                        self.pending.popitem(last=False)
        self.emit()

    def observe_read(self, store, keys, pages, sequence, *, prefix_only=False):
        now = time.monotonic()
        count = 0
        for key, page in zip(keys, pages):
            if page is None:
                if prefix_only:
                    break
                continue
            marker = self.pending.get(key)
            # Exclude reads already in flight when the warmup finished.
            if marker is None or marker[2] > sequence:
                continue
            del self.pending[key]
            if now < marker[1] and store.page_publication(key) is marker[0]:
                count += 1
        if count:
            self.totals["reread_pages"] += count
            self.emit()


class XavierCacheActor(xo.StatelessActor):
    _protect_scale_in = False
    _namespace: Optional[str]
    _page_elements: int
    _store: Optional[SnapshotBackend]

    @classmethod
    def default_uid(cls):
        return "xavier-cache"

    def __init__(self, capacity_bytes: int, cache_backend: Optional[dict] = None):
        super().__init__()
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("Xavier CPU cache capacity must be a positive integer")
        self.capacity_bytes = capacity_bytes
        backend = cache_backend or {}
        self._backend_name, self._backend_options = normalize_cache_backend(
            backend.get("name"), backend.get("config")
        )
        self._deployment = backend.get("namespace") or uuid.uuid4().hex
        if self._backend_name == "lmcache":
            from ..lmcache import check_lmcache_available

            check_lmcache_available()
            self.capacity_bytes = self._backend_options["cpu_bytes"]
        self._namespace: Optional[str] = None
        self._page_elements = 0
        self._store: Optional[SnapshotBackend] = None
        self._counts = dict(
            stored_pages=0,
            read_pages=0,
            missed_pages=0,
            evicted_pages=0,
            imported_pages=0,
        )
        self._backend_prefix_timeouts = 0
        self._handoffs: dict[str, tuple[list[int], float, bool]] = {}
        # Engine-owned pins: the owner that took each, the tickets released
        # before their reserve arrived, and owners that have shut down.
        self._pin_owners: dict[str, str] = {}
        self._cancelled: "OrderedDict[str, None]" = OrderedDict()
        self._closed_owners: set = set()
        self._sessions = SessionPrefixPolicy()
        self._session_warmup = None
        self._warmup_stats = (
            _WarmupStats()
            if self._backend_name == "lmcache"
            and (
                agent_telemetry.service_metrics_enabled()
                or inference_diagnostics.ENABLED
            )
            else None
        )
        self._warmup_changed = asyncio.Event()
        self._warmup_due: dict[str, float] = {}
        self._pools: Optional[Union[PoolPageStore, "LMCachePoolPageStore"]] = None
        self._pipeline_pool_registration = None

    def get_cache_sessions(self, session_ids):
        return self._sessions.registry.get(session_ids)

    def bind_cache_session(self, session, keys):
        return self._sessions.bind(session, keys)

    def update_cache_session(self, session):
        registry = self._sessions.registry
        session_id = session["id"]
        previous = registry.wait_windows.get(session_id)
        accepted = registry.update(session)
        self._order_waiting_prefixes()
        if not accepted or self._backend_name != "lmcache" or self._store is None:
            return accepted
        # One coalescing worker per actor. Drop evicted bindings and withdrawn
        # hints, and never reschedule a timed read on a heartbeat.
        for key in self._warmup_due.keys() - self._sessions.prefixes.keys():
            del self._warmup_due[key]
        window = registry.wait_windows.get(session_id)
        if session["phase"] != "waiting":
            self._warmup_due.pop(session_id, None)
        elif session_id in self._sessions.prefixes and (
            window is None or window != previous
        ):
            self._warmup_due[session_id] = (
                registry.clock() if window is None else window[0]
            )
        self._warmup_changed.set()
        if self._warmup_due and (
            self._session_warmup is None or self._session_warmup.done()
        ):
            self._session_warmup = asyncio.create_task(self._run_session_warmups())
        return accepted

    async def _run_session_warmups(self):
        registry = self._sessions.registry
        while self._warmup_due:
            now = registry.clock()
            due = {key for key, when in self._warmup_due.items() if when <= now}
            if due:
                for key in due:
                    del self._warmup_due[key]
                timed = due & registry.wait_windows.keys()
                if timed:
                    await self._warm_waiting_prefix(timed)
                # An evicted timer must not trigger an unguarded refresh.
                untimed = due - timed - self._warmup_due.keys()
                if untimed:
                    phases = registry.get(untimed)
                    if any(
                        phase == "waiting" and key in self._sessions.prefixes
                        for key, phase in phases.items()
                    ):
                        await self._warm_waiting_prefix(None)
                continue
            self._warmup_changed.clear()
            try:
                async with timeout(min(self._warmup_due.values()) - now):
                    await self._warmup_changed.wait()
            except asyncio.TimeoutError:
                pass

    def _waiting_storage_keys(self, session_ids=None):
        if self._namespace is None:
            return []
        return XavierCacheActor._keys(
            self, self._namespace, self._sessions.waiting_keys(session_ids), limit=4096
        )

    def _order_waiting_prefixes(self):
        if self._store is not None:
            self._store.ready_keys(self._waiting_storage_keys())

    async def _warm_waiting_prefix(self, session_ids: set[str] | None):
        from ..lmcache import LMCacheSnapshotBackend

        store = self._store
        if not isinstance(store, LMCacheSnapshotBackend):
            return
        timed = session_ids is not None
        stats = self._warmup_stats
        if session_ids is None:
            # Preserve the all-waiters refresh only among untimed sessions.
            session_ids = (
                self._sessions.prefixes.keys()
                - self._sessions.registry.wait_windows.keys()
            )
        elif not store.can_warm_prefix():
            if stats:
                stats.skip()
            return
        # Refresh a bounded set through real reads: an LMCache directory hit
        # alone does not establish residency after independent disk eviction.
        keys = self._waiting_storage_keys(session_ids)
        if not keys:
            if stats:
                stats.skip()
            return
        limit = min(store.capacity, (16 << 20) // (self._page_elements * 2))
        if not limit and timed:
            if stats:
                stats.skip()
            logging.getLogger(__name__).debug(
                "Skipping timed LMCache warmup for a %d-byte page over 16 MiB",
                self._page_elements * 2,
            )
            return
        keys = list(reversed(keys))[: max(1, limit)]
        if stats:
            publications = [store.page_publication(key) for key in keys]
            started = time.monotonic()
        pages = None
        try:
            pages = await read_page_snapshots(store, keys)
        except Exception:
            logging.getLogger(__name__).debug(
                "Agent cache warmup missed", exc_info=True
            )
        if stats:
            stats.completed(
                store, keys, publications, pages, started, self._page_elements * 2
            )

    def configure(self, contract: dict, storage_format: dict) -> str:
        contract_obj = KVCacheContract.from_dict(contract)
        if self._pools is not None:
            raise ValueError("Xavier cache already serves a multi-pool layout")
        if storage_format.get("layout") != "layer_first":
            raise ValueError("Unsupported Xavier storage page layout")
        namespace = fingerprint_metadata(
            {"contract": contract, "format": storage_format}
        )
        if self._namespace is not None:
            if namespace != self._namespace:
                raise ValueError("Xavier cache namespace differs between replicas")
            return namespace
        page_bytes = contract_obj.layer_nbytes * contract_obj.num_layers
        if self.capacity_bytes < page_bytes:
            raise ValueError("Xavier CPU cache budget cannot hold one complete page")
        self._page_elements = page_bytes // 2
        if storage_format.get("shared_memory") and self._backend_name == "native":
            from . import shared_pages

            try:
                self._store = shared_pages.SharedPageArena(
                    shared_pages.shared_directory(),
                    f"xinference-xavier-{self._deployment[:12]}-{namespace[:16]}",
                    page_bytes,
                    self.capacity_bytes // page_bytes,
                )
            except OSError:
                # Engines then exchange pages through this actor's RPCs.
                logging.getLogger(__name__).warning(
                    "Cannot create Xavier shared pages; using actor transfers",
                    exc_info=True,
                )
            else:
                self._namespace = namespace
                return namespace
        self._store = create_snapshot_backend(
            self.capacity_bytes // page_bytes,
            self._backend_name,
            self._backend_options,
            namespace=f"{self._deployment}-{namespace[:16]}",
            schema={"page": ((self._page_elements,), torch.float16)},
            protect_scale_in=self._protect_scale_in,
            retain_prefetched_pages=not (
                storage_format.get("engine") == "trt-llm"
                and storage_format.get("shard") == "kv-heads"
            ),
        )
        self._namespace = namespace
        return namespace

    def configure_pools(self, identity: dict, schema: dict) -> str:
        """Register an engine host cache made of several page pools.

        SGLang offloads MLA and hybrid models (DeepSeek-V4, for example) as one
        object per pool and page. Pages are opaque bytes; the engine validates
        and restores them into its own host pools.
        """
        if self._namespace is not None:
            raise ValueError("Xavier cache already serves a single-pool layout")
        if self._pools is not None:
            return self._pools.configure(identity, schema)
        if self._backend_name == "lmcache":
            from .pool_storage import LMCachePoolPageStore

            pools: Union[PoolPageStore, LMCachePoolPageStore] = LMCachePoolPageStore(
                self._backend_options, self._deployment
            )
        else:
            pools = PoolPageStore(self.capacity_bytes)
        namespace = pools.configure(identity, schema)
        self._pools = pools
        return namespace

    def configure_pipeline_pools(self, identity, schema, stage, stages):
        """Publish a host layout only after every pipeline stage agrees.

        Stages may have different layers and page sizes. They share one byte
        budget, including LMCache, but never the same physical pool name.
        """
        from ..bytes.pools import _require_schema

        if (
            type(stages) is not int
            or not 1 < stages <= 4096
            or type(stage) is not int
            or not 0 <= stage < stages
        ):
            raise ValueError("Invalid Xavier pipeline stage")
        _require_schema(schema)
        fingerprint = fingerprint_metadata({"identity": identity, "stages": stages})
        registration = self._pipeline_pool_registration
        if registration is None:
            if self._pools is not None or self._namespace is not None:
                raise ValueError("Xavier cache already serves another layout")
            registration = self._pipeline_pool_registration = {
                "identity": fingerprint,
                "schemas": {},
                "ready": False,
                "namespace": None,
                "error": None,
            }
        if registration["identity"] != fingerprint:
            raise ValueError("Xavier pipeline model identity differs between replicas")
        schemas = registration["schemas"]
        if stage in schemas and schemas[stage] != schema:
            raise ValueError("Xavier pipeline stage layout differs between replicas")
        schemas[stage] = schema
        if len(schemas) == stages and not registration["ready"]:
            try:
                registration["namespace"] = self.configure_pools(
                    {**identity, "pipeline_stages": stages},
                    {
                        f"{pool}@pp{index}": layout
                        for index, pools in schemas.items()
                        for pool, layout in pools.items()
                    },
                )
            except Exception as error:
                registration["error"] = str(error)
            registration["ready"] = True
        if registration["error"] is not None:
            raise ValueError(registration["error"])
        return registration["namespace"]

    def _require_pools(self) -> Union[PoolPageStore, "LMCachePoolPageStore"]:
        if self._pools is None:
            raise ValueError("Unregistered Xavier pool namespace")
        return self._pools

    def put_pool_pages(self, namespace, entries, pages, writer=""):
        return self._require_pools().put(namespace, entries, pages, writer)

    def get_pool_pages(self, namespace, entries):
        return self._require_pools().get(namespace, entries)

    def contains_pool_pages(self, namespace, entries):
        pools = self._require_pools()
        registration = self._pipeline_pool_registration
        if registration is None:
            return pools.contains(namespace, entries)
        # The KV anchor establishes a model-wide prefix. A stage's local hit
        # alone must not skip prefill while another stage has no matching KV.
        results = []
        for pool, key in entries:
            selected = [[pool, key]]
            if pool.startswith("kv@pp"):
                selected = [[f"kv@pp{stage}", key] for stage in registration["schemas"]]
            results.append(all(pools.contains(namespace, selected)))
        return results

    def _keys(self, namespace, keys, limit=128):
        if self._namespace is None or namespace != self._namespace:
            raise ValueError("Unregistered or incompatible Xavier cache namespace")
        if len(keys) > limit or any(
            not isinstance(key, str) or not key for key in keys
        ):
            raise ValueError("Invalid Xavier page keys or batch size")
        return [
            int.from_bytes(
                hashlib.sha256((namespace + "\0" + key).encode()).digest(), "big"
            )
            for key in keys
        ]

    def _expire_handoffs(self):
        for ticket, (_, deadline, _) in list(self._handoffs.items()):
            if deadline <= time.monotonic():
                self.release_handoff(ticket)

    def _owned_pin(self, ticket, owner) -> bool:
        """Accept an engine-chosen ticket unless it was already cancelled."""
        if ticket is None:
            return True
        if ticket in self._cancelled or owner in self._closed_owners:
            return False
        if ticket in self._handoffs:
            raise ValueError("Xavier pin ticket is already in use")
        return True

    def reserve_handoff(
        self, namespace, keys, expires: bool = True, ticket=None, owner=None
    ):
        """Atomically pin a complete prompt prefix before P acknowledges D.

        ``expires=False`` keeps the pin until ``release_handoff``: an admitted
        cache hit whose ranks have yet to read the pages must never lose them.
        Such callers choose ``ticket`` themselves, so they can release a pin
        whose reply was lost, and name an ``owner`` for ``release_owner``.
        """
        self._require_native_handoff()
        self._expire_handoffs()
        if not self._owned_pin(ticket, owner):
            return None
        storage_keys = self._keys(namespace, keys, limit=4096)
        store = self._store
        assert store is not None  # _keys requires a configured namespace.
        if len(storage_keys) > store.capacity:
            raise ValueError("Xavier CPU cache budget cannot hold this PD prefix")
        ticket = ticket or uuid.uuid4().hex
        if not store.reserve(ticket, storage_keys):
            return None
        # D releases on completion/cancellation; abandoned router processes are
        # bounded even when no explicit cleanup RPC can reach the store.
        deadline = time.monotonic() + 300 if expires else float("inf")
        self._handoffs[ticket] = (storage_keys, deadline, False)
        if owner is not None:
            self._pin_owners[ticket] = owner
        return ticket

    async def reserve_backend_prefix(
        self, namespace: str, keys: list[str], ticket: str, owner: str, group_size: int
    ) -> Optional[int]:
        """Stage the leading complete groups and return their pinned count."""
        storage_keys = self._keys(namespace, keys, limit=4096)
        if group_size < 1 or len(storage_keys) % group_size:
            raise ValueError("Xavier prefix keys must contain whole TP groups")
        store = self._store
        assert store is not None
        limit = min(len(storage_keys), store.capacity) // group_size
        if not limit or not self._owned_pin(ticket, owner):
            return None

        # Leave room for L1 buffers and asynchronous writes. A lease holds
        # each successful batch while we stage the next.
        batch_groups = max(1, store.capacity // (8 * group_size))
        provisional = uuid.uuid4().hex
        count = 0
        try:
            try:
                async with timeout(self._backend_options["read_timeout"]):
                    while count < limit:
                        end = min(count + batch_groups, limit)
                        batch = storage_keys[count * group_size : end * group_size]
                        if store.can_stage(set(batch)) and await store.prefetch(batch):
                            if not self._owned_pin(ticket, owner):
                                return None
                            if store.reserve(provisional, batch):
                                count = end
                                continue
                        # Capacity can shrink while another request pins pages.
                        # A miss may also be inside this batch. Retry its leading
                        # groups only, stopping at the first group we cannot pin.
                        batch_groups = (end - count) // 2
                        if not batch_groups or not self._owned_pin(ticket, owner):
                            break
            except asyncio.TimeoutError:
                self._backend_prefix_timeouts += 1

            if not count or not self._owned_pin(ticket, owner):
                return None
            pinned = storage_keys[: count * group_size]
            if not store.reserve(ticket, pinned):
                return None
            self._handoffs[ticket] = (pinned, float("inf"), False)
            self._pin_owners[ticket] = owner
            return count
        finally:
            store.release(provisional)

    def get_pinned(
        self, namespace: str, keys: list[str], ticket: str
    ) -> list[torch.Tensor]:
        """Read owned CPU copies from the caller's prefix lease."""
        storage_keys = self._keys(namespace, keys)
        store = self._store
        assert store is not None
        handoff = self._handoffs.get(ticket)
        pinned = store.leases.get(ticket)
        if (
            handoff is None
            or handoff[2]
            or pinned is None
            or not pinned.issuperset(storage_keys)
        ):
            raise ValueError("Xavier engine prefix pages are no longer pinned")
        if not storage_keys:
            return []
        pages = list(store.read("page", storage_keys).view(torch.uint8).unbind())
        stats = self._warmup_stats
        if stats and stats.pending:
            stats.observe_read(store, storage_keys, pages, stats.sequence)
        self._counts["read_pages"] += len(pages)
        return pages

    def prepare_handoff(self, namespace, keys):
        """Reserve capacity before P writes, including pages not yet present."""
        self._require_native_handoff()
        self._expire_handoffs()
        storage_keys = self._keys(namespace, keys, limit=4096)
        pinned = (
            set().union(*self._store.leases.values()) if self._store.leases else set()
        )
        if len(set(storage_keys)) > self._store.capacity:
            raise ValueError("Xavier CPU cache budget cannot hold this PD prefix")
        if len(pinned.union(storage_keys)) > self._store.capacity:
            raise RuntimeError("Xavier CPU cache is full of active PD handoffs")
        ticket = uuid.uuid4().hex
        self._store.leases[ticket] = set(storage_keys)
        self._handoffs[ticket] = (storage_keys, time.monotonic() + 300, True)
        return ticket

    def _require_native_handoff(self):
        if self._backend_name != "native":
            raise ValueError("P/D handoffs require the native Xavier backend")

    def validate_handoff(self, namespace, keys, ticket):
        self._expire_handoffs()
        storage_keys = self._keys(namespace, keys, limit=4096)
        handoff = self._handoffs.get(ticket)
        return (
            handoff is not None
            and handoff[0] == storage_keys
            and set(storage_keys).issubset(self._store.ready)
        )

    def release_handoff(self, ticket):
        handoff = self._handoffs.pop(ticket, None)
        self._pin_owners.pop(ticket, None)
        if handoff is None:
            # A reserve may still be on its way: make it fail when it arrives.
            self._cancelled[ticket] = None
            while len(self._cancelled) > 65536:
                self._cancelled.popitem(last=False)
        if self._store is not None:
            self._store.release(ticket)
            if handoff and handoff[2]:
                pinned = (
                    set().union(*self._store.leases.values())
                    if self._store.leases
                    else set()
                )
                for key in handoff[0]:
                    if key not in pinned:
                        self._store.blocks.pop(key, None)
                        self._store.logical_dtypes.pop(key, None)
                        self._store.ready.discard(key)

    def put(self, namespace, keys, pages):
        self._expire_handoffs()
        storage_keys = self._keys(namespace, keys)
        if len(storage_keys) != len(pages):
            raise ValueError("Xavier page and key counts differ")
        for page in pages:
            if (
                page.device.type != "cpu"
                or page.dtype != torch.uint8
                or page.ndim != 1
                or page.numel() != self._page_elements * 2
                or not page.is_contiguous()
                or page.storage_offset() % 2
            ):
                raise ValueError(
                    "Xavier page geometry or dtype differs from its contract"
                )
        results = []
        for key, page in zip(storage_keys, pages):
            self._order_waiting_prefixes()
            self._store.stage("page", [key], page.view(torch.float16).unsqueeze(0))
            results.append(bool(self._store.publish([key], {"page"})))
        self._counts["stored_pages"] += sum(results)
        self._counts["evicted_pages"] += len(self._store.take_evicted())
        return results

    def get(self, namespace, keys):
        storage_keys = self._keys(namespace, keys)
        if self._backend_name == "lmcache":
            return self._get_backend_pages(storage_keys)
        ready = set(self._store.ready_keys(storage_keys))
        pages = []
        for key in storage_keys:
            if key in ready:
                pages.append(self._store.read("page", [key])[0].view(torch.uint8))
            else:
                pages.append(None)
        self._counts["read_pages"] += sum(page is not None for page in pages)
        self._counts["missed_pages"] += sum(page is None for page in pages)
        # read() owns each response, so eviction cannot invalidate an in-flight RPC.
        return pages

    async def _get_backend_pages(
        self, storage_keys, *, verify=False, prefix_only=False
    ):
        stats = self._warmup_stats
        sequence = stats.sequence if stats else 0
        pages = await read_page_snapshots(self._store, storage_keys)
        pages = [page.view(torch.uint8) if page is not None else None for page in pages]
        if stats and stats.pending and not verify:
            stats.observe_read(
                self._store, storage_keys, pages, sequence, prefix_only=prefix_only
            )
        self._counts["read_pages"] += sum(page is not None for page in pages)
        self._counts["missed_pages"] += sum(page is None for page in pages)
        self._counts["evicted_pages"] += len(self._store.take_evicted())
        return pages

    def exists(self, namespace, keys):
        storage_keys = self._keys(namespace, keys)
        ready = set(self._store.ready_keys(storage_keys))
        for index, key in enumerate(storage_keys):
            if key not in ready:
                return index
        return len(storage_keys)

    def _shared(self, namespace):
        from .shared_pages import SharedPageArena

        self._keys(namespace, [])
        return self._store if isinstance(self._store, SharedPageArena) else None

    def shared_pages(self, namespace) -> Optional[dict]:
        """Describe the page file that same-host engines may map, if any."""
        arena = self._shared(namespace)
        return None if arena is None else arena.info()

    def allocate_shared(self, namespace, keys, writer: str = ""):
        """Reserve slots for new pages; -1 marks stored keys, None no room.

        The slots stay with ``writer`` until it commits them, aborts them
        after its copies drained, or calls ``release_writer``.
        """
        self._order_waiting_prefixes()
        arena = self._shared(namespace)
        slots = arena.allocate(self._keys(namespace, keys, 4096), writer)
        self._counts["evicted_pages"] += len(arena.take_evicted())
        return slots

    def release_writer(self, namespace, writer: str) -> int:
        """Return the pending slots of a writer that will not write again."""
        return self._shared(namespace).release_writer(writer)

    def supports_shared_flush(self) -> bool:
        from .shared_pages import SharedPageArena
        from .snapshot import KVSnapshotStore

        return self._backend_name == "native" and type(self._store) in (
            SharedPageArena,
            KVSnapshotStore,
        )

    def flush_shared_cache(self) -> int:
        from .shared_pages import SharedPageArena
        from .snapshot import KVSnapshotStore

        self._expire_handoffs()
        if self._handoffs:
            raise RuntimeError("Xavier handoff in progress")
        store = self._store
        if isinstance(store, SharedPageArena):
            count = store.flush_idle()
        elif type(store) is KVSnapshotStore:
            if store.leases:
                raise RuntimeError("Xavier pages are in use")
            count = len(store.blocks)
            self._store = KVSnapshotStore(store.capacity)
        else:
            raise ValueError("Shared flush requires a native single-pool Xavier store")
        self._counts["evicted_pages"] += count
        return count

    def eviction_count(self, namespace) -> int:
        """Pages evicted so far; any change invalidates engines' stored hints."""
        self._keys(namespace, [])
        if self._store is not None:
            self._counts["evicted_pages"] += len(self._store.take_evicted())
        return self._counts["evicted_pages"]

    def commit_shared(self, namespace, keys, slots, written: bool = True):
        """Publish slots after their bytes were written, or return them.

        Pass ``written=False`` only once no copy into the slots is pending.
        """
        arena = self._shared(namespace)
        storage_keys = self._keys(namespace, keys, 4096)
        if not written:
            arena.abort(storage_keys, slots)
            return 0
        published = arena.commit(storage_keys, slots)
        self._counts["stored_pages"] += published
        self._counts["evicted_pages"] += len(arena.take_evicted())
        return published

    def release_owner(self, namespace, owner: str) -> int:
        """Release every pin of an engine that stopped; refuse its later pins.

        Idempotent. ``namespace`` may be None: owners are unique, and the
        process that cleans up after an engine may not know the namespace.
        """
        if namespace is not None:
            self._keys(namespace, [])
        self._closed_owners.add(owner)
        tickets = [t for t, o in self._pin_owners.items() if o == owner]
        for ticket in tickets:
            self.release_handoff(ticket)
        return len(tickets)

    def reserve_shared(self, namespace, keys, ticket=None, owner=None):
        """Pin stored pages and return their slots, or None if any is missing.

        Engines copy straight from the returned slots, so the pin never
        expires: it lasts until ``release_handoff``, which the admitting
        scheduler calls once every rank has copied, or ``release_owner`` when
        it shuts down. ``ticket`` and ``owner`` work as in ``reserve_handoff``.
        """
        self._expire_handoffs()
        arena = self._shared(namespace)
        storage_keys = self._keys(namespace, keys, 4096)
        if not self._owned_pin(ticket, owner):
            return None
        ticket = ticket or uuid.uuid4().hex
        if not arena.reserve(ticket, storage_keys):
            return None
        self._handoffs[ticket] = (storage_keys, float("inf"), False)
        if owner is not None:
            self._pin_owners[ticket] = owner
        self._counts["read_pages"] += len(storage_keys)
        return {"ticket": ticket, "slots": arena.locate(storage_keys)}

    def record_import(self, namespace, pages: int):
        self._keys(namespace, [])
        if type(pages) is not int or pages <= 0:
            raise ValueError("Imported page count must be a positive integer")
        self._counts["imported_pages"] += pages

    def get_stats(self):
        self._expire_handoffs()
        if self._pools is not None:
            return {
                **self._pools.get_stats(),
                "backend": self._backend_name,
                "imported_pages": self._counts["imported_pages"],
                "active_handoffs": 0,
            }
        backend_stats = self._store.get_stats() if self._store else {}
        if self._backend_prefix_timeouts:
            backend_stats["timeouts"] = (
                backend_stats.get("timeouts", 0) + self._backend_prefix_timeouts
            )
        return {
            **self._counts,
            "backend": self._backend_name,
            "backend_stats": backend_stats,
            "namespace": self._namespace,
            "pages": backend_stats.get("pages", 0),
            "capacity_bytes": self.capacity_bytes,
            "active_handoffs": len(self._handoffs),
            "used_bytes": (
                backend_stats.get("resident_pages", backend_stats.get("pages", 0))
                * self._page_elements
                * 2
            ),
        }

    async def __pre_destroy__(self):
        if self._session_warmup is not None:
            self._session_warmup.cancel()
            await asyncio.gather(self._session_warmup, return_exceptions=True)
        if self._store is not None:
            await self._store.close()
        close_pools = getattr(self._pools, "close", None)
        if close_pools is not None:
            await close_pools()
