# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""GPU transfer of tensor-parallel shard rows between replicas over xoscar NIXL.

Every TP rank packs rows from its live engine KV cache into a transient
transfer slab. The scheduler revokes the offer before reassigning a source
slot. The CPU snapshot store can serve rows absent from the engine cache.

An xoscar NIXL channel runs one copy at a time and keeps only the registration
of its most recent copy. One copy therefore carries the persistent slab of every
shard: the registration stays warm across requests. Gathers, scatters and
synchronization stay per device, on threads, so the actor loop never waits on a
GPU and one rank's device never waits for another's.

Rows missing from live engine caches are left to the caller, which reads them from the
CPU snapshot store as before.
"""

import asyncio
import logging
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import xoscar as xo

from ...peer_fence import peer_read, peer_reads_fenced
from .gpu_transfer import finish_before_cancel

logger = logging.getLogger(__name__)

# xoscar retains the registration of one copy up to this size per channel.
REGISTRATION_BYTES = 256 * 1024 * 1024
# Rows per shard and round. Larger prefixes take several rounds.
MAX_SLAB_ROWS = 1024
# Small copies use a prefix view of the slab, kept registered while repeated.
SMALL_SLAB_BYTES = 4 * 1024 * 1024
# All TP ranks start a request's load in the same engine step.
RENDEZVOUS_SECONDS = 5.0
PREWARM_ATTEMPTS = 60
PREWARM_INTERVAL_SECONDS = 10.0
MAX_PENDING_HISTORY_OFFERS = 32

# (cache name, block shape, dtype, offset in the row, bytes)
Layout = Sequence[Tuple[str, Tuple[int, ...], torch.dtype, int, int]]


class ShardGPUUnavailable(RuntimeError):
    """The GPU path cannot serve this request; the caller reads from CPU."""


async def _all(awaitables):
    """Await every per-shard step, then raise the first failure.

    A plain ``gather`` raises as soon as one shard fails while the other
    shards still read or write device buffers. Callers release locks and
    hand rows to the CPU path on failure, so nothing may still be in flight.
    """
    results = await asyncio.gather(*awaitables, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


def _layout_key(layout: Layout):
    return [
        (name, tuple(shape), str(dtype), start, n)
        for name, shape, dtype, start, n in layout
    ]


class _Shard:
    """One TP rank's device: mapped engine caches, GPU row copy and slabs."""

    def __init__(
        self,
        caches: Dict[str, torch.Tensor],
        layout: Layout,
        row_bytes: int,
        groups: Optional[Dict[str, Any]] = None,
    ):
        devices = {cache.device for cache in caches.values()}
        if len(devices) != 1:
            raise ValueError("A Xavier TP shard must use one device")
        if row_bytes <= 0 or sum(entry[4] for entry in layout) != row_bytes:
            raise ValueError("Xavier TP shard layout does not match its row size")
        self.device = next(iter(devices))
        self.caches = caches
        self.layout = list(layout)
        # Caches of one group share a block mapping: loads send one per group.
        self.groups = dict(groups or {name: 0 for name in caches})
        self.row_bytes = row_bytes
        self.stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )
        # Filled once every shard has registered; slab sizes depend on them all.
        self.send: List[torch.Tensor] = []
        self.recv: List[torch.Tensor] = []
        # One thread per device: its CUDA state is set up once, here, rather
        # than on the first requests that happen to land on a pool thread.
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="xavier-tp-gpu")
        self.packed_gather = self.executor.submit(
            self._call, self._create_gather
        ).result()
        self.history: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.history_capacity = 0

    def _create_gather(self):
        if self.device.type != "cuda":
            return None
        try:
            from .packed_gather import PackedGather

            gather = PackedGather.try_create(self.caches, self.groups)
            if gather is not None and gather.layers == self.layout:
                return gather
        except Exception:
            logger.debug("Xavier TP packed gather unavailable", exc_info=True)
        return None

    def _call(self, function, *args):
        if self.stream is None:
            return function(*args)
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                return function(*args)
        finally:
            # Work enqueued before a failure still runs; finish it before
            # the caller reuses the buffers or the destination slots.
            self.stream.synchronize()

    async def run(self, function, *args):
        """Run device work on this shard's stream; return once it completed."""
        future = asyncio.get_running_loop().run_in_executor(
            self.executor, self._call, function, *args
        )
        # A cancelled caller must not release buffers the device still uses.
        return await finish_before_cancel(future)

    def close(self):
        self.executor.shutdown(wait=True)
        self.history.clear()
        self.packed_gather = None
        self.caches = {}
        self.send = []
        self.recv = []


@dataclass
class _Rendezvous:
    num_shards: int
    ready: asyncio.Future
    parts: Dict[int, Tuple[List[int], Dict[str, Dict[int, int]]]] = field(
        default_factory=dict
    )
    task: Optional[asyncio.Task] = None
    timer: Optional[asyncio.TimerHandle] = None


class ShardGPUTransfer:
    def __init__(self, actor, num_shards: int):
        if num_shards < 2:
            raise ValueError("Xavier shard GPU transfer requires TP>1")
        if not str(actor.address).startswith("nixl://"):
            raise RuntimeError("Xavier TP GPU transfer requires a NIXL actor pool")
        self.actor = actor
        self.num_shards = num_shards
        self.shards: Dict[int, _Shard] = {}
        # Slab classes: index 0 is the full slab, later ones are prefix views.
        self.class_rows: List[List[int]] = []
        self.recv_refs: List[List[Any]] = []
        self.send_lock = asyncio.Lock()
        self.recv_lock = asyncio.Lock()
        # The scheduler revokes offers before reusing their engine blocks.
        # Gather holds this lock through CUDA completion, then releases it
        # before the network copy starts.
        self.live_lock = asyncio.Lock()
        self.history_task: Optional[asyncio.Task] = None
        self.pending_history: OrderedDict[str, None] = OrderedDict()
        self.advertised_history: Optional[set[int]] = set()
        self._history_version: Optional[str] = None
        self._history_changes: set[int] = set()
        self.live_rows: Dict[int, Tuple[str, Dict[int, int]]] = {}
        self.offers: Dict[str, List[int]] = {}
        self.tracker_address: Optional[Tuple[str, Any]] = None
        self.rendezvous: Dict[Tuple[str, int], _Rendezvous] = {}
        self.failed: "OrderedDict[Tuple[str, int], None]" = OrderedDict()
        self.small_streak: Dict[int, int] = {}
        self.tasks: set = set()
        self.closing = False
        self.prewarmed: Dict[int, bool] = {}
        self.metrics: Dict[str, Any] = dict(
            sent_rows=0,
            sent_copies=0,
            loaded_rows=0,
            missed_rows=0,
            load_rounds=0,
            wire_bytes=0,
            useful_bytes=0,
            rendezvous_timeouts=0,
            failed_loads=0,
            last_failure="",
            gather_ms=0.0,
            copy_ms=0.0,
            peer_ms=0.0,
            scatter_ms=0.0,
            load_ms=0.0,
        )
        # Per-load timings, for diagnosing the transfer path.
        self.recent: deque = deque(maxlen=64)

    # Registration ------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return (
            not self.closing
            and len(self.shards) == self.num_shards
            and bool(self.class_rows)
        )

    def register(self, shard, caches, layout, row_bytes, groups=None, budget=0) -> bool:
        if self.closing:
            raise RuntimeError("Xavier shard GPU transfer is shutting down")
        if not 0 <= shard < self.num_shards:
            raise ValueError("Invalid Xavier TP shard")
        previous = self.shards.get(shard)
        if previous is not None:
            if (
                previous.row_bytes != row_bytes
                or _layout_key(previous.layout) != _layout_key(layout)
                or previous.history_capacity != budget // self.num_shards // row_bytes
            ):
                raise ValueError("Xavier TP shard registration changed")
            return self.ready  # A worker retried after a lost reply.
        if type(budget) is not int or budget < 0:
            raise ValueError("Invalid Xavier GPU history budget")
        self.shards[shard] = _Shard(caches, layout, row_bytes, groups)
        self.shards[shard].history_capacity = budget // self.num_shards // row_bytes
        if len(self.shards) == self.num_shards:
            try:
                self._allocate_slabs()
            except Exception:
                self.closing = True
                for registered in self.shards.values():
                    registered.close()
                self.recv_refs.clear()
                self.class_rows.clear()
                raise
            logger.info(
                "Xavier TP GPU transfer ready: shards=%s, row_bytes=%s, "
                "slab_rows=%s",
                self.num_shards,
                [self.shards[i].row_bytes for i in range(self.num_shards)],
                self.class_rows,
            )
            self._spawn(self._prewarm())
        return self.ready

    def _allocate_slabs(self):
        shards = [self.shards[i] for i in range(self.num_shards)]
        per_shard = REGISTRATION_BYTES // self.num_shards
        full = [max(1, min(MAX_SLAB_ROWS, per_shard // s.row_bytes)) for s in shards]
        small = [
            min(f, max(1, SMALL_SLAB_BYTES // s.row_bytes))
            for f, s in zip(full, shards)
        ]
        classes = [full] if small == full else [full, small]
        for i, shard in enumerate(shards):
            nbytes = full[i] * shard.row_bytes
            shard.send = [torch.zeros(nbytes, dtype=torch.uint8, device=shard.device)]
            shard.recv = [torch.zeros(nbytes, dtype=torch.uint8, device=shard.device)]
            # Persistent views keep their identity, and with it the registration.
            for counts in classes[1:]:
                count = counts[i] * shard.row_bytes
                shard.send.append(shard.send[0][:count])
                shard.recv.append(shard.recv[0][:count])
        self.class_rows = classes
        address = self.actor.address
        self.recv_refs = [
            [xo.buffer_ref(address, shard.recv[c]) for shard in shards]
            for c in range(len(classes))
        ]

    # Producer ----------------------------------------------------------------

    async def publish(
        self, ticket: str, keys: List[int], block_groups: Dict[int, List[int]]
    ):
        if not self.ready:
            return False
        async with self.live_lock:
            self.offers[ticket] = keys
            for index, key in enumerate(keys):
                self.live_rows[key] = (
                    ticket,
                    {group: ids[index] for group, ids in block_groups.items()},
                )
            if all(shard.history_capacity for shard in self.shards.values()):
                self.pending_history[ticket] = None
                if len(self.pending_history) > MAX_PENDING_HISTORY_OFFERS:
                    self.pending_history.popitem(last=False)
                if self.history_task is None or self.history_task.done():
                    self.history_task = self._spawn(self._retain_pending())
        return True

    async def _retain_pending(self):
        while self.pending_history and not self.closing:
            ticket, _ = self.pending_history.popitem(last=False)
            try:
                await self._retain_offer(ticket)
            except asyncio.CancelledError:
                self.advertised_history = None
                raise
            except Exception:
                # A shard may have evicted rows before its copy failed.
                self.advertised_history = None
                logger.warning(
                    "Xavier GPU history copy failed; using live/CPU rows", exc_info=True
                )
            await self._update_history_directory()

    async def _retain_offer(self, ticket):
        keys = self.offers.get(ticket)
        if not keys:
            return
        shards = list(self.shards.values())
        missing = [key for key in keys if any(key not in s.history for s in shards)][
            : min(s.history_capacity for s in shards)
        ]
        rows_per_copy = max(1, SMALL_SLAB_BYTES // max(s.row_bytes for s in shards))
        for start in range(0, len(missing), rows_per_copy):
            # A revoke may run between batches. Fence only the source slots
            # this batch copies, and recheck their current owner after yielding.
            async with self.live_lock:
                if self.closing or self.offers.get(ticket) is not keys:
                    return
                rows = {}
                for key in missing[start : start + rows_per_copy]:
                    owner, groups = self.live_rows.get(key, (None, None))
                    if owner == ticket:
                        rows[key] = groups
                if rows:
                    await _all(self._retain(shard, rows) for shard in shards)

    async def _retain(self, shard, rows):
        missing = [key for key in rows if key not in shard.history]
        if not missing:
            return
        temporary = torch.empty(
            len(missing) * shard.row_bytes, dtype=torch.uint8, device=shard.device
        )
        await self._gather(shard, [rows[key] for key in missing], temporary)

        def retain():
            evicted = []
            for key, row in zip(missing, temporary.view(len(missing), shard.row_bytes)):
                while len(shard.history) >= shard.history_capacity:
                    evicted.append(shard.history.popitem(last=False)[0])
                shard.history[key] = row.clone()
            return evicted

        evicted = await shard.run(retain)
        # Merge device-local changes on the actor loop after the copy finishes.
        self._history_changes.update(missing, evicted)

    async def revoke(self, tickets: Sequence[str]):
        async with self.live_lock:
            for ticket in tickets:
                self.pending_history.pop(ticket, None)
                for key in self.offers.pop(ticket, ()):
                    if self.live_rows.get(key, (None,))[0] == ticket:
                        del self.live_rows[key]

    async def update_directory(self, tickets, keys=None):
        if self.tracker_address is None:
            return
        address, uid = self.tracker_address

        async def update():
            tracker = await xo.actor_ref(address=address, uid=uid)
            if keys is None:
                await tracker.revoke_live_shard_offers(self.actor._rank, tickets)
            elif tickets[0] in self.offers:
                await tracker.publish_live_shard_rows(
                    self.actor._rank, tickets[0], keys
                )
                if tickets[0] not in self.offers:
                    await tracker.revoke_live_shard_offers(self.actor._rank, tickets)

        try:
            await asyncio.wait_for(update(), 2.0)
        except Exception:
            logger.debug("Xavier live shard directory unavailable", exc_info=True)

    async def _update_history_directory(self):
        changed, self._history_changes = self._history_changes, set()
        if self.tracker_address is None:
            self.advertised_history = None
            return
        retained = self.advertised_history
        delta = None
        if self.closing:
            if retained == set():
                return
            retained = set()
        elif retained is None:
            retained = set.intersection(*(set(s.history) for s in self.shards.values()))
        else:
            # Each device has its own LRU order. Recheck the union of their
            # changes and advertise only rows that survived on every device.
            complete = {
                key
                for key in changed
                if all(key in shard.history for shard in self.shards.values())
            }
            added = complete - retained
            removed = (changed - complete) & retained
            if not added and not removed:
                return
            retained.difference_update(removed)
            retained.update(added)
            if self._history_version is not None and len(added) + len(removed) < len(
                retained
            ):
                delta = self._history_version, list(added), list(removed)

        async def update():
            address, uid = self.tracker_address
            tracker = await xo.actor_ref(address=address, uid=uid)
            rank = self.actor._rank
            if delta is not None:
                version = await tracker.update_retained_shard_rows(rank, *delta)
                if version is not None:
                    return version
            # Bootstrap, resync a reset tracker, or send a smaller full set.
            # Older trackers return None and keep receiving full replacements.
            return await tracker.replace_retained_shard_rows(rank, list(retained))

        # A lost reply or cancelled RPC leaves the remote state unknown.
        # Rebuild from the shards at the next opportunity, even on a cache hit.
        self.advertised_history = None
        try:
            self._history_version = await asyncio.wait_for(update(), 2.0)
            self.advertised_history = retained
        except Exception:
            logger.debug("Xavier retained shard directory unavailable", exc_info=True)

    async def _gather(
        self, shard: _Shard, rows: List[Dict[int, int]], target: torch.Tensor
    ):
        out = target[: len(rows) * shard.row_bytes].view(len(rows), shard.row_bytes)
        indices = {
            group: [row[group] for row in rows] for group in set(shard.groups.values())
        }

        def gather():
            if shard.packed_gather is not None:
                return shard.packed_gather(
                    {name: indices[group] for name, group in shard.groups.items()},
                    out,
                )
            device_indices = {
                group: torch.tensor(ids, dtype=torch.long, device=shard.device)
                for group, ids in indices.items()
            }
            for name, shape, dtype, start, nbytes in shard.layout:
                cache = shard.caches[name]
                index = device_indices[shard.groups[name]]
                blocks = cache.index_select(0, index)
                out[:, start : start + nbytes].copy_(
                    blocks.reshape(len(rows), -1).view(torch.uint8)
                )

        await shard.run(gather)

    async def send(self, keys: List[List[int]], refs: List[Any], slab_class: int):
        """Write this replica's cached rows into a peer's slabs, one copy."""
        if not self.ready:
            raise ShardGPUUnavailable("Xavier TP GPU transfer is not ready")
        if len(keys) != self.num_shards or len(refs) != self.num_shards:
            raise ValueError("Xavier TP GPU transfer shard count differs")
        if not 0 <= slab_class < len(self.class_rows):
            raise ValueError("Xavier TP GPU slab classes differ")
        rows = self.class_rows[slab_class]
        if any(len(k) > r for k, r in zip(keys, rows)):
            raise ValueError("Xavier TP GPU batch exceeds the slab")
        async with self.send_lock:
            if self.closing:
                raise ShardGPUUnavailable("Xavier TP GPU transfer is shutting down")
            shards = [self.shards[i] for i in range(self.num_shards)]
            started = time.monotonic()
            async with self.live_lock:
                hits = [
                    [
                        key
                        for key in shard_keys
                        if key in self.live_rows or key in shard.history
                    ]
                    for shard, shard_keys in zip(shards, keys)
                ]
                await finish_before_cancel(
                    asyncio.create_task(
                        _all(
                            self._gather_cached(shard, hit, shard.send[slab_class])
                            for shard, hit in zip(shards, hits)
                            if hit
                        )
                    )
                )
            gathered = time.monotonic()
            self.metrics["gather_ms"] += (gathered - started) * 1000
            if any(hits):
                buffers = [shard.send[slab_class] for shard in shards]
                await finish_before_cancel(
                    asyncio.create_task(xo.copy_to(buffers, list(refs)))
                )
                self.metrics["copy_ms"] += (time.monotonic() - gathered) * 1000
                self.metrics["sent_copies"] += 1
                self.metrics["sent_rows"] += sum(len(h) for h in hits)
                self.metrics["wire_bytes"] += sum(b.numel() for b in buffers)
                self.metrics["useful_bytes"] += sum(
                    len(h) * s.row_bytes for h, s in zip(hits, shards)
                )
            return [list(h) for h in hits]

    async def _gather_cached(self, shard, keys, target):
        if not any(key in shard.history for key in keys):
            return await self._gather(
                shard, [self.live_rows[key][1] for key in keys], target
            )
        live = [key for key in keys if key not in shard.history]
        # Gather live rows to the front, then move them to their final indices
        # before filling holes from independent retained snapshots.
        if live:
            await self._gather(shard, [self.live_rows[key][1] for key in live], target)

        def merge():
            out = target[: len(keys) * shard.row_bytes].view(len(keys), shard.row_bytes)
            if live:
                positions = [
                    i for i, key in enumerate(keys) if key not in shard.history
                ]
                out[positions] = out[: len(live)].clone()
            for i, key in enumerate(keys):
                if key in shard.history:
                    out[i].copy_(shard.history[key])
                    shard.history.move_to_end(key)

        await shard.run(merge)

    async def warm(self, refs: List[Any], slab_class: int):
        """Copy the slabs once so that the first request finds a warm channel."""
        if not self.ready:
            raise ShardGPUUnavailable("Xavier TP GPU transfer is not ready")
        async with self.send_lock:
            if self.closing:
                raise ShardGPUUnavailable("Xavier TP GPU transfer is shutting down")
            await xo.copy_to(
                [self.shards[i].send[slab_class] for i in range(self.num_shards)],
                list(refs),
            )

    # Consumer ----------------------------------------------------------------

    async def load(
        self,
        shard: int,
        lease: str,
        from_rank: int,
        keys: List[int],
        mappings: Dict[str, Dict[int, int]],
    ) -> List[int]:
        """Load this shard's rows of one lease; return the keys now in place.

        ``mappings`` maps each cache group registered for the shard, or each
        cache name, to the destination block of every key. The ranks of a
        replica call this for the same lease in the same engine step. The first call waits for the others, then one copy per round
        carries every shard's rows. Keys that are not returned were not
        written and must be read from the CPU snapshot store.
        """
        if not self.ready or not keys:
            return []
        key = (lease, from_rank)
        if key in self.failed:
            return []
        entry = self.rendezvous.get(key)
        if entry is None:
            loop = asyncio.get_running_loop()
            entry = _Rendezvous(self.num_shards, loop.create_future())
            entry.timer = loop.call_later(RENDEZVOUS_SECONDS, self._expire, key)
            self.rendezvous[key] = entry
        if entry.task is not None or shard in entry.parts or entry.ready.done():
            return []
        entry.parts[shard] = (list(keys), mappings)
        if len(entry.parts) == entry.num_shards:
            if entry.timer is not None:
                entry.timer.cancel()
            entry.task = self._spawn(self._transfer(from_rank, entry.parts))
            entry.ready.set_result(True)
            entry.task.add_done_callback(lambda _: self.rendezvous.pop(key, None))
        try:
            started = await asyncio.shield(entry.ready)
        except asyncio.CancelledError:
            if entry.task is None:
                self._fail(key, "cancelled before every TP rank arrived")
            else:
                # The copy may still write this rank's caches: wait for it.
                await finish_before_cancel(entry.task)
            raise
        if not started or entry.task is None:
            return []
        loaded = await finish_before_cancel(entry.task)
        return loaded.get(shard, [])

    def _expire(self, key):
        entry = self.rendezvous.get(key)
        if entry is not None and entry.task is None:
            self.metrics["rendezvous_timeouts"] += 1
            self._fail(key, "TP ranks did not all request the lease")

    def _fail(self, key, reason):
        entry = self.rendezvous.pop(key, None)
        self.failed[key] = None
        while len(self.failed) > 4096:
            self.failed.popitem(last=False)
        if entry is not None:
            if entry.timer is not None:
                entry.timer.cancel()
            if not entry.ready.done():
                entry.ready.set_result(False)
        logger.debug("Xavier TP GPU load of %s skipped: %s", key, reason)

    def _select_class(self, from_rank: int, counts: List[int]) -> int:
        fitting = [
            c
            for c, rows in enumerate(self.class_rows)
            if all(n <= r for n, r in zip(counts, rows))
        ]
        candidate = fitting[-1]
        if candidate == 0:
            self.small_streak.pop(from_rank, None)
            return 0
        # xoscar keeps one registration per channel. Switch to the small view
        # only for repeated small copies, so mixed traffic does not alternate.
        streak = min(2, self.small_streak.get(from_rank, 0) + 1)
        self.small_streak[from_rank] = streak
        return candidate if streak == 2 else 0

    async def _transfer(self, from_rank, parts) -> Dict[int, List[int]]:
        started = time.monotonic()
        loaded: Dict[int, List[int]] = {shard: [] for shard in parts}
        peer_ms = scatter_ms = 0.0
        classes: List[int] = []
        try:
            peer = await xo.actor_ref(
                address=self.actor._world_addresses[from_rank],
                uid=f"{self.actor.default_uid()}-{from_rank}",
            )
            full = self.class_rows[0]
            rounds = max(
                (len(parts[s][0]) + full[s] - 1) // full[s]
                for s in range(self.num_shards)
            )
            async with self.recv_lock:
                for r in range(rounds):
                    chunk = [
                        parts[s][0][r * full[s] : (r + 1) * full[s]]
                        for s in range(self.num_shards)
                    ]
                    slab_class = self._select_class(from_rank, [len(c) for c in chunk])
                    classes.append(slab_class)
                    sent = time.monotonic()
                    hits = await peer.send_gpu_shards_v1(
                        chunk,
                        self.recv_refs[slab_class],
                        slab_class,
                        self.actor._kv_schema_v1,
                    )
                    scattered = time.monotonic()
                    peer_ms += (scattered - sent) * 1000
                    if len(hits) != self.num_shards or any(
                        not set(h) <= set(c) for h, c in zip(hits, chunk)
                    ):
                        raise RuntimeError("Xavier TP GPU peer returned other rows")
                    await _all(
                        self._scatter(self.shards[s], hits[s], parts[s][1], slab_class)
                        for s in range(self.num_shards)
                        if hits[s]
                    )
                    scatter_ms += (time.monotonic() - scattered) * 1000
                    for s in range(self.num_shards):
                        loaded[s].extend(hits[s])
                    self.metrics["load_rounds"] += 1
        except Exception as error:
            # Every scatter of the failed round has finished or failed, so no
            # write into the caches is pending. Rows of earlier rounds are
            # complete; report only those and let the CPU path write the rest.
            self.metrics["failed_loads"] += 1
            self.metrics["last_failure"] = repr(error)[:300]
            logger.warning(
                "Xavier TP GPU load from rank %s failed; reading from CPU",
                from_rank,
                exc_info=True,
            )
        total = sum(len(parts[s][0]) for s in parts)
        done = sum(len(v) for v in loaded.values())
        elapsed = (time.monotonic() - started) * 1000
        self.metrics["loaded_rows"] += done
        self.metrics["missed_rows"] += total - done
        self.metrics["peer_ms"] += peer_ms
        self.metrics["scatter_ms"] += scatter_ms
        self.metrics["load_ms"] += elapsed
        self.recent.append(
            dict(
                from_rank=from_rank,
                rows=done,
                requested=total,
                classes=classes,
                peer_ms=peer_ms,
                scatter_ms=scatter_ms,
                ms=elapsed,
            )
        )
        logger.debug(
            "Xavier TP GPU load from rank %s: %s/%s rows in %.2f ms",
            from_rank,
            done,
            total,
            elapsed,
        )
        return loaded

    async def _scatter(self, shard: _Shard, keys, mappings, slab_class):
        payload = shard.recv[slab_class][: len(keys) * shard.row_bytes].view(
            len(keys), shard.row_bytes
        )
        # A prompt can span many thousands of blocks and a rank many caches.
        # Resolve each group's rows and destinations once, not once per cache.
        indices: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {}
        writes = []
        for name, shape, dtype, start, nbytes in shard.layout:
            mapping = mappings.get(shard.groups.get(name, name), {})
            if id(mapping) not in indices:
                selected = [i for i, key in enumerate(keys) if key in mapping]
                indices[id(mapping)] = (
                    (
                        torch.tensor(selected, dtype=torch.long),
                        torch.tensor(
                            [mapping[keys[i]] for i in selected], dtype=torch.long
                        ),
                    )
                    if selected
                    else None
                )
            index = indices[id(mapping)]
            if index is not None:
                writes.append((shard.caches[name], index, shape, dtype, start, nbytes))

        def scatter():
            on_device: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for cache, index, shape, dtype, start, nbytes in writes:
                if id(index) not in on_device:
                    on_device[id(index)] = (
                        index[0].to(shard.device),
                        index[1].to(shard.device),
                    )
                rows, destinations = on_device[id(index)]
                blocks = payload[:, start : start + nbytes]
                if len(rows) != payload.shape[0]:
                    blocks = blocks[rows]
                cache[destinations] = (
                    blocks.contiguous().view(dtype).view(len(rows), *shape)
                )

        await shard.run(scatter)

    # Lifecycle ---------------------------------------------------------------

    def _spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.ensure_future(coroutine)
        self.tasks.add(task)

        def done(future):
            self.tasks.discard(future)
            if not future.cancelled():
                future.exception()

        task.add_done_callback(done)
        return task

    async def _prewarm(self):
        """Open the channel from every peer before the first request needs it."""
        own = getattr(self.actor, "_rank", None)
        peers = [
            rank
            for rank in range(len(self.actor._world_addresses))
            if rank != own and rank != 0
        ]
        for _ in range(PREWARM_ATTEMPTS):
            if self.closing:
                return
            for rank in peers:
                if self.prewarmed.get(rank):
                    continue
                try:
                    peer = await xo.actor_ref(
                        address=self.actor._world_addresses[rank],
                        uid=f"{self.actor.default_uid()}-{rank}",
                    )
                    started = time.monotonic()
                    async with self.recv_lock:
                        await peer.warm_gpu_shards_v1(self.recv_refs[0], 0)
                    self.prewarmed[rank] = True
                    logger.info(
                        "Xavier TP GPU channel from rank %s warmed in %.1f ms",
                        rank,
                        (time.monotonic() - started) * 1000,
                    )
                except Exception:
                    logger.debug(
                        "Xavier TP GPU peer %s is not ready yet", rank, exc_info=True
                    )
            if all(self.prewarmed.get(rank) for rank in peers):
                return
            await asyncio.sleep(PREWARM_INTERVAL_SECONDS)

    def stats(self) -> dict:
        return dict(
            self.metrics,
            ready=self.ready,
            registered=sorted(self.shards),
            live_rows=len(self.live_rows),
            history_bytes=sum(
                len(shard.history) * shard.row_bytes for shard in self.shards.values()
            ),
            history_capacity_bytes=sum(
                shard.history_capacity * shard.row_bytes
                for shard in self.shards.values()
            ),
            slab_rows=self.class_rows,
            prewarmed=dict(self.prewarmed),
            pending_rendezvous=len(self.rendezvous),
            recent=list(self.recent),
        )

    async def close(self):
        self.closing = True
        self.pending_history.clear()
        for key in list(self.rendezvous):
            self._fail(key, "shutting down")
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        async with self.send_lock:
            logger.info("Xavier TP GPU transfer stats: %s", self.stats())
            for shard in self.shards.values():
                if shard.stream is not None:
                    await asyncio.to_thread(shard.stream.synchronize)
                shard.close()
            self.recv_refs = []
            self.class_rows = []
            self.live_rows.clear()
            if self.offers:
                await self.update_directory(list(self.offers))
            if self.shards:
                await self._update_history_directory()
            self.offers.clear()


class ShardGPUTransferMixin:
    """TransferActor endpoints; the runtime exists once a TP rank registers."""

    def register_gpu_shard_v1(
        self, shard, num_shards, descriptors, layout, row_bytes, groups=None, budget=0
    ):
        from torch.multiprocessing.reductions import rebuild_cuda_tensor

        runtime = getattr(self, "_shard_gpu_transfer", None)
        if runtime is None:
            runtime = self._shard_gpu_transfer = ShardGPUTransfer(self, num_shards)
        elif runtime.num_shards != num_shards:
            raise ValueError("Xavier TP GPU transfer shard count changed")
        if shard in runtime.shards:
            return runtime.register(
                shard, runtime.shards[shard].caches, layout, row_bytes, groups, budget
            )
        caches = {
            name: rebuild_cuda_tensor(*descriptor)
            for name, descriptor in descriptors.items()
        }
        return runtime.register(shard, caches, layout, row_bytes, groups, budget)

    async def publish_live_shard_rows_v1(
        self, ticket, keys, block_groups, address, uid
    ):
        runtime = getattr(self, "_shard_gpu_transfer", None)
        if runtime is None or not await runtime.publish(ticket, keys, block_groups):
            return False
        runtime.tracker_address = (address, uid)
        runtime._spawn(runtime.update_directory([ticket], keys))
        return True

    async def revoke_live_shard_rows_v1(self, tickets):
        runtime = getattr(self, "_shard_gpu_transfer", None)
        if runtime is not None:
            await runtime.revoke(tickets)
            runtime._spawn(runtime.update_directory(tickets))

    def _ready_shard_gpu_transfer(self) -> ShardGPUTransfer:
        runtime = getattr(self, "_shard_gpu_transfer", None)
        if runtime is None or not runtime.ready:
            raise ShardGPUUnavailable("Xavier TP GPU transfer is not ready")
        return runtime

    async def send_gpu_shards_v1(self, keys, refs, slab_class, expected_schema):
        runtime = self._ready_shard_gpu_transfer()
        if (
            expected_schema is None
            or self._kv_schema_v1 != expected_schema
            # A fenced replica sends nothing; the peer loads the rows elsewhere.
            or peer_reads_fenced(self)
        ):
            return [[] for _ in range(runtime.num_shards)]
        with peer_read(self):
            return await runtime.send(keys, refs, slab_class)

    async def warm_gpu_shards_v1(self, refs, slab_class):
        return await self._ready_shard_gpu_transfer().warm(refs, slab_class)

    async def load_gpu_shard_v1(self, shard, lease, from_rank, keys, mappings):
        runtime = getattr(self, "_shard_gpu_transfer", None)
        if runtime is None:
            return []
        return await runtime.load(shard, lease, from_rank, keys, mappings)

    def get_gpu_shard_stats_v1(self):
        runtime = getattr(self, "_shard_gpu_transfer", None)
        return runtime.stats() if runtime is not None else {}

    async def close_gpu_shards_v1(self):
        runtime = getattr(self, "_shard_gpu_transfer", None)
        if runtime is not None:
            await runtime.close()
