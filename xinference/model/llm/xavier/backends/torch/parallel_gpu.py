# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Rank-local GPU handoff runtimes behind one replica's transport actor.

The scheduler owns request tickets across the whole model. Device workers only
load and acknowledge their own rank. Keep those two interfaces separate: one
worker releasing a ticket must never free another worker's source pages.
"""

import asyncio
import inspect
from types import SimpleNamespace

import xoscar as xo

from .gpu_transfer import GPUTransferMixin, finish_before_cancel

_WORKER_METHODS = frozenset(
    {
        "load_direct_gpu_v1",
        "load_direct_history_v1",
        "load_shared_prefix_v1",
        "poll_direct_gpu_v1",
        "send_direct_gpu_v1",
        "claim_direct_gpu_v1",
        "release_direct_gpu_v1",
        "close_gpu_caches_v1",
    }
)


class GPUShardRef:
    """A local RPC adapter, never serialized as an actor reference."""

    def __init__(self, ref, shard: int, topology: tuple[int, int]):
        self.ref, self.shard, self.topology = ref, shard, topology

    def __getattr__(self, method):
        if method not in _WORKER_METHODS:
            raise AttributeError(method)

        async def call(*args):
            return await self.ref.call_gpu_shard_v1(
                self.shard, self.topology, method, args
            )

        return call


class _GPUShard(GPUTransferMixin):
    def __init__(self, owner, shard: int, topology: tuple[int, int]):
        self.owner, self.shard, self.topology = owner, shard, topology
        self.address = owner.address
        self._world_addresses = owner._world_addresses
        self._rank = owner._rank
        self._snapshot_store = SimpleNamespace(
            capacity=max(
                1, owner._snapshot_store.capacity // (topology[0] * topology[1])
            )
        )

    def default_uid(self):
        return self.owner.default_uid()

    @property
    def _peer_lease_fence_until_v1(self):
        return getattr(self.owner, "_peer_lease_fence_until_v1", 0.0)

    @property
    def _peer_reads_v1(self):
        return getattr(self.owner, "_peer_reads_v1", 0)

    @_peer_reads_v1.setter
    def _peer_reads_v1(self, count):
        self.owner._peer_reads_v1 = count

    async def gpu_peer(self, rank):
        ref = await xo.actor_ref(
            address=self._world_addresses[rank], uid=f"{self.default_uid()}-{rank}"
        )
        return GPUShardRef(ref, self.shard, self.topology)


class ParallelGPUTransfer:
    """Scheduler operations require every TP rank and every pipeline stage."""

    def __init__(self, owner, topology: tuple[int, int]):
        if (
            len(topology) != 2
            or any(type(size) is not int or size < 1 for size in topology)
            or topology[0] * topology[1] < 2
        ):
            raise ValueError("Invalid Xavier GPU topology")
        self.owner, self.topology = owner, tuple(topology)
        self.shards: dict[int, _GPUShard] = {}
        self._finished: dict[str, set[int]] = {}

    def register(self, shard, descriptors, budget, direct_handoff, groups=None):
        count = self.topology[0] * self.topology[1]
        if type(shard) is not int or not 0 <= shard < count or shard in self.shards:
            raise ValueError("Duplicate or invalid Xavier GPU rank")
        endpoint = _GPUShard(self.owner, shard, self.topology)
        endpoint.layer_groups = dict(groups or {name: 0 for name in descriptors})
        if set(endpoint.layer_groups) != set(descriptors):
            raise ValueError("Incomplete Xavier rank KV group mapping")
        endpoint.map_gpu_caches_v1(descriptors, (budget or 0) // count, direct_handoff)
        self.shards[shard] = endpoint

    def complete(self):
        if len(self.shards) != self.topology[0] * self.topology[1]:
            raise RuntimeError("Xavier GPU handoff requires every TP and PP rank")
        return [self.shards[index]._gpu_transfer for index in sorted(self.shards)]

    async def run(self, function, *args):
        # Individual runtimes own cancellation fences and device buffers.
        return await function(*args)

    def register_direct(self, ticket, request_id, blocks, hashes=None, **kwargs):
        runtimes = self.complete()
        registered = []
        try:
            for runtime in runtimes:
                local = blocks
                if isinstance(blocks, dict):
                    local = {
                        name.split("#", 1)[0]: blocks.get(
                            name.split("#", 1)[0],
                            blocks.get(name.split("#", 1)[0].split("@tp", 1)[0]),
                        )
                        for name in runtime.caches
                    }
                runtime.register_direct(ticket, request_id, local, hashes, **kwargs)
                registered.append(runtime)
        except BaseException:
            for runtime in registered:
                runtime.release_direct(ticket)
            raise

    def register_grouped(self, ticket, request_id, groups, *, shared=False):
        self.complete()
        blocks = {}
        for endpoint in self.shards.values():
            for name, group in endpoint.layer_groups.items():
                if type(group) is not int or not 0 <= group < len(groups):
                    raise ValueError(
                        "Xavier rank KV groups differ from scheduler groups"
                    )
                blocks[name.split("#", 1)[0]] = groups[group]
        self.register_direct(ticket, request_id, blocks, shared=shared)

    def claim_direct(self, ticket):
        runtimes = self.complete()
        if all(runtime.claim_direct(ticket) for runtime in runtimes):
            return True
        for runtime in runtimes:
            runtime.release_direct(ticket)
        return False

    def release_direct(self, ticket):
        for endpoint in self.shards.values():
            endpoint._gpu_transfer.release_direct(ticket)

    def abandon_direct(self, ticket):
        for endpoint in self.shards.values():
            endpoint._gpu_transfer.abandon_direct(ticket)

    def poll_direct(self):
        for index, endpoint in self.shards.items():
            for request in endpoint._gpu_transfer.poll_direct():
                self._finished.setdefault(request, set()).add(index)
        done = {
            request
            for request, ranks in self._finished.items()
            if len(ranks) == len(self.complete())
        }
        for request in done:
            del self._finished[request]
        return done

    async def revoke_shared_prefix(self, ticket):
        await self._all(
            runtime.run(runtime.revoke_shared_prefix, ticket)
            for runtime in self.complete()
        )

    def reserve_history(self, lease, keys):
        runtimes = self.complete()
        try:
            matches = [runtime.reserve_history(lease, keys) for runtime in runtimes]
            count = min(map(len, matches))
        except BaseException:
            for runtime in runtimes:
                runtime.release_history(lease)
            raise
        if not count:
            for runtime in runtimes:
                runtime.release_history(lease)
        return list(keys[:count])

    def release_history(self, lease):
        for endpoint in self.shards.values():
            endpoint._gpu_transfer.release_history(lease)

    @staticmethod
    async def _all(calls):
        async def drain():
            results = await asyncio.gather(*calls, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            return results

        return await finish_before_cancel(asyncio.create_task(drain()))

    async def close(self):
        await self._all(
            endpoint.close_gpu_caches_v1() for endpoint in self.shards.values()
        )

    async def call(self, shard, topology, method, args):
        if tuple(topology) != self.topology or method not in _WORKER_METHODS:
            raise ValueError("Incompatible Xavier GPU rank or operation")
        if method != "close_gpu_caches_v1":
            self.complete()
        if type(shard) is not int or shard not in self.shards:
            raise ValueError("Unknown Xavier GPU rank")
        result = getattr(self.shards[shard], method)(*args)
        return await result if inspect.isawaitable(result) else result
