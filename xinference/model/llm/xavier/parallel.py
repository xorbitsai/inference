# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Logical rank identities for canonical full-attention Xavier fragments."""

import asyncio
import hashlib
from dataclasses import dataclass, replace

from .contract import KVCacheContract, fingerprint_metadata


@dataclass(frozen=True)
class ParallelKV:
    tp: int = 1
    pp: int = 1

    def __post_init__(self):
        if any(
            type(size) is not int or not 1 <= size <= 4096
            for size in (self.tp, self.pp)
        ):
            raise ValueError("Invalid Xavier tensor or pipeline topology")

    @property
    def size(self):
        return self.tp * self.pp

    def rank(self, tp_rank, pp_rank):
        if not 0 <= tp_rank < self.tp or not 0 <= pp_rank < self.pp:
            raise ValueError("Invalid Xavier logical rank")
        return pp_rank * self.tp + tp_rank

    def replica_rank(self, replica, shard):
        return replica if self.size == 1 else replica * self.size + shard

    def room(self, room, shard):
        if type(room) is not int or not 0 < room < 2**63 or not 0 <= shard < self.size:
            raise ValueError("Invalid Xavier parallel handoff room")
        if self.size == 1:
            return room
        digest = hashlib.sha256(
            f"xavier-pd-shard-v1:{room}:{self.tp}:{self.pp}:{shard}".encode()
        ).digest()
        return (int.from_bytes(digest[:8], "little") & (2**63 - 1)) or 1

    def namespace(self, contract):
        return (
            contract.fingerprint
            if self.size == 1
            else fingerprint_metadata(
                {
                    "protocol": "xavier-canonical-shards-v1",
                    "contract": contract.to_dict(),
                    "tp": self.tp,
                    "pp": self.pp,
                }
            )
        )

    def fragment(self, contract: KVCacheContract, shard, layers):
        layers = tuple(layers)
        if (
            not 0 <= shard < self.size
            or not layers
            or tuple(sorted(set(layers))) != layers
            or any(
                type(layer) is not int or not 0 <= layer < contract.num_layers
                for layer in layers
            )
        ):
            raise ValueError("Invalid Xavier global layer coverage")
        heads = contract.num_kv_heads
        if heads % self.tp and self.tp % heads:
            raise ValueError("Xavier KV heads and tensor ranks must divide one another")
        count = max(1, heads // self.tp)
        tp_rank = shard % self.tp
        start = tp_rank * count if heads >= self.tp else tp_rank // (self.tp // heads)
        coverage = {"layers": list(layers), "head_start": start, "heads": count}
        return (
            replace(
                contract,
                num_layers=len(layers),
                num_kv_heads=count,
                attention_fingerprint=fingerprint_metadata(
                    {"global": contract.fingerprint, "coverage": coverage}
                ),
            ),
            coverage,
        )


async def drain_all(calls):
    from .backends.torch.gpu_transfer import finish_before_cancel

    async def drain():
        results = await asyncio.gather(*calls, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results

    return await finish_before_cancel(asyncio.create_task(drain()))


class ParallelPrefillRef:
    """Scheduler fanout; workers retain separate per-shard completion polls."""

    def __init__(self, refs, plan):
        self.refs, self.plan = refs, plan

    async def register_prefill(self, room, *args):
        try:
            return await drain_all(
                ref.register_prefill(self.plan.room(room, shard), *args)
                for shard, ref in enumerate(self.refs)
            )
        except BaseException:
            await self.abort(room)
            raise

    async def abort(self, room):
        return await drain_all(
            ref.abort(self.plan.room(room, shard))
            for shard, ref in enumerate(self.refs)
        )
