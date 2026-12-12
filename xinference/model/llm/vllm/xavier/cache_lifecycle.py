# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Iterable

from ...xavier.cache_lifecycle import CACHE_SESSION_ARG

_MAX_SESSION_BLOCKS = 4096


@dataclass
class _SessionBlocks:
    session_id: str
    revision: int
    block_ids: list[int]
    hashes: list[Any]


class SnapshotCacheLifecycle:
    """Prefer completed sessions' free blocks without owning any GPU shards.

    vLLM's scheduler allocates block IDs for the whole TP x PP replica. Workers
    retain their existing transfer/drain fences; only unreferenced blocks with
    their original cache hashes may move in the scheduler's eviction queue.
    """

    def __init__(self):
        self.chains: OrderedDict[str, _SessionBlocks] = OrderedDict()
        self.block_count = 0

    def _remove(self, session_id):
        self.block_count -= len(self.chains.pop(session_id).block_ids)

    def session_ids(self):
        # The registry owns TTLs: a client may have refreshed a long tool wait
        # while this replica was idle. Check its state before dropping a chain.
        return list(self.chains)

    def remember(self, request, groups, pool, block_size):
        extra = getattr(getattr(request, "sampling_params", None), "extra_args", None)
        session = (extra or {}).get(CACHE_SESSION_ARG)
        if not isinstance(session, dict) or not isinstance(session.get("id"), str):
            return
        revision = session.get("revision", 0)
        previous = self.chains.get(session["id"])
        if previous is not None and revision < previous.revision:
            return
        count = max(
            0,
            (request.num_computed_tokens - getattr(request, "num_in_flight_tokens", 0))
            // block_size,
        )
        # Interleave groups so a truncated hint still keeps every group's head.
        ids = list(
            dict.fromkeys(
                block_id
                for position in range(min(count, _MAX_SESSION_BLOCKS))
                for group in groups
                if position < len(group)
                for block_id in [group[position]]
                if not pool.blocks[block_id].is_null
                and pool.blocks[block_id].block_hash is not None
            )
        )[:_MAX_SESSION_BLOCKS]
        if session["id"] in self.chains:
            self._remove(session["id"])
        if not ids:
            return
        self.chains[session["id"]] = _SessionBlocks(
            session["id"],
            revision,
            ids,
            [pool.blocks[block_id].block_hash for block_id in ids],
        )
        self.block_count += len(ids)
        while self.block_count > _MAX_SESSION_BLOCKS:
            self._remove(next(iter(self.chains)))

    def order(self, pool, phases, *, queried=None):
        waiting = []
        for session_id, chain in tuple(self.chains.items()):
            if queried is not None and queried.get(session_id) is not chain:
                continue  # Added or replaced while the phase lookup was in flight.
            if phases.get(session_id) in (None, "finished"):
                self._remove(session_id)
                continue
            # A block slot can have been reused since the request completed.
            current = [
                (block_id, block_hash)
                for block_id, block_hash in zip(chain.block_ids, chain.hashes)
                if pool.blocks[block_id].block_hash == block_hash
            ]
            self.block_count -= len(chain.block_ids) - len(current)
            chain.block_ids = [block_id for block_id, _ in current]
            chain.hashes = [block_hash for _, block_hash in current]
            if not current:
                self._remove(session_id)
            elif phases[session_id] == "waiting":
                waiting.append(chain)
        return order_free_session_blocks(pool, waiting, phases)


class PDCacheLifecycleMixin:
    """Only prefill defers finished-block cleanup until decode releases it."""

    running: Deque[Any]
    waiting: Deque[Any]
    swapped: Deque[Any]
    _transferring: Deque[Any]
    _free_finished_seq_group: Callable[[Any], None]

    def free_finished_seq_groups(self):
        if self._role != "prefill":
            super().free_finished_seq_groups()

    def free_seq_cache(self, request_id: str):
        for queue in (self.running, self._transferring, self.waiting, self.swapped):
            for seq_group in list(queue):
                if seq_group.request_id == request_id and seq_group.is_finished():
                    self._free_finished_seq_group(seq_group)
                    queue.remove(seq_group)


def order_free_session_blocks(
    pool: Any, offers: Iterable[Any], phases: Dict[str, str]
) -> int:
    """Move waiting chains to the tail, ordered so their heads survive longest.

    All blocks remain free. Active requests and in-progress transfers retain
    their existing ownership and reuse fences. Active, finished and expired
    hints leave blocks in their ordinary engine eviction order.
    """
    positions: Dict[int, int] = {}
    for offer in offers:
        if phases.get(offer.session_id) != "waiting":
            continue
        for position, block_id in enumerate(offer.block_ids):
            positions[block_id] = max(positions.get(block_id, -1), position)
    queue = pool.free_block_queue
    moved = 0
    for block_id in sorted(positions, key=positions.__getitem__, reverse=True):
        block = pool.blocks[block_id]
        if (
            block.ref_cnt
            or block.is_null
            or block.prev_free_block is None
            or block.next_free_block is None
        ):
            continue
        queue.remove(block)
        queue.append_n([block])
        moved += 1
    return moved
