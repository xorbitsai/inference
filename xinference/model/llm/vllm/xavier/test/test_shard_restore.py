# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
from unittest.mock import AsyncMock

import pytest
import torch

from ....xavier.backends.torch.backend import create_snapshot_backend
from ....xavier.tests.utils import mock_lmcache_backend
from ..shard_restore import ShardRestore

pytestmark = pytest.mark.asyncio


async def test_shards_restore_more_pages_than_fit_in_l1(monkeypatch):
    monkeypatch.delenv("XAVIER_LMCACHE_BORROW_BYTES", raising=False)
    backend, _ = mock_lmcache_backend(monkeypatch, cpu_bytes=4 * 4096)
    schema = {name: ((2,), torch.float32) for name in ("row@tp0", "row@tp1")}
    store = create_snapshot_backend(8, **backend, schema=schema)
    keys = [41, 13, 9, 27, 60]
    values = torch.arange(20, dtype=torch.float32).reshape(2, 5, 2)
    for i, key in enumerate(keys):
        for shard, name in enumerate(schema):
            store.stage(name, [key], values[shard, i : i + 1])
        assert store.publish([key], set(schema)) == [key]
    assert store.capacity == 4
    assert not await store.prefetch(keys)

    async def reserve(lease, batch):
        return await store.prefetch(batch) and store.reserve(lease, batch)

    restore = ShardRestore("1:r", keys, 2, 2, reserve, store.release)

    async def read(shard):
        rows = []
        start = 0
        while start < len(keys):
            end = await restore.acquire(shard, start)
            assert start < end <= start + 2
            rows.append(store.read(f"row@tp{shard}", keys[start:end]))
            start = end
        restore.worker_left()
        return torch.cat(rows)

    try:
        result = await asyncio.wait_for(asyncio.gather(read(0), read(1)), 5)
        assert torch.equal(torch.stack(result), values)
        assert store.get_stats()["l2_hits"] == len(keys)
    finally:
        await restore.close()
        assert not store.leases and not store.blocks
        await store.close()


async def test_fast_shard_waits_for_slow_reader_before_releasing_window():
    reserve = AsyncMock(return_value=True)
    released = []
    restore = ShardRestore("r", [10, 20, 30], 2, 1, reserve, released.append)
    try:
        assert await restore.acquire(0, 0) == 1
        assert await restore.acquire(0, 2) == 0  # Cannot skip a window.
        fast = asyncio.create_task(restore.acquire(0, 1))
        await asyncio.sleep(0)
        assert not fast.done() and not released
        assert reserve.await_count == 2  # Only one window ahead.
        assert await asyncio.wait_for(restore.acquire(0, 1), 1) == 0  # Duplicate.
        # A shard that never got this window cannot acknowledge it.
        assert await asyncio.wait_for(restore.acquire(1, 1), 1) == 0
        assert await restore.acquire(1, 0) == 1
        assert not released
        assert await asyncio.wait_for(restore.acquire(1, 1), 1) == 2
        assert await asyncio.wait_for(fast, 1) == 2
        assert released == ["r:0"]
        assert await restore.acquire(1, 0) == 0  # Stale offset.
        last = asyncio.gather(restore.acquire(1, 2), restore.acquire(0, 2))
        assert await asyncio.wait_for(last, 1) == [3, 3]
        assert released == ["r:0", "r:1"]
        assert reserve.await_count == 3
    finally:
        await restore.close()
    assert released == ["r:0", "r:1", "r:2"]


async def test_cancelled_waiter_does_not_cancel_a_shared_final_read():
    finish = asyncio.Event()
    released = []

    async def reserve(lease, keys):
        return await finish.wait()

    restore = ShardRestore("r", [1], 2, 1, reserve, released.append)
    try:
        waiter = asyncio.create_task(restore.acquire(0, 0))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        restore.worker_left()
        finish.set()
        assert await restore.acquire(1, 0) == 1
        assert not released
    finally:
        finish.set()
        await restore.close()
    assert released == ["r:0"]


async def test_early_departure_wakes_waiter_but_close_drains_pending_read():
    pending = asyncio.Event()
    finish = asyncio.Event()
    held = set()

    async def reserve(lease, keys):
        if keys == [2]:
            pending.set()
            await finish.wait()
        held.add(lease)
        return True

    restore = ShardRestore("r", [1, 2, 3], 2, 1, reserve, held.remove)
    assert await restore.acquire(0, 0) == 1
    await asyncio.wait_for(pending.wait(), 1)
    fast = asyncio.create_task(restore.acquire(0, 1))
    await asyncio.sleep(0)
    restore.worker_left()
    assert await asyncio.wait_for(fast, 1) == 0
    closing = asyncio.create_task(restore.close())
    await asyncio.sleep(0)
    assert not closing.done() and held == {"r:0"}
    finish.set()
    await asyncio.wait_for(closing, 1)
    assert not held


async def test_missing_second_window_fails_all_shards_without_reading_third():
    reserve = AsyncMock(side_effect=[True, False])
    released = []
    restore = ShardRestore("r", [11, 12, 13], 2, 1, reserve, released.append)
    try:
        for start, expected in [(0, 1), (1, 0)]:
            reads = asyncio.gather(*(restore.acquire(s, start) for s in range(2)))
            assert await asyncio.wait_for(reads, 1) == [expected, expected]
    finally:
        await restore.close()
    assert reserve.await_count == 2
    assert released == ["r:0", "r:1"]


async def test_missing_shard_ack_does_not_block_later_requests(monkeypatch):
    from .. import shard_restore

    monkeypatch.setattr(shard_restore, "_SHARD_BARRIER_TIMEOUT", 0.01)
    released = []
    restore = ShardRestore(
        "r", [1, 2], 2, 1, AsyncMock(return_value=True), released.append
    )
    try:
        assert await restore.acquire(0, 0) == 1
        assert await restore.acquire(1, 0) == 1
        assert await asyncio.wait_for(restore.acquire(0, 1), 1) == 0
        # A delayed worker might still be reading. Keep its pages until close.
        assert not released
        assert await restore.acquire(1, 1) == 0
    finally:
        await restore.close()
    assert released == ["r:0", "r:1"]


async def test_shutdown_drains_unbuffered_pack_before_returning_pages(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ..request_transfer import LayerRead
    from ..snapshot import KVSnapshotStore
    from ..transfer import TransferActor

    started, finish = asyncio.Event(), asyncio.Event()

    async def pack(write):
        started.set()
        await finish.wait()
        write()

    def start(actor, write):
        return asyncio.create_task(pack(write))

    monkeypatch.setattr(TransferActor, "_start_pack_write_v1", start)
    store = KVSnapshotStore(1)
    store.stage("K", [1], torch.full((1, 8), 7, dtype=torch.uint8))
    store.publish([1], {"K"})
    restore = SimpleNamespace(close=AsyncMock())
    actor = SimpleNamespace(
        _rank=1,
        _local_restores_v1={"1:r": restore},
        _snapshot_store=store,
        _layer_send_tasks_v1=set(),
        close_gpu_caches_v1=AsyncMock(),
        _context=Mock(),
    )
    actor._write_request_blocks_v1 = TransferActor._write_request_blocks_v1.__get__(
        actor
    )
    reads = [LayerRead("K", [1], [2], (8,), torch.uint8)]
    read = asyncio.create_task(TransferActor.read_request_blocks_v1(actor, 1, reads))
    await asyncio.wait_for(started.wait(), 1)
    closing = asyncio.create_task(TransferActor.__pre_destroy__(actor))
    try:
        await asyncio.sleep(0)
        assert not closing.done()
        restore.close.assert_not_awaited()
        with pytest.raises(RuntimeError, match="shutting down"):
            await TransferActor.read_request_blocks_v1(actor, 1, reads)
    finally:
        finish.set()
        payload, _ = await asyncio.gather(read, closing)
    assert payload.eq(7).all()
    restore.close.assert_awaited_once()
    assert not actor._local_read_tasks_v1


@pytest.mark.parametrize("borrow, pages", [(0, 16), (8192 * 6, 3), (1, 16)])
async def test_window_budgets_include_every_shard(monkeypatch, borrow, pages):
    monkeypatch.delenv("XAVIER_LMCACHE_BORROW_BYTES", raising=False)
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=64 * 8192)
    schema = {name: ((4096,), torch.uint8) for name in ("row@tp0", "row@tp1")}
    store = create_snapshot_backend(64, **backend, schema=schema)
    try:
        storages[0].borrow_bytes = borrow
        assert store.shard_read_window(65) == pages
        assert storages[0].read_headroom_bytes == pages * 8192
    finally:
        await store.close()


async def test_short_read_skips_barriers_only_with_borrow_and_l1_headroom(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.delenv("XAVIER_LMCACHE_BORROW_BYTES", raising=False)
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=64 * 8192)
    schema = {name: ((4096,), torch.uint8) for name in ("row@tp0", "row@tp1")}
    store = create_snapshot_backend(64, **backend, schema=schema)
    try:
        storage = storages[0]
        storage.borrow_bytes = 24 * 8192
        storage.manager = Mock()
        usage = storage.manager.get_l1_usage
        usage.return_value = (0, 64 * 8192)
        assert store.shard_read_window(24) == 24
        assert store.shard_read_window(25) == 12
        usage.return_value = (33 * 8192, 64 * 8192)
        assert store.shard_read_window(24) == 12
        usage.side_effect = RuntimeError("stats unavailable")
        assert store.shard_read_window(24) == 12
    finally:
        await store.close()


async def test_orphaned_shard_expires_only_after_pending_fetch(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ....xavier.backends.lmcache import LMCacheSnapshotBackend
    from .. import transfer

    finish = asyncio.Event()
    released = []
    store = Mock(spec=LMCacheSnapshotBackend)
    store.capacity = 4
    store.shard_read_window.return_value = 1

    async def reserve(lease, keys, schema):
        if keys == [2]:
            await finish.wait()
        return True

    actor = SimpleNamespace(
        _rank=1,
        _local_restores_v1={},
        _shard_releases_v1={},
        _kv_schema_v1=(16, {}, "auto"),
        _kv_schema_num_shards_v1=2,
        _snapshot_store=store,
        _cache_backend={"name": "lmcache", "config": {"read_timeout": 0.01}},
        prefetch_and_reserve_blocks_v1=reserve,
        release_blocks_v1=released.append,
    )
    monkeypatch.setattr(transfer, "_RESTORE_RELEASE_GRACE", 0)
    api = transfer.TransferActor
    assert await api.reserve_local_shard_window_v1(actor, "r", 0, 0, [1, 2]) == 1
    await api.release_remote_blocks_v1(actor, "r", {1: {}}, 0, 2)

    # The other worker vanished. The timer must still drain its prefetch.
    async def wait_expiry():
        while actor._restore_timers_v1:
            await asyncio.sleep(0.001)

    try:
        await asyncio.wait_for(wait_expiry(), 1)
        assert not actor._local_restores_v1 and not actor._shard_releases_v1
        assert not released and actor._closing_restores_v1
        assert not await api.reserve_local_shard_window_v1(actor, "r", 1, 1, None)
    finally:
        finish.set()
        await asyncio.gather(*actor._closing_restores_v1)
    assert released == ["r:0", "r:1"]
    # A delayed release cannot leave a new partial record forever.
    await api.release_remote_blocks_v1(actor, "r", {1: {}}, 1, 2)
    await asyncio.wait_for(wait_expiry(), 1)
    assert not actor._shard_releases_v1 and not actor._closing_restores_v1
    assert released == ["r:0", "r:1"]


async def test_disconnected_pack_keeps_borrowed_pages_until_last_copy(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ....xavier.backends.lmcache import _ReadHold
    from ..request_transfer import LayerRead
    from ..transfer import TransferActor

    backend, _ = mock_lmcache_backend(monkeypatch)
    store = create_snapshot_backend(4, **backend, schema={"K": ((8,), torch.uint8)})
    store.stage("K", [1], torch.full((1, 8), 7, dtype=torch.uint8))
    assert store.publish([1], {"K"}) == [1]
    assert await store.prefetch([1]) and store.reserve("r:0", [1])
    release = Mock()
    store._page_holds[1] = _ReadHold(release, {1}, 8, float("inf"))
    actor = SimpleNamespace(_snapshot_store=store, _rank=1)
    started = asyncio.Event()
    gates = [asyncio.Event(), asyncio.Event()]
    copies = []

    def start(actor, write):
        gate = gates[len(copies)]

        async def pack():
            if len(copies) == 2:
                started.set()
            await gate.wait()
            write()

        copies.append(asyncio.create_task(pack()))
        return copies[-1]

    monkeypatch.setattr(TransferActor, "_start_pack_write_v1", start)
    reads = [LayerRead("K", [1], [2], (8,), torch.uint8)]
    targets = [torch.empty(8, dtype=torch.uint8) for _ in gates]
    jobs = [
        asyncio.create_task(TransferActor._write_request_blocks_v1(actor, reads, t, 1))
        for t in targets
    ]
    try:
        await asyncio.wait_for(started.wait(), 2)
        store.release("r:0")
        assert not store.leases and not store._page_holds
        release.assert_not_called()
        gates[0].set()
        await jobs[0]
        release.assert_not_called()
    finally:
        for gate in gates:
            gate.set()
        await asyncio.gather(*jobs)
        await store.close()
    release.assert_called_once_with()
    assert all(t.eq(7).all() for t in targets)
