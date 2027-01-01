# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

from ....xavier.backends.bytes.hybrid import XavierHybridCacheActor

NS = "cache"
A, B, C = ("a" * 64, "b" * 64, "c" * 64)


@pytest.fixture
def marker():
    r, w = os.pipe()
    stat = os.fstat(r)
    try:
        yield (os.getpid(), r, stat.st_dev, stat.st_ino)
    finally:
        os.close(r)
        os.close(w)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared pages")
@pytest.mark.asyncio
async def test_mapped_and_rpc_peers_share_the_same_pinned_pages(marker):
    from ....xavier.backends.torch.shared_pages import map_pages

    cache = XavierHybridCacheActor(16)
    meta = (await cache.configure_pages(NS, 8))["hybrid_pages"]
    nonce = meta["nonce"]
    data = map_pages(meta["path"], bytes.fromhex(nonce), 8, 2).numpy()
    try:
        assert await cache.put(NS, [A], [b"a" * 8]) == [True]
        ticket, slots = await cache.reserve_pages(NS, nonce, [A, B], True, marker)
        assert slots[0] == -1
        data[slots[1]] = 5
        assert cache.contains(NS, [A, B]) == [True, False]
        assert await cache.put(NS, [C], [b"c" * 8]) == [False]
        assert cache.finish_pages(NS, ticket, True)
        assert not cache.finish_pages(NS, ticket, True)
        assert await cache.get(NS, [B]) == [bytes([5]) * 8]
        ticket, slots = await cache.reserve_pages(NS, nonce, [A, B], False, marker)
        assert data[slots[0]].tobytes() == b"a" * 8
        assert await cache.put(NS, [C], [b"c" * 8]) == [False]
        assert cache.finish_pages(NS, ticket, True)
        assert await cache.put(NS, [C], [b"c" * 8]) == [True]
        assert cache.contains(NS, [A, B, C]) == [True, False, True]
        assert cache.exists(NS, [A, B, C]) == 1
        cache.touch(NS, [A])
        assert await cache.get(NS, [C], refresh=False) == [b"c" * 8]
        assert await cache.put(NS, [B], [b"b" * 8]) == [True]
        assert cache.contains(NS, [A, B, C]) == [True, True, False]
        assert cache.get_stats()["active_transfers"] == 0
        assert cache.get_stats()["evicted_pages"] == 2
        assert not cache._pages
        with pytest.raises(ValueError):
            await cache.reserve_pages(NS, "stale", [A], False, marker)
        with pytest.raises(ValueError):
            await cache.reserve_pages("other", nonce, [A], False, marker)
    finally:
        await cache.__pre_destroy__()
    assert not os.path.exists(meta["path"])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared pages")
@pytest.mark.asyncio
async def test_lost_reply_does_not_leak_or_commit_a_reused_slot(marker):
    cache = XavierHybridCacheActor(8)
    nonce = (await cache.configure_pages(NS, 8))["hybrid_pages"]["nonce"]
    try:
        r, w = os.pipe()
        stat = os.fstat(r)
        try:
            stale, _ = await cache.reserve_pages(
                NS, nonce, [A], True, (os.getpid(), r, stat.st_dev, stat.st_ino)
            )
            assert await cache.reserve_pages(NS, nonce, [B], True, marker) is None
        finally:
            os.close(r)
            os.close(w)
        with patch("xinference.model.llm.xavier.backends.bytes.hybrid.os") as proc:
            proc.stat.side_effect = PermissionError
            assert await cache.put(NS, [B], [b"b" * 8]) == [False]
            assert stale in cache._active
        live, _ = await cache.reserve_pages(NS, nonce, [B], True, marker)
        assert not cache.finish_pages(NS, stale, True)
        assert cache.finish_pages(NS, live, False) is False
        assert cache.contains(NS, [A, B]) == [False, False]
        assert await cache.put(NS, [C], [b"c" * 8]) == [True]
    finally:
        await cache.__pre_destroy__()


@pytest.mark.asyncio
async def test_missing_shm_uses_bytes_and_stays_on_bytes():
    cache = XavierHybridCacheActor(16)
    with patch(
        "xinference.model.llm.xavier.backends.torch.shared_pages.SharedPageArena",
        side_effect=OSError,
    ):
        assert "hybrid_pages" not in (await cache.configure_pages(NS, 8))
    assert await cache.put(NS, [A], [b"A" * 8]) == [True]
    assert "hybrid_pages" not in (await cache.configure_pages(NS, 8))
    assert await cache.get(NS, [A]) == [b"A" * 8]
    await cache.__pre_destroy__()


@pytest.mark.asyncio
async def test_real_tier_copies_distinct_groups_and_releases_after_failure():
    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    import xoscar as xo
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key

    from .test_offload_tier import _make_tier, _transfer

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierHybridCacheActor, 32, address=pool.external_address, uid=b"pages"
        )
        rows = np.arange(32, dtype=np.uint8).reshape(4, 8)
        tier = _make_tier(rows, actor.address, actor.uid)
        keys = [make_offload_key(b"prefix", g) for g in (0, 1)]
        ctx = ReqContext(req_id="test")

        async def transfer(ids, read):
            return await asyncio.to_thread(_transfer, tier, keys, ids, read, ctx)

        try:
            assert (await transfer([0, 1], False)).success
            assert not (await transfer([2, 5], True)).success
            assert (await actor.get_stats())["active_transfers"] == 0
            assert (await transfer([2, 3], True)).success
            np.testing.assert_array_equal(rows[:2], rows[2:])
        finally:
            await asyncio.to_thread(tier.shutdown)
            await xo.destroy_actor(actor)


def test_query_bypasses_blocked_write_and_owns_its_loop(monkeypatch):
    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    import threading

    from vllm.v1.kv_offload.base import ReqContext, make_offload_key
    from vllm.v1.kv_offload.tiering.base import TransferJob

    from .. import offload_tier
    from .test_offload_tier import _make_tier

    ready = threading.Event()
    queried = threading.Event()
    resume = threading.Event()
    owners = []

    class Ref:
        async def configure_pages(self, *_):
            self.loop = asyncio.get_running_loop()
            owners.append((threading.get_ident(), self.loop))
            return {}

        async def contains(self, *_):
            assert self.loop is asyncio.get_running_loop()
            queried.set()
            return [False]

        async def put(self, *_):
            assert self.loop is asyncio.get_running_loop()
            ready.set()
            assert resume.wait(10)
            return [True]

    async def actor_ref(**kwargs):
        return Ref()

    monkeypatch.setattr(offload_tier.xo, "actor_ref", actor_ref)
    tier = _make_tier(np.ones((2, 8), dtype=np.uint8), "unused", b"test")
    ctx = ReqContext(req_id="r")
    keys = [make_offload_key(b"a", 0)]
    try:
        tier.submit_store(TransferJob(0, keys, np.array([1]), False, ctx))
        assert ready.wait(5)
        key = make_offload_key(b"b", 1)
        assert tier.lookup(key, ctx) is offload_tier.LookupResult.RETRY
        tier.on_schedule_end(None)
        assert queried.wait(3)
        assert tier.has_pending_work()
        assert (
            len(owners) == 2
            and owners[0][0] != owners[1][0]
            and owners[0][1] is not owners[1][1]
        )
    finally:
        resume.set()
        tier.shutdown()
        tier.shutdown()
    assert all(loop.is_closed() for _, loop in owners)


def test_lookup_batches_release_loops_on_failure_and_thread_changes(monkeypatch):
    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm.v1.kv_offload.base import ReqContext, make_offload_key

    from .. import offload_tier
    from .test_offload_tier import _make_tier

    refs = []
    loops = []

    class Ref:
        async def configure_pages(self, *_):
            self.owner = threading.current_thread()
            return {}

        async def contains(self, *_):
            assert threading.current_thread() is self.owner
            loops.append(asyncio.get_running_loop())
            if len(loops) == 2:
                raise RuntimeError("failed lookup")
            return [True]

    async def actor_ref(**kwargs):
        refs.append(Ref())
        return refs[-1]

    monkeypatch.setattr(offload_tier.xo, "actor_ref", actor_ref)
    tier = _make_tier(np.ones((2, 8), dtype=np.uint8), "unused", b"test")

    def batch():
        return tier._lookup.batch_lookup(
            [make_offload_key(b"x", 1)], ReqContext(req_id="x")
        )

    try:
        with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(1) as other:
            assert pool.submit(batch).result(timeout=5) == [True]
            assert loops[0].is_closed()
            with pytest.raises(RuntimeError, match="failed lookup"):
                pool.submit(batch).result(timeout=5)
            assert loops[1].is_closed() and len(refs) == 1
            assert pool.submit(batch).result(timeout=5) == [True]
            assert other.submit(batch).result(timeout=5) == [True]
            assert len(refs) == 3 and all(loop.is_closed() for loop in loops)
    finally:
        tier.shutdown()


def test_v035_hybrid_prefix_layout():
    interface = pytest.importorskip("vllm.v1.kv_cache_interface")
    if not hasattr(interface, "KVCacheLayerConfig"):
        pytest.skip("new cache group API")
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )

    from ..hybrid_gpu import _group_layout

    attention = interface.AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    recurrent = interface.MambaSpec(
        block_size=64, shapes=((2048,),), dtypes=(torch.bfloat16,)
    )
    a = FullAttentionManager.layer_config(attention)
    m = MambaManager.layer_config(recurrent, enable_prefix_caching=True)
    disabled = MambaManager.layer_config(recurrent, enable_prefix_caching=False)
    for lc in (a, m):
        assert _group_layout(interface.KVCacheGroup.from_layers({"layer": lc}))[0] == 64
    with pytest.raises(ValueError):
        _group_layout(interface.KVCacheGroup.from_layers({"layer": disabled}))


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared pages")
async def test_cancelled_rpc_write_drains_before_actor_shutdown(monkeypatch):
    import threading

    cache = XavierHybridCacheActor(8)
    await cache.configure_pages(NS, 8)
    started = threading.Event()
    resume = threading.Event()
    offload = asyncio.to_thread

    def pause(fn):
        started.set()
        assert resume.wait(5)
        return fn()

    async def blocked(fn):
        return await offload(pause, fn)

    monkeypatch.setattr(asyncio, "to_thread", blocked)
    pending = asyncio.create_task(cache.put(NS, [A], [b"X" * 8]))
    try:
        assert await offload(started.wait, 3)
        pending.cancel()
        closing = asyncio.create_task(cache.__pre_destroy__())
        await asyncio.sleep(0)
        assert not closing.done() and cache.get_stats()["active_transfers"] == 1
        assert cache.contains(NS, [A]) == [False]
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await closing
    assert not cache._active and not cache._copies


def test_shutdown_rejects_late_submissions_without_holding_a_copy_lock():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    from .test_offload_tier import _make_tier

    tier = _make_tier(np.ones((4, 8), dtype=np.uint8), "unused", b"test")
    started = threading.Event()
    release = threading.Event()

    def copy(_):
        started.set()
        assert release.wait(10)
        assert hasattr(tier, "_rows")

    closing = threading.Event()
    shutdown = tier._lookup.shutdown

    def begin_shutdown():
        closing.set()
        shutdown()

    tier._lookup.shutdown = begin_shutdown
    tier._transfer = copy
    tier.submit_store(None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            assert started.wait(5)
            close = pool.submit(tier.shutdown)
            assert closing.wait(3)
            assert tier._closed
            again = pool.submit(tier.shutdown)
            with pytest.raises(RuntimeError, match="closed"):
                tier.submit_load(None)
            assert not close.done() and not again.done()
        finally:
            release.set()
        close.result(timeout=5)
        again.result(timeout=5)
    assert not hasattr(tier, "_rows")


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared pages")
async def test_cancel_first_negotiation_does_not_split_the_store(monkeypatch):
    import threading

    started = threading.Event()
    resume = threading.Event()
    cache = XavierHybridCacheActor(64)
    allocate = cache._allocate

    def slow(*args):
        started.set()
        assert resume.wait(5)
        return allocate(*args)

    monkeypatch.setattr(cache, "_allocate", slow)
    first = asyncio.create_task(cache.configure_pages(NS, 8))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        another = asyncio.create_task(cache.configure_pages(NS, 8))
        await asyncio.sleep(0)
        assert not another.done()
    finally:
        resume.set()
    try:
        meta = await another
        assert (
            meta["hybrid_pages"] == (await cache.configure_pages(NS, 8))["hybrid_pages"]
        )
    finally:
        await cache.__pre_destroy__()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared pages")
@pytest.mark.asyncio
async def test_lazy_arena_grows_only_for_new_slots_and_keeps_existing_mapping(marker):
    from ....xavier.backends.torch.shared_pages import HEADER_BYTES, map_pages

    page = 1 << 20
    cache = XavierHybridCacheActor(64 * page)
    info = (await cache.configure_pages(NS, page))["hybrid_pages"]
    try:

        def backed(count):
            size = os.sysconf("SC_PAGE_SIZE")
            return (HEADER_BYTES + page * count + size - 1) // size * size

        def physical():
            return os.stat(info["path"]).st_blocks * 512

        assert physical() == backed(1)
        data = map_pages(info["path"], bytes.fromhex(info["nonce"]), page, 64).numpy()
        assert await cache.put(NS, [A], [b"a" * page]) == [True]
        pin, slots = await cache.reserve_pages(NS, info["nonce"], [A], False, marker)
        assert physical() == backed(1)
        with patch("os.posix_fallocate", side_effect=OSError("ENOSPC")):
            assert await cache.put(NS, [B], [b"b" * page]) == [False]
            assert not cache.contains(NS, [B])[0]
            assert await cache.put(NS, [B, C], [b"b" * page, b"c" * page]) == [
                False,
                False,
            ]
        assert data[slots[0], 0] == ord("a")
        assert cache.finish_pages(NS, pin, True)
        assert await cache.put(NS, [B, C], [b"b" * page, b"c" * page]) == [True, True]
        assert physical() == backed(3)
        assert cache.get_stats()["reserved_bytes"] == 3 * page
        assert await cache.put(NS, [B], [b"x" * page]) == [True]
        ticket, ids = await cache.reserve_pages(
            NS, info["nonce"], [A, B, C], False, marker
        )
        assert [data[i, 0] for i in ids] == [97, 98, 99]
        assert cache.finish_pages(NS, ticket, True)
        assert physical() == backed(3)
    finally:
        await cache.__pre_destroy__()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared pages")
@pytest.mark.asyncio
async def test_growth_single_flight_cancellation_and_close(monkeypatch):
    import threading

    cache = XavierHybridCacheActor(128)
    await cache.configure_pages(NS, 8)
    assert await cache.put(NS, [A], [b"a" * 8]) == [True]
    started = threading.Event()
    resume = threading.Event()
    reserve = os.posix_fallocate
    calls = []

    def blocked(fd, off, length):
        calls.append((off, length))
        started.set()
        assert resume.wait(5)
        reserve(fd, off, length)

    monkeypatch.setattr(os, "posix_fallocate", blocked)
    first = asyncio.create_task(cache.put(NS, [B], [b"b" * 8]))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        second = asyncio.create_task(cache.put(NS, [C], [b"c" * 8]))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert len(calls) == 1
        assert cache.contains(NS, [A, B, C]) == [True, False, False]
        closing = asyncio.create_task(cache.__pre_destroy__())
        await asyncio.sleep(0)
        assert not closing.done()
    finally:
        resume.set()
    assert await second == [False]
    await closing
    assert len(calls) == 1 and not cache._active


@pytest.mark.skipif(sys.platform != "linux", reason="Linux anonymous pages")
def test_mapping_pins_validated_fd_during_owner_reuse(monkeypatch):
    import tempfile

    import torch

    from ....xavier.backends.torch.shared_pages import HEADER_BYTES, _header, map_pages

    nonce = b"a" * 16
    with tempfile.TemporaryFile() as owner, tempfile.TemporaryFile() as other:
        for f, value in [(owner, b"x"), (other, b"y")]:
            f.write(_header(nonce, 8, 1))
            f.seek(HEADER_BYTES)
            f.write(value * 8)
            f.flush()
        path = f"/proc/{os.getpid()}/fd/{owner.fileno()}"
        original = torch.from_file

        def reopen(name, **kwargs):
            os.dup2(other.fileno(), owner.fileno())
            return original(name, **kwargs)

        monkeypatch.setattr(torch, "from_file", reopen)
        mapped = map_pages(path, nonce, 8, 1)
        assert mapped.numpy().tobytes() == b"x" * 8


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Linux anonymous pages")
async def test_expired_writer_cannot_evict_after_growth_failure(marker):
    cache = XavierHybridCacheActor(16)
    info = (await cache.configure_pages(NS, 8))["hybrid_pages"]
    try:
        assert await cache.put(NS, [A], [b"a" * 8]) == [True]
        with (
            patch("os.posix_fallocate", side_effect=OSError("ENOSPC")),
            patch(
                "xinference.model.llm.xavier.backends.bytes.hybrid._alive",
                side_effect=[True, False],
            ),
        ):
            assert (
                await cache.reserve_pages(NS, info["nonce"], [B], True, marker) is None
            )
        assert not cache._active
        assert await cache.get(NS, [A]) == [b"a" * 8]
    finally:
        await cache.__pre_destroy__()
