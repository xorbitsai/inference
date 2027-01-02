# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from ..backends import lmcache as module
from ..backends.config import normalize_cache_backend
from ..backends.torch.backend import create_snapshot_backend
from ..backends.torch.request_transfer import (
    LayerRead,
    copy_host_ranges,
    copy_host_rows,
    gather_host_rows,
    pack_reads,
    write_reads,
)
from ..backends.torch.snapshot import KVSnapshotStore
from .utils import DiskCacheActor, MemoryStorage, mock_lmcache_backend

# Fixtures replace the adapter in the module; tests of its copy-out use this.
LMCacheStorage = module._LMCacheStorage


def options(**overrides):
    return dict(
        cpu_bytes=8192,
        disk_bytes=32768,
        disk_path="/cache",
        read_timeout=1,
        **overrides,
    )


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(module, "_LMCacheStorage", MemoryStorage)
    return create_snapshot_backend(
        8,
        "lmcache",
        options(),
        namespace="deployment-rank1",
        schema={"K": ((4,), torch.float16), "V": ((4,), torch.bfloat16)},
    )


def publish(backend, keys):
    k = torch.arange(len(keys) * 4).reshape(len(keys), 4).half()
    v = (k + 100).bfloat16()
    backend.stage("K", keys, k)
    backend.stage("V", keys, v.view(torch.float16), logical_dtype=torch.bfloat16)
    return backend.publish(keys, {"K", "V"}), k, v


@pytest.mark.parametrize("backend", [None, "native"])
def test_default_backend_is_existing_native_store(backend):
    store = create_snapshot_backend(2, backend or "native")
    assert type(store) is KVSnapshotStore
    store.stage("K", [1], torch.ones(1, 2))
    store.publish([1], {"K"})
    assert store.ready_keys([1, 2, 1]) == [1]
    assert store.has_layer("K", [1], torch.float32)
    assert not store.has_layer("K", [1], torch.float16)
    assert store.reserve("1:read", [1])
    assert not store.can_stage({2, 3})
    store.release("1:read")
    assert store.can_stage({2, 3})


@pytest.mark.parametrize(
    "name,config",
    [
        ("unknown", None),
        ("native", {"cpu_bytes": 1}),
        ("lmcache", []),
        ("lmcache", {}),
        ("lmcache", {"disk_path": "relative", "disk_bytes": 8192}),
        ("lmcache", {"disk_path": "/cache", "disk_bytes": True}),
        (
            "lmcache",
            {"disk_path": "/cache", "disk_bytes": 8192, "read_timeout": float("nan")},
        ),
        ("lmcache", {"disk_path": "/cache", "disk_bytes": 8192, "unknown": 1}),
    ],
)
def test_invalid_backend_config(name, config):
    with pytest.raises(ValueError):
        normalize_cache_backend(name, config)


def test_partial_pages_are_never_published(backend):
    backend.stage("K", [1], torch.ones(1, 4).half())
    assert backend.publish([1], {"K", "V"}) == []
    assert backend.ready_keys([1]) == []
    assert not backend._storage.pages


@pytest.mark.asyncio
async def test_lmcache_roundtrip_and_read_leases(backend):
    accepted, k, v = publish(backend, [11, 22])
    assert accepted == [11, 22]
    assert not backend.blocks  # No second retained CPU cache.
    assert backend.ready_keys([11, 22]) == [11, 22]
    assert backend.publish([11, 22], {"K", "V"}) == [11, 22]  # Directory refresh.
    assert await backend.prefetch([11, 22])
    assert backend.reserve("1:r", [11, 22])
    assert torch.equal(backend.read("K", [11, 22]), k)
    assert torch.equal(backend.read("V", [11, 22]).view(torch.bfloat16), v)
    reads = [LayerRead("V", [11, 22], [0, 1], (4,), torch.float16, torch.bfloat16)]
    assert torch.equal(pack_reads(backend, reads), v.view(torch.uint8).reshape(-1))
    backend.release("1:r")
    assert not backend.blocks and not backend.leases
    assert backend.get_stats()["l2_hits"] == 2
    await backend.close()
    assert backend._storage.closed


@pytest.mark.asyncio
async def test_overlapping_leases_keep_independent_read_copies(backend):
    publish(backend, [1, 2])
    assert await backend.prefetch([1, 2])
    assert backend.reserve("1:a", [1, 2])
    assert backend.reserve("2:b", [2])
    backend.release_consumer(1)
    assert backend.ready == {2}
    backend.release_consumer(2)
    assert not backend.ready


@pytest.mark.asyncio
async def test_lmcache_eviction_is_miss_and_invalidates_directory(backend):
    publish(backend, [1, 2])
    del backend._storage.pages[1]
    assert not await backend.prefetch([1, 2])
    assert backend.ready_keys([1, 2]) == [2]
    assert backend.take_evicted() == [1]
    assert not backend.reserve("r", [1])


@pytest.mark.asyncio
async def test_concurrent_prefetch_waits_for_active_read(backend):
    _, k, v = publish(backend, [1, 2])
    entered, release = threading.Event(), threading.Event()
    original = backend._storage.load
    active = peak = 0

    def slow(keys):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            entered.set()
            assert release.wait(5)
            return original(keys)
        finally:
            active -= 1

    backend._storage.load = slow
    reads = [asyncio.create_task(backend.prefetch([1]))]
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        reads.append(asyncio.create_task(backend.prefetch([2])))
        await asyncio.sleep(0.01)
        assert not reads[1].done(), "A healthy concurrent read must not become a miss"
        release.set()
        assert await asyncio.gather(*reads) == [True, True]
        assert peak == 1
        assert backend.reserve("reader", [1, 2])
        assert torch.equal(backend.read("K", [1, 2]), k)
        assert torch.equal(backend.read("V", [1, 2]).view(torch.bfloat16), v)
        backend.release("reader")
    finally:
        release.set()
        await asyncio.gather(*reads, return_exceptions=True)
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_stopped_prefetch_waiter_does_not_cancel_owner(backend, cancel):
    publish(backend, [1, 2])
    entered, release = threading.Event(), threading.Event()
    original = backend._storage.load
    loads = []

    def slow(keys):
        loads.append(keys)
        entered.set()
        assert release.wait(5)
        return original(keys)

    backend._storage.load = slow
    owner = asyncio.create_task(backend.prefetch([1]))
    reads = [owner]
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        backend._config["read_timeout"] = 1 if cancel else 0.01
        waiter = asyncio.create_task(backend.prefetch([2]))
        reads.append(waiter)
        if cancel:
            await asyncio.sleep(0.01)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        else:
            assert not await waiter
            assert backend.get_stats()["timeouts"] == 1
        assert not owner.done()
        assert len(loads) == 1
        release.set()
        assert await owner
        assert await backend.prefetch([2])
    finally:
        release.set()
        await asyncio.gather(*reads, return_exceptions=True)
        await backend.close()


@pytest.mark.asyncio
async def test_lmcache_republishes_evicted_page_with_stale_directory(backend):
    keys = [1, 2]
    _, k, v = publish(backend, keys)
    del backend._storage.pages[1]
    assert backend.ready_keys(keys) == keys
    assert backend.publish(keys, {"K", "V"}) == keys
    assert 1 not in backend._storage.pages  # Metadata-only refresh.

    accepted, _, _ = publish(backend, keys)
    assert accepted == keys
    assert await backend.prefetch(keys)
    assert backend.reserve("1:read", keys)
    assert torch.equal(backend.read("K", keys), k)
    assert torch.equal(backend.read("V", keys).view(torch.bfloat16), v)
    backend.release("1:read")


@pytest.mark.asyncio
async def test_stale_prefetch_miss_preserves_republished_page(backend, monkeypatch):
    keys = [1, 2]
    publish(backend, keys)
    backend._storage.pages.clear()
    snapshot_taken, release = threading.Event(), threading.Event()
    load = backend._storage.load

    def delay_result(keys):
        result = load(keys)
        snapshot_taken.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(backend._storage, "load", delay_result)
    backend._config["read_timeout"] = 5
    read = asyncio.create_task(backend.prefetch(keys))
    try:
        assert await asyncio.to_thread(snapshot_taken.wait, 1)
        accepted, k, v = publish(backend, [1])
        assert accepted == [1]
        assert backend.publish([2], {"K", "V"}) == [2]  # Metadata only.
    finally:
        release.set()
        await read

    assert not read.result()
    assert backend.ready_keys(keys) == [1]
    assert backend.take_evicted() == [2]
    assert await backend.prefetch([1])
    assert backend.reserve("1:read", [1])
    assert torch.equal(backend.read("K", [1]), k)
    assert torch.equal(backend.read("V", [1]).view(torch.bfloat16), v)
    backend.release("1:read")


@pytest.mark.asyncio
async def test_prefetch_pressure_does_not_evict_active_reader(backend):
    publish(backend, [1, 2])
    assert await backend.prefetch([1])
    assert backend.reserve("1:a", [1])
    publish(backend, [3])
    assert not await backend.prefetch([2, 3])  # Two-slot transient budget.
    assert backend.has_layer("K", [1])
    backend.release("1:a")
    assert await backend.prefetch([2, 3])


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_timed_out_or_cancelled_read_is_drained_and_bounded(backend, cancel):
    publish(backend, [1])
    release = threading.Event()
    original = backend._storage.load

    def slow(keys):
        release.wait(5)
        return original(keys)

    backend._storage.load = slow
    backend._config["read_timeout"] = 0.01 if not cancel else 5
    read = asyncio.create_task(backend.prefetch([1]))
    await asyncio.sleep(0.02)
    if cancel:
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
    else:
        assert not await read
    assert not await backend.prefetch([1])  # No unbounded queue of I/O jobs.
    assert not backend.leases
    release.set()
    await backend._pending
    await backend.close()


def test_packed_export_owns_pages_independently(backend):
    packed = torch.arange(32, dtype=torch.uint8).reshape(2, 16)
    layers = [("K", (4,), torch.float16, 0, 8), ("V", (4,), torch.bfloat16, 8, 8)]
    backend.stage_packed_blocks([1, 2], packed, layers, retain_storage=True)
    assert backend.publish([1, 2], {"K", "V"}) == [1, 2]
    assert not backend.blocks and not backend._packed_slabs
    packed.zero_()
    assert backend._storage.pages[2].sum() > 0


def test_publication_stores_pages_in_bounded_batches(monkeypatch):
    monkeypatch.setattr(module, "_COPY_CHUNK_BYTES", 32)  # Two pages a batch.
    backend = lmcache_backend(
        monkeypatch,
        {"K": ((4,), torch.float16), "V": ((4,), torch.bfloat16)},
        cpu_bytes=1 << 20,
    )
    batches = []
    store_pages = backend._storage.store_pages

    def record(pages):
        batches.append([(key, [type(part) for part in parts]) for key, parts in pages])
        return store_pages(pages)

    backend._storage.store_pages = record
    packed = torch.arange(48, dtype=torch.uint8).reshape(3, 16)
    layers = [("K", (4,), torch.float16, 0, 8), ("V", (4,), torch.bfloat16, 8, 8)]
    backend.stage_packed_blocks([1, 2, 3], packed, layers, retain_storage=True)
    assert backend.publish([1, 2, 3], {"K", "V"}) == [1, 2, 3]
    assert [[key for key, _ in batch] for batch in batches] == [[1, 2], [3]]
    assert all(kinds == [np.ndarray] * 2 for batch in batches for _, kinds in batch)
    # Packed layers arrive as NumPy views of the shared slab.
    assert backend._storage.pages[3].tolist() == list(range(32, 48))

    # Staged tensors are stored as they are, in schema order.
    _, k, v = publish(backend, [4])
    assert batches[-1] == [(4, [torch.Tensor, torch.Tensor])]
    assert (
        backend._storage.pages[4].tolist()
        == torch.cat(
            [k.view(torch.uint8).reshape(-1), v.view(torch.uint8).reshape(-1)]
        ).tolist()
    )


def page_storage(page_bytes=8, remote_capacity=None):
    storage = LMCacheStorage.__new__(LMCacheStorage)
    storage._page_bytes = page_bytes
    storage._layout_type = lambda shapes, dtypes: (shapes, dtypes)
    storage._layout = storage._layout_type([torch.Size([page_bytes])], [torch.uint8])
    storage._key = lambda key, page_bytes=None: ("object", key)
    storage._l1_owners_of = lambda reserved: dict.fromkeys(reserved, 0)
    storage._remote_lock = threading.Lock()
    storage._remote_pins = Counter()
    storage._evicting_remote = None
    storage._remote_keys = None if remote_capacity is None else OrderedDict()
    storage._remote_capacity = remote_capacity
    calls = SimpleNamespace(
        reserved=[], layouts=[], finished=[], refuse=set(), objects={}, locked=set()
    )

    def reserve_write(keys, layout):
        calls.reserved.append(list(keys))
        calls.layouts.append(layout)
        (shape,), (dtype,) = layout
        objects = {}
        for key in keys:
            # LMCache refuses keys whose earlier reservation is still locked.
            if key[1] in calls.refuse or key in calls.locked:
                continue
            memory = torch.zeros(shape, dtype=dtype)
            # Odd keys expose only a tensor, as some LMCache objects do.
            objects[key] = (
                SimpleNamespace(tensor=memory)
                if key[1] % 2
                else SimpleNamespace(
                    tensor=memory,
                    data_ptr=memory.data_ptr(),
                    get_size=memory.numel,
                )
            )
        calls.objects.update(objects)
        calls.locked.update(objects)
        return objects

    def finish_write(keys, owners):
        assert set(owners) == set(keys)
        calls.locked.difference_update(keys)
        calls.finished.append(list(keys))

    def abort_write(keys, owners):
        assert set(owners) == set(keys)
        calls.locked.difference_update(keys)

    storage.manager = SimpleNamespace(
        reserve_write=reserve_write,
        finish_write=finish_write,
        abort_write=abort_write,
    )
    return storage, calls


def test_storage_adapter_stores_pages_with_one_reservation():
    storage, calls = page_storage(remote_capacity=8)
    calls.refuse = {3}
    pages = [
        (
            key,
            [torch.full((4,), key, dtype=torch.uint8), np.full(4, 10 + key, np.uint8)],
        )
        for key in (1, 2, 3, 4)
    ]
    assert storage.store_pages(pages) == [1, 2, 4]
    assert calls.reserved == [[("object", key) for key in (1, 2, 3, 4)]]
    assert calls.finished == [[("object", key) for key in (1, 2, 4)]]
    for key in (1, 2, 4):
        assert (
            calls.objects[("object", key)].tensor.tolist() == [key] * 4 + [10 + key] * 4
        )
    # LMCache refused page 3, so it is not recorded as stored remotely.
    assert list(storage._remote_keys) == [1, 2, 4]

    # A page whose parts do not fill it exactly is never reserved.
    with pytest.raises(ValueError):
        storage.store_pages([(5, [torch.zeros(8, dtype=torch.uint8)]), (6, [])])
    with pytest.raises(ValueError):
        storage.store_pages([(5, [torch.zeros((2, 8), dtype=torch.uint8)[:, :4]])])
    assert len(calls.reserved) == 1
    assert storage.store(6, torch.ones(8, dtype=torch.uint8))


def test_storage_adapter_round_trips_different_page_layouts():
    storage, calls = page_storage(page_bytes=7)
    storage._closed = threading.Event()
    storage._alignment = 1
    storage._copy_executor = None
    storage._group_type = lambda *args: args
    storage._spec_type = lambda groups, **kwargs: groups
    bitmap = SimpleNamespace(get_indices_list=lambda: [0])
    result = SimpleNamespace(
        hit_cells=[bitmap], found_cells=[bitmap], l1_hit_count=1, l2_hit_count=0
    )

    @contextmanager
    def read(keys):
        # Expose host addresses so the adapter has to use the requested size
        # to copy out each page.
        yield [
            SimpleNamespace(data_ptr=obj.data_ptr, get_size=obj.get_size)
            for obj in (calls.objects[key] for key in keys)
        ]

    def finish_read(keys):
        for key in keys:
            calls.objects[key].tensor.zero_()

    prefetch = Mock(return_value="task")
    storage.manager.submit_prefetch_task = prefetch
    storage.manager.wait_prefetch_status = lambda *args: True
    storage.manager.query_prefetch_status = lambda task: result
    storage.manager.read_prefetched_results = read
    storage.manager.finish_read_prefetched = finish_read

    for key, payload in ((2, b"tp-0"), (4, b"swa-tp0")):
        page_bytes = len(payload)
        layout = ([torch.Size([page_bytes])], [torch.uint8])
        parts = [np.frombuffer(payload, dtype=np.uint8)]
        assert storage.store_pages([(key, parts)], page_bytes=page_bytes) == [key]
        assert calls.layouts[-1] == layout
        pages, absent, _, _ = storage.load([key], page_bytes=page_bytes)
        prefetch.assert_called_with([(calls.reserved[-1], 0, layout)])
        assert not absent
        assert pages[key].shape == (page_bytes,)
        assert pages[key].numpy().tobytes() == payload


def test_storage_adapter_aborts_the_batch_when_a_copy_fails(monkeypatch):
    storage, calls = page_storage(remote_capacity=8)
    page_ranges = storage._page_ranges

    def fail_on_second(obj, parts, page_bytes):
        if obj is calls.objects[("object", 2)]:
            raise RuntimeError("copy failed")
        return page_ranges(obj, parts, page_bytes)

    monkeypatch.setattr(storage, "_page_ranges", fail_on_second)
    pages = [(key, [torch.full((8,), key, dtype=torch.uint8)]) for key in (1, 2, 3)]
    with pytest.raises(RuntimeError, match="copy failed"):
        storage.store_pages(pages)
    # The batch is copied at once, so none of it is admitted or leaves a trace.
    assert not calls.finished
    assert not storage._remote_keys
    assert not calls.locked
    monkeypatch.setattr(storage, "_page_ranges", page_ranges)
    assert storage.store_pages(pages) == [1, 2, 3]

    # LMCache before 0.5.9 discards through the L1 manager that reserved them.
    storage, calls = page_storage()
    discarded = []
    storage.manager.abort_write = None
    storage.manager._l1_managers_by_id = {
        0: SimpleNamespace(
            finish_write_and_delete=lambda keys, tag: discarded.append((keys, tag))
        )
    }
    monkeypatch.setattr(
        storage, "_page_ranges", Mock(side_effect=RuntimeError("copy failed"))
    )
    with pytest.raises(RuntimeError, match="copy failed"):
        storage.store_pages(pages[:2])
    assert discarded == [([("object", 1), ("object", 2)], "storage_manager")]


def test_host_row_copies_own_their_memory():
    packed = torch.arange(24, dtype=torch.uint8)
    rows = copy_host_rows(packed, 2, 8)
    packed.zero_()  # The worker reuses its buffer once the copy returns.
    assert [row.tolist() for row in rows] == [list(range(8)), list(range(8, 16))]
    assert all(row.untyped_storage().nbytes() == 8 for row in rows)
    rows = copy_host_rows(np.arange(16, dtype=np.uint8), 1, 16)
    assert rows[0].tolist() == list(range(16))
    with pytest.raises(ValueError):
        copy_host_rows(packed, 4, 8)
    with pytest.raises(ValueError):
        copy_host_rows(packed.view(3, 8)[:, :4], 1, 4)


@pytest.mark.parametrize("nbytes", [0, 5, 4096, 524272, 1_700_003])
def test_host_ranges_are_copied_exactly(nbytes):
    sources = [
        np.random.default_rng(seed).integers(0, 256, nbytes, dtype=np.uint8)
        for seed in range(3)
    ]
    # One spare byte on each side shows any write outside a range.
    target = np.full(3 * (nbytes + 2), 7, dtype=np.uint8)
    rows = target.reshape(3, nbytes + 2)
    copy_host_ranges(
        [
            (row.ctypes.data + 1, source.ctypes.data, nbytes)
            for row, source in zip(rows, sources)
        ]
    )
    for row, source in zip(rows, sources):
        assert np.array_equal(row[1:-1], source)
        assert row[0] == row[-1] == 7


def test_copy_host_ranges_batches_only_aligned_views(monkeypatch):
    nbytes = 524_272
    source = np.arange(nbytes + 32, dtype=np.uint8)
    targets = np.full((4, nbytes + 32), 7, dtype=np.uint8)
    offsets = [(0, 0), (1, 0), (0, 1), (8, 8)]
    foreach_copy = torch._foreach_copy_
    batches = []

    def check_alignment(dst, src):
        assert all(t.data_ptr() % 16 == 0 for t in dst + src)
        batches.append(len(dst))
        foreach_copy(dst, src)

    monkeypatch.setattr(torch, "_foreach_copy_", check_alignment)
    copy_host_ranges(
        [
            (row.ctypes.data + dst, source.ctypes.data + src, nbytes)
            for row, (dst, src) in zip(targets, offsets)
        ]
    )
    assert batches == [1]
    for row, (dst, src) in zip(targets, offsets):
        assert np.array_equal(row[dst : dst + nbytes], source[src : src + nbytes])
        assert np.all(row[:dst] == 7)
        assert np.all(row[dst + nbytes :] == 7)


@pytest.mark.parametrize(
    "field,l2,capacity,expected",
    [
        ("page", "filesystem", 17, 16384),
        ("page", "filesystem", 4, 8192),
        ("K", "filesystem", 17, 0),
        ("page", "mooncake", 17, 0),
    ],
)
def test_read_headroom_uses_one_aligned_disk_batch(
    monkeypatch, field, l2, capacity, expected
):
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=32 << 20)
    config = dict(backend["config"], storage_bytes=32 << 20, l2_backend=l2)
    module.LMCacheSnapshotBackend(
        capacity, config, "headroom", {field: ((4097,), torch.uint8)}
    )
    assert getattr(storages[0], "read_headroom_bytes", 0) == expected


@pytest.mark.parametrize(
    "case", ["pressure", "space", "l1", "disabled", "usage_error", "release_error"]
)
def test_storage_adapter_releases_every_successful_read_lock(case):
    storage = module._LMCacheStorage.__new__(module._LMCacheStorage)
    storage._closed = threading.Event()
    storage._remote_keys = None
    storage._key = lambda key, page_bytes=None: key
    storage._layout = None
    storage._page_bytes = 16
    storage._alignment = 1
    storage._copy_executor = None
    storage._group_type = lambda *args: args
    storage._spec_type = lambda *args, **kwargs: args
    storage.read_headroom_bytes = 0 if case == "disabled" else 4096
    both = SimpleNamespace(get_indices_list=lambda: [0, 1])
    disk = SimpleNamespace(get_indices_list=lambda: [1])
    result = SimpleNamespace(
        hit_cells=[both],
        found_cells=[both],
        l2_hit_cells=[disk],
        l1_hit_count=2 if case == "l1" else 1,
        l2_hit_count=0 if case == "l1" else 1,
    )
    events = []

    @contextmanager
    def read(keys):
        yield [SimpleNamespace(tensor=torch.ones(16, dtype=torch.uint8)) for _ in keys]

    def release(keys):
        events.append(("release", keys))
        if case == "release_error":
            raise RuntimeError("release failed")

    usage = Mock(
        return_value=(4096 if case == "space" else 8192, 8192),
        side_effect=RuntimeError("usage failed") if case == "usage_error" else None,
    )
    storage.manager = SimpleNamespace(
        submit_prefetch_task=lambda spec: "task",
        wait_prefetch_status=lambda *args: True,
        query_prefetch_status=lambda task: result,
        read_prefetched_results=read,
        finish_read_prefetched=lambda keys: events.append(("unlock", keys)),
        get_l1_usage=usage,
        delete_l1_keys=release,
    )
    pages, absent, _, _ = storage.load([1, 2, 3])
    assert set(pages) == {1, 2} and absent == {3}
    assert usage.called == (case not in ("l1", "disabled"))
    expected = [("unlock", [1, 2])]
    if case in ("pressure", "release_error"):
        expected.append(("release", [2]))
    assert events == expected


def test_storage_adapter_copies_pages_out_in_chunks(monkeypatch):
    monkeypatch.setattr(module, "_COPY_CHUNK_BYTES", 32)
    storage = module._LMCacheStorage.__new__(module._LMCacheStorage)
    storage._page_bytes = 16
    storage._alignment = 1
    storage._copy_executor = None
    pool = torch.arange(6, dtype=torch.uint8).repeat_interleave(16)
    # Adjacent and scattered pages, as LMCache's L1 allocator may return them.
    slots = [0, 1, 4, 2, 3]
    objects = [
        SimpleNamespace(data_ptr=pool[slot * 16 :].data_ptr(), get_size=lambda: 16)
        for slot in slots
    ]
    copies = storage._copy_out(objects)
    # Chunks are copied by the storage's copy threads.
    assert storage._copy_executor is not None
    storage._copy_executor.shutdown(wait=True)
    pool.zero_()  # LMCache may reuse its memory once the read ends.
    assert [int(page[0]) for page in copies] == slots
    assert all(int(page[-1]) == slot for page, slot in zip(copies, slots))
    assert all(page.shape == (16,) and page.is_contiguous() for page in copies)
    assert copies[0].untyped_storage().data_ptr() == (
        copies[1].untyped_storage().data_ptr()
    )
    assert copies[4].untyped_storage().nbytes() == 16

    # Objects that cannot expose exactly one page are copied one by one.
    source = torch.full((4, 4), 9, dtype=torch.uint8)
    (copy,) = storage._copy_out([SimpleNamespace(tensor=source)])
    source.zero_()
    assert copy.shape == (16,) and int(copy.sum()) == 9 * 16


def test_lmcache_copy_failure_keeps_read_lock_until_other_copies_finish(monkeypatch):
    monkeypatch.setattr(module, "_COPY_CHUNK_BYTES", 16)
    monkeypatch.setattr(module, "_COPY_THREADS", 2)
    monkeypatch.setattr(module.os, "cpu_count", lambda: 2)
    storage = LMCacheStorage.__new__(LMCacheStorage)
    storage._closed = threading.Event()
    storage._remote_keys = None
    storage._key = lambda key, page_bytes=None: key
    storage._layout = None
    storage._page_bytes = 16
    storage._alignment = 1
    storage._copy_executor = None
    storage._group_type = lambda *args: args
    storage._spec_type = lambda *args, **kwargs: args
    buffers = torch.empty((2, 16), dtype=torch.uint8)
    objects = [
        SimpleNamespace(data_ptr=row.data_ptr(), get_size=row.numel) for row in buffers
    ]
    slow_started = threading.Event()
    slow_finished = threading.Event()
    finish_slow = threading.Event()
    fast_failed = threading.Event()
    read_unlocked = threading.Event()

    def gather(addresses, nbytes, out):
        if addresses[0] == objects[0].data_ptr:
            assert slow_started.wait(5)
            fast_failed.set()
            raise RuntimeError("copy failed")
        slow_started.set()
        assert finish_slow.wait(5)
        slow_finished.set()

    @contextmanager
    def read(keys):
        try:
            yield objects
        finally:
            read_unlocked.set()
            assert slow_finished.is_set()

    monkeypatch.setattr(module, "gather_host_rows", gather)
    storage.manager = SimpleNamespace(
        submit_prefetch_task=lambda spec: "task",
        wait_prefetch_status=lambda *args: True,
        query_prefetch_status=lambda task: SimpleNamespace(
            hit_cells=[SimpleNamespace(get_indices_list=lambda: [0, 1])]
        ),
        read_prefetched_results=read,
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as caller:
            read_task = caller.submit(storage.load, [1, 2])
            try:
                assert fast_failed.wait(5)
                assert not read_unlocked.wait(0.1)
            finally:
                finish_slow.set()
            with pytest.raises(RuntimeError, match="copy failed"):
                read_task.result(timeout=5)
        assert read_unlocked.is_set()
    finally:
        if storage._copy_executor is not None:
            storage._copy_executor.shutdown(wait=True)


def lmcache_backend(monkeypatch, schema, **config):
    monkeypatch.setattr(module, "_LMCacheStorage", MemoryStorage)
    return create_snapshot_backend(
        8, "lmcache", {**options(), **config}, namespace="deployment", schema=schema
    )


def copy_out_like_lmcache(backend, alignment):
    """Serve the backend's reads through the real chunked copy-out."""
    adapter = LMCacheStorage.__new__(LMCacheStorage)
    adapter._page_bytes = backend._page_bytes
    adapter._alignment = alignment
    adapter._copy_executor = None
    load = backend._storage.load

    def chunked(keys):
        pages, absent, l1, l2 = load(keys)
        objects = [
            SimpleNamespace(data_ptr=page.data_ptr(), get_size=page.numel, tensor=page)
            for page in pages.values()
        ]
        return dict(zip(pages, adapter._copy_out(objects))), absent, l1, l2

    backend._storage.load = chunked


def live_bytes(store):
    storages = {
        tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
        for layers in store.blocks.values()
        for tensor in layers.values()
    }
    return sum(storages.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [1, 4])
async def test_lmcache_restores_mixed_dtype_pages_byte_for_byte(monkeypatch, width):
    # A 5-byte page cannot keep float32 aligned at every page of a chunk.
    schema = {"K": ((1,), torch.float32), "V": ((width,), torch.uint8)}
    backend = lmcache_backend(monkeypatch, schema)
    copy_out_like_lmcache(backend, alignment=4)
    keys = [1, 2]
    k = torch.tensor([[1.5], [-2.25]])
    v = torch.arange(2 * width, dtype=torch.uint8).view(2, width) + 7
    backend.stage("K", keys, k)
    backend.stage("V", keys, v)
    assert backend.publish(keys, {"K", "V"}) == keys

    assert await backend.prefetch(keys)
    assert backend.reserve("1:read", keys)
    assert torch.equal(backend.read("K", keys), k)
    assert torch.equal(backend.read("V", keys), v)
    shared = len(
        {backend.blocks[key]["K"].untyped_storage().data_ptr() for key in keys}
    )
    assert shared == (2 if width == 1 else 1)
    backend.release("1:read")
    assert not backend.blocks


@pytest.mark.asyncio
async def test_lmcache_charges_restored_chunks_until_every_page_is_released(
    monkeypatch,
):
    schema = {"K": ((4,), torch.float16), "V": ((4,), torch.bfloat16)}
    backend = lmcache_backend(monkeypatch, schema, cpu_bytes=4 * 4096)
    copy_out_like_lmcache(backend, alignment=2)
    assert backend.capacity == 4
    limit = backend.capacity * backend._page_bytes
    batches = [[0, 1, 2, 3], [4, 5, 6], [7, 8], [9]]
    data = {}
    for keys in batches:
        accepted, k, v = publish(backend, keys)
        assert accepted == keys
        data[tuple(keys)] = k, v

    # Unleased chunks are evicted whole to admit another restore.
    assert await backend.prefetch(batches[0])
    assert await backend.prefetch(batches[2])
    assert backend.ready == set(batches[2])
    assert live_bytes(backend) == 2 * backend._page_bytes
    # Republishing restored pages drops their chunk only after storing all.
    assert backend.publish(batches[2], {"K", "V"}) == batches[2]
    assert not backend.blocks and not backend._packed_slabs

    assert await backend.prefetch(batches[0])
    assert backend.reserve("1:all", batches[0])
    assert backend.reserve("2:first", batches[0][:1])
    backend.release("1:all")
    # The remaining lease keeps the whole chunk alive, so it stays charged.
    assert backend.ready == set(batches[0])
    assert backend._used_slots() == backend.capacity
    for keys in batches[1:]:
        assert not await backend.prefetch(keys)
        assert live_bytes(backend) <= limit
        assert backend._used_slots() <= backend.capacity
    assert backend.ready == set(batches[0])

    backend.release("2:first")
    assert not backend.blocks and backend._used_slots() == 0
    assert await backend.prefetch(batches[1])
    assert backend.reserve("3:read", batches[1])
    k, v = data[tuple(batches[1])]
    assert torch.equal(backend.read("K", batches[1]), k)
    assert torch.equal(backend.read("V", batches[1]).view(torch.bfloat16), v)
    assert live_bytes(backend) == 3 * backend._page_bytes
    backend.release("3:read")
    assert not backend.blocks and not backend._packed_slabs
    assert backend._used_slots() == 0


@pytest.mark.asyncio
async def test_lmcache_restore_replaces_partially_staged_page(backend):
    copy_out_like_lmcache(backend, alignment=2)
    keys = [1, 2]
    accepted, k, v = publish(backend, keys)
    assert accepted == keys

    backend.stage("K", [keys[0]], k[:1])
    assert await backend.prefetch(keys)
    assert backend.reserve("read", keys)
    assert live_bytes(backend) == backend.capacity * backend._page_bytes
    assert torch.equal(backend.read("K", keys), k)
    assert torch.equal(backend.read("V", keys).view(torch.bfloat16), v)
    backend.release("read")
    assert not backend.blocks and backend._used_slots() == 0
    await backend.close()


@pytest.mark.asyncio
async def test_lmcache_admission_charges_chunks_pinned_by_the_next_restore(monkeypatch):
    schema = {"K": ((4,), torch.float16), "V": ((4,), torch.bfloat16)}
    backend = lmcache_backend(monkeypatch, schema, cpu_bytes=4 * 4096)
    copy_out_like_lmcache(backend, alignment=2)
    assert publish(backend, [1, 2, 3, 4])[0] == [1, 2, 3, 4]
    assert publish(backend, [5])[0] == [5]

    assert await backend.prefetch([1, 2, 3])
    assert not await backend.prefetch([1, 4, 5])
    assert backend.ready == {1, 2, 3}
    assert live_bytes(backend) == 3 * backend._page_bytes
    assert backend._used_slots() == 3
    await backend.close()


def test_gather_host_rows_reads_only_the_given_rows():
    pool = torch.arange(6, dtype=torch.uint8).repeat_interleave(16)
    out = torch.empty(4 * 16, dtype=torch.uint8)
    gather_host_rows([pool[s * 16 :].data_ptr() for s in (4, 0, 5, 2)], 16, out)
    assert out.view(4, 16)[:, 0].tolist() == [4, 0, 5, 2]
    assert out.view(4, 16).min(dim=1).values.tolist() == [4, 0, 5, 2]

    # Layer slices of pages: rows of 4 bytes, 16 bytes apart, from two storages.
    pages = [torch.arange(32, dtype=torch.uint8).view(2, 16) + 100 * i for i in (0, 1)]
    blocks = [pages[1][1, 4:8], pages[0][0, 4:8], pages[0][1, 4:8]]
    out = torch.empty(12, dtype=torch.uint8)
    gather_host_rows([block.data_ptr() for block in blocks], 4, out)
    assert out.tolist() == torch.cat(blocks).tolist()

    # Aligned pages: rows of 12 bytes, 16 bytes apart, in runs and out of order.
    order = [3, 4, 5, 0, 1, 5, 2]
    out = torch.empty(len(order) * 12, dtype=torch.uint8)
    gather_host_rows([pool[s * 16 :].data_ptr() for s in order], 12, out)
    assert out.view(-1, 12).tolist() == [[s] * 12 for s in order]

    # Overlapping strides and a single row are plain copies too.
    out = torch.empty(16, dtype=torch.uint8)
    gather_host_rows([pool.data_ptr() + 3, pool.data_ptr() + 1], 8, out)
    assert out.tolist() == pool[3:11].tolist() + pool[1:9].tolist()
    out = torch.empty(16, dtype=torch.uint8)
    gather_host_rows([pool[16:].data_ptr()], 16, out)
    assert out.tolist() == [1] * 16
    with pytest.raises(ValueError):
        gather_host_rows([pool.data_ptr()], 8, torch.empty(16, dtype=torch.uint8))


def test_write_reads_gathers_blocks_in_read_order():
    pages = torch.arange(3 * 24, dtype=torch.int16).view(3, 24)
    # Two layers per page with different block sizes, as staged LMCache pages.
    first = [pages[i, :8].view(2, 4) for i in (2, 0)]
    second = [pages[i, 8:].view(4, 4) for i in (1, 2)]
    reads = [
        LayerRead("a", [1, 2], [0, 1], (2, 4), torch.int16),
        LayerRead("b", [3, 4], [0, 1], (4, 4), torch.int16),
    ]
    backing = torch.full(
        (sum(read.nbytes for read in reads) + 4,), 255, dtype=torch.uint8
    )
    out = backing[2:-2]
    write_reads([first, second], reads, out)
    expected = torch.cat([block.reshape(-1) for block in first + second])
    assert torch.equal(out.view(torch.int16), expected)
    assert backing[:2].tolist() == backing[-2:].tolist() == [255, 255]

    # Non-contiguous blocks keep the torch copy.
    strided = [pages[i, ::3] for i in (0, 1)]
    read = LayerRead("c", [5, 6], [0, 1], (8,), torch.int16)
    out = torch.empty(read.nbytes, dtype=torch.uint8)
    write_reads([strided], [read], out)
    assert torch.equal(out.view(torch.int16), torch.cat(strided))


def test_write_reads_copies_slab_row_views_in_few_copies(monkeypatch):
    from ..backends.torch import request_transfer

    # Restored layers are row views of a packed slab: contiguous rows of one
    # layer a slab row apart, as contiguous_layer_rows borrows them.
    slab = np.arange(4 * 20, dtype=np.uint8).reshape(4, 20)
    first = slab[1:3, 4:10]
    second = slab[0:4, 12:14]
    assert not first.flags.c_contiguous
    reads = [
        LayerRead("a", [1, 2], [0, 1], (6,), torch.uint8),
        LayerRead("b", [3, 4, 5, 6], [0, 1, 2, 3], (2,), torch.uint8),
    ]
    copies = []
    real_memmove = request_transfer._MEMMOVE
    real_gather = request_transfer.gather_host_rows

    def memmove(target, source, size):
        copies.append(("memmove", size))
        return real_memmove(target, source, size)

    def gather(addresses, nbytes, out):
        copies.append(("gather", len(addresses), nbytes))
        return real_gather(addresses, nbytes, out)

    monkeypatch.setattr(request_transfer, "_MEMMOVE", memmove)
    monkeypatch.setattr(request_transfer, "gather_host_rows", gather)
    backing = torch.full(
        (sum(read.nbytes for read in reads) + 4,), 255, dtype=torch.uint8
    )
    out = backing[2:-2]
    request_transfer.write_reads([first, second], reads, out)
    expected = np.concatenate([first.reshape(-1), second.reshape(-1)])
    assert out.numpy().tolist() == expected.tolist()
    assert backing[:2].tolist() == backing[-2:].tolist() == [255, 255]
    # One copy per run of equal rows, not one per row or per layer.
    assert copies == [("gather", 2, 6), ("gather", 4, 2)]

    # Contiguous arrays are one run; a mismatched total is rejected.
    out = torch.empty(12, dtype=torch.uint8)
    copies.clear()
    request_transfer.write_reads(
        [np.ascontiguousarray(first)],
        [LayerRead("a", [1, 2], [0, 1], (6,), torch.uint8)],
        out,
    )
    assert copies == [("memmove", 12)]
    with pytest.raises(ValueError):
        request_transfer.write_reads(
            [first],
            [LayerRead("a", [1, 2, 3], [0, 1, 2], (6,), torch.uint8)],
            torch.empty(18, dtype=torch.uint8),
        )


def test_gather_host_rows_needs_no_strided_temporary():
    import tracemalloc

    from ..backends.torch import request_transfer

    # Rows of padded slab columns: the gather stride differs from the row size,
    # and a plain take would copy the padding or the rows once more.
    slab = np.random.default_rng(0).integers(
        0, 256, size=(64, (1 << 16) + 512), dtype=np.uint8
    )
    parts = np.hsplit(slab[:, : 1 << 16], 16)
    addresses = [
        part.ctypes.data + row * slab.strides[0] for part in parts for row in range(64)
    ]
    nbytes = parts[0].shape[1]
    out = torch.empty(len(addresses) * nbytes, dtype=torch.uint8)
    tracemalloc.start()
    try:
        request_transfer.gather_host_rows(addresses, nbytes, out)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    expected = np.concatenate([part.reshape(-1) for part in parts])
    assert np.array_equal(out.numpy(), expected)
    assert out.numel() == 4 << 20
    assert peak < 1 << 20


def _require_real_lmcache():
    import sys

    if sys.platform != "linux" or not torch.cuda.is_available():
        pytest.skip("LMCache disk integration requires Linux CUDA")
    pytest.importorskip("lmcache")


async def _clear_l1_after_disk_writes(store, path, count):
    deadline = asyncio.get_running_loop().time() + 10
    manager = store._storage.manager
    while True:
        status = manager.report_status()
        if (
            len(list(path.rglob("*.data"))) >= count
            and all(
                not controller["pending_keys_count"]
                and not controller.get("queued_keys_count", 0)
                and not controller["in_flight_task_count"]
                for controller in status["store_controllers"].values()
            )
            and all(
                l1["read_locked_count"] == l1["write_locked_count"] == 0
                for l1 in status["l1_managers"].values()
            )
        ):
            # A writer can acquire a lock after the status snapshot. clear()
            # keeps locked objects, so verify the next read must go to disk.
            manager.clear()
            remaining = manager.report_status()["l1_managers"].values()
            if not any(l1["total_object_count"] for l1 in remaining):
                return
        assert (
            asyncio.get_running_loop().time() < deadline
        ), "Disk writes or L1 locks did not drain"
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_disk_read_waits_for_locked_l1_objects(tmp_path):
    (tmp_path / "page.data").touch()
    manager = Mock()
    store = SimpleNamespace(_storage=SimpleNamespace(manager=manager))
    idle = {
        "store_controllers": {
            "cpu": {"pending_keys_count": 0, "in_flight_task_count": 0}
        },
        "l1_managers": {"cpu": {"read_locked_count": 0, "write_locked_count": 0}},
    }
    manager.report_status.side_effect = [
        idle,
        {"l1_managers": {"cpu": {"total_object_count": 1}}},
        idle,
        {"l1_managers": {"cpu": {"total_object_count": 0}}},
    ]
    await _clear_l1_after_disk_writes(store, tmp_path, 1)
    assert manager.clear.call_args_list == [call(), call()]


@pytest.mark.asyncio
@pytest.mark.parametrize("read_mode", ["normal", "timeout", "cancel"])
async def test_lmcache_real_disk_roundtrip(tmp_path, read_mode):
    """Run automatically in a Linux CUDA environment with the optional extra."""
    _require_real_lmcache()
    config = dict(
        cpu_bytes=16 << 20,
        disk_bytes=32 << 20,
        disk_path=str(tmp_path),
        read_timeout=10,
    )
    store = create_snapshot_backend(
        8,
        "lmcache",
        config,
        namespace="disk-roundtrip",
        schema={"K": ((4,), torch.float16), "V": ((4,), torch.bfloat16)},
    )
    try:
        accepted, k, v = publish(store, [1, 2])
        assert accepted == [1, 2]
        await _clear_l1_after_disk_writes(store, tmp_path, 2)
        if read_mode == "timeout":
            store._config["read_timeout"] = 1e-9
            assert not await store.prefetch([1, 2])
            assert store.get_stats()["timeouts"] == 1
        elif read_mode == "cancel":
            reading = asyncio.create_task(store.prefetch([1, 2]))
            await asyncio.sleep(0)
            assert store._pending is not None
            reading.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reading
        if read_mode != "normal":
            pending = store._pending
            if pending is not None:
                await asyncio.shield(pending)
            assert not store.blocks and not store.leases
            # Drained reads must have released every LMCache lock. Otherwise
            # clear() retains those objects and the retry silently hits L1.
            store._storage.manager.clear()
            store._config["read_timeout"] = 10
        assert await store.prefetch([1, 2])
        assert store.reserve("1:disk", [1, 2])
        assert torch.equal(store.read("K", [1, 2]), k)
        assert torch.equal(store.read("V", [1, 2]).view(torch.bfloat16), v)
        assert store.get_stats()["l2_hits"] == 2
        store.release("1:disk")
    finally:
        await store.close()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_lmcache_real_l1_pressure_keeps_disk_candidates(tmp_path):
    _require_real_lmcache()
    page_bytes = 2 << 20
    store = create_snapshot_backend(
        8,
        "lmcache",
        dict(
            cpu_bytes=16 << 20,
            disk_bytes=64 << 20,
            disk_path=str(tmp_path),
            read_timeout=10,
        ),
        namespace="disk-admission",
        schema={"KV": ((page_bytes,), torch.uint8)},
    )
    payload = torch.ones(2, page_bytes, dtype=torch.uint8)
    payload[0].fill_(7)
    payload[1].fill_(123)
    try:
        store.stage("KV", [1, 2], payload)
        assert store.publish([1, 2], {"KV"}) == [1, 2]
        await _clear_l1_after_disk_writes(store, tmp_path, 2)
        manager = store._storage.manager
        held = {}
        # Keep the remaining DRAM write-locked, as during slow disk exports.
        for key in range(10, 30):
            reserved = manager.reserve_write(
                [store._storage._key(key)], store._storage._layout
            )
            if not reserved:
                break
            for obj in reserved.values():
                obj.tensor.zero_()
            held.update(reserved)
        assert held
        assert not await store.prefetch([1, 2])
        assert store.ready_keys([1, 2]) == [1, 2]
        assert store.take_evicted() == []
        store._storage.finish_write(held)
        await _clear_l1_after_disk_writes(store, tmp_path, 2 + len(held))
        assert await store.prefetch([1, 2])
        assert store.reserve("1:retry", [1, 2])
        assert torch.equal(store.read("KV", [1, 2]), payload)
        store.release("1:retry")
    finally:
        await store.close()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_prefetch_rejects_invalid_pages_before_modifying_residency(backend):
    publish(backend, [1, 2])
    backend._storage.pages[2] = torch.ones(16, dtype=torch.float16)
    with pytest.raises(ValueError, match="Invalid Xavier LMCache page"):
        await backend.prefetch([1, 2])
    assert not backend.blocks and not backend.leases
    assert backend._pending is None


@pytest.mark.asyncio
async def test_completed_read_job_does_not_retain_payload(backend):
    publish(backend, [1])
    assert await backend.prefetch([1])
    assert backend._pending is None
    assert backend.reserve("1:r", [1])
    backend.release("1:r")
    assert not backend.blocks


@pytest.mark.asyncio
async def test_shared_page_actor_bounds_reads_and_releases_copies(monkeypatch):
    from ..backends.torch.storage import XavierCacheActor
    from ..contract import KVCacheContract

    config, storages = mock_lmcache_backend(monkeypatch)
    actor = XavierCacheActor(8192, cache_backend=config)
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 2, 4, 4, "bfloat16"
    )
    namespace = actor.configure(contract.to_dict(), {"layout": "layer_first"})
    nbytes = contract.layer_nbytes * contract.num_layers
    page = torch.arange(nbytes, dtype=torch.int32).to(torch.uint8)
    assert actor.put(namespace, ["a", "b", "c"], [page] * 3) == [True] * 3
    # The disk candidate set can exceed L1; a single owned RPC result is bounded.
    assert actor.exists(namespace, ["a", "b", "c"]) == 3
    a, b, c = await actor.get(namespace, ["a", "b", "c"])
    assert torch.equal(a, page) and torch.equal(b, page) and c is None
    assert actor.get_stats()["used_bytes"] == 0
    assert not actor._store.leases
    a.zero_()
    assert torch.equal((await actor.get(namespace, ["a"]))[0], page)
    storages[0].pages.clear()
    assert await actor.get(namespace, ["a"]) == [None]
    assert actor.exists(namespace, ["a"]) == 0
    with pytest.raises(ValueError, match="P/D handoffs"):
        actor.prepare_handoff(namespace, ["b"])
    await actor.__pre_destroy__()
    assert storages[0].stopped and storages[0].closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,dtype", [("sglang", "float16"), ("trt-llm", "bfloat16")]
)
async def test_shared_actor_real_disk_roundtrip(tmp_path, engine, dtype):
    from ..contract import KVCacheContract

    _require_real_lmcache()
    config = dict(
        name="lmcache",
        config=dict(cpu_bytes=16 << 20, disk_bytes=32 << 20, disk_path=str(tmp_path)),
        namespace="shared-" + engine,
    )
    actor = DiskCacheActor(16 << 20, cache_backend=config)
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 4, 8, 16, dtype
    )
    try:
        namespace = actor.configure(
            contract.to_dict(), {"engine": engine, "layout": "layer_first"}
        )
        size = contract.layer_nbytes * contract.num_layers // 2
        pages = [
            (torch.arange(size, dtype=torch.float32) + offset)
            .to(getattr(torch, dtype))
            .view(torch.uint8)
            for offset in (0, 100)
        ]
        assert actor.put(namespace, ["first", "second"], pages) == [True, True]
        await actor.force_disk_reads()
        result = await actor.get(namespace, ["first", "second"])
        assert all(
            torch.equal(actual, expected) for actual, expected in zip(result, pages)
        )
        stats = actor.get_stats()
        assert stats["backend_stats"]["l2_hits"] == 2
        assert stats["used_bytes"] == 0
        assert not actor._store.leases
    finally:
        await actor.__pre_destroy__()
    assert not list(tmp_path.iterdir())


class BorrowingStorage(MemoryStorage):
    """Lends its own page tensors, as the adapter lends LMCache's L1 pages."""

    borrow_bytes = 1 << 30

    def __init__(self, *args):
        super().__init__(*args)
        self.locked = []
        self.delay = None
        self.hold_seconds = 30

    def load(self, keys, *, page_bytes=None, holds=None):
        if self.delay is not None:
            assert self.delay.wait(5)
        if holds is None:
            return super().load(keys, page_bytes=page_bytes)
        pages = {key: self.pages[key] for key in keys if key in self.pages}
        if pages:
            batch = tuple(pages)
            self.locked.append(batch)
            holds.append(
                module._ReadHold(
                    lambda: self.locked.remove(batch),
                    set(pages),
                    0,
                    time.monotonic() + self.hold_seconds,
                )
            )
        return pages, set(keys) - pages.keys(), 0, len(pages)


@pytest.fixture
def borrowing(monkeypatch):
    monkeypatch.setattr(module, "_LMCacheStorage", BorrowingStorage)
    return create_snapshot_backend(
        8,
        "lmcache",
        options(),
        namespace="deployment-rank1",
        schema={"K": ((4,), torch.float16), "V": ((4,), torch.bfloat16)},
    )


@pytest.mark.asyncio
async def test_lmcache_borrowed_pages_hold_read_locks_until_released(borrowing):
    storage = borrowing._storage
    _, k, v = publish(borrowing, [1, 2])
    assert await borrowing.prefetch([1, 2])
    assert storage.locked == [(1, 2)]
    # Staged pages are the storage's own memory, not copies of it.
    assert borrowing.blocks[1]["K"].data_ptr() == storage.pages[1].data_ptr()
    assert borrowing.reserve("1:a", [1, 2])
    assert borrowing.reserve("2:b", [2])
    assert torch.equal(borrowing.read("K", [1, 2]), k)
    assert torch.equal(borrowing.read("V", [1, 2]).view(torch.bfloat16), v)
    borrowing.release("1:a")
    # Page 2 is still leased, so the read locks stay.
    assert borrowing.ready == {2} and storage.locked == [(1, 2)]
    borrowing.release("2:b")
    assert not borrowing.blocks and storage.locked == []
    await borrowing.close()


@pytest.mark.asyncio
async def test_lmcache_evicting_borrowed_pages_releases_their_read_locks(borrowing):
    storage = borrowing._storage
    assert borrowing.capacity == 2
    publish(borrowing, [1, 2])
    publish(borrowing, [3, 4])
    assert await borrowing.prefetch([1, 2])
    assert await borrowing.prefetch([3, 4])
    assert borrowing.ready == {3, 4} and storage.locked == [(3, 4)]
    await borrowing.close()
    assert storage.locked == [] and storage.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["release", "consumer", "fence"])
async def test_rejected_reservation_returns_borrowed_pages_immediately(
    borrowing, cause
):
    from ...vllm.xavier.transfer import TransferActor

    actor = TransferActor.__new__(TransferActor)
    actor._rank = 1
    actor._snapshot_store = borrowing
    actor._kv_schema_v1 = (16, borrowing._schema, "auto")
    actor._snapshot_tracker_v1 = None
    publish(borrowing, [1, 2])
    storage = borrowing._storage
    storage.delay = threading.Event()
    pending = asyncio.create_task(
        actor.prefetch_and_reserve_blocks_v1("2:r", [1, 2], actor._kv_schema_v1)
    )
    try:
        await asyncio.sleep(0)
        assert borrowing._pending is not None
        if cause == "release":
            actor.release_blocks_v1("2:r")
        elif cause == "consumer":
            actor.release_consumer_leases_v1(2)
        else:
            actor.fence_peer_leases_v1(30)
        storage.delay.set()
        assert not await pending
        assert borrowing.get_stats()["l2_hits"] == 2
        # No timeout, unrelated read or later release should be needed.
        assert not borrowing.leases
        assert not storage.locked and not borrowing._page_holds
        assert not borrowing.ready and not borrowing.blocks
    finally:
        storage.delay.set()
        await borrowing.close()


@pytest.mark.asyncio
async def test_discard_unleased_borrows_preserves_other_prefetches(borrowing):
    publish(borrowing, [1, 2])
    try:
        assert await borrowing.prefetch([1])
        assert await borrowing.prefetch([2])
        borrowing.discard_unleased_borrows([2])
        assert borrowing.ready == {1}
        assert borrowing._storage.locked == [(1,)]
    finally:
        await borrowing.close()


@pytest.mark.asyncio
async def test_discard_unleased_borrows_respects_leases_and_pack_readers(borrowing):
    _, k, _ = publish(borrowing, [1, 2])
    try:
        assert await borrowing.prefetch([1, 2])
        assert borrowing.reserve("3:other", [1])
        with borrowing.hold_pack_sources([SimpleNamespace(keys=[2])]):
            borrowing.discard_unleased_borrows([1, 2])
            assert borrowing.ready == {1}
            assert torch.equal(borrowing.read("K", [1]), k[:1])
            borrowing.release("3:other")
            assert not borrowing._page_holds
            assert borrowing._storage.locked == [(1, 2)]
        assert not borrowing._storage.locked
    finally:
        await borrowing.close()


@pytest.mark.asyncio
async def test_lmcache_close_during_borrow_does_not_stage_pages(borrowing):
    storage = borrowing._storage
    publish(borrowing, [1])
    storage.delay = threading.Event()
    read = asyncio.create_task(borrowing.prefetch([1]))
    await asyncio.sleep(0)
    assert borrowing._pending is not None
    closing = asyncio.create_task(borrowing.close())
    await asyncio.sleep(0)
    assert storage.stopped and not storage.closed
    storage.delay.set()
    await closing
    assert read.done()
    assert not await read
    assert storage.closed and not storage.locked
    assert not borrowing.blocks and not borrowing.leases


@pytest.mark.asyncio
async def test_lmcache_abandoned_borrow_releases_read_locks(borrowing):
    storage = borrowing._storage
    publish(borrowing, [1])
    storage.delay = threading.Event()
    # The read outlives the 1 s read timeout; nobody stages what it returns.
    assert not await borrowing.prefetch([1])
    task = borrowing._pending
    storage.delay.set()
    await asyncio.gather(task, return_exceptions=True)
    for _ in range(3):
        await asyncio.sleep(0)
    assert storage.locked == [] and not borrowing.blocks
    await borrowing.close()


@pytest.mark.asyncio
async def test_lmcache_borrow_staging_failure_releases_read_locks(
    borrowing, monkeypatch
):
    storage = borrowing._storage
    publish(borrowing, [1, 2])

    def fail(*args, **kwargs):
        raise RuntimeError("staging failed")

    monkeypatch.setattr(KVSnapshotStore, "stage_owned", fail)
    with pytest.raises(RuntimeError, match="staging failed"):
        await borrowing.prefetch([1, 2])
    assert storage.locked == [] and not borrowing.blocks
    await borrowing.close()


@pytest.mark.asyncio
async def test_lmcache_expired_borrows_are_returned_unless_leased(borrowing):
    storage = borrowing._storage
    storage.hold_seconds = 0
    publish(borrowing, [1])
    assert await borrowing.prefetch([1])
    assert storage.locked == [(1,)]
    # A prefetch nobody leased is given back at the next expiry check.
    borrowing.release("unknown")
    assert storage.locked == [] and not borrowing.blocks

    assert await borrowing.prefetch([1])
    assert borrowing.reserve("1:read", [1])
    borrowing.release("unknown")
    # A reader is still copying from the page: it stays borrowed.
    assert storage.locked == [(1,)]
    borrowing.release("1:read")
    assert storage.locked == [] and not borrowing.blocks
    await borrowing.close()


def test_borrow_retains_pack_node_across_unknown_placement():
    storage = LMCacheStorage.__new__(LMCacheStorage)
    storage._borrow_lock = threading.Lock()
    storage._alignment = 1
    storage._borrowed_bytes = 0
    storage.borrow_bytes = 64
    storage.read_cpus = None
    storage._placement = Mock()
    storage._placement.cpus_near.side_effect = [None, frozenset({7}), None]
    storage._placement.pack_fallback.return_value = frozenset({3})
    pool = torch.arange(48, dtype=torch.uint8)
    for offset, expected in [(0, {3}), (16, {7}), (32, {7})]:
        ptr = pool[offset:].data_ptr()
        obj = SimpleNamespace(data_ptr=ptr, get_size=lambda: 16)
        (page,) = storage._borrow([obj], 16)
        assert page.data_ptr() == ptr
        assert storage.read_cpus == expected
    storage._placement.pack_fallback.assert_called_once_with(pool.data_ptr())


@pytest.mark.parametrize("budget", [1 << 20, 16])
def test_storage_adapter_borrows_pages_within_budget(budget):
    storage = LMCacheStorage.__new__(LMCacheStorage)
    storage._closed = threading.Event()
    storage._remote_keys = None
    storage._key = lambda key, page_bytes=None: key
    storage._layout = None
    storage._page_bytes = 16
    storage._alignment = 1
    storage._copy_executor = None
    storage._group_type = lambda *args: args
    storage._spec_type = lambda *args, **kwargs: args
    storage._read_timeout = 30
    storage._borrow_lock = threading.Lock()
    storage._borrowed_bytes = 0
    storage.borrow_bytes = budget
    storage._placement = SimpleNamespace(
        cpus_near=lambda address: {7} if address == objects[0].data_ptr else None
    )
    storage.read_cpus = None
    storage.read_headroom_bytes = 1
    pool = torch.arange(3, dtype=torch.uint8).repeat_interleave(16)
    objects = [
        SimpleNamespace(data_ptr=pool[slot * 16 :].data_ptr(), get_size=lambda: 16)
        for slot in (2, 0)
    ]
    events = []
    both = SimpleNamespace(get_indices_list=lambda: [0, 1])
    disk = SimpleNamespace(get_indices_list=lambda: [1])

    @contextmanager
    def read(keys):
        yield objects

    storage.manager = SimpleNamespace(
        submit_prefetch_task=lambda spec: "task",
        wait_prefetch_status=lambda *args: True,
        query_prefetch_status=lambda task: SimpleNamespace(
            hit_cells=[both],
            found_cells=[both],
            l2_hit_cells=[disk],
            l1_hit_count=1,
            l2_hit_count=1,
        ),
        read_prefetched_results=read,
        finish_read_prefetched=lambda keys: events.append(("unlock", keys)),
        get_l1_usage=lambda: (8192, 8192),
        delete_l1_keys=lambda keys: events.append(("delete", keys)),
    )
    holds = []
    pages, absent, _, _ = storage.load([1, 2], holds=holds)
    assert storage.read_cpus == ({7} if budget > 32 else None)
    assert not absent and [int(pages[key][0]) for key in (1, 2)] == [2, 0]
    try:
        if budget < 32:
            # Over budget: copied out, and the locks are released at once.
            assert not holds
            assert pages[1].data_ptr() != objects[0].data_ptr
            assert events == [("unlock", [1, 2]), ("delete", [2])]
            return
        (hold,) = holds
        assert pages[1].data_ptr() == objects[0].data_ptr
        assert storage._borrowed_bytes == 32 and not events
        hold.drop(1)
        assert not events
        hold.drop(2)
        # The disk hit is deleted only once its view is gone.
        assert events == [("unlock", [1, 2]), ("delete", [2])]
        assert storage._borrowed_bytes == 0
        hold.release()
        assert len(events) == 2
    finally:
        if storage._copy_executor is not None:
            storage._copy_executor.shutdown(wait=True)


class SlowStorage(MemoryStorage):
    """Holds each store until the test lets it go on."""

    def __init__(self, *args):
        super().__init__(*args)
        self.entered = threading.Event()
        self.proceed = threading.Event()
        self.stores = []

    def store_pages(self, pages, **kwargs):
        self.entered.set()
        assert self.proceed.wait(5)
        assert not self.closed
        self.stores.append([key for key, _ in pages])
        return super().store_pages(pages, **kwargs)


@pytest.fixture
def slow(monkeypatch):
    monkeypatch.setattr(module, "_LMCacheStorage", SlowStorage)
    return create_snapshot_backend(
        8,
        "lmcache",
        options(),
        namespace="deployment-rank1",
        schema={"K": ((4,), torch.float16), "V": ((4,), torch.bfloat16)},
    )


def stage(backend, keys):
    k = torch.arange(len(keys) * 4).reshape(len(keys), 4).half()
    backend.stage("K", keys, k)
    backend.stage("V", keys, (k + 100).bfloat16())
    return k


@pytest.mark.asyncio
async def test_lmcache_async_publish_stores_off_the_event_loop(slow):
    storage = slow._storage
    k = stage(slow, [1, 2])
    task = asyncio.create_task(slow.publish_async([1, 2], {"K", "V"}))
    # The loop keeps running while the store is blocked.
    while not storage.entered.is_set():
        await asyncio.sleep(0.001)
    assert not task.done()
    # A second shard's call neither stores nor reports the same pages.
    assert await slow.publish_async([1, 2], {"K", "V"}) == []
    # Another request may push the staged copies out meanwhile.
    slow._discard_resident(1)
    slow._discard_resident(2)
    slow.evicted.update([1, 2])
    storage.proceed.set()

    assert await task == [1, 2]
    assert sum(storage.stores, []) == [1, 2]
    assert slow.take_evicted() == []
    assert not slow.blocks and not slow._storing
    assert await slow.prefetch([1, 2]) and slow.reserve("1:a", [1, 2])
    assert torch.equal(slow.read("K", [1, 2]), k)
    await slow.close()


@pytest.mark.asyncio
async def test_lmcache_async_publish_keeps_pages_leased_meanwhile(slow):
    storage = slow._storage
    k = stage(slow, [1])
    task = asyncio.create_task(slow.publish_async([1], {"K", "V"}))
    while not storage.entered.is_set():
        await asyncio.sleep(0.001)
    assert slow.reserve("1:a", [1])
    storage.proceed.set()
    assert await task == [1]
    assert torch.equal(slow.read("K", [1]), k)
    slow.release("1:a")
    assert not slow.blocks
    await slow.close()


@pytest.mark.asyncio
async def test_lmcache_close_waits_for_an_async_publish(slow):
    storage = slow._storage
    stage(slow, [1])
    task = asyncio.create_task(slow.publish_async([1], {"K", "V"}))
    while not storage.entered.is_set():
        await asyncio.sleep(0.001)
    close = asyncio.create_task(slow.close())
    await asyncio.sleep(0.02)
    assert not close.done() and not storage.closed
    storage.proceed.set()
    await asyncio.gather(task, close)
    assert storage.closed
    assert await slow.publish_async([2], {"K", "V"}) == []


@pytest.mark.asyncio
async def test_lmcache_failed_async_publish_keeps_earlier_batches(slow, monkeypatch):
    storage = slow._storage
    storage.proceed.set()
    slow._store_batch = 1
    stage(slow, [1, 2])
    store = storage.store_pages

    def fail_on_second(pages, **kwargs):
        if pages[0][0] == 2:
            raise RuntimeError("full")
        return store(pages, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "store_pages", fail_on_second)
        assert await slow.publish_async([1, 2], {"K", "V"}) == [1]
    stage(slow, [2])
    assert await slow.publish_async([2], {"K", "V"}) == [2]
    await slow.close()


@pytest.mark.asyncio
async def test_lmcache_async_publish_of_bad_rows_can_be_repeated(slow, monkeypatch):
    slow._storage.proceed.set()
    stage(slow, [1])
    with monkeypatch.context() as patch:
        patch.setattr(slow, "_page_parts", Mock(side_effect=ValueError("shape")))
        with pytest.raises(ValueError, match="shape"):
            await slow.publish_async([1], {"K", "V"})
    assert await slow.publish_async([1], {"K", "V"}) == [1]
    await slow.close()


@pytest.mark.asyncio
async def test_lmcache_publish_leaves_out_pages_being_stored(slow):
    storage = slow._storage
    stage(slow, [1])
    task = asyncio.create_task(slow.publish_async([1], {"K", "V"}))
    while not storage.entered.is_set():
        await asyncio.sleep(0.001)
    calls = Mock(wraps=storage.store_pages)
    storage.store_pages, original = calls, storage.store_pages
    slow.publish([1], {"K", "V"})
    calls.assert_not_called()
    storage.store_pages = original
    storage.proceed.set()
    assert await task == [1]
    await slow.close()


@pytest.mark.asyncio
async def test_lmcache_publish_announces_nothing_after_close(slow):
    storage = slow._storage
    stage(slow, [1])
    task = asyncio.create_task(slow.publish_async([1], {"K", "V"}))
    while not storage.entered.is_set():
        await asyncio.sleep(0.001)
    closing = asyncio.create_task(slow.close())
    await asyncio.sleep(0.01)
    storage.proceed.set()
    assert await task == []
    await closing


@pytest.mark.asyncio
async def test_lmcache_async_publish_leaves_borrowed_pages_alone(borrowing):
    storage = borrowing._storage
    publish(borrowing, [1])
    assert await borrowing.prefetch([1]) and borrowing.reserve("1:a", [1])
    storage.store_pages = Mock(side_effect=AssertionError("LMCache has this page"))
    # A worker stages rows of the restored page again. Its memory is LMCache's
    # and goes back with the lease, possibly while a store would still wait.
    stage(borrowing, [1])
    assert await borrowing.publish_async([1], {"K", "V"}) == [1]
    borrowing.release("1:a")
    assert storage.locked == [] and not borrowing._storing
    await borrowing.close()


@pytest.mark.parametrize("cause", ["release", "publish"])
@pytest.mark.asyncio
async def test_lmcache_prefetch_keeps_pages_that_were_ready(borrowing, cause):
    storage = borrowing._storage
    _, k, _ = publish(borrowing, [1, 2])
    assert await borrowing.prefetch([1]) and borrowing.reserve("1:a", [1])
    storage.delay = threading.Event()
    prefetch = asyncio.create_task(borrowing.prefetch([1, 2]))
    await asyncio.sleep(0.02)
    if cause == "release":
        borrowing.release("1:a")
    else:
        borrowing.leases.pop("1:a")
        borrowing._finish_publish([1], [1], [1])
    storage.delay.set()
    assert await prefetch
    assert torch.equal(borrowing.read("K", [1, 2]), k)
    assert not borrowing.leases
    await borrowing.close()
