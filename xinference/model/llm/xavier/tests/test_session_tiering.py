# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Pressure, expiry and actual restore semantics at the shared storage boundary."""

import asyncio
from unittest.mock import AsyncMock

import pytest
import torch

from ..backends.bytes.history import XavierHistoryCacheActor
from ..backends.bytes.storage import XavierBytesCacheActor
from ..backends.torch import storage
from ..backends.torch.storage import XavierCacheActor
from ..cache_lifecycle import SessionPrefixPolicy
from .test_bytes_storage import contract
from .utils import mock_lmcache_backend


def session(phase="active", revision=0, id="agent"):
    return dict(id=id, revision=revision, phase=phase, scope="credential")


@pytest.mark.asyncio
async def test_concurrent_opaque_reads_share_one_staging_slot(monkeypatch):
    backend, _ = mock_lmcache_backend(monkeypatch, cpu_bytes=4096)
    actor = XavierHistoryCacheActor(backend)
    namespace = "a" * 64
    actor.configure_pages(namespace, 4096)
    keys = [f"{i:064x}" for i in [1, 2]]
    pages = [bytes([i]) * 4096 for i in [1, 2]]
    assert actor.put(namespace, keys, pages) == [True, True]
    try:
        for _ in range(10):
            results = await asyncio.gather(
                *(actor.get(namespace, [key]) for key in keys)
            )
            assert results == [[page] for page in pages]
        assert not actor._store.ready and not actor._store.leases
        assert actor.get_stats()["missed_pages"] == 0
    finally:
        await actor.__pre_destroy__()


@pytest.mark.parametrize("backend", ["bytes", "torch"])
@pytest.mark.parametrize("end", ["waiting", "soon", "distant", "finished", "expired"])
def test_waiting_prefix_survives_pressure_but_does_not_pin_capacity(backend, end):
    c = contract()
    page_bytes = c.num_layers * c.layer_nbytes
    keys = [f"{i:064x}" for i in range(8)]
    if backend == "bytes":
        actor = XavierBytesCacheActor(3 * page_bytes)
        namespace = actor.configure(c.to_dict())["namespace"]
        page = bytes(page_bytes)
    else:
        actor = XavierCacheActor(3 * page_bytes)
        namespace = actor.configure(c.to_dict(), {"layout": "layer_first"})
        page = torch.zeros(page_bytes, dtype=torch.uint8)
    actor.put(namespace, keys[:2], [page, page])
    actor.bind_cache_session(session(), keys[:2])
    wait = session("waiting", 1)
    if end in ("soon", "distant"):
        actor._sessions.registry.clock = lambda: 0.0
        wait["expected_wait_ms"] = 100 if end == "soon" else 30_000
    actor.update_cache_session(wait)
    if end == "finished":
        actor.update_cache_session(session(end, 2))
    elif end == "expired":
        actor._sessions.registry.clock = lambda: float("inf")
    for key in keys[2:5]:
        actor.put(namespace, [key], [page])
    assert actor.exists(namespace, keys[:2]) == (2 if end in ("waiting", "soon") else 0)
    assert actor.exists(namespace, keys[4:5]) == 1
    # Even a cache entirely occupied by waiting prefixes remains allocatable.
    actor.bind_cache_session(session(id="other"), keys[4:5])
    actor.update_cache_session(session("waiting", 1, id="other"))
    assert actor.put(namespace, keys[5:6], [page]) == [True]


def _bind_with_stale_sessions(policy: SessionPrefixPolicy, end: str) -> list[str]:
    now = [0.0]
    policy.registry.clock = lambda: now[0]
    keys = [f"{i:064x}" for i in range(4200)]
    assert policy.bind(session("waiting", id="live"), keys[:1000])
    now[0] = 10.0
    for i in range(3):
        assert policy.bind(
            session(id=f"stale-{i}"), keys[1000 * (i + 1) : 1000 * (i + 2)]
        )
    assert policy.key_count == 4000
    now[0] = 240.0
    assert policy.registry.update(session("waiting", id="live"))
    if end == "finished":
        for i in range(3):
            assert policy.registry.update(session("finished", 1, id=f"stale-{i}"))
    now[0] = 320.0
    # The live hint lasts until 540; older hints expired at 310 or finished.
    # Bind before any storage operation gets a chance to prune the old hints.
    assert policy.bind(session(id="new"), keys[4000:])
    return keys


@pytest.mark.parametrize("end", ["expired", "finished"])
def test_stale_bindings_are_pruned_before_session_key_limit(end):
    policy = SessionPrefixPolicy()
    keys = _bind_with_stale_sessions(policy, end)
    assert policy.key_count == 1200
    assert set(policy.prefixes) == {"live", "new"}
    assert policy.waiting_keys() == list(reversed(keys[:1000]))


@pytest.mark.parametrize("backend", ["bytes", "torch"])
@pytest.mark.parametrize("end", ["expired", "finished"])
def test_stale_binding_page_is_evicted_before_live_waiting_page(backend, end):
    c = contract()
    page_bytes = c.num_layers * c.layer_nbytes
    live, stale, new = [f"{i:064x}" for i in (0, 1000, 4000)]
    if backend == "bytes":
        actor = XavierBytesCacheActor(2 * page_bytes)
        namespace = actor.configure(c.to_dict())["namespace"]
        page = bytes(page_bytes)
    else:
        actor = XavierCacheActor(2 * page_bytes)
        namespace = actor.configure(c.to_dict(), {"layout": "layer_first"})
        page = torch.zeros(page_bytes, dtype=torch.uint8)
    # Make the live page the oldest, so only its waiting hint saves it.
    assert actor.put(namespace, [live], [page]) == [True]
    assert actor.put(namespace, [stale], [page]) == [True]
    _bind_with_stale_sessions(actor._sessions, end)
    assert actor.put(namespace, [new], [page]) == [True]
    assert actor.exists(namespace, [live]) == 1
    assert actor.exists(namespace, [stale]) == 0
    assert actor.exists(namespace, [new]) == 1
    assert actor.get_stats()["evicted_pages"] == 1


def test_session_bindings_are_bounded_and_ignore_reordered_hints():
    policy = SessionPrefixPolicy()
    keys = [f"{i:064x}" for i in range(4096)]
    assert policy.bind(session(), keys)
    assert policy.registry.update(session("finished", 2))
    assert not policy.bind(session(revision=1), keys)
    assert policy.waiting_keys() == []
    assert policy.key_count == 0
    for i in range(8):
        policy.bind(session(id=str(i)), keys[:1024])
    assert policy.key_count <= 4096
    assert len(policy.registry.states) <= 4096
    with pytest.raises(ValueError, match="prefix keys"):
        policy.bind(session(), ["unvalidated"])


@pytest.mark.asyncio
async def test_warmup_counts_only_demand_reads_of_same_publication(monkeypatch):
    backend, stores = mock_lmcache_backend(monkeypatch, cpu_bytes=16384)
    rows = []
    monkeypatch.setattr(storage.inference_diagnostics, "ENABLED", True)
    monkeypatch.setattr(
        storage.inference_diagnostics,
        "record",
        lambda stage, **kw: rows.append((stage, kw)),
    )
    actor = XavierHistoryCacheActor(backend)
    ns = "a" * 64
    actor.configure_pages(ns, 4096)
    keys = [f"{i:064x}" for i in range(4)]
    pages = [bytes(4096)] * 4
    try:
        assert all(actor.put(ns, keys, pages))
        actor.bind_cache_session(session(), keys)
        actor.update_cache_session(session("waiting", 1))
        await actor._session_warmup
        stage, first = rows[0]
        assert stage == "cache_warmup"
        assert first["requested_pages"] == first["read_pages"] == 4
        assert first["read_bytes"] == 16384 and first["read_us"] >= 0
        assert first["reread_pages"] == 0
        assert all(await actor.verified_pages(ns, keys))
        assert actor.contains(ns, keys) == [True] * 4
        assert len(rows) == 1
        stores[0].pages.pop(actor._keys(ns, keys)[1])
        # A missing middle page makes the rest of this batch unusable.
        assert await actor.get(ns, keys) == pages[:1]
        assert rows[-1][1]["reread_pages"] == 1
        assert actor.put(ns, keys[1:2], pages[1:2]) == [True]
        for _ in range(2):
            assert await actor.get(ns, keys) == pages
        assert len(rows) == 3
        assert rows[-1][1]["reread_pages"] == 3
        assert rows[-1][1]["sequence"] == 3
        assert rows[-1][1]["actor_id"] == first["actor_id"]
        assert ns not in str(rows) and keys[0] not in str(rows)
    finally:
        await actor.__pre_destroy__()


def test_warmup_otel_setup_attempted_once_per_process(monkeypatch):
    from unittest.mock import Mock

    from xinference import constants

    telemetry = storage.agent_telemetry
    setup = Mock()
    monkeypatch.setattr(constants, "XINFERENCE_ENABLE_OTEL", True)
    monkeypatch.setattr(telemetry, "_setup_pid", None)
    monkeypatch.setattr(telemetry, "setup_otel", setup)
    monkeypatch.setattr(telemetry, "is_otel_initialized", lambda: False)
    assert not telemetry.service_metrics_enabled()
    assert not telemetry.service_metrics_enabled()
    setup.assert_called_once_with(instrument_app=False, register_worker_metrics=False)
    # A later successful process-wide setup must still be visible.
    monkeypatch.setattr(telemetry, "is_otel_initialized", lambda: True)
    assert telemetry.service_metrics_enabled()
    assert setup.call_count == 1


def test_warmup_otel_exports_deltas_without_log_snapshots(monkeypatch):
    from unittest.mock import Mock

    metrics = {}
    telemetry = storage.agent_telemetry
    monkeypatch.setattr(telemetry, "is_otel_initialized", lambda: True)
    monkeypatch.setattr(
        telemetry, "_counter", lambda name: metrics.setdefault(name, Mock())
    )
    monkeypatch.setattr(storage.inference_diagnostics, "ENABLED", False)
    backend, _ = mock_lmcache_backend(monkeypatch)
    actor = XavierHistoryCacheActor(backend)
    stats = actor._warmup_stats
    marker = object()
    store = Mock()
    store.page_publication.return_value = marker
    stats.skip()
    stats.completed(store, [1], [marker], [marker], storage.time.monotonic(), 64)
    stats.observe_read(store, [1], [marker], stats.sequence)
    stats.emit()
    for key in ("skipped", "attempts", "requested_pages", "read_pages"):
        metrics["warmup." + key].add.assert_called_once_with(1)
    assert [c.args[0] for c in metrics["warmup.reread_pages"].add.call_args_list] == [
        0,
        1,
    ]
    metrics["warmup.read_bytes"].add.assert_called_once_with(64)


def test_warmup_observation_excludes_inflight_expired_and_displaced_pages(monkeypatch):
    from types import SimpleNamespace

    now = 0.0
    monkeypatch.setattr(storage, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(storage, "MAX_SESSION_PREFIX_KEYS", 1)
    stats = storage._WarmupStats()
    page = object()
    store = SimpleNamespace(page_publication=lambda key: page)
    stats.skip()
    stats.completed(store, [1], [page], None, now, 64)
    before = stats.sequence
    stats.completed(store, [1, 2], [page, page], [page, page], now, 64)
    assert list(stats.pending) == [2]
    stats.observe_read(store, [2], [page], before)
    assert list(stats.pending) == [2]
    now = storage.CACHE_SESSION_TTL
    stats.observe_read(store, [2], [page], stats.sequence)
    assert stats.totals["skipped"] == stats.totals["errors"] == 1
    assert stats.totals["read_pages"] == 2 and not stats.pending
    assert stats.totals["reread_pages"] == 0


@pytest.mark.asyncio
async def test_disabled_diagnostics_still_warm(monkeypatch):
    backend, _ = mock_lmcache_backend(monkeypatch)
    monkeypatch.setattr(storage.inference_diagnostics, "ENABLED", False)
    monkeypatch.setattr(
        storage.agent_telemetry, "service_metrics_enabled", lambda: False
    )
    actor = XavierHistoryCacheActor(backend)
    ns, key = "a" * 64, "1" * 64
    actor.configure_pages(ns, 4096)
    try:
        actor.put(ns, [key], [bytes(4096)])
        actor.bind_cache_session(session(), [key])
        actor.update_cache_session(session("waiting", 1))
        await actor._session_warmup
        assert actor._warmup_stats is None
        assert actor.get_stats()["backend_stats"]["l2_hits"] == 1
    finally:
        await actor.__pre_destroy__()


@pytest.mark.asyncio
async def test_opaque_lmcache_restore_exceeds_ram_and_reconciles_eviction(monkeypatch):
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=4096)
    actor = XavierHistoryCacheActor(backend)
    namespace = "a" * 64
    meta = actor.configure_pages(namespace, 4096)
    assert meta["capacity_pages"] > 1
    keys = [f"{i:064x}" for i in range(3)]
    pages = [bytes([i + 1]) * 4096 for i in range(3)]
    assert actor.put(namespace, keys, pages) == [True] * 3
    actor.bind_cache_session(session(), keys)
    actor.update_cache_session(session("waiting", 1))
    if actor._session_warmup is not None:
        await actor._session_warmup
    assert await actor.get(namespace, keys) == pages
    assert actor.get_stats()["backend_stats"]["l2_hits"] >= 3
    assert actor._store.leases == {}
    # Independent L2 eviction leaves optimistic metadata until an actual read.
    storage_keys = actor._keys(namespace, keys)
    storages[0].pages.pop(storage_keys[1])
    assert actor.contains(namespace, keys) == [True] * 3
    assert await actor.get(namespace, keys) == pages[:1]
    assert actor.contains(namespace, keys) == [True, False, True]
    assert actor.put(namespace, keys[1:2], pages[1:2]) == [True]
    assert await actor.get(namespace, keys) == pages
    with pytest.raises(ValueError, match="namespace"):
        actor.configure_pages("b" * 64, 4096)
    with pytest.raises(ValueError, match="native"):
        actor.prepare_handoff(namespace, keys)
    await actor.__pre_destroy__()


@pytest.mark.asyncio
async def test_waiting_disk_warmup_does_not_delay_control_or_escape_shutdown(
    monkeypatch,
):
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=4096)
    actor = XavierHistoryCacheActor(backend)
    actor.configure_pages("a" * 64, 4096)
    actor.bind_cache_session(session(), ["1" * 64])
    assert actor.update_cache_session(session("waiting", 1))
    await actor.__pre_destroy__()
    assert actor._session_warmup.done()
    assert storages[0].closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "window, wake_at, expected_hits",
    [
        (None, 29.5, 1),
        ([12000, 36000], 12, 1),
        ([12000, 36000], 36.000001, 0),
    ],
)
async def test_timed_warmup_coalesces_and_rechecks_before_read(
    monkeypatch, window, wake_at, expected_hits
):
    backend, storages = mock_lmcache_backend(monkeypatch)
    actor = XavierHistoryCacheActor(backend)
    now = [0.0]
    actor._sessions.registry.clock = lambda: now[0]
    namespace = "a" * 64
    actor.configure_pages(namespace, 4096)
    keys = [f"{i:064x}" for i in range(3)]
    assert all(actor.put(namespace, keys, [bytes(4096)] * 3))
    try:
        for name, key in zip(("later", "early", "done"), keys):
            actor.bind_cache_session(session(id=name), [key])
            assert actor.update_cache_session(
                dict(
                    session("waiting", 1, name),
                    expected_wait_ms=30_000,
                    wait_window_ms=window,
                )
            )
        worker = actor._session_warmup
        await asyncio.sleep(0)
        assert not worker.done()
        assert not actor._waiting_storage_keys()
        assert actor.update_cache_session(session("active", 2, "early"))
        assert actor.update_cache_session(session("finished", 2, "done"))
        assert not actor.update_cache_session(session("waiting", 1, "done"))
        assert actor.get_stats()["backend_stats"]["l2_hits"] == 0
        # A heartbeat wakes the worker but cannot reopen a missed window.
        now[0] = wake_at
        wait = dict(session("waiting", 1, "later"), expected_wait_ms=30_000)
        assert actor.update_cache_session(wait)
        assert actor._session_warmup is worker
        await asyncio.wait_for(worker, 2)
        assert actor.get_stats()["backend_stats"]["l2_hits"] == expected_hits
        assert actor.update_cache_session(wait)
        assert actor._session_warmup is worker
        assert not actor._store.leases
    finally:
        await actor.__pre_destroy__()
    assert storages[0].closed


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", ["read", "lease", "bypass", "oversize"])
async def test_timed_warmup_skips_busy_or_nonretaining_storage(
    monkeypatch, busy, caplog
):
    backend, _ = mock_lmcache_backend(monkeypatch)
    actor = XavierHistoryCacheActor(backend)
    ns, key = "a" * 64, "1" * 64
    actor.configure_pages(ns, 4096)
    assert actor.put(ns, [key], [bytes(4096)]) == [True]
    actor.bind_cache_session(session(), [key])
    store = actor._store
    if busy == "read":
        store._prefetch_idle.clear()
    elif busy == "lease":
        store.leases["active"] = set(actor._keys(ns, [key]))
    elif busy == "oversize":
        actor._page_elements = (16 << 20) // 2 + 1
        caplog.set_level("DEBUG", logger=storage.__name__)
    else:
        store._config["_retain_prefetched_pages"] = False
    try:
        actor.update_cache_session(dict(session("waiting", 1), expected_wait_ms=50))
        await asyncio.wait_for(actor._session_warmup, 1)
        assert store.get_stats()["l2_hits"] == 0
        assert ("active" in store.leases) == (busy == "lease")
        if busy == "oversize":
            assert "over 16 MiB" in caplog.text
    finally:
        if busy == "read":
            store._prefetch_idle.set()  # Finish the simulated read before draining.
        await actor.__pre_destroy__()


@pytest.mark.asyncio
@pytest.mark.parametrize("retain", [True, False])
async def test_timed_and_untimed_warmups_stay_separate(monkeypatch, retain):
    backend, _ = mock_lmcache_backend(monkeypatch)
    actor = XavierHistoryCacheActor(backend)
    ns = "a" * 64
    actor.configure_pages(ns, 4096)
    actor._store._config["_retain_prefetched_pages"] = retain
    read = AsyncMock()
    monkeypatch.setattr(storage, "read_page_snapshots", read)
    try:
        actor.bind_cache_session(session("waiting", 1, "old"), ["1" * 64])
        actor.bind_cache_session(session(id="new"), ["2" * 64])
        actor.bind_cache_session(session(id="timed"), ["3" * 64])
        actor.update_cache_session(session("waiting", 1, "new"))
        actor.update_cache_session(
            dict(session("waiting", 1, "timed"), expected_wait_ms=50)
        )
        await asyncio.wait_for(actor._session_warmup, 2)
        batches = [set(call.args[1]) for call in read.await_args_list]
        assert len(batches) == (2 if retain else 1)
        assert set(actor._keys(ns, ["1" * 64, "2" * 64])) in batches
        if retain:
            assert set(actor._keys(ns, ["3" * 64])) in batches
    finally:
        await actor.__pre_destroy__()


@pytest.mark.asyncio
async def test_evicted_timer_cannot_refresh_other_waiters(monkeypatch):
    backend, _ = mock_lmcache_backend(monkeypatch)
    actor = XavierHistoryCacheActor(backend)
    actor.configure_pages("a" * 64, 4096)
    actor._sessions.registry.scope_capacity = 1
    read = AsyncMock()
    monkeypatch.setattr(storage, "read_page_snapshots", read)
    try:
        actor.bind_cache_session(session(), ["1" * 64])
        actor.update_cache_session(dict(session("waiting", 1), expected_wait_ms=50))
        actor.bind_cache_session(session("waiting", 1, "new"), ["2" * 64])
        await asyncio.wait_for(actor._session_warmup, 2)
        read.assert_not_awaited()
    finally:
        await actor.__pre_destroy__()


@pytest.mark.asyncio
async def test_immediate_wait_interrupts_sleep_and_shutdown_cancels_timer(monkeypatch):
    backend, _ = mock_lmcache_backend(monkeypatch)
    actor = XavierHistoryCacheActor(backend)
    actor.configure_pages("a" * 64, 4096)
    read = asyncio.Event()

    async def warm(ids):
        assert ids == {"soon"}
        read.set()

    monkeypatch.setattr(actor, "_warm_waiting_prefix", warm)
    try:
        for name in ("later", "soon"):
            actor.bind_cache_session(session(id=name), ["1" * 64])
            actor.update_cache_session(
                dict(session("waiting", 1, name), expected_wait_ms=299_000)
            )
            await asyncio.sleep(0)
        assert actor.update_cache_session(
            dict(session("waiting", 2, "soon"), expected_wait_ms=10)
        )
        await asyncio.wait_for(read.wait(), 2)
        assert set(actor._warmup_due) == {"later"}
        assert not actor._session_warmup.done()
    finally:
        await actor.__pre_destroy__()
    assert actor._session_warmup.done()


@pytest.mark.asyncio
async def test_real_disk_restore_does_not_fill_l1_with_earlier_read_batches(tmp_path):
    import xoscar as xo

    from .test_backends import _require_real_lmcache
    from .utils import DiskHistoryCacheActor

    _require_real_lmcache()
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            DiskHistoryCacheActor,
            dict(
                name="lmcache",
                namespace="opaque-pressure",
                config=dict(
                    cpu_bytes=16 << 20,
                    disk_bytes=64 << 20,
                    disk_path=str(tmp_path),
                    read_timeout=10,
                ),
            ),
            address=pool.external_address,
        )
        try:
            namespace = "a" * 64
            await actor.configure_pages(namespace, 2 << 20)
            keys = [f"{i:064x}" for i in range(6)]
            pages = [bytes([i + 1]) * (2 << 20) for i in range(6)]
            assert await actor.put(namespace, keys, pages) == [True] * 6
            await actor.force_disk_reads()
            await actor.fill_l1_below_watermark(6)
            assert await actor.get(namespace, keys) == pages
            assert (await actor.get_stats())["backend_stats"]["l2_hits"] == 6
        finally:
            await xo.destroy_actor(actor)


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_head_metadata", [False, True])
async def test_rewrite_reconciles_entire_stale_suffix_beyond_ram(
    monkeypatch, missing_head_metadata
):
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=4096)
    actor = XavierHistoryCacheActor(backend)
    namespace = "a" * 64
    actor.configure_pages(namespace, 4096)
    keys = [f"{i:064x}" for i in range(3)]
    pages = [bytes([i + 1]) * 4096 for i in range(3)]
    assert actor.put(namespace, keys, pages) == [True] * 3
    storages[0].pages.clear()
    if missing_head_metadata:
        actor._store._known.pop(actor._keys(namespace, keys[:1])[0])
    assert await actor.verified_prefix(namespace, keys) == 0
    assert actor.put(namespace, keys, pages) == [True] * 3
    assert await actor.get(namespace, keys) == pages
    await actor.__pre_destroy__()


def test_opaque_registration_cannot_reinterpret_canonical_pages(monkeypatch):
    backend, _ = mock_lmcache_backend(monkeypatch, cpu_bytes=32768)
    actor = XavierHistoryCacheActor(backend)
    c = contract()
    actor.configure(c.to_dict())
    with pytest.raises(ValueError, match="namespace"):
        actor.configure_pages(c.fingerprint, c.layer_nbytes * c.num_layers)
