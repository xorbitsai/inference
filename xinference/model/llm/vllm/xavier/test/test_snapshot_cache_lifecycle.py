# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ....xavier.block_tracker import BlockTracker
from ....xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionRegistry
from ....xavier.tests.test_cache_lifecycle import _pool
from ..cache_lifecycle import SnapshotCacheLifecycle


def _request(session="agent", computed=48):
    return SimpleNamespace(
        request_id="request",
        num_computed_tokens=computed,
        sampling_params=SimpleNamespace(
            extra_args={CACHE_SESSION_ARG: {"id": session}}
        ),
    )


def _cached_pool(active=()):
    pool = _pool(active=active)
    for block in pool.blocks:
        block.block_hash = bytes([block.block_id])
    return pool


def test_waiting_keeps_free_prefix_heads_without_allocating_gpu_capacity():
    pool = _cached_pool(active=(2,))
    policy = SnapshotCacheLifecycle()
    policy.remember(_request(), [[0, 1, 2]], pool, 16)
    assert policy.order(pool, {"agent": "waiting"}) == 2
    assert [b.block_id for b in pool.free_block_queue] == [3, 4, 5, 6, 7, 1, 0]
    assert pool.blocks[2].ref_cnt == 1
    assert all(pool.blocks[i].ref_cnt == 0 for i in (0, 1))


def test_reused_uncached_and_inflight_blocks_are_not_retained():
    pool = _cached_pool()
    pool.blocks[1].block_hash = None
    request = _request()
    request.num_in_flight_tokens = 16
    policy = SnapshotCacheLifecycle()
    policy.remember(request, [[0, 1, 2]], pool, 16)
    pool.blocks[0].block_hash = b"reassigned"
    before = list(pool.free_block_queue)
    assert policy.order(pool, {"agent": "waiting"}) == 0
    assert pool.free_block_queue == before
    assert policy.block_count == 0


def test_only_imminent_wait_gets_gpu_preference_and_late_wait_remains_tracked():
    tracker = BlockTracker()
    now = [0.0]
    tracker._cache_sessions.clock = lambda: now[0]
    pool = _cached_pool(active=(1,))
    policy = SnapshotCacheLifecycle()
    for name, blocks, delay in (("soon", [0, 1, 2], 300), ("later", [3, 4, 5], 5000)):
        policy.remember(_request(name), [blocks], pool, 16)
        assert tracker.update_cache_session(
            {"id": name, "revision": 1, "phase": "waiting", "expected_wait_ms": delay}
        )

    def refresh():
        return policy.order(pool, tracker.get_cache_sessions(policy.session_ids()))

    assert refresh() == 2
    assert [b.block_id for b in pool.free_block_queue][-2:] == [2, 0]
    now[0] = 2
    assert refresh() == 0
    assert set(policy.session_ids()) == {"soon", "later"}
    pool.blocks[5].block_hash = b"reused"
    now[0] = 4.5
    assert refresh() == 2
    assert [b.block_id for b in pool.free_block_queue][-2:] == [4, 3]
    assert pool.blocks[1].ref_cnt == 1


@pytest.mark.parametrize("phase", ["active", "finished", None])
def test_resume_finish_and_expiry_remove_waiting_preference(phase):
    pool = _cached_pool()
    policy = SnapshotCacheLifecycle()
    policy.remember(_request(), [[0, 1, 2]], pool, 16)
    before = list(pool.free_block_queue)
    assert policy.order(pool, {"agent": phase} if phase else {}) == 0
    assert pool.free_block_queue == before
    assert bool(policy.chains) == (phase == "active")


def test_tracking_is_bounded_and_does_not_retain_partial_or_null_blocks(monkeypatch):
    from .. import cache_lifecycle

    monkeypatch.setattr(cache_lifecycle, "_MAX_SESSION_BLOCKS", 3)
    pool = _cached_pool()
    policy = SnapshotCacheLifecycle()
    pool.blocks[1].is_null = True
    policy.remember(_request("a", 47), [[0, 1, 2]], pool, 16)
    assert policy.chains["a"].block_ids == [0]
    policy.remember(_request("b"), [[3, 4, 5]], pool, 16)
    assert set(policy.chains) == {"b"}
    policy.order(pool, {})
    assert policy.session_ids() == []
    assert policy.block_count == 0


def test_refreshed_wait_survives_idle_replica_and_expires_with_registry():
    now = [0.0]
    registry = CacheSessionRegistry(ttl=5, clock=lambda: now[0])
    pool = _cached_pool()
    policy = SnapshotCacheLifecycle()
    policy.remember(_request(), [[0, 1, 2]], pool, 16)
    registry.update({"id": "agent", "revision": 1, "phase": "waiting"})
    now[0] = 4
    registry.update({"id": "agent", "revision": 1, "phase": "waiting"})
    now[0] = 6
    assert policy.order(pool, registry.get(policy.session_ids())) == 3
    now[0] = 9
    assert policy.order(pool, registry.get(policy.session_ids())) == 0
    assert policy.session_ids() == []


@pytest.mark.parametrize("tp,pp", [(2, 1), (1, 2), (2, 2), (4, 2)])
def test_scheduler_retains_replica_blocks_across_all_tensor_and_pipeline_ranks(
    connector_module, connector_config, tp, pp
):
    connector_config.parallel_config.tensor_parallel_size = tp
    connector_config.parallel_config.pipeline_parallel_size = pp
    connector_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "role": "hybrid",
        "world_size": 3,
    }
    caches = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            SimpleNamespace(layer_names=["attention"], kv_cache_spec=SimpleNamespace())
        ],
    )
    connector = connector_module.XavierConnector(connector_config, None, caches)
    pool = _cached_pool()
    connector.bind_kv_cache_manager(SimpleNamespace(block_pool=pool))
    tracker = BlockTracker()
    rpc = SimpleNamespace(
        get_cache_sessions=AsyncMock(side_effect=tracker.get_cache_sessions)
    )
    connector._get_tracker_ref = AsyncMock(return_value=rpc)
    connector._session_cache.remember(_request(), [[0, 1, 2]], pool, 16)
    assert tracker.update_cache_session(
        {"id": "agent", "revision": 1, "phase": "waiting"}
    )
    try:
        connector._order_snapshot_sessions()
        connector._order_snapshot_sessions()
        assert [b.block_id for b in pool.free_block_queue][-3:] == [2, 1, 0]
        assert connector._snapshot_shards == tp * pp
        assert len(pool.free_block_queue) == len(pool.blocks)
        # A delayed tool-wait update cannot reactivate a finished session.
        assert tracker.update_cache_session(
            {"id": "agent", "revision": 3, "phase": "finished"}
        )
        assert not tracker.update_cache_session(
            {"id": "agent", "revision": 2, "phase": "waiting"}
        )
        connector._session_refresh_at = 0
        connector._order_snapshot_sessions()
        connector._order_snapshot_sessions()
        assert not connector._session_cache.chains
    finally:
        connector.shutdown()


def test_failed_lifecycle_rpc_leaves_eviction_order_untouched(connector):
    pool = _cached_pool()
    connector._shared_snapshots = True
    connector.bind_kv_cache_manager(SimpleNamespace(block_pool=pool))
    connector._session_cache.remember(_request(), [[0, 1, 2]], pool, 16)
    connector._get_tracker_ref = AsyncMock(side_effect=RuntimeError("unavailable"))
    before = list(pool.free_block_queue)
    try:
        connector._order_snapshot_sessions()
        connector._order_snapshot_sessions()
        assert pool.free_block_queue == before
    finally:
        connector.shutdown()


def test_completion_binds_only_prefix_cacheable_groups(connector):
    pool = _cached_pool()
    connector._shared_snapshots = True
    connector._has_recurrent_cache = False
    connector._store_group_ids = frozenset({0})
    connector.bind_kv_cache_manager(SimpleNamespace(block_pool=pool))
    assert connector.request_finished_all_groups(
        _request(), ([0, 1, 2], [3, 4, 5])
    ) == (False, None)
    assert connector._session_cache.chains["agent"].block_ids == [0, 1, 2]


def test_older_completion_cannot_replace_a_resumed_sessions_prefix():
    pool = _cached_pool()
    policy = SnapshotCacheLifecycle()
    new = _request()
    new.sampling_params.extra_args[CACHE_SESSION_ARG]["revision"] = 2
    policy.remember(new, [[3, 4, 5]], pool, 16)
    policy.remember(_request(), [[0, 1, 2]], pool, 16)
    assert policy.chains["agent"].block_ids == [3, 4, 5]


def test_stalled_lifecycle_rpc_cannot_block_admission(connector):
    release = asyncio.Event()

    async def stalled():
        await release.wait()
        return SimpleNamespace(get_cache_sessions=AsyncMock(return_value={}))

    pool = _cached_pool()
    connector._shared_snapshots = True
    connector.bind_kv_cache_manager(SimpleNamespace(block_pool=pool))
    connector._session_cache.remember(_request(), [[0, 1, 2]], pool, 16)
    connector._get_tracker_ref = AsyncMock(side_effect=stalled)
    before = list(pool.free_block_queue)
    try:
        connector._order_snapshot_sessions()
        assert pool.free_block_queue == before
        assert connector._session_refresh is not None
        assert not connector._session_refresh.done()
        # An old response must not prune a newer chain recorded while it waited.
        new = _request()
        new.sampling_params.extra_args[CACHE_SESSION_ARG]["revision"] = 2
        connector._session_cache.remember(new, [[3, 4, 5]], pool, 16)
        release.set()
        connector._order_snapshot_sessions()
        connector._order_snapshot_sessions()
        assert connector._session_refresh is None
        assert connector._session_cache.chains["agent"].block_ids == [3, 4, 5]
    finally:
        connector.shutdown()


def test_existing_requests_progress_a_phase_lookup_between_admissions(connector):
    release = asyncio.Event()

    async def phases(session_ids):
        assert session_ids == ["agent"]
        await release.wait()
        return {"agent": "waiting"}

    pool = _cached_pool()
    connector._shared_snapshots = True
    connector._export_snapshots = False
    connector._is_consumer = False
    connector._is_producer = False
    connector.bind_kv_cache_manager(SimpleNamespace(block_pool=pool))
    connector._session_cache.remember(_request(), [[0, 1, 2]], pool, 16)
    connector._get_tracker_ref = AsyncMock(
        return_value=SimpleNamespace(get_cache_sessions=phases)
    )
    connector._order_snapshot_sessions()
    assert connector._session_refresh is not None
    before = list(pool.free_block_queue)
    connector.build_connector_meta(SimpleNamespace())
    assert pool.free_block_queue == before
    release.set()
    for _ in range(4):
        connector.build_connector_meta(SimpleNamespace())
        if connector._session_refresh is None:
            break
    assert connector._session_refresh is None
    assert [block.block_id for block in pool.free_block_queue][-3:] == [2, 1, 0]
