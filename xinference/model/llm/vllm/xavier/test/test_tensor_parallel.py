# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from ..request_transfer import LayerRead
from ..snapshot import KVSnapshotStore
from ..transfer import TransferActor


def _groups(*specs):
    return SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            SimpleNamespace(layer_names=list(names), kv_cache_spec=spec)
            for names, spec in specs
        ],
    )


def _spec(prefix_cacheable=True, block_size=16):
    return SimpleNamespace(prefix_cacheable=prefix_cacheable, block_size=block_size)


@pytest.fixture
def shared_config(connector_config):
    # Ordinary replicas: no P/D role, no GPU cache budget.
    connector_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "role": "hybrid",
    }
    return connector_config


def _worker(connector_module, config, caches, tp_rank, kv_caches):
    instance = connector_module.XavierConnector(config, None, caches)
    # vLLM initializes the TP group in each worker before its connector
    # registers the caches; the scheduler process has no TP group.
    instance._current_snapshot_shard = lambda: tp_rank
    instance.register_kv_caches(kv_caches)
    return instance


@pytest.mark.parametrize(
    "xavier_config",
    [
        {"rank": 1, "role": "prefill", "gpu_cache_bytes": 0},
        {"rank": 1, "role": "decode", "gpu_cache_bytes": 1024},
    ],
)
@pytest.mark.parametrize("pp", [1, 2])
def test_tensor_parallel_gpu_handoff_has_rank_local_transport(
    connector_module, shared_config, xavier_config, pp
):
    shared_config.parallel_config.tensor_parallel_size = 2
    shared_config.parallel_config.pipeline_parallel_size = pp
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: xavier_config
    connector = connector_module.XavierConnector(
        shared_config, None, _groups((["layer"], _spec()))
    )
    assert connector._direct_handoff
    assert connector._snapshot_shards == 2 * pp


@pytest.fixture(params=["native", "nixl", "lmcache"])
def prefetch_config(connector_module, shared_config, request, monkeypatch):
    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "bind_kv_cache_manager",
        None,
        raising=False,
    )
    shared_config.parallel_config.tensor_parallel_size = 2
    shared_config.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=1)
    options = {
        "native": {},
        "nixl": {"rank_address": "nixl://localhost:123"},
        "lmcache": {"cache_backend": {"name": "lmcache"}},
    }[request.param]
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 2,
        "role": "hybrid",
        **options,
    }
    return shared_config


@pytest.mark.parametrize("tp,pp", [(2, 1), (1, 2), (2, 2)])
def test_parallel_ordinary_gpu_budget_uses_retained_shard_rows(
    connector_module, shared_config, monkeypatch, tp, pp
):
    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "bind_kv_cache_manager",
        None,
        raising=False,
    )
    shared_config.parallel_config.tensor_parallel_size = tp
    shared_config.parallel_config.pipeline_parallel_size = pp
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "role": "hybrid",
        "gpu_cache_bytes": 8192,
        "rank_address": "nixl://localhost:123",
    }
    connector = connector_module.XavierConnector(
        shared_config, None, _groups((["layer"], _spec()))
    )
    assert connector._shared_snapshots and connector._live_shards
    assert connector._shard_gpu_budget == 8192
    assert connector._gpu_budget is None


@pytest.mark.parametrize("num_external_tokens", [16, 0], ids=["accepted", "discarded"])
def test_shard_prefetch_metadata_follows_scheduler_allocation(
    connector_module, prefetch_config, num_external_tokens
):
    scheduler = connector_module.XavierConnector(
        prefetch_config, None, _groups((["layer"], _spec()))
    )
    release_lookup = asyncio.Event()

    async def delayed_lookup(*args, **kwargs):
        await release_lookup.wait()
        return {1: {(1, 3, 0)}}

    scheduler._query_remote_blocks = AsyncMock(side_effect=delayed_lookup)
    scheduler._reserve_load_request = AsyncMock(return_value=True)
    release = scheduler._release_load_request = AsyncMock()
    request = SimpleNamespace(
        request_id="request",
        prompt_token_ids=list(range(17)),
        num_prompt_tokens=17,
        num_computed_tokens=0,
        skip_reading_external_kv=True,
    )
    try:
        assert not scheduler.may_load_async(request)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        request.skip_reading_external_kv = False
        request.resumable = True
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        scheduler._query_remote_blocks.assert_not_awaited()
        request.resumable = False
        assert scheduler.may_load_async(request)
        # The scheduler can keep stepping while discovery waits for the tracker.
        for _ in range(3):
            assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        scheduler._query_remote_blocks.assert_awaited_once()
        assert not scheduler._requests_need_load
        release_lookup.set()
        lookup = scheduler._pending_prefetch_lookups[request.request_id].task
        scheduler._call(lookup)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
        scheduler._query_remote_blocks.assert_awaited_once()
        scheduler._reserve_load_request.assert_not_awaited()

        blocks = SimpleNamespace(get_block_ids=lambda: ([7],))
        # vLLM can discard the hit before allocation and run a regular prefill.
        scheduler.update_state_after_alloc(request, blocks, num_external_tokens)
        scheduled_new_reqs = (
            [] if num_external_tokens else [SimpleNamespace(req_id=request.request_id)]
        )
        meta = connector_module.XavierConnectorMetadata()
        scheduler._build_load_meta(
            SimpleNamespace(
                scheduled_new_reqs=scheduled_new_reqs,
                scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            ),
            meta,
        )
        if not num_external_tokens:
            assert not meta.load_requests
            assert request.request_id not in scheduler._requests_need_load
            assert request.request_id not in scheduler._shard_prefetch_attempted
            release.assert_not_awaited()
            return

        assert not scheduler.may_load_async(request)
        assert len(meta.load_requests) == 1
        load = meta.load_requests[0]
        assert load.prefetch_shards
        assert load.local_transfers_by_group == {0: {1: {3: 7}}}
        assert not scheduler._leased_requests
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        # vLLM increments this counter when it requeues a preempted request.
        request.num_preemptions = 1
        assert scheduler.may_load_async(request)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
        assert scheduler._query_remote_blocks.await_count == 2
        release.assert_not_awaited()
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    ("tp_size", "limit", "options"),
    [
        (1, 1, {"gpu_cache_bytes": 1024}),
        (2, None, {"cache_backend": {"name": "lmcache"}}),
        (2, 0, {"cache_backend": {"name": "lmcache"}}),
        (2, 0, {}),
    ],
)
def test_shard_prefetch_requires_supported_scheduler_and_tensor_parallelism(
    connector_module, shared_config, tp_size, limit, options
):
    shared_config.parallel_config.tensor_parallel_size = tp_size
    if limit is not None:
        shared_config.scheduler_config = SimpleNamespace(
            max_num_inflight_kv_loads=limit
        )
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "role": "hybrid",
        **options,
    }
    scheduler = connector_module.XavierConnector(
        shared_config, None, _groups((["layer"], _spec()))
    )
    try:
        assert not scheduler._prefetch_shards
        assert not scheduler.may_load_async(SimpleNamespace(kv_transfer_params=None))
    finally:
        scheduler.shutdown()


def test_tracker_lookup_cap_counts_only_pending_tasks(
    connector, connector_module, monkeypatch
):
    monkeypatch.setattr(connector_module, "_MAX_PENDING_PREFETCH_LOOKUPS", 1)
    hold = asyncio.Event()

    async def delayed_lookup():
        await hold.wait()
        return "hit"

    async def immediate_miss():
        return None

    assert connector._poll_prefetch_lookup("delayed", 0, delayed_lookup) == (
        False,
        None,
    )
    assert connector._poll_prefetch_lookup("cold", 0, immediate_miss) == (False, None)
    hold.set()
    connector._call(asyncio.sleep(0))
    assert connector._poll_prefetch_lookup("cold", 0, immediate_miss) == (True, None)
    assert connector._poll_prefetch_lookup("delayed", 0, immediate_miss) == (
        True,
        "hit",
    )


def test_tracker_lookup_times_out_after_poll_budget(
    connector, connector_module, monkeypatch
):
    monkeypatch.setattr(connector_module, "_MAX_PREFETCH_LOOKUP_POLLS", 3)
    hold = asyncio.Event()

    assert connector._poll_prefetch_lookup("r", 0, hold.wait) == (False, None)
    task = connector._pending_prefetch_lookups["r"].task
    clock = connector._loop.time
    monkeypatch.setattr(connector._loop, "time", lambda: clock() + 10)
    assert connector._poll_prefetch_lookup("r", 0, hold.wait) == (False, None)
    assert connector._poll_prefetch_lookup("r", 0, hold.wait) == (True, None)
    assert not connector._pending_prefetch_lookups
    with pytest.raises(asyncio.CancelledError):
        connector._call(task)


def test_shard_lookup_is_replaced_refreshed_and_cancelled(
    connector_module, prefetch_config, monkeypatch
):
    scheduler = connector_module.XavierConnector(
        prefetch_config, None, _groups((["layer"], _spec()))
    )
    clock = Mock(return_value=10)
    monkeypatch.setattr(connector_module, "time", SimpleNamespace(monotonic=clock))
    hold = asyncio.Event()

    async def query(request_id, hashes, **kwargs):
        if hashes[0][1] == 0:
            await hold.wait()
        return {1: {(key, 100 + position, position) for key, position in hashes}}

    scheduler._query_remote_blocks = AsyncMock(side_effect=query)
    request = SimpleNamespace(
        request_id="r",
        prompt_token_ids=list(range(33)),
        num_prompt_tokens=33,
        num_computed_tokens=0,
    )
    try:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        task = scheduler._pending_prefetch_lookups["r"].task
        assert scheduler.get_num_new_matched_tokens(request, 16) == (16, True)
        assert task.cancelled()
        assert scheduler.get_num_new_matched_tokens(request, 16) == (16, True)
        assert scheduler._query_remote_blocks.await_count == 2
        clock.return_value += 1
        assert scheduler.get_num_new_matched_tokens(request, 16) == (16, True)
        assert scheduler._query_remote_blocks.await_count == 3

        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        task = scheduler._pending_prefetch_lookups["r"].task
        scheduler.request_finished(request, [])
        with pytest.raises(asyncio.CancelledError):
            scheduler._call(task)
        assert not scheduler._requests_need_load
        assert not scheduler._pending_prefetch_lookups
        assert not scheduler._shard_prefetch_lookups
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    ("reserved", "failed"), [(True, False), (True, True), (False, False)]
)
def test_shard_prefetch_reports_completion_after_its_lease_is_released(
    connector_module, prefetch_config, monkeypatch, reserved, failed
):
    worker = _worker(
        connector_module,
        prefetch_config,
        _groups((["layer"], _spec())),
        1,
        {"layer": torch.zeros(8, 2, 4)},
    )
    worker._is_producer = False
    load = connector_module.XavierLoadRequest(
        "request", {1: {3: 0}}, "lease", prefetch_shards=True
    )
    metadata = connector_module.XavierConnectorMetadata(load_requests=[load])
    worker._get_connector_metadata = lambda: metadata
    allow_load = asyncio.Event()
    allow_release = asyncio.Event()

    async def restore(request, stream, *, watchdog):
        await allow_load.wait()
        if failed:
            raise OSError("source disconnected")

    async def release(request):
        await allow_release.wait()

    worker._reserve_load_request = AsyncMock(return_value=reserved)
    worker._load_shard_rows = AsyncMock(side_effect=restore)
    worker._release_load_request = AsyncMock(side_effect=release)

    def get_transfer_results(instance, ids):
        sent, received = instance.get_finished(ids)
        return SimpleNamespace(finished_recving=received, failed_recving=set())

    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "get_transfer_results",
        get_transfer_results,
        raising=False,
    )
    try:
        worker.start_load_kv(SimpleNamespace())
        assert not worker.get_transfer_results(set()).finished_recving
        allow_load.set()
        pending = worker.get_transfer_results({"request"})
        assert not pending.finished_recving and not pending.failed_recving
        allow_release.set()
        worker._call(asyncio.gather(*worker._gpu_load_jobs))
        result = worker.get_transfer_results({"request"})
        assert result.finished_recving == {"request"}
        assert result.failed_recving == (
            {"request"} if failed or not reserved else set()
        )
        assert not worker.get_transfer_results(set()).finished_recving
        worker._reserve_load_request.assert_awaited_once_with(load)
        assert worker._load_shard_rows.await_count == int(reserved)
        worker._release_load_request.assert_awaited_once_with(load)
    finally:
        allow_load.set()
        allow_release.set()
        worker.shutdown()


@pytest.mark.parametrize("backend", ["native", "lmcache"])
@pytest.mark.parametrize("stalled", ["reserve", "read", "release"])
@pytest.mark.parametrize("live_miss", [False, True], ids=["host", "live-fallback"])
def test_host_shard_timeout_reports_failure_without_reusing_live_resources(
    connector_module, shared_config, monkeypatch, caplog, backend, stalled, live_miss
):
    shared_config.parallel_config.tensor_parallel_size = 2
    shared_config.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=2)
    shared_config.kv_transfer_config.get_from_extra_config = lambda *args: {
        "role": "hybrid",
        "cache_backend": {
            "name": backend,
            "config": {"read_timeout": 0.02 if stalled == "reserve" else 30.0},
        },
    }
    monkeypatch.setattr(connector_module, "_HOST_SHARD_STALL_TIMEOUT", 0.02)
    cache = torch.zeros(8, 2, 4)
    worker = _worker(
        connector_module,
        shared_config,
        _groups((["layer"], _spec())),
        1,
        {"layer": cache},
    )
    worker._is_producer = False
    load = connector_module.XavierLoadRequest(
        "slow",
        {1: {3: 0}},
        "lease",
        {0: {1: {3: 0}}},
        prefetch_shards=True,
        live_fallback_sources={3: 1} if live_miss else {},
    )
    worker._live_shards = live_miss
    worker._ensure_shard_gpu = AsyncMock(return_value=True)
    worker._load_shard_rows_gpu = AsyncMock(return_value=set())
    worker._get_connector_metadata = lambda: connector_module.XavierConnectorMetadata(
        load_requests=[load]
    )
    unblock = asyncio.Event()

    async def reserve(request):
        if stalled == "reserve":
            await unblock.wait()
        return True

    async def read(*args):
        if stalled == "read":
            await unblock.wait()
        return torch.zeros(worker._shard_rows.row_bytes, dtype=torch.uint8)

    async def release(request):
        if stalled == "release" and request == load:
            await unblock.wait()

    worker._reserve_load_request = AsyncMock(side_effect=reserve)
    worker._get_transfer_ref = AsyncMock(return_value=None)
    worker._attach_local_read = AsyncMock(return_value=None)
    worker._read_shard_rows = AsyncMock(side_effect=read)
    worker._release_load_request = AsyncMock(side_effect=release)

    def get_transfer_results(instance, ids):
        _, received = instance.get_finished(ids)
        return SimpleNamespace(finished_recving=received, failed_recving=set())

    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "get_transfer_results",
        get_transfer_results,
        raising=False,
    )
    try:
        worker.start_load_kv(SimpleNamespace())
        worker._call(asyncio.wait(tuple(worker._gpu_load_jobs), timeout=1))
        result = worker.get_transfer_results(set())
        assert result.finished_recving == result.failed_recving == {"slow"}
        assert worker._load_shard_rows_gpu.await_count == int(live_miss)
        assert worker._late_shard_loads
        assert "request=slow" in caplog.text
        reason = (
            "reservation deadline" if stalled == "reserve" else "no transfer progress"
        )
        assert reason in caplog.text
        assert worker._release_load_request.await_count == int(stalled == "release")

        if stalled in {"read", "release"}:
            later = replace(load, request_id="later", lease="later-lease")
            worker._get_connector_metadata = (
                lambda: connector_module.XavierConnectorMetadata(load_requests=[later])
            )
            worker.start_load_kv(SimpleNamespace())
            for _ in range(60):
                next_result = worker.get_transfer_results(set())
                if next_result.finished_recving:
                    break
            assert next_result.finished_recving == {"later"}
            assert next_result.failed_recving == (
                {"later"} if stalled == "read" else set()
            )
            assert len(worker._late_shard_loads) == 1
            if stalled == "read":
                assert "request=slow is still draining" in caplog.text
                worker._reserve_load_request.assert_awaited_once_with(load)

        # vLLM may reuse the destination immediately after failure. A late
        # read must drain and release its source without writing into it.
        cache[0].fill_(17)
        unblock.set()
        for _ in range(60):
            worker.get_transfer_results(set())
            if not worker._late_shard_loads and not worker._pending_shard_releases:
                break
        assert not worker._late_shard_loads
        assert not worker._pending_shard_releases
        assert not worker._late_shard_reads
        assert worker._read_shard_rows.await_count == int(stalled != "reserve") + int(
            stalled == "release"
        )
        assert worker._release_load_request.await_args_list.count(((load,), {})) == 1
        assert cache[0].eq(17).all()
        assert not worker.get_transfer_results(set()).failed_recving
    finally:
        unblock.set()
        worker.shutdown()


@pytest.mark.parametrize(
    "total_timeout", [False, True], ids=["progress", "total-timeout"]
)
def test_host_shard_progress_extends_only_the_stall_deadline(
    connector_module, shared_config, monkeypatch, caplog, total_timeout
):
    shared_config.parallel_config.tensor_parallel_size = 2
    monkeypatch.setattr(
        connector_module, "_HOST_SHARD_STALL_TIMEOUT", 1.0 if total_timeout else 0.12
    )
    monkeypatch.setattr(
        connector_module, "_HOST_SHARD_TRANSFER_TIMEOUT", 0.15 if total_timeout else 0.6
    )
    from .. import request_transfer

    def one_row_batches(reads, max_bytes=None):
        (read,) = reads
        for key, destination in zip(read.keys, read.destinations):
            yield [replace(read, keys=[key], destinations=[destination])]

    monkeypatch.setattr(request_transfer, "batch_reads", one_row_batches)
    cache = torch.zeros(8, 2, 4)
    worker = _worker(
        connector_module,
        shared_config,
        _groups((["layer"], _spec())),
        1,
        {"layer": cache},
    )
    mapping = {key: key for key in range(6)}
    load = connector_module.XavierLoadRequest(
        "progressing", {1: mapping}, "lease", {0: {1: mapping}}, prefetch_shards=True
    )
    unblock = asyncio.Event()

    async def read(*args):
        if total_timeout and worker._read_shard_rows.await_count == 3:
            # Keep a read in flight when the deadline fires. Otherwise a
            # delayed loop can finish both the timer and the RPC in one turn.
            await unblock.wait()
        else:
            await asyncio.sleep(0.035)
        return torch.ones(2, 4, dtype=cache.dtype).view(torch.uint8).reshape(-1)

    worker._reserve_load_request = AsyncMock(return_value=True)
    worker._get_transfer_ref = AsyncMock(return_value=None)
    worker._attach_local_read = AsyncMock(return_value=None)
    worker._read_shard_rows = AsyncMock(side_effect=read)
    worker._release_load_request = AsyncMock()
    try:
        worker._call(worker._prefetch_shard(load))
        if total_timeout:
            assert worker._failed_shard_loads == {load.request_id}
            assert "transfer deadline" in caplog.text
            assert worker._read_shard_rows.await_count > 1
            assert worker._late_shard_loads
            unblock.set()
            worker._call(asyncio.wait(tuple(worker._late_shard_loads), timeout=1))
            assert not worker._late_shard_loads
        else:
            assert not worker._failed_shard_loads
            assert worker._read_shard_rows.await_count == len(mapping)
            assert cache[: len(mapping)].eq(1).all()
        worker._release_load_request.assert_awaited_once_with(load)
    finally:
        unblock.set()
        worker.shutdown()


@pytest.mark.parametrize("outcome", ["loaded", "failed", "one-buffer"])
def test_rank_restores_through_two_receive_buffers(
    connector_module, shared_config, monkeypatch, outcome
):
    shared_config.parallel_config.tensor_parallel_size = 2
    from .. import request_transfer

    def one_row_batches(reads, max_bytes=None):
        (read,) = reads
        for key, destination in zip(read.keys, read.destinations):
            yield [replace(read, keys=[key], destinations=[destination])]

    monkeypatch.setattr(request_transfer, "batch_reads", one_row_batches)
    cache = torch.zeros(8, 2, 4)
    worker = _worker(
        connector_module,
        shared_config,
        _groups((["layer"], _spec())),
        1,
        {"layer": cache},
    )
    mapping = {key: key for key in range(6)}
    load = connector_module.XavierLoadRequest(
        "r", {1: mapping}, "lease", {0: {1: mapping}}, prefetch_shards=True
    )
    active, peak, slots, finished = 0, 0, [], []

    async def attach(transfer, slot=0, *, rank=None):
        if slot and outcome == "one-buffer":
            return None
        return SimpleNamespace(capacity=1 << 20)

    async def read(transfer, rank, reads, device, stream=None, *, slot=0):
        nonlocal active, peak
        (key,) = reads[0].keys
        slots.append(slot)
        active += 1
        peak = max(peak, active)
        # Replies arrive out of order.
        await asyncio.sleep(0.02 if slot == 0 else 0.005)
        active -= 1
        finished.append(key)
        if outcome == "failed" and slot == 1:
            raise RuntimeError("peer lost")
        return torch.full((2, 4), key + 1.0).view(torch.uint8).reshape(-1)

    worker._get_transfer_ref = AsyncMock(return_value=None)
    worker._attach_local_read = attach
    worker._read_shard_rows = read
    try:
        if outcome == "failed":
            with pytest.raises(RuntimeError, match="peer lost"):
                worker._call(worker._load_shard_rows(load))
            # The other lane ended too, took no more work and wrote nothing.
            assert active == 0 and sorted(finished) == [0, 1]
            assert not cache.any()
            return
        worker._call(worker._load_shard_rows(load))
        assert sorted(finished) == list(mapping)
        assert peak == (1 if outcome == "one-buffer" else 2)
        assert set(slots) == ({0} if outcome == "one-buffer" else {0, 1})
        for key in mapping:
            assert cache[key].eq(key + 1).all()
        assert not cache[6:].any()
    finally:
        worker.shutdown()


@pytest.mark.parametrize("immediate", [False, True])
def test_decode_advances_only_reservation(connector_module, prefetch_config, immediate):
    worker = _worker(
        connector_module,
        prefetch_config,
        _groups((["layer"], _spec())),
        1,
        {"layer": torch.zeros(8, 2, 4)},
    )
    worker._is_producer = False
    request = connector_module.XavierLoadRequest(
        "r", {1: {3: 0}}, "lease", prefetch_shards=True
    )
    metadata = connector_module.XavierConnectorMetadata(load_requests=[request])
    worker._get_connector_metadata = lambda: metadata
    reply, release = asyncio.Event(), asyncio.Event()

    async def reserve(request):
        if not immediate:
            await reply.wait()
        return True

    async def cleanup(request):
        await release.wait()

    worker._reserve_load_request = AsyncMock(side_effect=reserve)
    worker._load_shard_rows = AsyncMock()
    worker._release_load_request = AsyncMock(side_effect=cleanup)
    try:
        worker.start_load_kv(SimpleNamespace())
        worker._reserve_load_request.assert_awaited_once_with(request)
        assert worker._shard_reservations == int(not immediate)
        worker._load_shard_rows.assert_not_awaited()
        metadata.load_requests.clear()
        worker._loop.call_soon(reply.set)
        worker.start_load_kv(SimpleNamespace())
        assert not worker._shard_reservations
        worker._load_shard_rows.assert_not_awaited()
        assert not worker.get_finished(set())[1]
        worker._load_shard_rows.assert_awaited_once()
        worker._release_load_request.assert_awaited_once_with(request)
        release.set()
        assert worker.get_finished(set())[1] == {"r"}
        assert not worker.get_finished(set())[1]
    finally:
        reply.set()
        release.set()
        worker.shutdown()


def test_shard_upload_waits_for_new_reservation_poll(connector, connector_module):
    connector._prefetch_shards = True
    connector._get_connector_metadata = connector_module.XavierConnectorMetadata
    connector._shard_reservations = 1
    uploads = []

    async def upload():
        await connector._wait_for_shard_io()
        uploads.append(True)

    async def schedule():
        # Simulate an old lane becoming ready while the new RPC is polling.
        connector._loop.call_soon(lambda: asyncio.create_task(upload()))

    connector._call(schedule())
    for _ in range(2):
        connector.start_load_kv(SimpleNamespace())
        assert not uploads
    connector._call(connector_module._turn_loop())
    assert uploads == [True]


def test_shard_upload_keeps_lease_through_repeated_cancel(connector, monkeypatch):
    started, finish = threading.Event(), threading.Event()
    loop_thread = threading.get_ident()

    def copy(device):
        assert threading.get_ident() != loop_thread
        started.set()
        assert finish.wait(5)

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    payload = SimpleNamespace(
        nbytes=4 << 20, device=torch.device("cpu"), is_cuda=False, to=copy
    )
    local = SimpleNamespace(token=b"token", view=Mock(return_value=payload))
    connector._attach_local_read = AsyncMock(return_value=local)
    transfer = SimpleNamespace(
        read_request_blocks_local_v1=AsyncMock(return_value=b"lease"),
        release_local_read_v1=AsyncMock(),
    )

    async def exercise():
        task = asyncio.create_task(
            connector._read_shard_rows(
                transfer, 0, [payload], torch.device("cuda"), object()
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, 3)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                transfer.release_local_read_v1.assert_not_awaited()
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        transfer.release_local_read_v1.assert_awaited_once_with(b"lease")

    connector._call(exercise())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shard_upload_survives_immediate_lane_reuse(connector):
    stream = torch.cuda.Stream()
    buffers = [torch.full((4 << 20,), i, dtype=torch.uint8) for i in (1, 2)]
    lanes = [
        SimpleNamespace(token=i, view=Mock(return_value=buf))
        for i, buf in enumerate(buffers)
    ]
    connector._attach_local_read = AsyncMock(side_effect=lambda t, s, rank: lanes[s])
    transfer = SimpleNamespace(
        read_request_blocks_local_v1=AsyncMock(side_effect=lambda r, b, token: token),
        release_local_read_v1=AsyncMock(side_effect=lambda i: buffers[i].zero_()),
    )

    async def exercise():
        return await asyncio.gather(
            *(
                connector._read_shard_rows(
                    transfer, 0, [buf], stream.device, stream, slot=i
                )
                for i, buf in enumerate(buffers)
            )
        )

    restored = connector._call(exercise())
    assert connector._shard_uploader is not None
    for i, result in enumerate(restored):
        assert not buffers[i].any()
        assert result.device == stream.device
        assert result.cpu().eq(i + 1).all()


def test_polling_a_restore_advances_its_round_trips(connector, connector_module):
    turns = 3 * connector_module._LOOP_TURNS_PER_POLL

    async def restore():
        for _ in range(turns):
            await asyncio.sleep(0)

    async def start(coroutine):
        return asyncio.create_task(coroutine)

    task = connector._call(start(restore()))
    stuck = connector._call(start(asyncio.Event().wait()))
    connector._gpu_load_jobs = {task: {"r"}, stuck: {"stuck"}}
    received = set()
    for polls in range(1, turns):
        received |= connector.get_finished(set())[1]
        if received:
            break
    # Not one poll per turn; and a reply that never comes blocks nothing.
    assert received == {"r"} and polls <= 5
    stuck.cancel()
    connector._gpu_load_jobs.clear()


def test_shutdown_keeps_local_read_open_until_prefetch_drains(
    connector, connector_module
):
    local_read = connector._local_read = Mock()
    unblock = asyncio.Event()
    loaded = Mock()

    async def prefetch(request):
        await unblock.wait()
        local_read.close.assert_not_called()
        loaded(request)

    connector._prefetch_shard = prefetch
    request = connector_module.XavierLoadRequest("r", {}, prefetch_shards=True)
    connector._call(connector._submit_shard_prefetches([request]))
    connector._loop.call_soon(unblock.set)
    connector.shutdown()
    loaded.assert_called_once_with(request)
    local_read.close.assert_called_once()


def test_multimodal_requires_shared_snapshots(connector_module, shared_config):
    shared_config.model_config.is_multimodal_model = True
    instance = connector_module.XavierConnector(shared_config, None, _groups())
    instance.shutdown()
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "role": "prefill",
        "gpu_cache_bytes": 0,
    }
    with pytest.raises(ValueError, match="multimodal"):
        connector_module.XavierConnector(shared_config, None, _groups())


@pytest.mark.parametrize("name", ["prefix", "cross_engine", "hybrid_gpu"])
def test_specialized_connectors_keep_one_text_worker(name):
    source = (
        __import__("pathlib").Path(__file__).parents[1].joinpath(f"{name}.py")
    ).read_text()
    assert "_shards_snapshots = False" in source


def test_workers_register_rank_qualified_shards(connector_module, shared_config):
    shared_config.parallel_config.tensor_parallel_size = 2
    caches = _groups((["layer"], _spec()))
    workers = [
        _worker(
            connector_module,
            shared_config,
            caches,
            rank,
            {"layer": torch.zeros(8, 2, 4)},
        )
        for rank in range(2)
    ]
    scheduler = connector_module.XavierConnector(shared_config, None, caches)
    try:
        schemas = {i: w.get_handshake_metadata() for i, w in enumerate(workers)}
        # A rank keeps its caches under rank-qualified names and exposes them
        # to the replica as one packed row per block.
        assert [list(w._registered_kv_caches) for w in workers] == [
            ["layer@tp0"],
            ["layer@tp1"],
        ]
        rows = [w._shard_rows for w in workers]
        assert [list(s.layers) for s in schemas.values()] == [
            [rows[0].layer],
            [rows[1].layer],
        ]
        assert rows[0].layer.endswith("@tp0") and rows[1].layer.endswith("@tp1")
        # Ranks that pack the same caches agree on the row's name and size.
        assert rows[0].layer[:-1] == rows[1].layer[:-1]
        assert rows[1].row_bytes == 2 * 4 * 4
        assert rows[1].layout == [("layer@tp1", (2, 4), torch.float32, 0, 32)]
        assert workers[1]._get_layer_group_id("layer@tp1") == 0
        assert workers[1]._shard_args() == (1, 2)
        # The scheduler has no TP rank and addresses the whole replica.
        assert scheduler._shard_args() == ()
        scheduler.set_xfer_handshake_metadata(schemas)
        assert scheduler._kv_schema.layers == {
            rows[0].layer: ((32,), torch.uint8),
            rows[1].layer: ((32,), torch.uint8),
        }
        with pytest.raises(ValueError, match="one worker per TP rank"):
            scheduler.set_xfer_handshake_metadata({0: schemas[0]})
        with pytest.raises(ValueError, match="Inconsistent"):
            scheduler.set_xfer_handshake_metadata({0: schemas[0], 1: schemas[0]})
    finally:
        for instance in (*workers, scheduler):
            instance.shutdown()


@pytest.mark.parametrize("backend", ["native", "lmcache"])
def test_pipeline_stages_register_distinct_snapshot_shards(
    connector_module, shared_config, monkeypatch, backend
):
    shared_config.parallel_config.tensor_parallel_size = 2
    shared_config.parallel_config.pipeline_parallel_size = 2
    shared_config.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=1)
    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "bind_kv_cache_manager",
        None,
        raising=False,
    )
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "role": "hybrid",
        "world_size": 2,
        "cache_backend": {"name": backend},
        "rank_address": "nixl://localhost:123",
    }
    caches = _groups((["stage0", "stage1"], _spec()))
    scheduler = connector_module.XavierConnector(shared_config, None, caches)
    ranks = SimpleNamespace(
        get_tp_group=lambda: SimpleNamespace(rank_in_group=rank),
        get_pp_group=lambda: SimpleNamespace(rank_in_group=stage),
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", ranks)
    workers = []
    try:
        schemas = {}
        for stage in range(2):
            for rank in range(2):
                worker = connector_module.XavierConnector(shared_config, None, caches)
                workers.append(worker)
                worker.register_kv_caches({f"stage{stage}": torch.zeros(8, 2, 4)})
                assert worker._shard_args() == (2 * stage + rank, 4)
                schemas[stage, rank] = worker.get_handshake_metadata()

        with pytest.raises(ValueError, match="every pipeline and tensor rank"):
            scheduler.set_xfer_handshake_metadata_pp_aware({(0, 0): schemas[0, 0]})
        scheduler.set_xfer_handshake_metadata_pp_aware(schemas)
        assert scheduler._reuse_own_snapshots == (backend == "lmcache")
        assert scheduler._prefetch_shards and scheduler._live_shards
        assert len(scheduler._kv_schema.layers) == 4
    finally:
        for instance in (*workers, scheduler):
            instance.shutdown()


@pytest.mark.parametrize("reserve_ok", [True, False])
@pytest.mark.asyncio
async def test_single_lmcache_replica_reads_snapshot_without_peer_rpc(
    monkeypatch, reserve_ok
):
    transfer = TransferActor.__new__(TransferActor)
    transfer._rank = 1
    transfer._kv_schema_v1 = (16, {"row": ((2,), torch.uint8)}, "auto")
    transfer.prefetch_and_reserve_blocks_v1 = AsyncMock(return_value=reserve_ok)
    transfer.release_blocks_v1 = Mock()
    tensor = torch.tensor([[1, 2]], dtype=torch.uint8)
    transfer._snapshot_store = SimpleNamespace(
        has_layer=Mock(return_value=True), blocks={42: {"row": tensor[0]}}
    )
    actor_ref = AsyncMock(side_effect=AssertionError("local reads do not need RPC"))
    monkeypatch.setattr(
        "xinference.model.llm.vllm.xavier.transfer.xo.actor_ref", actor_ref
    )

    transfers = {1: {42: 7}}
    assert await transfer.reserve_remote_blocks_v1("lease", transfers) is reserve_ok
    transfer.prefetch_and_reserve_blocks_v1.assert_awaited_once_with(
        "lease", [42], transfer._kv_schema_v1
    )
    if not reserve_ok:
        transfer.release_blocks_v1.assert_called_once_with("lease")
        actor_ref.assert_not_called()
        return
    read = LayerRead("row", [42], [0], (2,), torch.uint8, torch.uint8)
    assert torch.equal(
        await transfer.read_request_blocks_v1(1, [read]), tensor.reshape(-1)
    )
    await transfer.release_remote_blocks_v1("lease", transfers)
    transfer.release_blocks_v1.assert_called_once_with("lease")
    actor_ref.assert_not_called()


@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.asyncio
async def test_lmcache_snapshot_lookup_restores_own_snapshots(
    world_size, connector_module, shared_config
):
    shared_config.parallel_config.tensor_parallel_size = 2
    shared_config.kv_transfer_config.get_from_extra_config = lambda *args: {
        "rank": 1,
        "role": "hybrid",
        "world_size": world_size,
        "cache_backend": {"name": "lmcache"},
    }
    connector = connector_module.XavierConnector(shared_config, None, _groups())
    tracker = SimpleNamespace(query_blocks=AsyncMock(return_value={}))
    connector._get_tracker_ref = AsyncMock(return_value=tracker)
    connector._directory_disabled = True
    queries = [(17, 0)]
    assert await connector._query_remote_blocks("r", queries) == {}
    # One replica reuses everything it published. With a peer, the replica
    # still skips its own engine blocks but restores its own snapshots.
    scope = (
        {"exclude_rank": None}
        if world_size == 2
        else {"exclude_rank": 1, "own_snapshots": True}
    )
    tracker.query_blocks.assert_awaited_once_with(0, queries, **scope)


@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.asyncio
async def test_lmcache_live_shard_lookup_restores_own_snapshots(
    world_size, connector_module, shared_config
):
    shared_config.parallel_config.tensor_parallel_size = 2
    shared_config.kv_transfer_config.get_from_extra_config = lambda *args: {
        "rank": 1,
        "role": "hybrid",
        "world_size": world_size,
        "cache_backend": {"name": "lmcache"},
    }
    connector = connector_module.XavierConnector(shared_config, None, _groups())
    tracker = SimpleNamespace(
        query_live_shard_blocks=AsyncMock(return_value=({2: set()}, {17: 1}))
    )
    connector._get_tracker_ref = AsyncMock(return_value=tracker)
    connector._directory_disabled = True
    queries = [(17, 0)]
    sources = {}
    assert await connector._query_remote_blocks(
        "r", queries, live_fallback_sources=sources
    ) == {2: set()}
    assert sources == {17: 1}
    # With a peer replica, the live query may use this replica's own
    # snapshots as host sources and fallbacks.
    scope = {} if world_size == 2 else {"own_snapshots": True}
    tracker.query_live_shard_blocks.assert_awaited_once_with(1, queries, **scope)


def test_single_worker_layer_names_are_unchanged(connector):
    connector.register_kv_caches({"layer": torch.zeros(8, 2, 4)})
    assert list(connector.get_handshake_metadata().layers) == ["layer"]
    assert connector._shard_args() == ()


def _sliding_group(extra_retained_tokens=0):
    window = _spec()
    window.manager_cls = type("SlidingWindowManager", (), {})
    window.manager_config = SimpleNamespace(
        params=SimpleNamespace(extra_retained_tokens=extra_retained_tokens)
    )
    return window


def test_sliding_snapshots_reject_extra_retained_tokens(
    connector_module, shared_config
):
    window = _sliding_group(extra_retained_tokens=1)
    caches = SimpleNamespace(num_blocks=8, kv_cache_groups=[window])
    with pytest.raises(ValueError, match="extra_retained_tokens"):
        connector_module.XavierConnector(shared_config, None, caches)


@pytest.mark.parametrize(
    "role,gpu_bytes,world_size,tp,pp,allowed",
    [
        ("hybrid", None, 3, 1, 1, True),
        ("hybrid", 0, 2, 1, 1, True),
        ("hybrid", 0, 3, 2, 1, True),
        ("hybrid", 0, 3, 1, 2, True),
        ("hybrid", 0, 3, 1, 1, False),
        ("hybrid", 1024, 2, 2, 1, False),
        ("prefill", None, 3, 1, 1, False),
        ("decode", None, 3, 1, 1, False),
    ],
)
def test_cacheable_sliding_group_requires_cpu_snapshots(
    connector_module, shared_config, role, gpu_bytes, world_size, tp, pp, allowed
):
    shared_config.parallel_config.tensor_parallel_size = tp
    shared_config.parallel_config.pipeline_parallel_size = pp
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "world_size": world_size,
        "role": role,
        "gpu_cache_bytes": gpu_bytes,
    }
    caches = SimpleNamespace(num_blocks=8, kv_cache_groups=[_sliding_group()])
    if not allowed:
        with pytest.raises(ValueError, match="omit xavier_gpu_cache_bytes"):
            connector_module.XavierConnector(shared_config, None, caches)
        return
    instance = connector_module.XavierConnector(shared_config, None, caches)
    try:
        assert instance._shared_snapshots and instance._gpu_budget is None
    finally:
        instance.shutdown()


def test_single_gpu_sliding_snapshots_require_one_block_size(
    connector_module, shared_config
):
    full = _spec(block_size=32)
    full.manager_cls = type("FullAttentionManager", (), {})
    caches = SimpleNamespace(num_blocks=8, kv_cache_groups=[full, _sliding_group()])
    with pytest.raises(ValueError, match=r"one block size.*\[16, 32\]"):
        connector_module.XavierConnector(shared_config, None, caches)


@pytest.mark.parametrize(
    "tp,full_size,window_size,extra_retained_tokens",
    [(2, 16, 16, 0), (1, 32, 32, 0), (1, 32, 16, 0), (1, 16, 16, 1)],
)
def test_cpu_snapshots_store_full_and_sliding_groups(
    shared_config, tp, full_size, window_size, extra_retained_tokens
):
    vllm = pytest.importorskip("vllm")
    if vllm.__version__.split("+")[0] not in ("0.35.0", "0.36.0"):
        pytest.skip("Requires vLLM 0.35/0.36 KV cache groups")
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    from ..v1_connector import XavierConnector, XavierConnectorMetadata

    shared_config.parallel_config.tensor_parallel_size = tp
    shared_config.model_config.architecture = "Gemma3ForCausalLM"
    spec = AttentionSpec(
        block_size=window_size, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    full = FullAttentionManager.layer_config(replace(spec, block_size=full_size))
    window = SlidingWindowManager.layer_config(
        spec, sliding_window=512, extra_retained_tokens=extra_retained_tokens
    )
    groups = [
        KVCacheGroup.from_layers({"full": full}),
        KVCacheGroup.from_layers({"window": window}),
    ]
    caches = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups)
    if extra_retained_tokens:
        assert groups[1].prefix_cacheable
        with pytest.raises(ValueError, match="extra_retained_tokens"):
            XavierConnector(shared_config, KVConnectorRole.SCHEDULER, caches)
        return
    if full_size != window_size:
        for role in (KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER):
            with pytest.raises(ValueError, match=r"one block size.*\[16, 32\]"):
                XavierConnector(shared_config, role, caches)
        return
    instance = XavierConnector(shared_config, KVConnectorRole.SCHEDULER, caches)
    try:
        assert instance._block_size == full_size
        meta = XavierConnectorMetadata()
        tokens = list(range(2 * full_size + 1))
        instance._add_store_request(meta, "r", tokens, [[1, 2], [3, 4]])
        (store,) = meta.store_requests
        assert store.block_ids_by_group == [[1, 2], [3, 4]]

        # Let vLLM evict a window block between prefill chunks. The delta
        # names only new blocks, so the old allocation still looks valid.
        manager = KVCacheManager(
            caches,
            max_model_len=1024,
            scheduler_block_size=full_size,
            hash_block_size=full_size,
        )
        instance.bind_kv_cache_manager(manager)
        first = 512 + full_size
        tokens = list(range(first + full_size + 1))
        allocate = manager.coordinator.allocate_new_blocks
        allocate("long", first, first)
        instance._chunked_prefill["long"] = (
            list(manager.get_block_ids("long")),
            tokens,
        )
        manager.remove_skipped_blocks("long", first)
        delta = allocate("long", len(tokens), len(tokens))
        current = manager.get_block_ids("long")
        assert current[1][0] == 0
        step = SimpleNamespace(
            scheduled_new_reqs=[],
            num_scheduled_tokens={"long": len(tokens) - first},
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["long"],
                num_computed_tokens=[first],
                new_block_ids=[tuple([b.block_id for b in group] for group in delta)],
            ),
        )
        meta = XavierConnectorMetadata()
        instance._build_store_meta(step, meta)
        (remaining,) = meta.store_requests
        assert remaining.block_ids_by_group == [ids[1:-1] for ids in current]
        hashes = instance._build_xavier_hashes(tokens[:-1])
        assert remaining.block_hashes == [key for key, _ in hashes[1:]]

        # The shorter prompt needs a real first window block. It must miss.
        instance._query_remote_blocks = AsyncMock(
            side_effect=lambda req, keys: {
                2: {(k, 7, pos) for k, pos in keys if k in remaining.block_hashes}
            }
        )
        short = SimpleNamespace(
            request_id="short", prompt_token_ids=tokens[: full_size + 1]
        )
        assert instance.get_num_new_matched_tokens(short, 0) == (0, False)
        instance._query_remote_blocks.assert_awaited_once()
        assert not instance._requests_need_load
    finally:
        instance.shutdown()


def test_window_snapshots_keep_logical_positions_across_eviction(
    connector_module, shared_config, monkeypatch
):
    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "has_pending_push_work",
        lambda self: False,
        raising=False,
    )
    shared_config.parallel_config.tensor_parallel_size = 2
    window = _spec()
    window.sliding_window = 16
    caches = _groups((["full"], _spec()), (["window"], window))
    instance = connector_module.XavierConnector(shared_config, None, caches)
    try:
        tokens = list(range(49))
        hashes = [key for key, _ in instance._build_xavier_hashes(tokens[:-1])]
        meta = connector_module.XavierConnectorMetadata()
        instance._add_store_request(meta, "r", tokens, [[1, 2, 3], [0, 5, 6]])
        (store,) = meta.store_requests
        assert store.block_hashes == hashes[1:]
        assert store.block_ids_by_group == [[2, 3], [5, 6]]
        # One more window position expired during decoding. The drain
        # indexes the original hashes and the current allocation together.
        request = SimpleNamespace(request_id="r", num_computed_tokens=48)
        drain = instance._shard_drain_request(request, ([1, 2, 3], [0, 0, 6]))
        assert drain == connector_module.XavierStoreRequest(
            "r", [3], hashes[2:], [[3], [6]]
        )
        meta = connector_module.XavierConnectorMetadata()
        instance._add_store_request(meta, "r", tokens, [[1, 2, 3], [0, 0, 0]])
        assert not meta.store_requests
        assert instance._shard_drain_request(request, ([1, 2, 3], [0, 0, 0])) is None

        # Workers must never gather the null row, even with unfiltered metadata.
        unsafe = connector_module.XavierStoreRequest(
            "r", [1, 2, 3], hashes, [[1, 2, 3], [0, 5, 6]]
        )
        rows = {name: torch.arange(8).view(8, 1) for name in ("full", "window")}
        instance._registered_kv_caches = rows
        (batch,) = instance._cpu_export_batches([unsafe])
        assert [
            (name, keys, data.flatten().tolist()) for name, keys, data in batch[0]
        ] == [("full", hashes[1:], [2, 3]), ("window", hashes[1:], [5, 6])]
        instance._shard_rows = SimpleNamespace(caches=rows, row_bytes=16)
        assert instance._shard_row_sources([unsafe], 1024) == (
            hashes[1:],
            {"full": [2, 3], "window": [5, 6]},
        )
    finally:
        instance.shutdown()


@pytest.mark.parametrize("layer_configs", [False, True])
def test_only_prefix_cacheable_groups_are_shared(
    connector_module, shared_config, layer_configs
):
    # A ring buffer holds one block per request; vLLM rebuilds it and the
    # replayed sliding window after a prefix hit.
    caches = _groups(
        (["ring"], _spec(prefix_cacheable=False, block_size=8)),
        (["latent", "index"], _spec()),
        (["window"], _spec(prefix_cacheable=False, block_size=32)),
    )
    if layer_configs:
        for group, manager in zip(
            caches.kv_cache_groups,
            ("CircularBufferManager", "FullAttentionManager", "SlidingWindowManager"),
        ):
            group.manager_cls = type(manager, (), {})
            group.block_size = group.kv_cache_spec.block_size
            group.prefix_cacheable = group.kv_cache_spec.prefix_cacheable
            del group.kv_cache_spec
        with pytest.raises(ValueError, match="Unsupported Xavier"):
            connector_module.XavierConnector(shared_config, None, caches)
        shared_config.model_config.architecture = "DeepseekV41ForCausalLM"
        caches.kv_cache_groups[2].prefix_cacheable = True
        with pytest.raises(ValueError, match="Unsupported Xavier"):
            connector_module.XavierConnector(shared_config, None, caches)
        caches.kv_cache_groups[2].prefix_cacheable = False
    instance = connector_module.XavierConnector(shared_config, None, caches)
    try:
        shared = torch.zeros(8, 2, 4)
        instance.register_kv_caches(
            {
                "ring": torch.zeros(8, 3),
                "latent": shared,
                "alias": shared,  # A layer reading another layer's cache.
                "index": torch.zeros(8, 5),
                "window": torch.zeros(8, 7),
            }
        )
        assert list(instance.get_handshake_metadata().layers) == ["latent", "index"]
        assert instance._block_size == 16

        meta = connector_module.XavierConnectorMetadata()
        instance._add_store_request(meta, "r", list(range(33)), [[9], [1, 2], [0, 5]])
        (store,) = meta.store_requests
        assert store.block_ids == [1, 2]
        assert len(store.block_hashes) == 2
        # Groups that are not shared carry no block IDs; one ring block per
        # request cannot be indexed by hashed block.
        assert store.block_ids_by_group == [[], [1, 2], []]
        (missing,) = instance._missing_store_requests([store], {store.block_hashes[0]})
        assert missing.block_ids == [2]
        assert missing.block_ids_by_group == [[], [2], []]
        assert instance._get_source_block_ids(missing, "index") == [2]

        instance._requests_need_load["r"] = connector_module.XavierLoadRequest(
            "r", {2: {40: 0, 41: 1}}
        )
        blocks = SimpleNamespace(
            get_block_ids=lambda: ([9], [1, 2], [0, 5]),
            blocks=([], [], []),
        )
        instance.update_state_after_alloc(
            SimpleNamespace(request_id="r", kv_transfer_params={}), blocks, 32
        )
        load = instance._requests_need_load["r"]
        assert load.local_transfers_by_group == {1: {2: {40: 1, 41: 2}}}
        assert instance._get_local_transfer_map(load, "index", 2) == {40: 1, 41: 2}
        # Only the prefix-cacheable group identifies the request's blocks.
        instance.request_finished = lambda request, block_ids: (False, block_ids)
        assert instance.request_finished_all_groups(
            SimpleNamespace(request_id="r"), ([9], [1, 2], [0, 5])
        ) == (False, [1, 2])
    finally:
        instance.shutdown()


def test_load_maps_only_blocks_the_scheduler_accepted(connector, connector_module):
    # Four 16-token blocks were offered after a 16-token local hit. vLLM
    # accepted 32 external tokens and has allocated three blocks so far.
    connector._requests_need_load["r"] = connector_module.XavierLoadRequest(
        "r", {2: {41: 1, 42: 2, 43: 3, 44: 4}}, local_hit_tokens=16
    )
    blocks = SimpleNamespace(get_block_ids=lambda: ([7, 8, 9],), blocks=([],))
    request = SimpleNamespace(request_id="r", kv_transfer_params={})
    connector.update_state_after_alloc(request, blocks, 32)
    load = connector._requests_need_load["r"]
    assert load.local_transfers_by_group == {0: {2: {41: 8, 42: 9}}}

    # A partial final block of the accepted range is still loaded.
    connector._requests_need_load["r"] = connector_module.XavierLoadRequest(
        "r", {2: {41: 1, 42: 2}}, local_hit_tokens=16
    )
    connector.update_state_after_alloc(request, blocks, 17)
    load = connector._requests_need_load["r"]
    assert load.local_transfers_by_group == {0: {2: {41: 8, 42: 9}}}


@pytest.mark.parametrize("mode", ["tp", "multimodal"])
def test_shards_and_multimodal_keys_need_one_block_size(
    connector_module, shared_config, mode
):
    caches = _groups((["a"], _spec(block_size=16)), (["b"], _spec(block_size=32)))
    # Single-GPU text replicas keep the engine's configured block size.
    instance = connector_module.XavierConnector(shared_config, None, caches)
    assert instance._block_size == 16
    instance.shutdown()
    if mode == "tp":
        shared_config.parallel_config.tensor_parallel_size = 2
    else:
        shared_config.model_config.is_multimodal_model = True
    with pytest.raises(ValueError, match="one block size"):
        connector_module.XavierConnector(shared_config, None, caches)


def _image(offset, length, identifier):
    return SimpleNamespace(
        mm_position=SimpleNamespace(offset=offset, length=length),
        identifier=identifier,
    )


def test_multimodal_items_identify_their_blocks(connector):
    # Placeholder tokens are the same for every image.
    tokens = [7] * 64
    keys = connector._mm_hash_keys
    text = connector._build_xavier_hashes(tokens)
    red = connector._build_xavier_hashes(tokens, None, keys([_image(20, 20, "red")]))
    blue = connector._build_xavier_hashes(tokens, None, keys([_image(20, 20, "blue")]))
    assert red == connector._build_xavier_hashes(
        tokens, None, keys([_image(20, 20, "red")])
    )
    # Block 0 precedes the image; blocks 1-2 contain it; block 3 chains on them.
    assert red[0] == blue[0] == text[0]
    assert all(len({r, b, t}) == 3 for r, b, t in zip(red[1:], blue[1:], text[1:]))
    moved = connector._build_xavier_hashes(tokens, None, keys([_image(21, 20, "red")]))
    assert moved[1] != red[1]
    # An item beyond the hashed prefix does not affect it.
    assert connector._build_xavier_hashes(
        tokens[:16], None, keys([_image(20, 20, "red")])
    ) == connector._build_xavier_hashes(tokens[:16])


def test_multimodal_requests_probe_and_store_with_item_identity(
    connector, connector_module
):
    tokens = [7] * 33
    request = SimpleNamespace(
        request_id="r",
        prompt_token_ids=tokens,
        mm_features=[_image(4, 8, "red")],
        kv_transfer_params={},
    )
    expected = connector._build_xavier_hashes(
        tokens[:32], None, connector._mm_hash_keys(request.mm_features)
    )
    queried = []

    async def query(request_id, hashes):
        queried.extend(hashes)
        return {}

    connector._query_remote_blocks = query
    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    assert queried == expected[:1]

    connector.update_state_after_alloc(request, None, 0)
    meta = connector_module.XavierConnectorMetadata()
    connector._add_store_request(meta, "r", tokens, [[1, 2]])
    assert meta.store_requests[0].block_hashes == [key for key, _ in expected]
    connector._requests_need_load.clear()
    connector.request_finished(request, [1, 2])
    assert "r" not in connector._request_mm_keys


def test_unidentified_multimodal_items_are_rejected(connector):
    request = SimpleNamespace(
        request_id="r", prompt_token_ids=list(range(17)), mm_features=[object()]
    )
    with pytest.raises(ValueError, match="identified multimodal"):
        connector.get_num_new_matched_tokens(request, 0)


def _actor(**fields):
    return SimpleNamespace(_kv_schema_v1=None, **fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["normal", "one-page", "miss", "timeout"])
async def test_local_lmcache_shard_windows(
    connector_module, shared_config, monkeypatch, case
):
    from ....xavier.tests.utils import mock_lmcache_backend

    monkeypatch.delenv("XAVIER_LMCACHE_BORROW_BYTES", raising=False)
    backend, storages = mock_lmcache_backend(
        monkeypatch, cpu_bytes=4096 if case == "one-page" else 8192
    )
    shared_config.parallel_config.tensor_parallel_size = 2
    shared_config.kv_transfer_config.get_from_extra_config = lambda *args: {
        "rank": 1,
        "world_size": 2,
        "role": "hybrid",
        "cache_backend": backend,
    }
    actor = _actor(
        _rank=1,
        _snapshot_store=None,
        _cache_backend=backend,
        _local_restores_v1={},
        _shard_releases_v1={},
    )
    for method in (
        "reserve_local_shard_window_v1",
        "prefetch_and_reserve_blocks_v1",
        "reserve_blocks_v1",
        "release_blocks_v1",
        "release_remote_blocks_v1",
        "read_request_blocks_v1",
        "_write_request_blocks_v1",
    ):
        setattr(actor, method, getattr(TransferActor, method).__get__(actor))
    workers = []
    caches = [torch.zeros(8, 2, 4) for _ in range(2)]
    for shard, cache in enumerate(caches):
        worker = _worker(
            connector_module,
            shared_config,
            _groups((["layer"], _spec())),
            shard,
            {"layer": cache},
        )
        worker._get_transfer_ref = AsyncMock(return_value=actor)
        worker._attach_local_read = AsyncMock(return_value=None)
        workers.append(worker)
        TransferActor.configure_kv_schema_v1(
            actor, 16, worker._kv_schema.layers, "auto", shard, 2
        )
    TransferActor.configure_snapshots_v1(actor, 8)
    store = actor._snapshot_store
    # The scheduler accepted just three of five offered blocks. Neither
    # the local prefix nor skipped and truncated positions may be touched.
    keys = [85, 13, 36]
    for key in keys:
        for shard, worker in enumerate(workers):
            row = torch.full((1, 8), key + shard, dtype=torch.float32)
            store.stage(worker._shard_rows.layer, [key], row.view(torch.uint8))
        assert store.publish([key], set(actor._kv_schema_v1[1])) == [key]
    load = connector_module.XavierLoadRequest(
        "request",
        {1: {85: 1, 99: 2, 13: 3, 36: 4, 98: 5}},
        "1:lease",
        {0: {1: {85: 5, 13: 2, 36: 6}}},
        prefetch_shards=True,
    )
    if case == "miss":
        del storages[0].pages[13]
    unblock = asyncio.Event()
    if case == "timeout":
        read = actor.read_request_blocks_v1

        async def stall(rank, reads):
            if reads[0].keys == [13]:
                await unblock.wait()
            return await read(rank, reads)

        actor.read_request_blocks_v1 = stall
        monkeypatch.setattr(connector_module, "_HOST_SHARD_STALL_TIMEOUT", 0.2)
    try:
        jobs = asyncio.gather(*(worker._prefetch_shard(load) for worker in workers))
        await asyncio.wait_for(jobs, 3)
        for worker, cache in zip(workers, caches):
            assert cache[[0, 1, 3, 4, 7]].eq(0).all()
            assert cache[5].eq(85 + worker._snapshot_shard).all()
            if case in ("miss", "timeout"):
                assert worker._failed_shard_loads == {"request"}
                assert cache[[2, 6]].eq(0).all()
            else:
                assert not worker._failed_shard_loads
                assert cache[2].eq(13 + worker._snapshot_shard).all()
                assert cache[6].eq(36 + worker._snapshot_shard).all()
        if case == "timeout":
            for cache in caches:
                cache.fill_(-1)  # The engine recycled these destinations.
            unblock.set()
            await asyncio.gather(*(job for w in workers for job in w._late_shard_loads))
            assert all(cache.eq(-1).all() for cache in caches)
        assert not store.leases and not actor._local_restores_v1
        assert not actor._shard_releases_v1
        assert store.get_stats()["l2_hits"] == (1 if case == "miss" else 3)
    finally:
        unblock.set()
        for worker in workers:
            worker.shutdown()
        await store.close()


def test_replica_schema_waits_for_every_shard():
    actor = _actor()
    shard = {"layer@tp0": ((2,), torch.float16)}
    other = {"layer@tp1": ((2,), torch.float16)}
    TransferActor.configure_kv_schema_v1(actor, 16, shard, "auto", 0, 2)
    assert actor._kv_schema_v1 is None
    # Re-registration by a restarted worker is idempotent.
    TransferActor.configure_kv_schema_v1(actor, 16, shard, "auto", 0, 2)
    TransferActor.configure_kv_schema_v1(actor, 16, other, "auto", 1, 2)
    assert actor._kv_schema_v1 == (16, {**shard, **other}, "auto")
    # The scheduler registers the merged schema it collected from the workers.
    TransferActor.configure_kv_schema_v1(actor, 16, {**shard, **other}, "auto")
    with pytest.raises(ValueError, match="schema changed"):
        TransferActor.configure_kv_schema_v1(
            actor, 16, {"layer@tp0": ((4,), torch.float16)}, "auto", 0, 2
        )
    with pytest.raises(ValueError, match="schema changed"):
        TransferActor.configure_kv_schema_v1(actor, 16, shard, "auto")


@pytest.mark.parametrize(
    "shards,error",
    [
        ([(16, "layer", "auto"), (16, "layer", "auto")], "overlapping"),
        ([(16, "a", "auto"), (32, "b", "auto")], "different"),
        ([(16, "a", "auto"), (16, "b", "fp8")], "different"),
    ],
)
def test_inconsistent_shards_are_rejected(shards, error):
    actor = _actor()
    with pytest.raises(ValueError, match=error):
        for index, (block_size, layer, dtype) in enumerate(shards):
            TransferActor.configure_kv_schema_v1(
                actor, block_size, {layer: ((2,), torch.float16)}, dtype, index, 2
            )


def test_blocks_publish_once_all_shards_are_staged():
    store = KVSnapshotStore(4)
    actor = _actor(_snapshot_store=store)
    for rank in range(2):
        TransferActor.configure_kv_schema_v1(
            actor, 16, {f"layer@tp{rank}": ((2,), torch.float32)}, "auto", rank, 2
        )
    store.stage("layer@tp0", [5, 6], torch.ones(2, 2))
    # One shard alone is not a readable block, whatever its worker reports.
    assert TransferActor.publish_blocks_v1(actor, [5, 6], {"layer@tp0"}) == ([], [])
    assert not store.reserve("2:r", [5])
    store.stage("layer@tp1", [5], torch.full((1, 2), 2.0))
    assert TransferActor.publish_blocks_v1(actor, [5, 6], {"layer@tp1"}) == ([5], [])
    assert store.reserve("2:r", [5])
    assert store.read("layer@tp1", [5]).tolist() == [[2.0, 2.0]]


def test_unsharded_publication_uses_reported_layers():
    store = KVSnapshotStore(2)
    actor = _actor(_snapshot_store=store)
    TransferActor.configure_kv_schema_v1(
        actor, 16, {"K": ((2,), torch.float32), "V": ((2,), torch.float32)}, "auto"
    )
    store.stage("K", [5], torch.ones(1, 2))
    assert TransferActor.publish_blocks_v1(actor, [5], {"K"}) == ([5], [])


@pytest.mark.asyncio
async def test_lease_is_released_after_every_shard(monkeypatch):
    import xoscar as xo

    remote = SimpleNamespace(release_blocks_v1=AsyncMock())
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    actor = SimpleNamespace(_world_addresses=["a", "b", "c"])
    transfers = {2: {1: 0}}

    await TransferActor.release_remote_blocks_v1(actor, "lease", transfers, 0, 2)
    await TransferActor.release_remote_blocks_v1(actor, "lease", transfers, 0, 2)
    remote.release_blocks_v1.assert_not_awaited()
    await TransferActor.release_remote_blocks_v1(actor, "lease", transfers, 1, 2)
    remote.release_blocks_v1.assert_awaited_once_with("lease")
    assert not actor._shard_releases_v1

    # The scheduler owns the lease and releases it without waiting for workers.
    await TransferActor.release_remote_blocks_v1(actor, "other", transfers, 0, 2)
    await TransferActor.release_remote_blocks_v1(actor, "other", transfers)
    assert remote.release_blocks_v1.await_count == 2
    assert not actor._shard_releases_v1


@pytest.mark.asyncio
async def test_shard_workers_share_one_source_reservation(monkeypatch):
    import xoscar as xo

    started = asyncio.Event()
    ready = asyncio.Event()
    transfers = {0: {44: 0}}

    async def reserve(lease, requested_transfers):
        assert lease == "lease" and requested_transfers == transfers
        started.set()
        await ready.wait()
        return True

    actor = SimpleNamespace(
        _shard_reservations_v1={},
        _world_addresses=["producer"],
        reserve_remote_blocks_v1=AsyncMock(side_effect=reserve),
    )
    remote = SimpleNamespace(release_blocks_v1=AsyncMock())
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    workers = [
        asyncio.create_task(
            TransferActor.reserve_remote_shards_v1(actor, "lease", transfers)
        )
        for _ in range(2)
    ]
    await asyncio.wait_for(started.wait(), timeout=2)
    assert all(not worker.done() for worker in workers)
    ready.set()
    assert await asyncio.gather(*workers) == [True, True]
    actor.reserve_remote_blocks_v1.assert_awaited_once()
    await TransferActor.release_remote_blocks_v1(actor, "lease", transfers, 0, 2)
    assert "lease" in actor._shard_reservations_v1
    remote.release_blocks_v1.assert_not_awaited()
    await TransferActor.release_remote_blocks_v1(actor, "lease", transfers, 1, 2)
    assert not actor._shard_reservations_v1
    remote.release_blocks_v1.assert_awaited_once_with("lease")


@pytest.mark.asyncio
async def test_concurrent_shard_reads_do_not_interleave(monkeypatch):
    import xoscar as xo
    from xoscar.collective import xoscar_pygloo as xp

    events = []
    release = threading.Event()

    async def start_send(to_rank, reads):
        events.append(("send", reads[0].layer))

    def recv(context, pointer, size, dtype, from_rank):
        events.append(("recv", size))
        assert release.wait(5)

    monkeypatch.setattr(xp, "recv", recv)
    monkeypatch.setattr(
        xo,
        "actor_ref",
        AsyncMock(
            return_value=SimpleNamespace(start_send_request_blocks_v1=start_send)
        ),
    )
    actor = SimpleNamespace(
        _world_addresses=["sender"], _rank=1, _context=None, get_gloo_dtype=lambda t: t
    )
    reads = [
        [LayerRead(f"K@tp{rank}", [1], [0], (rank + 1,), torch.float32)]
        for rank in range(2)
    ]
    tasks = [
        asyncio.create_task(TransferActor.read_request_blocks_v1(actor, 0, read))
        for read in reads
    ]
    for _ in range(50):
        await asyncio.sleep(0.01)
        if len(events) >= 2:
            break
    # The second shard waits for the first send/receive pair to complete.
    assert events == [("send", "K@tp0"), ("recv", 4)]
    release.set()
    payloads = await asyncio.gather(*tasks)
    assert events == [
        ("send", "K@tp0"),
        ("recv", 4),
        ("send", "K@tp1"),
        ("recv", 8),
    ]
    assert [payload.numel() for payload in payloads] == [4, 8]


def test_every_shard_gets_one_receive_buffer_before_any_gets_two(monkeypatch):
    from ....xavier.backends.torch import local_read

    monkeypatch.setattr(sys, "platform", "linux")
    made = []

    def buffer(*args, **kwargs):
        made.append(SimpleNamespace(metadata=lambda number=len(made): number))
        return made[-1]

    monkeypatch.setattr(local_read, "SharedReadBuffer", buffer)
    actor = SimpleNamespace(_kv_schema_num_shards_v1=2)
    metadata = partial(TransferActor.get_local_read_metadata_v1, actor)
    assert metadata(0) == 0
    assert metadata(0, 1) is None
    assert metadata(1) == 1
    assert metadata(0, 1) == 2 and metadata(1, 1) == 3
    assert metadata(0, 1) == 2 and len(made) == 4


@pytest.mark.skipif(sys.platform != "linux", reason="requires /dev/shm")
@pytest.mark.parametrize("from_rank", [1, 7], ids=["self", "remote-gloo"])
@pytest.mark.asyncio
async def test_each_shard_reads_through_its_own_shared_buffer(from_rank):
    actor = SimpleNamespace(
        _rank=1,
        _read_request_blocks_shared_v1=AsyncMock(
            side_effect=AssertionError(
                "self reads do not need a peer shared-buffer RPC"
            )
        ),
    )
    try:
        metadata = [TransferActor.get_local_read_metadata_v1(actor, i) for i in (0, 1)]
        assert metadata[0]["token"] != metadata[1]["token"]
        # Repeated discovery by a worker reuses its buffer.
        assert TransferActor.get_local_read_metadata_v1(actor, 1) == metadata[1]
        assert getattr(actor, "_local_read_buffer_v1", None) is None

        async def read(from_rank, reads, *, _buffer):
            _buffer.fill_(from_rank)

        actor.read_request_blocks_v1 = read
        # This peer is not on the same host: the buffers receive over Gloo.
        actor._shared_pack_ranks_v1 = {7: False}
        reads = [LayerRead("K", [1], [0], (2,), torch.float32)]
        # Both shards hold a lease at once; neither falls back to tensor RPC.
        leases = [
            await TransferActor.read_request_blocks_local_v1(
                actor, from_rank, reads, item["token"]
            )
            for item in metadata
        ]
        assert None not in leases and leases[0] != leases[1]
        assert (
            await TransferActor.read_request_blocks_local_v1(
                actor, 7, reads, b"unknown"
            )
            is None
        )
        for lease in leases:
            TransferActor.release_local_read_v1(actor, lease)
        owners = list(actor._local_read_shard_buffers_v1.values())
        assert all(owner._lease is None for owner in owners)
        actor._read_request_blocks_shared_v1.assert_not_awaited()
    finally:
        for owner in getattr(actor, "_local_read_shard_buffers_v1", {}).values():
            owner.close()


def test_tp_workers_stage_their_shard_through_host_memory(
    connector_module, shared_config, monkeypatch
):
    # A CUDA IPC export would make the replica's single TransferActor wait on
    # a GPU that a rank may hold in a collective while waiting for the actor.
    shared_config.parallel_config.tensor_parallel_size = 2
    caches = _groups((["layer"], _spec()))
    worker = _worker(
        connector_module, shared_config, caches, 1, {"layer": torch.zeros(8, 2, 4)}
    )
    try:
        assert worker._packed_gather is None and worker._gpu_export_arena is None
        store = connector_module.XavierStoreRequest("r", [4], [222], [[4]])
        assert not worker._can_queue_ipc_export([store])
        worker._get_connector_metadata = (
            lambda: connector_module.XavierConnectorMetadata(store_requests=[store])
        )

        async def filter_requests(pending):
            return pending

        staged = []
        # Without same-host buffers the worker stages through actor RPCs.
        worker._save_shard_blocks = lambda pending: False
        worker._kv_schema_complete = True  # Every rank has registered.
        worker._filter_store_requests = filter_requests
        worker._stage_missing_registered_layers = staged.append
        worker._register_blocks = AsyncMock()
        worker._enqueue_ipc_export = Mock(side_effect=AssertionError("CUDA IPC"))
        worker.wait_for_save()
        assert staged == [[store]]
        worker._register_blocks.assert_awaited_once_with([store])

        # Staging is synchronous, so each step takes a bounded leading part.
        # Every rank computes the same bound and completes the same blocks.
        block_bytes = worker._cpu_export_size([store])
        monkeypatch.setattr(connector_module, "_MAX_SHARD_STAGE_BYTES", 3 * block_bytes)
        first = connector_module.XavierStoreRequest("a", [1, 2], [11, 12], [[1, 2]])
        second = connector_module.XavierStoreRequest(
            "b", [3, 4, 5], [13, 14, 15], [[3, 4, 5]]
        )
        admitted = worker._admit_shard_stages([first, second])
        assert [request.block_hashes for request in admitted] == [[11, 12], [13]]
        assert admitted[1].block_ids_by_group == [[3]]

        # A chunked prefill repeats blocks that still wait for peer shards.
        # They do not use the next step's budget, so this rank keeps up.
        admitted = worker._admit_shard_stages([first, second])
        assert [request.block_hashes for request in admitted] == [[14, 15]]
        assert worker._admit_shard_stages([first, second]) == []
        # If the peers never completed a block, it becomes eligible again.
        later = time.monotonic() + 60
        monkeypatch.setattr(connector_module.time, "monotonic", lambda: later)
        admitted = worker._admit_shard_stages([first])
        assert [request.block_hashes for request in admitted] == [[11, 12]]
    finally:
        worker.shutdown()


def test_rank_loads_peer_rows_into_its_caches(connector_module, shared_config):
    shared_config.parallel_config.tensor_parallel_size = 2
    groups = _groups((["a", "b"], _spec()))
    values = {
        "a": torch.arange(64, dtype=torch.float32).reshape(8, 2, 4),
        "b": torch.arange(24, dtype=torch.int16).reshape(8, 3),
    }
    producer = _worker(connector_module, shared_config, groups, 1, values)
    consumer = _worker(
        connector_module,
        shared_config,
        groups,
        1,
        {name: torch.zeros_like(value) for name, value in values.items()},
    )
    try:
        rows = consumer._shard_rows
        assert rows.layer == producer._shard_rows.layer
        assert rows.row_bytes == 2 * 4 * 4 + 3 * 2
        stored = {44: 4, 66: 6}  # Content key -> block on the producer.
        reads = []

        async def read(transfer, rank, batch, device, stream=None):
            reads.append((rank, [(part.layer, part.keys) for part in batch]))
            keys = [key for part in batch for key in part.keys]
            sources = {name: [stored[k] for k in keys] for name in rows.caches}
            return producer._gather_shard_rows(sources, len(keys))[0].reshape(-1)

        async def transfer_ref():
            return None

        async def attach(transfer, *, rank=None):
            return None  # No same-host buffer: rows arrive as tensors.

        consumer._read_shard_rows = read
        consumer._attach_local_read = attach
        consumer._get_transfer_ref = transfer_ref
        consumer._load_request_blocks(
            connector_module.XavierLoadRequest(
                "r",
                {2: {66: 0, 44: 1}},
                local_transfers_by_group={0: {2: {66: 1, 44: 3}}},
            )
        )
        # One read fetched each row once, for every cache of the rank.
        assert reads == [(2, [(rows.layer, [66, 44])])]
        for name, value in values.items():
            loaded = consumer._registered_kv_caches[f"{name}@tp1"]
            assert torch.equal(loaded[[1, 3]], value[[6, 4]])
            assert not loaded[[0, 2, 4, 5, 6, 7]].any()
    finally:
        producer.shutdown()
        consumer.shutdown()


@pytest.mark.parametrize("gpu_result", [[66], RuntimeError("peer lost"), []])
def test_rank_reads_from_cpu_only_rows_the_gpu_did_not_load(
    connector_module, shared_config, gpu_result
):
    shared_config.parallel_config.tensor_parallel_size = 2
    groups = _groups((["a"], _spec()))
    values = {"a": torch.arange(64, dtype=torch.float32).reshape(8, 2, 4)}
    producer = _worker(connector_module, shared_config, groups, 1, values)
    consumer = _worker(
        connector_module, shared_config, groups, 1, {"a": torch.zeros(8, 2, 4)}
    )
    try:
        stored = {44: 4, 66: 6}
        reads, gpu_calls = [], []

        async def read(transfer, rank, batch, device, stream=None):
            keys = [key for part in batch for key in part.keys]
            reads.append(keys)
            sources = {name: [stored[k] for k in keys] for name in rows.caches}
            return producer._gather_shard_rows(sources, len(keys))[0].reshape(-1)

        class Transfer:
            async def load_gpu_shard_v1(self, shard, lease, rank, keys, mappings):
                gpu_calls.append((shard, lease, rank, keys, mappings))
                if isinstance(gpu_result, BaseException):
                    raise gpu_result
                return gpu_result

        async def transfer_ref():
            return Transfer()

        async def attach(transfer, *, rank=None):
            return None

        rows = consumer._shard_rows
        consumer._live_shards = True
        consumer._shard_gpu_state = True  # Registered with the actor.
        consumer._read_shard_rows = read
        consumer._attach_local_read = attach
        consumer._get_transfer_ref = transfer_ref

        async def reserve(request):
            assert gpu_calls
            expected = {3: {44: 1}} if gpu_result == [66] else {3: {44: 1}, 2: {66: 0}}
            assert request.transfers == expected
            return True

        async def release(request):
            pass

        consumer._reserve_load_request = reserve
        consumer._release_load_request = release
        consumer._call(
            consumer._prefetch_shard(
                connector_module.XavierLoadRequest(
                    "r",
                    {2: {66: 0, 44: 1}},
                    lease="lease-1",
                    local_transfers_by_group={0: {2: {66: 1, 44: 3}}},
                    prefetch_shards=True,
                    live_fallback_sources={44: 3, 66: 2},
                )
            )
        )
        # One mapping per cache group, not per cache.
        assert gpu_calls == [(1, "lease-1", 2, [66, 44], {0: {66: 1, 44: 3}})]
        expected = [[44]] if gpu_result == [66] else [[66], [44]]
        assert reads == expected
        loaded = consumer._registered_kv_caches["a@tp1"]
        assert torch.equal(loaded[3], values["a"][4])
    finally:
        producer.shutdown()
        consumer.shutdown()


def _shard_actor(tracker, monkeypatch, shards=2):
    from .. import transfer as transfer_module

    async def actor_ref(**kwargs):
        return tracker

    monkeypatch.setattr(transfer_module.xo, "actor_ref", actor_ref)
    actor = _actor(
        _snapshot_store=KVSnapshotStore(8),
        _snapshot_export_lock_v1=asyncio.Lock(),
        _rank=1,
    )
    actor.publish_blocks_v1 = TransferActor.publish_blocks_v1.__get__(actor)
    return actor


def _close_shard_actor(actor):
    pool = actor.__dict__.pop("_shard_stage_pool_v1", None)
    if pool is not None:
        pool.shutdown()
    for reader in actor.__dict__.get("_shard_stage_readers_v1", {}).values():
        reader.close()


def _handover(connector_module, config, actor, tp_rank, values):
    """A TP worker whose actor calls reach ``actor`` on the worker's loop."""
    caches = _groups((["layer"], _spec()))
    worker = _worker(connector_module, config, caches, tp_rank, {"layer": values})
    calls = []

    class Ref:
        async def stage_shard_blocks_v1(self, *args):
            calls.append(args)
            return await TransferActor.stage_shard_blocks_v1(actor, *args)

    async def transfer_ref():
        return Ref()

    schema = worker._kv_schema
    TransferActor.configure_kv_schema_v1(
        actor, schema.block_size, schema.layers, schema.cache_dtype, tp_rank, 2
    )
    worker._kv_schema_complete = True  # The test registers every rank up front.
    worker._snapshot_shard = tp_rank
    worker._get_transfer_ref = transfer_ref
    worker._stage_missing_registered_layers = Mock(
        side_effect=AssertionError("staged through actor RPCs")
    )
    return worker, calls


def _settle(worker):
    """Wait for the actor's replies, then let the worker collect them."""
    jobs = worker._shard_stage.jobs
    if jobs:
        worker._call(asyncio.wait([job[0] for job in jobs]))
    worker.get_finished(set())


def _store_step(connector_module, worker, *requests):
    worker._get_connector_metadata = lambda: connector_module.XavierConnectorMetadata(
        store_requests=list(requests)
    )
    worker.wait_for_save()


@pytest.mark.skipif(sys.platform != "linux", reason="requires /dev/shm")
@pytest.mark.parametrize("placed", [False, True])
def test_tp_workers_hand_their_shard_over_without_waiting(
    connector_module, shared_config, monkeypatch, placed
):
    shared_config.parallel_config.tensor_parallel_size = 2
    tracker = SimpleNamespace(
        unregister_blocks=AsyncMock(), register_snapshot_blocks=AsyncMock()
    )
    actor = _shard_actor(tracker, monkeypatch)
    values = [
        torch.arange(64, dtype=torch.float32).reshape(8, 2, 4) + 100 * rank
        for rank in (0, 1)
    ]
    workers = [
        _handover(connector_module, shared_config, actor, rank, values[rank])
        for rank in (0, 1)
    ]
    request = connector_module.XavierStoreRequest("r", [4, 6], [44, 66], [[4, 6]])
    store = actor._snapshot_store
    try:
        (first, first_calls), (second, second_calls) = workers
        if placed:
            import os

            from ....xavier.backends.torch.local_read import SharedReadBuffer

            allowed = os.sched_getaffinity(0)
            local = frozenset({min(allowed)})
            monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
            for worker, _ in workers:
                stage = worker._shard_stage_state()
                stage.cpus = local
                stage.start_copier()
                assert stage.copier is not None
            acquire = SharedReadBuffer.acquire

            caller = threading.get_ident()

            def check_affinity(buffer, size):
                assert threading.get_ident() != caller
                assert os.sched_getaffinity(0) == local
                return acquire(buffer, size)

            monkeypatch.setattr(SharedReadBuffer, "acquire", check_affinity)
        _store_step(connector_module, first, request)
        if placed:
            assert os.sched_getaffinity(0) == allowed
        # The request was submitted, and the step did not wait for its reply.
        state = first._shard_stage
        assert len(first_calls) == 1 and len(state.jobs) == 1
        assert state.pending == {44, 66}
        assert len(state.free) == connector_module._SHARD_STAGE_BUFFERS - 1
        # A chunked prefill repeats the blocks while the reply is pending.
        _store_step(connector_module, first, request)
        assert len(first_calls) == 1

        _settle(first)
        assert not state.jobs and not state.pending
        assert len(state.free) == connector_module._SHARD_STAGE_BUFFERS
        assert set(state.known) == {44, 66}
        # One shard alone is not readable, and nothing reached the tracker.
        assert not store.reserve("2:r", [44])
        tracker.register_snapshot_blocks.assert_not_awaited()

        _store_step(connector_module, second, request)
        _settle(second)
        tracker.register_snapshot_blocks.assert_awaited_once_with(0, [44, 66], 1)
        assert store.reserve("2:r", [44, 66])
        for rank, (worker, _) in enumerate(workers):
            stored = store.read(worker._shard_rows.layer, [44, 66])
            assert torch.equal(
                stored.view(torch.float32).view(2, 2, 4), values[rank][[4, 6]]
            )

        # Confirmed blocks cost nothing until the trust in them expires. Then
        # the worker only asks, again without waiting.
        _store_step(connector_module, first, request)
        assert len(first_calls) == 1
        later = time.monotonic() + 60
        monkeypatch.setattr(connector_module.time, "monotonic", lambda: later)
        _store_step(connector_module, first, request)
        assert first_calls[-1][1] == [] and first_calls[-1][4] == [44, 66]
        _settle(first)
        assert set(state.known) == {44, 66}

        # A block the store evicted is staged again by the next request.
        later += 60
        store.release("2:r")
        while store._evict_one(set()):
            pass
        _store_step(connector_module, first, request)
        _settle(first)
        assert not state.known
        _store_step(connector_module, first, request)
        assert [keys for _, _, keys in first_calls[-1][1]] == [[44, 66]]
    finally:
        for worker, _ in workers:
            worker.shutdown()
        _close_shard_actor(actor)


def test_finished_request_keeps_its_blocks_for_tp_staging(
    connector_module, shared_config, monkeypatch
):
    shared_config.parallel_config.tensor_parallel_size = 2
    scheduler = connector_module.XavierConnector(
        shared_config, None, _groups((["layer"], _spec()))
    )
    empty_step = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={},
    )
    try:
        meta = connector_module.XavierConnectorMetadata()
        scheduler._add_store_request(meta, "r", list(range(50)), [[1, 2, 3, 4]], 48)
        hashes = meta.store_requests[0].block_hashes
        assert len(hashes) == 3
        # Without vLLM's keep-alive hook an idle engine could stop with the
        # blocks held: they are freed at once.
        request = SimpleNamespace(request_id="r", num_computed_tokens=48)
        assert scheduler.request_finished_all_groups(request, ([1, 2, 3],)) == (
            False,
            None,
        )
        assert not scheduler.has_pending_push_work()

        monkeypatch.setattr(
            connector_module.KVConnectorBase_V1,
            "has_pending_push_work",
            lambda self: False,
            raising=False,
        )
        scheduler._add_store_request(meta, "r", list(range(50)), [[1, 2, 3, 4]], 48)
        # The request holds other blocks after a preemption, and only the
        # first two are computed completely.
        request = SimpleNamespace(request_id="r", num_computed_tokens=40)
        assert scheduler.request_finished_all_groups(request, ([7, 8, 9],)) == (
            True,
            None,
        )
        drains = scheduler.build_connector_meta(empty_step).drain_requests
        assert drains == [
            connector_module.XavierStoreRequest("r", [7, 8], hashes[:2], [[7, 8]])
        ]
        assert not scheduler.build_connector_meta(empty_step).drain_requests
        # The engine keeps stepping until every worker reported the request.
        assert scheduler.has_pending_push_work()
        scheduler.update_connector_output(SimpleNamespace(finished_sending=None))
        assert scheduler.has_pending_push_work()
        scheduler.update_connector_output(SimpleNamespace(finished_sending={"r"}))
        assert not scheduler.has_pending_push_work()
        # Without a store request there is nothing to stage.
        assert scheduler.request_finished_all_groups(request, ([7, 8],)) == (
            False,
            None,
        )
    finally:
        scheduler.shutdown()


def test_drain_skips_blocks_that_were_cached_when_scheduled(
    connector_module, shared_config, monkeypatch
):
    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "has_pending_push_work",
        lambda self: False,
        raising=False,
    )
    shared_config.parallel_config.tensor_parallel_size = 2
    scheduler = connector_module.XavierConnector(
        shared_config, None, _groups((["layer"], _spec()))
    )
    try:
        # The first block came from the prefix cache or the store.
        new = SimpleNamespace(
            req_id="r",
            prompt_token_ids=list(range(50)),
            block_ids=([1, 2, 3, 4],),
            num_computed_tokens=16,
        )
        meta = connector_module.XavierConnectorMetadata()
        scheduler._build_store_meta(
            SimpleNamespace(
                scheduled_new_reqs=[new],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
                num_scheduled_tokens={"r": 34},
            ),
            meta,
        )
        hashes = meta.store_requests[0].block_hashes
        request = SimpleNamespace(request_id="r", num_computed_tokens=50)
        assert scheduler.request_finished_all_groups(request, ([1, 2, 3, 4],)) == (
            True,
            None,
        )
        drains = scheduler.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
                num_scheduled_tokens={},
            )
        ).drain_requests
        assert drains == [
            # The last, partial block is not offered either.
            connector_module.XavierStoreRequest("r", [2, 3], hashes[1:3], [[2, 3]])
        ]
        assert not scheduler.__dict__.get("_drain_from")
    finally:
        scheduler.shutdown()


def test_resumed_request_never_drains_blocks_it_did_not_compute(
    connector_module, shared_config, monkeypatch
):
    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "has_pending_push_work",
        lambda self: False,
        raising=False,
    )
    shared_config.parallel_config.tensor_parallel_size = 2
    scheduler = connector_module.XavierConnector(
        shared_config, None, _groups((["layer"], _spec()))
    )
    tokens = list(range(50))
    try:
        new = SimpleNamespace(
            req_id="r",
            prompt_token_ids=tokens,
            block_ids=([1, 2, 3, 4],),
            num_computed_tokens=0,
        )
        meta = connector_module.XavierConnectorMetadata()
        scheduler._build_store_meta(
            SimpleNamespace(
                scheduled_new_reqs=[new],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
                num_scheduled_tokens={"r": 48},
            ),
            meta,
        )
        assert len(meta.store_requests[0].block_hashes) == 3
        # Preempted and resumed in a new block table: the step computes only
        # part of the first block, then the request is cancelled.
        meta = connector_module.XavierConnectorMetadata()
        scheduler._build_store_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["r"],
                    num_computed_tokens=[0],
                    new_block_ids=[([9],)],
                    resumed_req_ids={"r"},
                ),
                num_scheduled_tokens={"r": 10},
            ),
            meta,
        )
        assert not meta.store_requests
        request = SimpleNamespace(request_id="r", num_computed_tokens=10)
        assert scheduler.request_finished_all_groups(request, ([9],)) == (
            False,
            None,
        )
        assert not scheduler.has_pending_push_work()
    finally:
        scheduler.shutdown()


@pytest.mark.skipif(sys.platform != "linux", reason="requires /dev/shm")
def test_finished_requests_are_staged_before_their_blocks_are_freed(
    connector_module, shared_config, monkeypatch
):
    shared_config.parallel_config.tensor_parallel_size = 2
    tracker = SimpleNamespace(
        unregister_blocks=AsyncMock(), register_snapshot_blocks=AsyncMock()
    )
    actor = _shard_actor(tracker, monkeypatch)
    worker, calls = _handover(
        connector_module, shared_config, actor, 0, torch.zeros(8, 2, 4)
    )
    monkeypatch.setattr(connector_module, "_MAX_SHARD_STAGE_BYTES", 2 * 4 * 4)
    Request = connector_module.XavierStoreRequest
    finished = Request("done", [1, 2, 3], [11, 12, 13], [[1, 2, 3]])
    live = Request("live", [5], [15], [[5]])

    def step(store=(), drains=()):
        meta = connector_module.XavierConnectorMetadata(
            store_requests=list(store), drain_requests=list(drains)
        )
        worker._connector_metadata = meta
        worker._get_connector_metadata = lambda: meta
        worker.wait_for_save()
        jobs = worker._shard_stage.jobs
        if jobs:
            worker._call(asyncio.wait([job[0] for job in jobs]))
        sent, _ = worker.get_finished(set())
        return sent

    try:
        # One row per step: the finished request goes first, and it is
        # reported once, when its last block left the device. The actor
        # does not confirm rank 0's rows alone; they are not staged twice.
        assert step([live], [finished]) == set()
        assert step([live]) == set()
        assert step([live]) == {"done"}
        assert step([live]) == set()
        staged = [keys for call in calls for _, _, keys in call[1]]
        assert staged == [[11], [12], [13], [15]]

        # The last request of an idle engine: steps without new work still
        # stage it, one batch at a time.
        assert step(drains=[Request("last", [2, 3], [21, 22], [[2, 3]])]) == set()
        assert step() == {"last"}
        staged = [keys for call in calls for _, _, keys in call[1]]
        assert staged[-2:] == [[21], [22]]

        # Staging that makes no progress releases the blocks after a while.
        worker._save_shard_blocks = lambda pending: True
        assert step(drains=[Request("stalled", [6], [16], [[6]])]) == set()
        later = time.monotonic() + connector_module._SHARD_DRAIN_STALL_SECONDS + 1
        monkeypatch.setattr(connector_module.time, "monotonic", lambda: later)
        assert step() == {"stalled"}

        # A worker that cannot stage releases a finished request at once.
        worker._kv_schema_complete = False
        worker._register_kv_schema = AsyncMock(return_value=False)
        assert step(drains=[Request("early", [7], [17], [[7]])]) == {"early"}
    finally:
        worker.shutdown()
        _close_shard_actor(actor)


@pytest.mark.skipif(sys.platform != "linux", reason="requires /dev/shm")
def test_shard_handover_is_bounded_and_falls_back(
    connector_module, shared_config, monkeypatch
):
    shared_config.parallel_config.tensor_parallel_size = 2
    tracker = SimpleNamespace(
        unregister_blocks=AsyncMock(), register_snapshot_blocks=AsyncMock()
    )
    actor = _shard_actor(tracker, monkeypatch)
    worker, calls = _handover(
        connector_module, shared_config, actor, 0, torch.zeros(8, 2, 4)
    )
    TransferActor.configure_kv_schema_v1(
        actor, 16, {"rows@tp1": ((32,), torch.uint8)}, "auto", 1, 2
    )
    try:
        # Every rank takes the same leading blocks of an oversized step.
        row_bytes = 2 * 4 * 4
        monkeypatch.setattr(connector_module, "_MAX_SHARD_STAGE_BYTES", 3 * row_bytes)
        first = connector_module.XavierStoreRequest("a", [1, 2], [11, 12], [[1, 2]])
        second = connector_module.XavierStoreRequest(
            "b", [3, 4, 5], [13, 14, 15], [[3, 4, 5]]
        )
        _store_step(connector_module, worker, first, second)
        assert [keys for _, _, keys in calls[-1][1]] == [[11, 12, 13]]
        _settle(worker)
        _store_step(connector_module, worker, first, second)
        assert [keys for _, _, keys in calls[-1][1]] == [[14, 15]]
        _settle(worker)

        # An actor that cannot attach the buffers gets tensors instead.
        from ....xavier.backends.torch import local_read

        for reader in actor.__dict__.pop("_shard_stage_readers_v1").values():
            reader.close()
        monkeypatch.setattr(
            local_read.LocalReadBuffer,
            "attach",
            classmethod(lambda cls, metadata, **kwargs: None),
        )
        third = connector_module.XavierStoreRequest("c", [6], [16], [[6]])
        _store_step(connector_module, worker, third)
        _settle(worker)
        assert not worker._shard_stage.buffers

        async def filter_requests(pending):
            return pending

        staged = []
        worker._filter_store_requests = filter_requests
        worker._stage_missing_registered_layers = staged.append
        worker._register_blocks = AsyncMock()
        _store_step(connector_module, worker, third)
        assert [request.block_hashes for request in staged[0]] == [[16]]
    finally:
        worker.shutdown()
        _close_shard_actor(actor)


@pytest.mark.skipif(sys.platform != "linux", reason="requires /dev/shm")
def test_buffers_of_an_unacknowledged_handover_are_never_reused(
    connector_module, shared_config, monkeypatch
):
    # The worker loses the reply while the actor still copies the buffer. A
    # second request must not land in that buffer, or the actor would store
    # its row under the first request's key.
    from concurrent.futures import ThreadPoolExecutor

    shared_config.parallel_config.tensor_parallel_size = 2
    tracker = SimpleNamespace(
        unregister_blocks=AsyncMock(), register_snapshot_blocks=AsyncMock()
    )
    actor = _shard_actor(tracker, monkeypatch)
    values = torch.arange(64, dtype=torch.float32).reshape(8, 2, 4)
    worker, _ = _handover(connector_module, shared_config, actor, 0, values)
    TransferActor.configure_kv_schema_v1(
        actor, 16, {"rows@tp1": ((32,), torch.uint8)}, "auto", 1, 2
    )
    gate = threading.Event()
    pool = ThreadPoolExecutor(1)

    class Held:
        def submit(self, fn, *args):
            return pool.submit(lambda: (gate.wait(), fn(*args))[1])

    monkeypatch.setattr(
        TransferActor, "_shard_stage_executor_v1", lambda self: Held(), raising=False
    )
    copies = []

    class Ref:
        async def stage_shard_blocks_v1(self, *args):
            copy = asyncio.ensure_future(
                TransferActor.stage_shard_blocks_v1(actor, *args)
            )
            copies.append(copy)
            if len(copies) == 1:
                await asyncio.sleep(0)  # The actor takes its view of the buffer.
                raise ConnectionError("connection closed")
            return await copy

    async def transfer_ref():
        return Ref()

    worker._get_transfer_ref = transfer_ref
    store = actor._snapshot_store
    layer = worker._shard_rows.layer
    try:
        state = worker._shard_stage_state()
        buffers = list(state.buffers)
        _store_step(
            connector_module,
            worker,
            connector_module.XavierStoreRequest("a", [2], [44], [[2]]),
        )
        (job,) = state.jobs
        used = job[1][0][0]
        worker._call(asyncio.wait([job[0]]))
        worker.get_finished(set())
        # The buffer left the pool for good and a fresh one took its place.
        assert used not in state.buffers and used not in state.free
        assert len(state.buffers) == len(buffers) == len(state.free)
        assert 44 not in state.known

        _store_step(
            connector_module,
            worker,
            connector_module.XavierStoreRequest("b", [3], [66], [[3]]),
        )
        gate.set()
        worker._call(asyncio.wait(copies))
        _settle(worker)
        assert torch.equal(
            store.blocks[66][layer].view(torch.float32).view(2, 4), values[3]
        )
        # The first request's key holds its own row or nothing at all.
        block = store.blocks.get(44)
        assert block is None or torch.equal(
            block[layer].view(torch.float32).view(2, 4), values[2]
        )
    finally:
        gate.set()
        pool.shutdown()
        worker.shutdown()
        _close_shard_actor(actor)


@pytest.mark.skipif(sys.platform != "linux", reason="requires /dev/shm")
def test_copies_that_no_longer_fit_the_surviving_pool_use_actor_rpcs(
    connector_module, shared_config, monkeypatch
):
    # Lost replies retire buffers, and /dev/shm may have no room to replace
    # them. A copy sized for the old pool must not wait forever for buffers
    # that no longer exist, and later copies have to fit the smaller pool.
    import errno

    from ....xavier.backends.torch import local_read

    shared_config.parallel_config.tensor_parallel_size = 2
    worker = _worker(
        connector_module,
        shared_config,
        _groups((["layer"], _spec())),
        0,
        {"layer": torch.arange(64, dtype=torch.float32).reshape(8, 2, 4)},
    )
    worker._kv_schema_complete = True
    row_bytes = worker._shard_rows.row_bytes
    monkeypatch.setattr(connector_module, "_MAX_SHARD_STAGE_BYTES", 6 * row_bytes)
    lost = []
    handovers = []
    rpc_rows = []
    disconnect = asyncio.Event()

    class Ref:
        async def stage_shard_blocks_v1(self, shard, stages, *args):
            keys = [key for _, _, staged in stages for key in staged]
            if len(lost) < 2:
                lost.append(keys)
                await disconnect.wait()
                raise ConnectionError("connection closed")
            handovers.append([staged for _, _, staged in stages])
            return keys

        async def stage_layer_batches_v1(self, entries, metadata):
            rpc_rows.extend(key for _, keys, _ in entries for key in keys)

        refresh_snapshot_blocks_v1 = AsyncMock(return_value=([], []))

    async def transfer_ref():
        return Ref()

    worker._get_transfer_ref = transfer_ref

    def request(first_key):
        return connector_module.XavierStoreRequest(
            "r", list(range(6)), list(range(first_key, first_key + 6)), [list(range(6))]
        )

    try:
        state = worker._shard_stage_state()
        for buffer in state.buffers:
            buffer.close()
        # Eight slots of two rows each: a step of six rows takes three.
        state.buffers = [local_read.SharedReadBuffer(2 * row_bytes) for _ in range(8)]
        state.free = list(state.buffers)
        _store_step(connector_module, worker, request(100))
        _store_step(connector_module, worker, request(200))
        assert len(state.jobs) == 2 and len(state.free) == 2
        # The third step's copy waits: only two slots are free for now.
        _store_step(connector_module, worker, request(300))
        assert len(state.copies) == 1 and len(state.jobs) == 2 and not rpc_rows

        def no_space(*args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(local_read, "SharedReadBuffer", no_space)
        disconnect.set()
        _settle(worker)
        # Both replies were lost and nothing could be replaced: two slots are
        # left, fewer than the waiting copy needs. It went through the RPCs.
        assert lost == [list(range(100, 106)), list(range(200, 206))]
        assert len(state.buffers) == 2 == len(state.free)
        assert not state.copies and not state.pending
        assert rpc_rows == list(range(300, 306))
        Ref.refresh_snapshot_blocks_v1.assert_awaited_once()
        assert set(state.known) == set(range(300, 306))

        # New steps are sized for the surviving pool and use it again.
        _store_step(connector_module, worker, request(400))
        _settle(worker)
        assert handovers == [[[400, 401], [402, 403]]] or handovers == [
            [[402, 403], [400, 401]]
        ]
        assert set(range(400, 404)) <= set(state.known)
    finally:
        worker.shutdown()


@pytest.mark.skipif(sys.platform != "linux", reason="requires /dev/shm")
@pytest.mark.asyncio
@pytest.mark.parametrize("shard", [None, 0])
async def test_same_host_peer_fills_receive_buffer_directly(monkeypatch, shard):
    from ....xavier.backends.torch.local_read import LocalReadBuffer
    from .. import transfer as transfer_module

    store = KVSnapshotStore(4)
    store.stage("K@tp0", [5, 6], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    store.publish([5, 6], {"K@tp0"})
    producer = _actor(_snapshot_store=store, _rank=1)
    reachable = True

    class Peer:
        async def pack_request_blocks_shared_v1(self, *args):
            if not reachable:
                return False
            return await TransferActor.pack_request_blocks_shared_v1(producer, *args)

    async def actor_ref(**kwargs):
        return Peer()

    monkeypatch.setattr(transfer_module.xo, "actor_ref", actor_ref)
    consumer = SimpleNamespace(_rank=2, _world_addresses={1: "producer"})
    for name in ("_read_request_blocks_shared_v1", "_retire_local_read_buffer_v1"):
        setattr(
            consumer,
            name,
            getattr(TransferActor, name).__get__(consumer),
        )
    consumer.read_request_blocks_v1 = AsyncMock()
    reads = [LayerRead("K@tp0", [6, 5], [0, 1], (2,), torch.float32)]
    local = None
    try:
        metadata = TransferActor.get_local_read_metadata_v1(consumer, shard)
        local = LocalReadBuffer.attach(metadata)
        lease = await TransferActor.read_request_blocks_local_v1(
            consumer, 1, reads, metadata["token"]
        )
        # The peer wrote the blocks itself: no Gloo receive was needed.
        consumer.read_request_blocks_v1.assert_not_awaited()
        payload = local.copy(lease, reads[0].nbytes, pin_memory=False)
        assert payload.view(torch.float32).tolist() == [3.0, 4.0, 1.0, 2.0]
        TransferActor.release_local_read_v1(consumer, lease)

        # A peer that cannot reach the buffer is remembered and uses Gloo.
        reachable = False
        for _ in range(2):
            lease = await TransferActor.read_request_blocks_local_v1(
                consumer, 1, reads, metadata["token"]
            )
            TransferActor.release_local_read_v1(consumer, lease)
        assert consumer.read_request_blocks_v1.await_count == 2
        assert consumer._shared_pack_ranks_v1 == {1: False}

        # After a failed write the peer may still own the buffer: retire it.
        consumer._shared_pack_ranks_v1.clear()
        reachable = True
        store.release_consumer(2)
        reads = [LayerRead("K@tp0", [7], [0], (2,), torch.float32)]
        with pytest.raises(KeyError):
            await TransferActor.read_request_blocks_local_v1(
                consumer, 1, reads, metadata["token"]
            )
        assert not transfer_module._local_read_owners(consumer)
        assert not local.valid()
        assert TransferActor.get_local_read_metadata_v1(consumer, shard) != metadata
    finally:
        if local is not None:
            local.close()
        for owner in transfer_module._local_read_owners(consumer):
            owner.close()
        for writer in producer.__dict__.get("_shared_pack_writers_v1", {}).values():
            writer.close()


def test_ranks_do_not_stage_before_every_shard_is_registered(
    connector_module, shared_config, monkeypatch
):
    # A backend such as LMCache is created from the replica's complete schema.
    # The rank that reaches its first save before its peer has registered must
    # neither stage into the missing store nor publish.
    from ....xavier.backends.torch import backend as backend_module
    from .. import transfer as transfer_module

    shared_config.parallel_config.tensor_parallel_size = 2
    monkeypatch.setattr(
        backend_module,
        "create_snapshot_backend",
        lambda capacity, *args, **kwargs: KVSnapshotStore(capacity),
    )
    tracker = SimpleNamespace(
        unregister_blocks=AsyncMock(), register_snapshot_blocks=AsyncMock()
    )
    actor = _actor(
        _snapshot_store=None,
        _snapshot_capacity=None,
        _cache_backend={"name": "lmcache"},
        _snapshot_export_lock_v1=asyncio.Lock(),
        _rank=1,
    )
    actor.configure_snapshots_v1 = TransferActor.configure_snapshots_v1.__get__(actor)
    actor.publish_blocks_v1 = TransferActor.publish_blocks_v1.__get__(actor)

    class Ref:
        def __getattr__(self, name):
            method = getattr(TransferActor, name)

            async def call(*args, **kwargs):
                result = method(actor, *args, **kwargs)
                return await result if asyncio.iscoroutine(result) else result

            return call

    async def actor_ref(address=None, uid=None):
        is_transfer = uid is not None and uid.startswith(TransferActor.default_uid())
        return Ref() if is_transfer else tracker

    monkeypatch.setattr(transfer_module.xo, "actor_ref", actor_ref)
    request = connector_module.XavierStoreRequest("r", [4], [44], [[4]])
    workers = [
        _worker(
            connector_module,
            shared_config,
            _groups((["layer"], _spec())),
            rank,
            {"layer": torch.full((8, 2, 4), float(rank + 1))},
        )
        for rank in (0, 1)
    ]
    try:
        for worker in workers:
            # Stage through actor RPCs on every platform.
            worker._save_shard_blocks = lambda pending: False
        first, second = workers
        _store_step(connector_module, first, request)
        assert actor._snapshot_store is None and actor._kv_schema_v1 is None
        tracker.register_snapshot_blocks.assert_not_awaited()

        # The second rank completes the schema, which creates the backend.
        _store_step(connector_module, second, request)
        store = actor._snapshot_store
        assert store is not None and not store.ready
        row = store.blocks[44][second._shard_rows.layer]
        assert row.view(torch.float32).eq(2).all()

        # The first rank stages its shard with the next request for the block.
        _store_step(connector_module, first, request)
        assert store.reserve("2:r", [44])
        row = store.read(first._shard_rows.layer, [44])
        assert row.view(torch.float32).eq(1).all()
    finally:
        for worker in workers:
            worker.shutdown()


def test_actor_skips_staging_without_a_store():
    actor = _actor(_snapshot_store=None, _kv_schema_num_shards_v1=2)
    entries = [("layer@tp0", [44], torch.zeros(8, dtype=torch.uint8))]
    TransferActor.stage_layer_batches_v1(actor, entries, [((2,), torch.float32)])
    assert TransferActor.publish_blocks_v1(actor, [44], {"layer@tp0"}) == ([], [])


def test_source_gpu_offer_is_fenced_before_block_reuse(connector_module, shared_config):
    shared_config.parallel_config.tensor_parallel_size = 2
    connector = connector_module.XavierConnector(
        shared_config, None, _groups((["a"], _spec()), (["b"], _spec()))
    )
    source = AsyncMock()
    connector._get_transfer_ref = AsyncMock(return_value=source)
    connector._xavier_config.update(
        block_tracker_address="tracker", block_tracker_uid="blocks"
    )
    blocks = [SimpleNamespace(block_id=i, is_null=i == 0) for i in range(6)]
    pool = SimpleNamespace(blocks=blocks, touch=Mock(), unpin_blocks=Mock())
    connector._kv_cache_manager = SimpleNamespace(block_pool=pool)
    connector._store_hashes = {"r": [11, 22, 33]}
    request = SimpleNamespace(
        request_id="r", num_computed_tokens=48, num_in_flight_tokens=16
    )
    try:
        connector._publish_live_shard_prefix(request, ([1, 2, 3], [4, 0, 5]))
        ticket, keys, groups, address, uid = (
            source.publish_live_shard_rows_v1.await_args.args
        )
        # The second row has a null group and the third is still in flight.
        assert keys == [11]
        assert groups == {0: [1], 1: [4]}
        assert {b.block_id for b in pool.touch.call_args.args[0]} == {1, 4}
        assert pool.touch.call_args.args[0] == pool.unpin_blocks.call_args.args[0]
        assert (address, uid) == ("tracker", "blocks")
        watch = pool.unpin_blocks.call_args.args[1]
        watch(blocks[4])
        source.revoke_live_shard_rows_v1.assert_awaited_once_with((ticket,))
        assert not connector._live_shard_keys
        watch(blocks[1])
        source.revoke_live_shard_rows_v1.assert_awaited_once()
    finally:
        connector.shutdown()


def test_live_gpu_offer_prefers_gpu_and_preserves_alternate_host_source():
    from ....xavier.block_tracker import BlockTracker

    tracker = BlockTracker()
    keys = [(11, 0), (22, 1)]
    tracker.register_snapshot_blocks(0, [11, 22], 3)
    tracker.publish_live_shard_rows(1, "offer", [11])
    remote, fallback = tracker.query_live_shard_blocks(2, keys)
    assert remote == {1: {(11, 11, 0)}, 3: {(22, 22, 1)}}
    assert fallback == {11: 3}
    tracker.revoke_live_shard_offers(1, ["offer"])
    assert tracker.query_live_shard_blocks(2, keys) == (
        {3: {(11, 11, 0), (22, 22, 1)}},
        {},
    )


@pytest.mark.parametrize(
    "world,backend,export,budget",
    [
        (3, "native", True, 0),
        (3, "lmcache", True, 0),
        (2, "native", False, None),
        (2, "lmcache", True, None),
    ],
)
@pytest.mark.parametrize("tp", [1, 2])
def test_existing_transport_and_local_only_export_boundary(
    connector_module, shared_config, monkeypatch, world, backend, export, budget, tp
):
    shared_config.parallel_config.tensor_parallel_size = tp
    monkeypatch.setattr(
        connector_module.KVConnectorBase_V1,
        "has_pending_push_work",
        lambda *a: True,
        raising=False,
    )
    shared_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "role": "hybrid",
        "gpu_cache_bytes": 0,
        "world_size": world,
        "cache_backend": {"name": backend},
    }
    instance = connector_module.XavierConnector(
        shared_config, None, _groups((["layer"], _spec()))
    )
    try:
        assert instance._gpu_budget == (budget if tp == 1 else None)
        assert instance._export_snapshots is export
        if not export:
            meta = connector_module.XavierConnectorMetadata()
            instance._build_store_meta(object(), meta)
            assert not meta.store_requests
            instance._store_hashes = {"r": [111]}
            assert (
                instance._shard_drain_request(
                    SimpleNamespace(request_id="r", num_computed_tokens=16), ([0],)
                )
                is None
            )
            assert not instance._store_hashes
        assert instance._reuse_own_snapshots is (world == 2 and backend == "lmcache")
        assert instance._restore_own_snapshots is (
            world > 2 and backend == "lmcache" and instance._gpu_budget is None
        )
        instance._rank = 1
        if instance._reuse_own_snapshots:
            scope = {"exclude_rank": None}
        elif instance._restore_own_snapshots:
            scope = {"exclude_rank": 1, "own_snapshots": True}
        else:
            scope = {"exclude_rank": 1}
        assert instance._snapshot_query_scope() == scope
        assert instance._live_query_scope() == (
            {"own_snapshots": True} if instance._restore_own_snapshots else {}
        )
    finally:
        instance.shutdown()


@pytest.mark.parametrize("rank", [0, 1])
def test_shard_drain_bounds_work_and_tracks_shared_rows(
    connector_module, shared_config, monkeypatch, rank
):
    shared_config.parallel_config.tensor_parallel_size = 2
    groups = _groups(
        (["a"], _spec()), (["ring"], _spec(prefix_cacheable=False)), (["b"], _spec())
    )
    values = torch.arange(8, dtype=torch.int32).reshape(8, 1) + rank * 100
    worker = _worker(
        connector_module, shared_config, groups, rank, {"a": values, "b": values + 10}
    )
    worker._kv_schema_complete = True
    row_bytes = worker._shard_rows.row_bytes
    monkeypatch.setattr(connector_module, "_MAX_SHARD_STAGE_BYTES", 2 * row_bytes)
    buffer = Mock(capacity=row_bytes)
    state = worker._shard_stage = connector_module._ShardStage(buffers=[buffer])
    # Model the actor's replies manually. A copy alone, even before any
    # peer confirms it, must count for every request sharing those rows.
    worker._poll_shard_stages = Mock()
    sources = worker._shard_row_sources = Mock(wraps=worker._shard_row_sources)
    Request = connector_module.XavierStoreRequest
    ids = list(range(7))
    first = Request("a", ids, [11, 12, 13, 14, 15, 16, 17], [ids, [], ids[::-1]])
    other = Request("b", ids, [11, 12, 13, 14, 15, 18, 19], [ids, [], ids[::-1]])

    def step(keys, positions, done):
        worker._connector_metadata = connector_module.XavierConnectorMetadata()
        assert worker._finish_shard_drains() == done
        assert sum(len(r.block_hashes) for r in sources.call_args.args[0]) <= len(keys)
        (copy,) = state.copies
        state.copies.clear()
        assert copy[0] == keys
        payload = copy[1].view(torch.int32).tolist()
        assert payload == [[rank * 100 + i, rank * 100 + 16 - i] for i in positions]
        state.pending.clear()

    try:
        # Already copied rows outside the first window may disappear from
        # pending before we reach them. Expired entries still need a check.
        state.pending.add(16)
        state.known[14] = 0.0
        worker._connector_metadata = connector_module.XavierConnectorMetadata(
            drain_requests=[first, other]
        )
        worker._get_connector_metadata = lambda: worker._connector_metadata
        worker.wait_for_save()
        assert worker._finish_shard_drains() == set()
        assert state.check == [14]
        assert [r.block_hashes for r in sources.call_args.args[0]] == [[11]]
        assert state.copies.pop()[0] == [11]
        state.pending.clear()
        assert [r.block_hashes for r in worker._shard_drain_requests()] == [
            [12, 13],
            [12, 13],
        ]

        # Backpressure must not advance past a batch we could not gather.
        buffer.capacity = 2 * row_bytes
        monkeypatch.setattr(connector_module, "_SHARD_STAGE_COPIES", 0)
        worker._connector_metadata = connector_module.XavierConnectorMetadata()
        assert worker._finish_shard_drains() == set()
        assert not state.copies
        monkeypatch.setattr(connector_module, "_SHARD_STAGE_COPIES", 2)
        step([12, 13], [1, 2], set())
        step([15, 17], [4, 6], {"a"})
        step([18, 19], [5, 6], {"b"})

        # None of the copies was acknowledged by the actor. Progress is
        # local to the finished requests: a later request can retry them.
        retry = Request("retry", [1, 2], [12, 13], [[1, 2], [], [5, 4]])
        assert worker._save_shard_blocks([retry])
        assert state.copies.pop()[0] == [12, 13]
    finally:
        worker.shutdown()


@pytest.mark.parametrize("other", [(8,), (7,), None])
def test_admission_requires_agreement_from_all_workers(other):
    actor = _actor()
    layers = [{"a": ((2,), torch.float16)}, {"b": ((2,), torch.float16)}]
    TransferActor.configure_kv_schema_v1(actor, 64, layers[0], "auto", 0, 2, (8,))
    assert TransferActor.get_admission_groups_v1(actor) is None
    TransferActor.configure_kv_schema_v1(actor, 64, layers[1], "auto", 1, 2, other)
    TransferActor.configure_kv_schema_v1(
        actor, 64, {**layers[0], **layers[1]}, "auto", admission_groups=(8,)
    )
    expected = (8,) if other == (8,) else None
    assert TransferActor.get_admission_groups_v1(actor) == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_mm_admission_reports_cacheable_specs(
    connector_module, shared_config, monkeypatch, enabled
):
    from xinference import inference_diagnostics

    monkeypatch.setattr(inference_diagnostics, "MM_ADMISSION", enabled)
    shared_config.model_config.is_multimodal_model = True
    caches = _groups(
        (["window"], _spec(prefix_cacheable=False, block_size=32)),
        (["latent"], _spec()),
        (["index"], _spec()),
    )
    instance = connector_module.XavierConnector(shared_config, None, caches)
    try:
        assert instance._admission_groups == ((1, 2) if enabled else None)
    finally:
        instance.shutdown()
