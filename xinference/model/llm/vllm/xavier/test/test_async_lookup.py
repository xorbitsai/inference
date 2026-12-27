# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Deferred/compact prefix discovery for ordinary snapshot replicas."""

import asyncio
import time
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ..block_tracker import VLLMBlockTracker


def _caches():
    return SimpleNamespace(
        num_blocks=16,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["layer"],
                kv_cache_spec=SimpleNamespace(),
            )
        ],
    )


def _connector(connector_module, connector_config, *, async_queue, role="hybrid"):
    if async_queue:
        connector_config.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=1)
        base = connector_config.kv_transfer_config.get_from_extra_config
        connector_config.kv_transfer_config.get_from_extra_config = (
            lambda *args, **kwargs: {**base(*args, **kwargs), "role": role}
        )
    else:
        connector_config.scheduler_config = SimpleNamespace()
    return connector_module.XavierConnector(connector_config, None, _caches())


def _request(request_id, tokens=65, **updates):
    values = dict(
        request_id=request_id,
        prompt_token_ids=list(range(tokens)),
        num_prompt_tokens=tokens,
        num_computed_tokens=0,
        skip_reading_external_kv=False,
        resumable=False,
        cache_salt=None,
        mm_features=None,
    )
    values.update(updates)
    return SimpleNamespace(**values)


def _compact_tracker():
    tracker = SimpleNamespace()
    tracker.get_snapshot_directory = AsyncMock(return_value=None)

    async def compact(engine, hashes, exclude_rank=None):
        return {
            2: (
                array("Q", [content for content, _ in hashes]),
                array("i", [placeholder for _, placeholder in hashes]),
            )
        }

    async def compact_many(engine, queries, exclude_rank=None):
        return [await compact(engine, hashes, exclude_rank) for hashes in queries]

    tracker.query_blocks_compact = AsyncMock(side_effect=compact)
    tracker.query_blocks_compact_many = AsyncMock(side_effect=compact_many)
    tracker.query_blocks = AsyncMock()
    return tracker


def _wire(connector, tracker):
    connector._get_tracker_ref = AsyncMock(return_value=tracker)
    connector._reserve_load_request = AsyncMock(return_value=True)


def test_compact_lookup_builds_transfers_without_legacy_sets(
    connector_module, connector_config
):
    connector = _connector(connector_module, connector_config, async_queue=False)
    tracker = _compact_tracker()
    _wire(connector, tracker)
    try:
        request = _request("compact")
        assert connector.get_num_new_matched_tokens(request, 0) == (64, False)
        # One probe for the first uncached block and one remainder query.
        assert tracker.query_blocks_compact.await_count == 2
        assert connector._tracker_compact is True
        load = connector._requests_need_load["compact"]
        assert sum(len(blocks) for blocks in load.transfers.values()) == 4
        assert list(load.transfers) == [2]
        tracker.query_blocks.assert_not_awaited()
    finally:
        connector.shutdown()


def test_missing_compact_method_falls_back_to_legacy_protocol(
    connector_module, connector_config
):
    connector = _connector(connector_module, connector_config, async_queue=False)
    tracker = SimpleNamespace(
        get_snapshot_directory=AsyncMock(return_value=None),
        query_blocks=AsyncMock(
            side_effect=lambda engine, hashes, exclude_rank=None: {
                2: {(content, content, placeholder) for content, placeholder in hashes}
            }
        ),
    )
    _wire(connector, tracker)
    try:
        request = _request("legacy")
        assert connector.get_num_new_matched_tokens(request, 0) == (64, False)
        assert connector._tracker_compact is False
        assert tracker.query_blocks.await_count == 2
        load = connector._requests_need_load["legacy"]
        assert sum(len(blocks) for blocks in load.transfers.values()) == 4
    finally:
        connector.shutdown()


def test_deferred_lookup_returns_none_then_caches_the_hit(
    connector_module, connector_config
):
    connector = _connector(connector_module, connector_config, async_queue=True)
    tracker = _compact_tracker()
    _wire(connector, tracker)
    try:
        request = _request("deferred")
        assert connector._async_snapshot_lookup is True
        assert connector.may_load_async(request) is True
        assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
        pending = connector._pending_prefetch_lookups[request.request_id]
        connector._call(pending.task)
        assert connector.get_num_new_matched_tokens(request, 0) == (64, False)
        # A second call before allocation uses the cached result, not the
        # tracker, so the scheduler cannot probe repeatedly.
        calls = tracker.query_blocks_compact_many.await_count
        assert connector.get_num_new_matched_tokens(request, 0) == (64, False)
        assert tracker.query_blocks_compact_many.await_count == calls
        cached = connector._snapshot_lookup_cache[request.request_id]
        assert cached.retry_at - time.monotonic() > 1.0
    finally:
        connector.shutdown()


def test_deferred_lookups_coalesce_into_one_tracker_call(
    connector_module, connector_config, monkeypatch
):
    monkeypatch.setattr(connector_module, "_LOOKUP_BATCH_WINDOW", 0.05)
    connector = _connector(connector_module, connector_config, async_queue=True)
    tracker = _compact_tracker()
    _wire(connector, tracker)
    try:
        first = _request("first")
        second = _request("second", tokens=97)
        assert connector.get_num_new_matched_tokens(first, 0) == (None, False)
        assert connector.get_num_new_matched_tokens(second, 0) == (None, False)
        tasks = [
            connector._pending_prefetch_lookups[request.request_id].task
            for request in (first, second)
        ]
        connector._call(asyncio.gather(*tasks))
        batched_sizes = [
            len(call.args[1])
            for call in tracker.query_blocks_compact_many.await_args_list
        ]
        assert batched_sizes, "the deferred lookups should reach the tracker"
        assert max(batched_sizes) >= 2
        assert connector.get_num_new_matched_tokens(first, 0) == (64, False)
        assert connector.get_num_new_matched_tokens(second, 0) == (96, False)
    finally:
        connector.shutdown()


def test_batch_attribute_error_falls_back_to_legacy_protocol(
    connector_module, connector_config
):
    connector = _connector(connector_module, connector_config, async_queue=True)
    tracker = SimpleNamespace(
        get_snapshot_directory=AsyncMock(return_value=None),
        query_blocks=AsyncMock(
            side_effect=lambda engine, hashes, exclude_rank=None: {
                2: {(content, content, placeholder) for content, placeholder in hashes}
            }
        ),
    )
    _wire(connector, tracker)
    try:
        first = _request("batch-a")
        second = _request("batch-b", tokens=97)
        assert connector.get_num_new_matched_tokens(first, 0) == (None, False)
        assert connector.get_num_new_matched_tokens(second, 0) == (None, False)
        tasks = [
            connector._pending_prefetch_lookups[request.request_id].task
            for request in (first, second)
        ]
        connector._call(asyncio.gather(*tasks))
        assert connector._tracker_compact is False
        assert tracker.query_blocks.await_count >= 2
        assert connector.get_num_new_matched_tokens(first, 0) == (64, False)
        assert connector.get_num_new_matched_tokens(second, 0) == (96, False)
    finally:
        connector.shutdown()


def test_shutdown_cancels_inflight_batch_lookup(connector_module, connector_config):
    connector = _connector(connector_module, connector_config, async_queue=True)
    gate = asyncio.Event()

    async def hang(engine, queries, exclude_rank=None):
        await gate.wait()
        return [{} for _ in queries]

    tracker = SimpleNamespace(
        get_snapshot_directory=AsyncMock(return_value=None),
        query_blocks_compact_many=AsyncMock(side_effect=hang),
        query_blocks_compact=AsyncMock(return_value={}),
        query_blocks=AsyncMock(return_value={}),
    )
    _wire(connector, tracker)
    request = _request("shutdown")
    try:
        assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
        # Run the batch window and let the flush task enter the tracker call.
        connector._call(asyncio.sleep(0))
        connector._call(asyncio.sleep(0.01))
        assert connector._lookup_batch_tasks
        connector.shutdown()
        connector._call(asyncio.sleep(0))
        assert getattr(connector, "_lookup_batch_task", None) is None
        assert not getattr(connector, "_lookup_batch_tasks", set())
    finally:
        connector.shutdown()


def test_batch_timeout_finishes_lookups_as_misses(
    connector_module, connector_config, monkeypatch
):
    monkeypatch.setattr(connector_module, "_LOOKUP_BATCH_TIMEOUT", 0.01)
    connector = _connector(connector_module, connector_config, async_queue=True)

    async def slow(engine, queries, exclude_rank=None):
        await asyncio.sleep(5)
        return [{} for _ in queries]

    tracker = SimpleNamespace(
        get_snapshot_directory=AsyncMock(return_value=None),
        query_blocks_compact_many=AsyncMock(side_effect=slow),
        query_blocks_compact=AsyncMock(return_value={}),
        query_blocks=AsyncMock(return_value={}),
    )
    _wire(connector, tracker)
    request = _request("timeout")
    try:
        assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
        pending = connector._pending_prefetch_lookups[request.request_id]
        connector._call(pending.task)
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    finally:
        connector.shutdown()


def test_resumable_request_keeps_synchronous_lookup(connector_module, connector_config):
    connector = _connector(connector_module, connector_config, async_queue=True)
    tracker = _compact_tracker()
    _wire(connector, tracker)
    try:
        request = _request("resumable", resumable=True)
        assert connector.may_load_async(request) is False
        assert connector.get_num_new_matched_tokens(request, 0) == (64, False)
        # The synchronous path answers at once instead of deferring.
        assert not connector._pending_prefetch_lookups
        assert tracker.query_blocks_compact.await_count == 2
        tracker.query_blocks_compact_many.assert_not_awaited()
    finally:
        connector.shutdown()


def test_malformed_remote_payload_raises(connector_module):
    with pytest.raises(ValueError, match="payload"):
        connector_module.XavierConnector._remote_by_placeholder({1: ([101], [0])})


def test_lookup_during_inflight_batch_starts_a_new_flush(
    connector_module, connector_config, monkeypatch
):
    monkeypatch.setattr(connector_module, "_LOOKUP_BATCH_WINDOW", 0.0)
    connector = _connector(connector_module, connector_config, async_queue=True)
    gate = asyncio.Event()
    calls = []

    async def compact_many(engine, queries, exclude_rank=None):
        calls.append(len(queries))
        if len(calls) == 1:
            await gate.wait()
        return [{} for _ in queries]

    tracker = SimpleNamespace(
        get_snapshot_directory=AsyncMock(return_value=None),
        query_blocks_compact_many=AsyncMock(side_effect=compact_many),
        query_blocks_compact=AsyncMock(return_value={}),
        query_blocks=AsyncMock(return_value={}),
    )
    _wire(connector, tracker)
    first = _request("inflight-first")
    second = _request("inflight-second")
    try:
        assert connector.get_num_new_matched_tokens(first, 0) == (None, False)
        for _ in range(50):
            if calls:
                break
            connector._call(asyncio.sleep(0.001))
        assert calls == [1]
        # The first RPC is in flight, but its window is already detached.
        assert getattr(connector, "_lookup_batch_task", None) is None

        assert connector.get_num_new_matched_tokens(second, 0) == (None, False)
        for _ in range(50):
            if len(calls) >= 2:
                break
            connector._call(asyncio.sleep(0.001))
        assert len(calls) == 2, "a lookup in a new window must flush its own RPC"

        gate.set()
        pending = [
            lookup.task for lookup in connector._pending_prefetch_lookups.values()
        ]
        if pending:
            connector._call(asyncio.gather(*pending, return_exceptions=True))
        assert connector.get_num_new_matched_tokens(first, 0) == (0, False)
        assert connector.get_num_new_matched_tokens(second, 0) == (0, False)
    finally:
        gate.set()
        connector.shutdown()


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_async_lookup_is_disabled_for_pd_roles(
    connector_module, connector_config, role
):
    connector = _connector(
        connector_module, connector_config, async_queue=True, role=role
    )
    tracker = _compact_tracker()
    _wire(connector, tracker)
    try:
        assert connector._async_snapshot_lookup is False
        request = _request(f"pd-{role}")
        assert connector.get_num_new_matched_tokens(request, 0) == (64, False)
        assert not connector._pending_prefetch_lookups
        assert tracker.query_blocks_compact.await_count == 2
        tracker.query_blocks_compact_many.assert_not_awaited()
    finally:
        connector.shutdown()


def test_compact_tracker_protocol_matches_legacy_tracker(connector_module):
    """Both formats resolve the same placeholder-to-block mapping."""
    tracker = VLLMBlockTracker()
    keys = [11, 22, 33]
    tracker.register_snapshot_blocks(0, keys, 2)
    hashes = [(11, 0), (22, 1), (33, 2)]
    remote = tracker.query_blocks_compact(0, hashes, exclude_rank=1)
    by_placeholder = connector_module.XavierConnector._remote_by_placeholder(remote)
    assert by_placeholder == {0: (2, 11), 1: (2, 22), 2: (2, 33)}
    legacy = tracker.query_blocks(0, hashes, exclude_rank=1)
    assert (
        connector_module.XavierConnector._remote_by_placeholder(legacy)
        == by_placeholder
    )


@pytest.mark.asyncio
async def test_snapshot_reservation_with_legacy_actor(connector, connector_module):
    peer = SimpleNamespace(reserve_remote_blocks_v1=AsyncMock(return_value=True))
    connector._get_transfer_ref = AsyncMock(return_value=peer)
    load = connector_module.XavierLoadRequest(
        "hit", {2: {10: 0}}, "lease", async_snapshot=True
    )
    assert await connector._reserve_load_request(load)
    assert not load.async_snapshot
    peer.reserve_remote_blocks_v1.assert_awaited_once_with("lease", load.transfers)

    # A failure inside the new RPC must not cause a second reservation.
    peer.reserve_snapshot_load_v1 = AsyncMock(side_effect=AttributeError("bad schema"))
    load.async_snapshot = True
    with pytest.raises(AttributeError, match="bad schema"):
        await connector._reserve_load_request(load)
    assert peer.reserve_remote_blocks_v1.await_count == 1


def _results(connector, ids):
    _, received = connector.get_finished(ids)
    return SimpleNamespace(finished_recving=received, failed_recving=set())


@pytest.mark.parametrize(
    "threshold,block_bytes,expected",
    [
        (None, 8 << 20, False),
        (None, (8 << 20) + 1, True),
        (0, 1, True),
        (64 << 20, 16 << 20, False),
        (64 << 20, (16 << 20) + 1, True),
    ],
)
def test_async_snapshot_size_threshold(
    connector_module, connector_config, monkeypatch, threshold, block_bytes, expected
):
    # Export tuning must not affect the four-block restore decision.
    monkeypatch.setattr(connector_module, "_MAX_EXPORT_BYTES", 1)
    config = {} if threshold is None else {"async_snapshot_threshold_bytes": threshold}
    connector_config.kv_transfer_config.get_from_extra_config = lambda *a: config
    c = _connector(connector_module, connector_config, async_queue=True)
    c._async_snapshot_load = True
    c._snapshot_block_bytes = block_bytes
    _wire(c, _compact_tracker())
    hit = _request("hit")
    try:
        assert c.get_num_new_matched_tokens(hit, 0) == (None, False)
        c._call(c._pending_prefetch_lookups["hit"].task)
        assert c.get_num_new_matched_tokens(hit, 0) == (64, False)
        decoder = _request(
            "decoder",
            status=SimpleNamespace(name="RUNNING"),
            is_prefill_chunk=False,
            num_computed_tokens=66,
            num_output_tokens=1,
        )
        c.update_state_after_alloc(decoder, None, 0)
        assert c.get_num_new_matched_tokens(hit, 0) == (64, expected)
    finally:
        c._release_load_request = AsyncMock()
        c.shutdown()


@pytest.mark.parametrize("local,accepted", [(False, 64), (True, 0), (True, 32)])
def test_snapshot_receive_plan(
    connector_module, connector_config, monkeypatch, local, accepted
):
    import torch

    module = connector_module
    monkeypatch.setattr(module.sys, "platform", "linux")
    monkeypatch.setattr(
        module.KVConnectorBase_V1, "get_transfer_results", _results, raising=False
    )
    connector_config.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=1)
    connector_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 1,
        "role": "hybrid",
        "world_size": 3,
    }
    caches = _caches()
    # vLLM 0.35 stores the block size and prefix policy on the group.
    caches.kv_cache_groups = [
        SimpleNamespace(
            layer_names=["layer"],
            block_size=16,
            prefix_cacheable=True,
            manager_cls=type("FullAttentionManager", (), {}),
        )
    ]
    c = module.XavierConnector(connector_config, None, caches)
    c.set_xfer_handshake_metadata(
        {
            0: module.XavierKVSchema(
                16,
                {"layer": ((5 << 20,), torch.bfloat16)},
                "auto",
                async_snapshot_ready=True,
            )
        }
    )
    c._get_tracker_ref = AsyncMock(return_value=_compact_tracker())
    peer = SimpleNamespace(
        reserve_snapshot_load_v1=AsyncMock(return_value=(True, local))
    )
    c._get_transfer_ref = AsyncMock(return_value=peer)
    c._release_load_request = AsyncMock()
    request = _request("hit")

    decoder = _request(
        "decoder",
        num_computed_tokens=66,
        num_output_tokens=2,
        num_output_placeholders=0,
        is_prefill_chunk=False,
        max_tokens=32,
        status=SimpleNamespace(name="RUNNING"),
    )

    def match():
        assert c.get_num_new_matched_tokens(request, 0) == (None, False)
        c._call(c._pending_prefetch_lookups["hit"].task)
        # No concurrent work. Keep the lease when allocation has to retry.
        assert c.get_num_new_matched_tokens(request, 0) == (64, False)
        c.update_state_after_alloc(decoder, None, 0)
        for field, inactive in [
            ("status", SimpleNamespace(name="PREEMPTED")),
            ("status", SimpleNamespace(name="WAITING_FOR_REMOTE_KVS")),
            ("num_output_tokens", 0),
            ("num_computed_tokens", 1),
            ("is_prefill_chunk", True),
            ("status", SimpleNamespace(name="FINISHED_LENGTH_CAPPED")),
        ]:
            assert c.get_num_new_matched_tokens(request, 0) == (64, local)
            previous = getattr(decoder, field)
            setattr(decoder, field, inactive)
            assert c.get_num_new_matched_tokens(request, 0) == (64, False)
            setattr(decoder, field, previous)
        assert c.get_num_new_matched_tokens(request, 0) == (64, local)
        # A final decode output may still be in flight. Do not block it by
        # switching cached hits back to synchronous restoration prematurely.
        decoder.num_output_tokens = decoder.max_tokens - 1
        decoder.num_output_placeholders = 1
        assert c.get_num_new_matched_tokens(request, 0) == (64, local)
        c._is_producer = False
        c.build_connector_meta(
            SimpleNamespace(
                num_scheduled_tokens={},
                preempted_req_ids={"decoder"},
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            )
        )
        assert not c._snapshot_candidates
        assert c.get_num_new_matched_tokens(request, 0) == (64, False)
        c.update_state_after_alloc(decoder, None, 0)
        assert c.get_num_new_matched_tokens(request, 0) == (64, local)
        peer.reserve_snapshot_load_v1.assert_awaited_once()

    try:
        # Neither a single-window hit nor an unavailable receiver may park
        # a request in WAITING_FOR_REMOTE_KVS.
        peer.reserve_remote_blocks_v1 = AsyncMock(return_value=True)
        schema = c._kv_schema
        for ready, tokens in [(True, 49), (False, 65)]:
            schema.async_snapshot_ready = ready
            c.set_xfer_handshake_metadata({0: schema})
            small = _request("sync", tokens)
            assert c.get_num_new_matched_tokens(small, 0) == (None, False)
            c._call(c._pending_prefetch_lookups["sync"].task)
            assert c.get_num_new_matched_tokens(small, 0) == (tokens - 1, False)
            c.request_finished(small, [])
        assert peer.reserve_remote_blocks_v1.await_count == 2
        c._release_load_request.reset_mock()
        schema.async_snapshot_ready = True
        c.set_xfer_handshake_metadata({0: schema})
        match()
        blocks = SimpleNamespace(get_block_ids=lambda: ([7, 8, 9, 10],))
        c.update_state_after_alloc(request, blocks, accepted)
        # A running decoder can finish between allocation and metadata.
        c.request_finished(decoder, [])
        assert "decoder" not in c._snapshot_candidates
        if local and accepted:
            assert c.get_num_new_matched_tokens(request, 0) == (0, False)
            # Abort before metadata still requires a receive acknowledgement.
            c.request_finished(request, [])
        output = SimpleNamespace(
            scheduled_new_reqs=[] if local else [SimpleNamespace(req_id="hit")],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        )
        meta = module.XavierConnectorMetadata()
        c._build_load_meta(output, meta)
        c._build_load_meta(output, meta)
        assert not c._leased_requests and not c._requests_need_load
        if not accepted:
            assert not meta.load_requests
            c._release_load_request.assert_awaited_once()
        else:
            (load,) = meta.load_requests
            assert load.async_snapshot is local
            assert (
                list(load.local_transfers_by_group[0][2].values())
                == [7, 8, 9, 10][: accepted // 16]
            )
            c._release_load_request.assert_not_awaited()
    finally:
        c.shutdown()


@pytest.mark.parametrize("fault", [None, "rpc", "fence", "rebind", "shutdown"])
def test_receive_drains_before_ack_even_on_abort(
    connector_module, connector_config, monkeypatch, fault
):
    import threading
    from contextlib import nullcontext

    m = connector_module
    monkeypatch.setattr(
        m.KVConnectorBase_V1, "get_transfer_results", _results, raising=False
    )
    c = _connector(m, connector_config, async_queue=True)
    c._async_snapshot_load = True
    c._vllm_config, c._role = connector_config, None
    load = m.XavierLoadRequest(
        "hit", {2: {1: 0}}, "lease", {0: {2: {1: 4}}}, async_snapshot=True
    )
    sync = m.XavierLoadRequest("small", {2: {2: 0}})
    c._registered_kv_caches = {"layer": object()}
    c._load_request_blocks = Mock()
    c._get_connector_metadata = lambda: m.XavierConnectorMetadata(
        load_requests=[load, sync]
    )
    current = threading.get_ident()
    draining, unblock = threading.Event(), threading.Event()
    order = []

    def drain():
        draining.set()
        assert unblock.wait(5)
        if fault == "fence":
            raise RuntimeError("failed CUDA fence")
        order.append("drained")

    stream = SimpleNamespace(wait_event=order.append, synchronize=drain)
    cuda = m.torch.cuda
    monkeypatch.setattr(cuda, "set_device", lambda device: None)
    monkeypatch.setattr(cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(
        cuda,
        "current_stream",
        lambda device: SimpleNamespace(record_event=lambda: "prior"),
    )
    monkeypatch.setattr(cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(cuda, "is_current_stream_capturing", lambda: False)
    try:
        main_loop = c._call(_running_loop())
        receiver = c._snapshot_receiver = m._SnapshotReceiver(c, "cuda")
        reader = receiver._reader
        loop = reader._loop

        def restore(request):
            assert request is load
            assert threading.get_ident() != current
            assert reader._call(_running_loop()) is loop and loop is not main_loop
            order.append("write")
            if fault == "rpc":
                raise OSError("after partial scatter")

        reader._load_request_blocks = restore
        reader._release_lease_quietly = lambda request: order.append("released")
        c.start_load_kv(SimpleNamespace())
        c._load_request_blocks.assert_called_once_with(sync)
        assert draining.wait(5)
        assert order == ["prior", "write"]
        assert not c.get_transfer_results({"hit"}).finished_recving
        (job,) = c._snapshot_jobs
        assert not job.cancel()
        if fault == "shutdown":
            # A close must wait for the scatter, but leave the gate unlocked
            # so a racing submission can fail instead of sitting behind it.
            joining = threading.Event()
            join = receiver._thread.join

            def wait_thread():
                joining.set()
                join(timeout=5)

            monkeypatch.setattr(receiver._thread, "join", wait_thread)
            closer = threading.Thread(target=receiver.close)
            closer.start()
            try:
                assert joining.wait(5)
                with pytest.raises(RuntimeError, match="receiver is closed"):
                    receiver.submit(load)
                assert not job.done()
            finally:
                unblock.set()
                closer.join(timeout=5)
            assert not closer.is_alive() and loop.is_closed()
        unblock.set()
        if fault == "fence":
            with pytest.raises(RuntimeError, match="failed CUDA fence"):
                job.result(timeout=5)
            with pytest.raises(RuntimeError, match="failed CUDA fence"):
                c.get_transfer_results(set())
            assert order == ["prior", "write", "released"]
            return
        assert job.result(timeout=5) is (fault != "rpc")
        if fault == "rebind":
            # The old cache was filled, but the new one is still empty.
            c.register_kv_caches({"layer": m.torch.zeros(16, 2, 4)})
            assert loop.is_closed()
        result = c.get_transfer_results(set())
        assert result.finished_recving == {"hit"}
        assert result.failed_recving == (
            {"hit"} if fault in {"rpc", "rebind"} else set()
        )
        assert order == ["prior", "write", "drained", "released"]
        assert not c.get_transfer_results(set()).finished_recving
        c.shutdown()
        assert loop.is_closed() and not receiver._thread.is_alive()
    finally:
        unblock.set()
        c.shutdown()


async def _running_loop():
    return asyncio.get_running_loop()


def test_shutdown_releases_only_unsubmitted_snapshot_leases(
    connector_module, connector_config
):
    c = _connector(connector_module, connector_config, async_queue=True)
    c._async_snapshot_load = True
    parked = connector_module.XavierLoadRequest("parked", {2: {1: 0}}, "lease")
    c._leased_requests["parked"] = parked
    c._requests_need_load["parked"] = parked
    c._release_load_request = AsyncMock()
    c.shutdown()
    c.shutdown()
    c._release_load_request.assert_awaited_once_with(parked)
    assert not c._leased_requests and not c._requests_need_load


@pytest.mark.parametrize("fault", ["incomplete", "capture", "submit"])
def test_unwritable_snapshot_fails_before_submission(
    connector_module, connector_config, monkeypatch, fault
):
    m = connector_module
    monkeypatch.setattr(
        m.KVConnectorBase_V1, "get_transfer_results", _results, raising=False
    )
    monkeypatch.setattr(
        m.torch.cuda, "is_current_stream_capturing", lambda: fault == "capture"
    )
    c = _connector(m, connector_config, async_queue=True)
    c._async_snapshot_load = True
    c._snapshot_receiver = Mock()
    c._snapshot_receiver.submit.side_effect = RuntimeError("record event failed")
    c._load_request_blocks = Mock()
    c._registered_kv_caches = {"layer": object()}
    c._release_load_request = AsyncMock()
    request = _request("hit")
    c._requests_need_load["hit"] = m.XavierLoadRequest(
        "hit", {2: {10: 0, 11: 1}}, "lease", async_snapshot=True
    )
    # vLLM accepted two blocks. An incomplete mapping must never turn into
    # a successful one-block restore.
    blocks = SimpleNamespace(
        get_block_ids=lambda: ([3] if fault == "incomplete" else [3, 4],)
    )
    try:
        c.update_state_after_alloc(request, blocks, 32)
        output = SimpleNamespace(
            scheduled_new_reqs=[], scheduled_cached_reqs=SimpleNamespace(req_ids=[])
        )
        meta = m.XavierConnectorMetadata()
        c._build_load_meta(output, meta)
        sync = m.XavierLoadRequest("small", {2: {12: 0}}, "sync")
        meta.load_requests.append(sync)
        c._get_connector_metadata = lambda: meta
        c.start_load_kv(SimpleNamespace())
        assert c._snapshot_receiver.submit.call_count == int(fault == "submit")
        c._load_request_blocks.assert_called_once_with(sync)
        assert [
            call.args[0].lease for call in c._release_load_request.await_args_list
        ] == ["lease", "sync"]
        result = c.get_transfer_results(set())
        assert result.failed_recving == result.finished_recving == {"hit"}
        assert not c.get_transfer_results(set()).finished_recving
    finally:
        c.shutdown()
