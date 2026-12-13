# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Deferred/compact prefix discovery for ordinary snapshot replicas."""

import asyncio
import time
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
