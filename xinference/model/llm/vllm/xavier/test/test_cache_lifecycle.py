# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import importlib.util
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ....xavier.block_tracker import BlockTracker
from ....xavier.cache_lifecycle import CACHE_SESSION_ARG
from ....xavier.tests.test_cache_lifecycle import _pool


@pytest.fixture
def hybrid(monkeypatch, connector_module):
    """Run the real hybrid connector and tracker; stub the vLLM import surface."""
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.32.0"))
    base = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.base"]
    monkeypatch.setattr(base, "KVConnectorRole", SimpleNamespace(SCHEDULER="scheduler"))
    monkeypatch.setattr(base, "KVConnectorTransferResults", object, raising=False)
    for name, values in {
        "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector": {
            "MultiConnector": object
        },
        "vllm.model_executor.layers.mamba.mamba_utils": {
            "get_conv_state_layout": lambda: "test"
        },
        "vllm.v1.kv_cache_interface": {
            "FullAttentionSpec": type("Attention", (), {}),
            "MambaSpec": type("Mamba", (), {}),
        },
        "vllm.v1.metrics.cache_hit_source": {
            "CacheHitSource": SimpleNamespace(P2P="p2p")
        },
        "vllm.v1.request": {
            "RequestStatus": SimpleNamespace(
                FINISHED_STOPPED="stopped", FINISHED_LENGTH_CAPPED="length"
            )
        },
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**values))
    monkeypatch.setitem(
        sys.modules, "xinference.model.llm.vllm.xavier.v1_connector", connector_module
    )
    name = "xinference.model.llm.vllm.xavier._test_hybrid_lifecycle"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "hybrid_gpu.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    connector = module.XavierHybridGPUConnector.__new__(module.XavierHybridGPUConnector)
    connector._offers = OrderedDict()
    connector._offers_by_block = {}
    connector._session_admissions = set()
    connector._session_phases = {}
    connector._attempted = set()
    connector._prefetch_lookups = {}
    connector._pending_prefetch_lookups = {}
    connector._requests_need_load = {}
    connector._mappings = {}
    connector._rank = 1
    connector._block_size = 16
    connector._identity = "model"
    connector._recurrent_groups = {1}
    connector._layer_group_ids = {"attention": 0, "recurrent": 1}
    connector._loop = None
    pool = _pool()
    pool.hash_block_size = 16
    pool.touch = Mock()
    pool.unpin_blocks = Mock()
    groups = [
        pool.blocks[:2],
        [SimpleNamespace(block_id=7, is_null=True), pool.blocks[2]],
    ]
    connector._kv_cache_manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(
            find_longest_cache_hit=Mock(return_value=(groups, 32, None))
        ),
    )
    tracker = BlockTracker()
    tracker_ref = SimpleNamespace(
        query_gpu_prefix=AsyncMock(side_effect=tracker.query_gpu_prefix),
        publish_gpu_prefix=AsyncMock(side_effect=tracker.publish_gpu_prefix),
        remove_gpu_prefix=AsyncMock(side_effect=tracker.remove_gpu_prefix),
        get_cache_sessions=AsyncMock(side_effect=tracker.get_cache_sessions),
    )
    connector._get_tracker_ref = AsyncMock(return_value=tracker_ref)
    transfer = SimpleNamespace(
        register_shared_prefix_v1=AsyncMock(), revoke_shared_prefix_v1=AsyncMock()
    )
    connector._get_transfer_ref = AsyncMock(return_value=transfer)
    yield module, connector, tracker, tracker_ref, transfer
    connector.shutdown()


def _request(session="agent", request_id="request", tokens=33):
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=tokens,
        num_prompt_tokens=tokens,
        prompt_token_ids=list(range(tokens)),
        mm_features=[],
        lora_request=None,
        cache_salt="scope",
        num_computed_tokens=32,
        block_hashes=[b"first", b"last"],
        skip_reading_prefix_cache=False,
        sampling_params=SimpleNamespace(
            extra_args={CACHE_SESSION_ARG: {"id": session}}
        ),
        status="stopped",
    )


def _finish_lookup(connector, request, local_tokens):
    result = connector.get_num_new_matched_tokens(request, local_tokens)
    if result[0] is None:
        connector._call(connector._pending_prefetch_lookups[request.request_id].task)
        result = connector.get_num_new_matched_tokens(request, local_tokens)
    return result


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"num_tokens": 16}, False),
        ({"num_computed_tokens": 16}, False),
        ({"resumable": True}, False),
        ({"skip_reading_prefix_cache": True}, False),
        ({"skip_reading_external_kv": True}, False),
        ({"skip_reading_external_kv": False}, True),
    ],
)
def test_prefetch_admission_is_local_and_respects_cache_read_policy(
    hybrid, overrides, expected
):
    _, connector, _, rpc, _ = hybrid
    request = _request()
    vars(request).update({"num_computed_tokens": 0, **overrides})
    assert connector.may_load_async(request) is expected
    assert (request.request_id in connector._prefetch_lookups) is expected
    rpc.query_gpu_prefix.assert_not_awaited()


@pytest.mark.parametrize("had_initial_hit", [False, True])
def test_prefetch_reuses_pending_probes_and_refreshes_after_expiry(
    hybrid, monkeypatch, had_initial_hit
):
    module, connector, tracker, rpc, _ = hybrid
    clock = Mock(return_value=10)
    monkeypatch.setattr(module, "monotonic", clock)
    request = _request()
    request.num_computed_tokens = 0
    groups = [[0, 1], [0, 2]]
    key = ("model", b"last")
    if had_initial_hit:
        tracker.publish_gpu_prefix(2, key, "first", 32, groups)

    assert connector.may_load_async(request)
    initial = (32, True) if had_initial_hit else (0, False)
    assert _finish_lookup(connector, request, 0) == initial
    assert connector.get_num_new_matched_tokens(request, 0) == initial
    rpc.query_gpu_prefix.assert_awaited_once()

    tracker.publish_gpu_prefix(2, key, "updated", 32, groups)
    clock.return_value += module._PREFETCH_LOOKUP_INTERVAL * 2
    assert _finish_lookup(connector, request, 0) == (32, True)
    assert connector._requests_need_load[request.request_id].lease == "updated"
    assert rpc.query_gpu_prefix.await_count == 2
    connector._publish = Mock()
    connector.request_finished_all_groups(request, [])
    assert request.request_id not in connector._prefetch_lookups
    assert request.request_id not in connector._requests_need_load


def test_prefetch_refreshes_when_local_match_changes_and_clears_on_allocation(
    hybrid, monkeypatch
):
    module, connector, tracker, rpc, _ = hybrid
    monkeypatch.setattr(module, "monotonic", lambda: 10)
    request = _request()
    request.num_computed_tokens = 0
    tracker.publish_gpu_prefix(2, ("model", b"last"), "lease", 32, [[1, 2], [0, 3]])
    assert connector.may_load_async(request)
    assert _finish_lookup(connector, request, 0) == (32, True)
    # A local match can disappear while the replacement lookup is pending.
    original_lookup = rpc.query_gpu_prefix.side_effect

    async def wait_for_tracker(*args, **kwargs):
        await asyncio.Event().wait()

    rpc.query_gpu_prefix.side_effect = wait_for_tracker
    assert connector.get_num_new_matched_tokens(request, 16) == (None, False)
    rpc.query_gpu_prefix.side_effect = original_lookup
    assert _finish_lookup(connector, request, 0) == (32, True)
    assert _finish_lookup(connector, request, 16) == (16, True)

    blocks = SimpleNamespace(
        blocks=(
            [SimpleNamespace(block_id=i, is_null=False) for i in (4, 5)],
            [
                SimpleNamespace(block_id=0, is_null=True),
                SimpleNamespace(block_id=6, is_null=False),
            ],
        )
    )
    connector.update_state_after_alloc(request, blocks, 16)
    assert request.request_id not in connector._prefetch_lookups
    assert not connector.may_load_async(request)
    mapped = connector._mappings[request.request_id]
    assert mapped.local_transfers_by_group == {0: {2: {2: 5}}, 1: {2: {3: 6}}}


def test_pending_gpu_prefix_lookup_can_be_replaced_or_aborted(hybrid):
    _, connector, tracker, rpc, _ = hybrid
    release = asyncio.Event()

    async def delayed_lookup(*args, **kwargs):
        await release.wait()
        return tracker.query_gpu_prefix(*args, **kwargs)

    rpc.query_gpu_prefix.side_effect = delayed_lookup
    request = _request()
    request.num_computed_tokens = 0
    assert connector.may_load_async(request)
    assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    before_local_hit = connector._pending_prefetch_lookups[request.request_id].task
    for _ in range(3):
        assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    rpc.query_gpu_prefix.assert_awaited_once()
    assert not connector._requests_need_load

    assert connector.get_num_new_matched_tokens(request, 16) == (None, False)
    after_local_hit = connector._pending_prefetch_lookups[request.request_id].task
    with pytest.raises(asyncio.CancelledError):
        connector._call(before_local_hit)
    assert not after_local_hit.done()

    request.status = "aborted"
    connector.request_finished_all_groups(request, [])
    release.set()
    with pytest.raises(asyncio.CancelledError):
        connector._call(after_local_hit)
    assert not connector._pending_prefetch_lookups
    assert not connector._requests_need_load
    assert not connector._session_admissions


def test_publish_tags_ordered_blocks_and_replaces_same_sessions_old_offer(hybrid):
    _, connector, tracker, _, transfer = hybrid
    request = _request()
    connector._publish(request)
    ticket = next(iter(connector._offers))
    assert connector._offers[ticket].session_id == "agent"
    assert connector._offers[ticket].block_ids == [0, 1, 2]
    assert tracker.query_gpu_prefix(2, [("model", b"last")])[1] == ticket
    assert tracker.match_routing_prefixes(request.prompt_token_ids, "scope") == {1: 32}
    assert tracker.match_routing_prefixes(request.prompt_token_ids, "other") == {1: 0}
    request.block_hashes[-1] = b"new"
    connector._publish(request)
    transfer.revoke_shared_prefix_v1.assert_awaited_once_with(ticket)
    assert len(connector._offers) == 1
    assert tracker.query_gpu_prefix(2, [("model", b"last")]) is None
    assert tracker.query_gpu_prefix(2, [("model", b"new")]) is not None
    assert all(ticket not in tickets for tickets in connector._offers_by_block.values())


@pytest.mark.parametrize("tokens", [2, 33])
def test_admission_orders_once_and_combines_phase_lookup_with_prefix_rpc(
    hybrid, tokens
):
    _, connector, tracker, rpc, _ = hybrid
    connector._publish(_request())
    tracker.update_cache_session({"id": "agent", "revision": 1, "phase": "waiting"})
    request = _request("other", tokens=tokens)
    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    assert [
        b.block_id for b in connector._kv_cache_manager.block_pool.free_block_queue
    ] == [3, 4, 5, 6, 7, 2, 1, 0]
    assert rpc.query_gpu_prefix.await_count == 1
    assert rpc.query_gpu_prefix.await_args.kwargs == {"session_ids": ["agent"]}
    rpc.get_cache_sessions.assert_not_awaited()
    connector.get_num_new_matched_tokens(request, 0)
    assert rpc.query_gpu_prefix.await_count == (2 if tokens == 33 else 1)
    connector._publish = Mock()
    connector.request_finished_all_groups(request, [])
    assert request.request_id not in connector._session_admissions


@pytest.mark.parametrize("deferred", [False, True])
def test_waiting_offers_do_not_displace_other_sessions_slots(
    hybrid, monkeypatch, deferred
):
    module, connector, tracker, _, transfer = hybrid
    monkeypatch.setattr(module, "_MAX_OFFERS", 3)
    tickets = {}
    for session, phase in [("a", "waiting"), ("b", "active"), ("c", "waiting")]:
        connector._publish(_request(session))
        tickets[session] = next(reversed(connector._offers))
        update = {"id": session, "revision": 1, "phase": phase}
        if deferred and session == "b":
            update.update(phase="waiting", expected_wait_ms=30_000)
        tracker.update_cache_session(update)
    connector.get_num_new_matched_tokens(_request("d"), 0)
    if deferred:
        assert connector._session_phases["b"] == "deferred"
    connector._publish(_request("d"))
    transfer.revoke_shared_prefix_v1.assert_awaited_once_with(tickets["b"])
    assert {offer.session_id for offer in connector._offers.values()} == {"a", "c", "d"}


def test_ordering_failure_cannot_abort_model_admission(hybrid):
    _, connector, tracker, rpc, _ = hybrid
    connector._publish(_request())
    tracker.update_cache_session({"id": "agent", "revision": 1, "phase": "waiting"})
    pool = connector._kv_cache_manager.block_pool
    before = list(pool.free_block_queue)
    pool.free_block_queue.remove = Mock(side_effect=RuntimeError("invalid block"))
    assert connector.get_num_new_matched_tokens(_request("other"), 0) == (0, False)
    assert pool.free_block_queue == before
    assert rpc.query_gpu_prefix.await_count == 1


def test_tracker_combined_lookup_keeps_legacy_return_shape():
    tracker = BlockTracker()
    tracker.publish_gpu_prefix(1, "hash", "ticket", 32, [[0, 1]])
    tracker.update_cache_session({"id": "agent", "revision": 1, "phase": "waiting"})
    offer = (1, "ticket", 32, [[0, 1]])
    assert tracker.query_gpu_prefix(2, ["hash"]) == offer
    assert tracker.query_gpu_prefix(2, ["hash"], ["agent"]) == (
        offer,
        {"agent": "waiting"},
    )
    assert tracker.query_gpu_prefix(1, ["hash"], ["agent"]) == (
        None,
        {"agent": "waiting"},
    )


@pytest.mark.parametrize(
    ("refs", "owned", "expected_tokens"),
    [(0, False, 24), (1, True, 24), (1, False, 16), (2, True, 16)],
)
def test_partial_checkpoint_requires_a_stable_source(
    hybrid, refs, owned, expected_tokens
):
    _, connector, tracker, _, transfer = hybrid
    manager = connector._kv_cache_manager
    pool = manager.block_pool
    pool.hash_block_size = 8
    head, tail, full_state, partial_state = pool.blocks[:4]
    partial_state.ref_cnt = refs
    null = SimpleNamespace(block_id=7, is_null=True)
    manager.coordinator.find_longest_cache_hit.side_effect = [
        (([head, tail], [null, partial_state]), 24, None),
        (([head], [full_state]), 16, None),
    ]
    request = _request(tokens=25)
    request.block_hashes = [b"eight", b"sixteen", b"twenty-four"]
    finished = (
        [head.block_id, tail.block_id],
        [partial_state.block_id] if owned else [],
    )
    connector.request_finished_all_groups(request, finished)

    offer = tracker.query_gpu_prefix(
        2, [], fine_prefix=("model", 8, 0, request.block_hashes)
    )
    assert offer[2] == expected_tokens
    # A different suffix can still hit the whole block on this peer.
    divergent = [*request.block_hashes[:2], b"different"]
    assert (
        tracker.query_gpu_prefix(2, [], fine_prefix=("model", 8, 0, divergent))[2] == 16
    )
    if expected_tokens == 24:
        ticket = offer[1]
        transfer.register_shared_prefix_v1.assert_any_await(
            ticket,
            {
                "attention": [head.block_id, tail.block_id],
                "recurrent": [partial_state.block_id],
            },
        )
        connector._on_reuse(partial_state)
        transfer.revoke_shared_prefix_v1.assert_awaited_once_with(ticket)
        assert (
            tracker.query_gpu_prefix(
                2, [], fine_prefix=("model", 8, 0, request.block_hashes)
            )[2]
            == 16
        )


def test_partial_resume_matches_exact_hash_and_maps_both_cache_groups(hybrid):
    _, connector, tracker, _, _ = hybrid
    connector._kv_cache_manager.block_pool.hash_block_size = 8
    tracker.publish_gpu_prefix(2, ("model", b"tail"), "ticket", 24, [[1, 2], [0, 3]])
    tracker.publish_gpu_prefix(
        3, ("other-model", b"tail"), "other", 24, [[6, 7], [0, 8]]
    )
    request = _request(tokens=32)
    request.block_hashes = [b"first", b"full", b"different", b"tail"]
    assert connector.get_num_new_matched_tokens(request, 16) == (0, False)
    request.block_hashes[2] = b"tail"
    assert connector.get_num_new_matched_tokens(request, 16) == (8, True)
    blocks = SimpleNamespace(
        blocks=(
            [SimpleNamespace(block_id=i, is_null=False) for i in (4, 5)],
            [
                SimpleNamespace(block_id=0, is_null=True),
                SimpleNamespace(block_id=6, is_null=False),
            ],
        )
    )
    connector.update_state_after_alloc(request, blocks, 8)
    load = connector._mappings[request.request_id]
    assert load.lease == "ticket"
    assert load.local_transfers_by_group == {0: {2: {2: 5}}, 1: {2: {3: 6}}}


def test_full_checkpoint_lookup_skips_earlier_partial_boundaries(hybrid):
    _, connector, _, _, _ = hybrid
    manager = connector._kv_cache_manager
    manager.block_pool.hash_block_size = 8
    lookup = manager.coordinator.find_longest_cache_hit
    head, full_state = manager.block_pool.blocks[:2]
    whole_groups = ([head], [full_state])
    lookup.side_effect = [((), 40, None), ((), 24, None), (whole_groups, 16, None)]
    connector._can_borrow_partial = Mock(return_value=False)
    connector._publish_checkpoint = Mock()
    request = _request(tokens=41)
    request.num_computed_tokens = 40
    connector._publish(request)

    assert [call.args[1] for call in lookup.call_args_list] == [40, 32, 16]
    connector._publish_checkpoint.assert_called_once_with(request, whole_groups, 16)


def test_tiered_gpu_miss_is_reused_while_cpu_promotes(hybrid):
    module, connector, _, ref, _ = hybrid
    request = _request()
    request.num_computed_tokens = 0
    waiting = asyncio.Event()

    async def miss(*args, **kwargs):
        await waiting.wait()
        return None

    ref.query_gpu_prefix.side_effect = miss
    cpu = Mock()
    cpu.get_num_new_matched_tokens.side_effect = [(None, False), (32, True)]
    tiered = SimpleNamespace(_connectors=[connector, cpu], _requests_to_connector={})
    lookup = module.XavierHybridTieredConnector.get_num_new_matched_tokens
    assert lookup(tiered, request, 0) == (None, False)
    cpu.get_num_new_matched_tokens.assert_not_called()
    waiting.set()
    connector._call(connector._pending_prefetch_lookups[request.request_id].task)
    assert lookup(tiered, request, 0) == (None, False)
    assert lookup(tiered, request, 0) == (32, True)
    assert tiered._requests_to_connector == {request.request_id: 1}
    assert ref.query_gpu_prefix.await_count == 1
    connector.update_state_after_alloc(request, None, 0)
    assert request.request_id not in connector._prefetch_lookups


def test_truncated_hybrid_checkpoint_cannot_restore_recurrent_state(hybrid):
    _, connector, tracker, _, _ = hybrid
    tracker.publish_gpu_prefix(2, ("model", b"last"), "ticket", 32, [[1, 2], [0, 3]])
    request = _request()
    assert connector.get_num_new_matched_tokens(request, 0) == (32, True)
    connector.update_state_after_alloc(request, SimpleNamespace(blocks=([], [])), 16)
    load = connector._mappings[request.request_id]
    assert not connector._call(connector._load_prefix(load))


def test_per_layer_hybrid_rejects_partial_recurrent_checkpoint(hybrid, monkeypatch):
    module, connector, *_ = hybrid
    monkeypatch.setattr(module.XavierConnector, "__init__", lambda *args, **kw: None)
    connector._group_block_sizes = (576, 576)
    connector._has_recurrent_cache = True
    config = SimpleNamespace(cache_config=SimpleNamespace(prefix_match_unit=32))
    groups = SimpleNamespace(kv_cache_groups=[SimpleNamespace(), SimpleNamespace()])
    with pytest.raises(ValueError, match="Unset prefix_match_unit"):
        connector.__init__(config, module.KVConnectorRole.SCHEDULER, groups)
