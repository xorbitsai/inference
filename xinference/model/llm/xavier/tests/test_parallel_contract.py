# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
from types import SimpleNamespace

import pytest

from ...sglang.xavier.directory import XavierPDDirectory
from ..contract import KVCacheContract
from ..parallel import ParallelKV


def contract():
    return KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 4, 4, 8, 64, "float16"
    )


@pytest.mark.parametrize("tp,pp", [(2, 1), (1, 2), (2, 2), (4, 2), (8, 2)])
def test_canonical_fragments_identify_global_layers_heads_and_topology(tp, pp):
    plan, model = ParallelKV(tp, pp), contract()
    fingerprints = set()
    for stage in range(pp):
        for rank in range(tp):
            shard = plan.rank(rank, stage)
            layers = tuple(range(stage * (4 // pp), (stage + 1) * (4 // pp)))
            local, coverage = plan.fragment(model, shard, layers)
            assert local.num_layers == 4 // pp
            assert local.num_kv_heads == max(1, 4 // tp)
            assert coverage["layers"] == list(layers)
            fingerprints.add(local.fingerprint)
    # Replicated GQA heads intentionally describe identical canonical bytes.
    assert len(fingerprints) == min(tp, 4) * pp
    rooms = {plan.room(12345, shard) for shard in range(plan.size)}
    assert len(rooms) == plan.size
    assert plan.namespace(model) != model.fingerprint


def prepared():
    directory, model, plan = XavierPDDirectory(), contract(), ParallelKV(2, 2)
    directory.configure(plan.namespace(model), model.to_dict())
    for replica in (1, 2):
        for shard in range(plan.size):
            layers = (0, 1) if shard < 2 else (2, 3)
            _, coverage = plan.fragment(model, shard, layers)
            directory.register_parallel_peer(
                replica, shard, (2, 2), coverage, f"worker-{replica}-{shard}"
            )
    return directory, model, plan


@pytest.mark.asyncio
async def test_parallel_pd_requires_all_shards_before_counting_a_request():
    directory, model, plan = prepared()
    for role, rank in (("prefill", 1), ("decode", 2)):
        directory.prepare_parallel(
            12345, plan.namespace(model), "prompt", role, rank, (2, 2), prompt_tokens=65
        )
    for shard in range(3):
        directory.complete(plan.room(12345, shard), 100, 64)
    assert directory.completed_requests == 0
    assert not await directory.parallel_control("check", 12345, (2, 2))
    directory.complete(plan.room(12345, 3), 200, 64)
    assert await directory.parallel_control("check", 12345, (2, 2))
    assert directory.completed_requests == 1
    assert directory.imported_tokens == 64
    assert directory.gpu_bytes == 500
    await directory.parallel_control("release", 12345, (2, 2))
    assert not directory.rooms and not directory.parallel_requests


def test_model_parallel_contract_rejects_different_layer_placement_and_heads():
    directory, model, plan = prepared()
    _, wrong = plan.fragment(model, 0, (0, 2))
    with pytest.raises(ValueError, match="coverage differs"):
        directory.register_parallel_peer(3, 0, (2, 2), wrong, "bad-worker")
    _, valid = plan.fragment(model, 0, (0, 1))
    with pytest.raises(ValueError, match="head coverage"):
        directory.register_parallel_peer(
            3, 0, (2, 2), {**valid, "head_start": 1}, "bad-worker"
        )
    with pytest.raises(ValueError, match="topology differs"):
        directory.register_parallel_peer(3, 0, (4, 1), valid, "bad-worker")


def test_model_death_invalidates_parallel_admission():
    directory, model, plan = prepared()
    assert directory.unregister_peer(plan.replica_rank(2, 3))
    with pytest.raises(ValueError, match="every rank"):
        directory.prepare_parallel(
            12345, plan.namespace(model), "prompt", "decode", 2, (2, 2)
        )


def test_single_rank_wire_identity_stays_compatible():
    model, plan = contract(), ParallelKV()
    assert plan.namespace(model) == model.fingerprint
    assert plan.room(12345, 0) == 12345
    assert plan.replica_rank(2, 0) == 2


@pytest.mark.parametrize("failure", ["duplicate", "prompt", "partial", "expired"])
def test_failed_parallel_prepare_preserves_the_first_role(monkeypatch, failure):
    directory, model, plan = prepared()
    args = (12345, plan.namespace(model), "prompt")
    directory.prepare_parallel(*args, "prefill", 1, (2, 2), prompt_tokens=65)
    states = dict(directory.rooms)
    for key in states:
        directory.publish_source(key, {"ticket": str(key)})
    if failure in ("partial", "expired"):
        prepare = directory.prepare

        def fail_after_prepare(room, *args):
            prepare(room, *args)
            if room == plan.room(12345, 2):
                if failure == "expired":
                    directory._drop(room)
                raise RuntimeError("injected registration failure")

        monkeypatch.setattr(directory, "prepare", fail_after_prepare)
    with pytest.raises((ValueError, RuntimeError)):
        directory.prepare_parallel(
            12345,
            plan.namespace(model),
            "wrong" if failure == "prompt" else "prompt",
            "prefill" if failure == "duplicate" else "decode",
            2,
            (2, 2),
            prompt_tokens=65,
        )
    for shard in range(4):
        key = plan.room(12345, shard)
        state = states[key]
        if failure == "expired" and shard == 2:
            assert key not in directory.rooms
            continue
        assert directory.rooms[key] is state
        assert state["roles"] == ["prefill"]
        assert state["ranks"] == {"prefill": plan.replica_rank(1, shard)}
        assert state["source"] == {"ticket": str(key)}
        assert state["source_ready"].is_set() and not state["complete_ready"].is_set()
    expected = set(states) - ({plan.room(12345, 2)} if failure == "expired" else set())
    assert directory.parallel_requests[12345]["active"] == expected


@pytest.mark.asyncio
async def test_distributed_request_binding_is_validated_and_released_with_all_ranks():
    import struct

    from ..pd_contract import prompt_digest

    directory, model, plan = prepared()
    tokens = list(range(65))
    for role, replica in (("prefill", 1), ("decode", 2)):
        directory.prepare_parallel(
            12345,
            plan.namespace(model),
            prompt_digest(tokens),
            role,
            replica,
            (2, 2),
            prompt_tokens=len(tokens),
        )
        directory.bind_request(replica, replica + 100, 12345, tokens, role)
    assert struct.unpack("<65I", directory.request_binding(1, 101)["tokens"]) == tuple(
        tokens
    )
    with pytest.raises(ValueError, match="Unprepared"):
        directory.bind_request(3, 103, 12345, tokens, "prefill")
    with pytest.raises(ValueError, match="Unprepared"):
        directory.bind_request(1, 103, 12345, tokens + [66], "prefill")
    with pytest.raises(ValueError, match="duplicated"):
        directory.bind_request(1, 101, 12345, tokens, "prefill")
    directory._drop(plan.room(12345, 0))
    assert directory.request_binding(1, 101) is not None
    await directory.parallel_control("release", 12345, (2, 2))
    assert not directory.request_bindings and not directory.room_bindings


def test_expired_parallel_request_releases_distributed_bindings(monkeypatch):
    from ..pd_contract import prompt_digest

    clock = [0]
    monkeypatch.setattr(
        "xinference.model.llm.sglang.xavier.directory.time",
        SimpleNamespace(monotonic=lambda: clock[0]),
    )
    directory, model, plan = prepared()
    tokens = list(range(65))
    directory.prepare_parallel(
        12345,
        plan.namespace(model),
        prompt_digest(tokens),
        "prefill",
        1,
        (2, 2),
        timeout=5,
        prompt_tokens=len(tokens),
    )
    directory.bind_request(1, 101, 12345, tokens, "prefill")
    clock[0] = 5
    assert directory.request_binding(1, 101) is None
    assert (
        not directory.rooms
        and not directory.parallel_requests
        and not directory.room_bindings
    )


def test_parallel_admission_and_polling_do_not_scan_live_requests():
    from ..pd_contract import prompt_digest

    class NoScan(dict):
        def __iter__(self):
            raise AssertionError("scanned unrelated handoffs")

        items = values = __iter__

    directory, model, plan = prepared()
    tokens = [1, 2]
    args = (plan.namespace(model), prompt_digest(tokens), "prefill", 1, (2, 2))
    directory.prepare_parallel(10, *args)
    directory.bind_request(1, 10, 10, tokens, "prefill")
    directory.rooms = NoScan(directory.rooms)
    directory.request_bindings = NoScan(directory.request_bindings)
    directory.prepare_parallel(11, *args)
    directory.bind_request(1, 11, 11, tokens, "prefill")
    assert directory.request_binding(1, 11)["room"] == 11
    key = plan.room(11, 0)
    assert not directory.check(key)
    assert directory.renew_completed(key)
    assert directory.source(key) is None
    assert directory.get_stats()["active_handoffs"] == plan.size * 2


def test_parallel_binding_budget_reclaimed_once_per_request(monkeypatch):
    from ...sglang.xavier import directory as module
    from ..pd_contract import prompt_digest

    tokens = [1, 2]
    monkeypatch.setattr(module, "MAX_BINDING_BYTES", 4 * len(tokens))
    directory, model, plan = prepared()
    args = (plan.namespace(model), prompt_digest(tokens), "prefill", 1, (2, 2))
    for room in (10, 11):
        directory.prepare_parallel(room, *args)
    directory.bind_request(1, 10, 10, tokens, "prefill")
    directory.release(plan.room(10, 0))
    with pytest.raises(ValueError, match="full"):
        directory.bind_request(1, 11, 11, tokens, "prefill")
    for shard in range(1, plan.size):
        directory.release(plan.room(10, shard))
    directory.unbind_request(1, 10)
    directory.bind_request(1, 11, 11, tokens, "prefill")
    with pytest.raises(ValueError, match="full"):
        directory.bind_request(1, 12, 11, tokens, "prefill")
    directory.unbind_request(1, 11)
    directory.bind_request(1, 12, 11, tokens, "prefill")
