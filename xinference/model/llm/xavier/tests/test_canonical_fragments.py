# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import numpy as np
import pytest

from ..backends.bytes.fragments import fragment_batch_pages, select_fragment
from ..backends.bytes.storage import XavierBytesCacheActor
from ..contract import KVCacheContract
from ..parallel import ParallelKV


def model():
    return KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 4, 4, 2, 4, "bfloat16"
    )


def contents(c, shift=0):
    return (
        np.arange(c.num_layers * c.layer_nbytes // 2, dtype=np.uint16) + shift
    ).tobytes()


def packet(plan, c, shard, data):
    stage = shard // plan.tp
    size = c.num_layers // plan.pp
    _, coverage = plan.fragment(c, shard, range(stage * size, (stage + 1) * size))
    return coverage, select_fragment(data, c, coverage)


@pytest.mark.parametrize("topology", [(2, 1), (1, 2), (2, 2), (8, 2)])
def test_only_complete_pages_are_visible_and_restore_different_topologies(topology):
    c, plan = model(), ParallelKV(*topology)
    cache = XavierBytesCacheActor(4096)
    cache.configure(c.to_dict())
    expected, key = contents(c), "a" * 64
    for shard in range(plan.size):
        coverage, data = packet(plan, c, shard, expected)
        assert cache.put_fragment(
            c.fingerprint, "writer", topology, shard, coverage, [key], [data]
        ) == [True]
        assert cache.exists(c.fingerprint, [key]) == int(shard == plan.size - 1)
    assert cache.get(c.fingerprint, [key]) == [expected]
    reader = ParallelKV(4, 1)
    for shard in range(reader.size):
        coverage, data = packet(reader, c, shard, expected)
        assert select_fragment(cache.get(c.fingerprint, [key])[0], c, coverage) == data


def test_independent_writers_cannot_complete_one_anothers_partial_pages():
    c, plan, key = model(), ParallelKV(2, 1), "a" * 64
    cache = XavierBytesCacheActor(4096)
    cache.configure(c.to_dict())
    for writer, shard, data in (
        ("first", 0, contents(c)),
        ("second", 1, contents(c, 1)),
    ):
        coverage, page = packet(plan, c, shard, data)
        cache.put_fragment(
            c.fingerprint, writer, (2, 1), shard, coverage, [key], [page]
        )
    assert cache.get(c.fingerprint, [key]) == []
    coverage, page = packet(plan, c, 1, contents(c))
    cache.put_fragment(c.fingerprint, "first", (2, 1), 1, coverage, [key], [page])
    assert cache.get(c.fingerprint, [key]) == [contents(c)]


def test_fragment_arena_is_bounded_and_expired_incomplete_writers_drain(monkeypatch):
    from ..backends.bytes import fragments

    c, plan = model(), ParallelKV(2, 1)
    cache = XavierBytesCacheActor(4096)
    cache.configure(c.to_dict())
    coverage, page = packet(plan, c, 0, contents(c))
    keys = [f"{index:064x}" for index in range(100)]
    result = cache.put_fragment(
        c.fingerprint, "stalled", (2, 1), 0, coverage, keys, [page] * len(keys)
    )
    assert result == [True, True] + [False] * 98
    assert (
        sum(entry["reserved"] for entry in cache._canonical_fragments.values()) <= 2048
    )
    assert cache.get(c.fingerprint, keys) == []
    original = fragments.time.monotonic()
    monkeypatch.setattr(fragments.time, "monotonic", lambda: original + 31)
    cache.put_fragment(c.fingerprint, "fresh", (2, 1), 0, coverage, keys[:1], [page])
    assert list(cache._canonical_fragments) == [("fresh", keys[0])]


def test_skewed_ranks_cannot_block_another_writer_until_expiry():
    c, plan = model(), ParallelKV(2, 2)
    raw = contents(c)
    cache = XavierBytesCacheActor(len(raw) * 6)
    cache.configure(c.to_dict())
    keys = ["a" * 64, "b" * 64, "c" * 64]
    coverage, page = packet(plan, c, 0, raw)
    assert cache.put_fragment(
        c.fingerprint, "ahead", (2, 2), 0, coverage, keys, [page] * 3
    ) == [True, True, False]
    # Another request can publish without waiting thirty seconds for the
    # abandoned tail. Its ranks arrive out of order, with a retried first rank.
    for shard in (1, 3, 2, 0):
        coverage, page = packet(plan, c, shard, raw)
        cache.put_fragment(
            c.fingerprint, "fresh", (2, 2), shard, coverage, keys[:1], [page]
        )
    assert cache.get(c.fingerprint, keys[:1]) == [raw]
    assert set(cache._canonical_fragments) == {("ahead", key) for key in keys[:2]}


def test_pipeline_rank_ahead_of_peer_preserves_head_and_batches_completed_pages(
    monkeypatch,
):
    c, plan = model(), ParallelKV(1, 2)
    raw = contents(c)
    capacity = len(raw) * 12
    cache = XavierBytesCacheActor(capacity)
    cache.configure(c.to_dict())
    batch = fragment_batch_pages(len(raw), capacity)
    assert batch >= 2
    keys = [f"{index:064x}" for index in range(batch * 2)]
    put = cache.put
    calls = []

    def counted(namespace, keys, pages, start):
        calls.append((start, len(pages)))
        return put(namespace, keys, pages, start)

    monkeypatch.setattr(cache, "put", counted)
    for rank in range(2):
        coverage, page = packet(plan, c, rank, raw)
        for start in range(0, len(keys), batch):
            assert all(
                cache.put_fragment(
                    c.fingerprint,
                    "writer",
                    (1, 2),
                    rank,
                    coverage,
                    keys[: start + batch],
                    [page] * batch,
                    start,
                )
            )
    assert calls == [(0, batch), (batch, batch)]
    assert cache.get(c.fingerprint, keys) == [raw] * len(keys)


def test_complete_suffix_cannot_publish_without_its_causal_head():
    c, plan = model(), ParallelKV(2, 1)
    cache = XavierBytesCacheActor(4096)
    cache.configure(c.to_dict())
    keys = ["a" * 64, "b" * 64]
    for shard in range(2):
        coverage, page = packet(plan, c, shard, contents(c))
        flags = cache.put_fragment(
            c.fingerprint, "writer", (2, 1), shard, coverage, keys, [page], 1
        )
    assert flags == [True, False]
    assert cache.get(c.fingerprint, keys[1:]) == []


def test_large_canonical_pages_allow_a_pipeline_rank_one_batch_ahead():
    # CodeLlama 13B, 64 tokens per page, 40 layers and 40 KV heads.
    c = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 40, 40, 128, 64, "float16"
    )
    page_bytes = c.num_layers * c.layer_nbytes
    assert page_bytes == 50 << 20
    capacity = 512 << 20
    cache = XavierBytesCacheActor(capacity)
    cache.configure(c.to_dict())
    plan = ParallelKV(1, 2)
    keys = ["a" * 64, "b" * 64]
    assert fragment_batch_pages(page_bytes, capacity) == 1
    for rank in range(2):
        _, coverage = plan.fragment(c, rank, range(20 * rank, 20 * (rank + 1)))
        page = bytes(page_bytes // 2)
        for offset in range(2):
            assert cache.put_fragment(
                c.fingerprint,
                "writer",
                (1, 2),
                rank,
                coverage,
                keys[: offset + 1],
                [page],
                offset,
            ) == [True] * (offset + 1)
        assert cache.exists(c.fingerprint, keys) == 2 * rank
    assert not cache._canonical_fragments


def test_single_page_budget_still_accepts_peer_fragments_when_full():
    c, plan = model(), ParallelKV(1, 2)
    raw, key = contents(c), "a" * 64
    cache = XavierBytesCacheActor(len(raw))
    cache.configure(c.to_dict())
    for rank in range(2):
        coverage, page = packet(plan, c, rank, raw)
        assert cache.put_fragment(
            c.fingerprint, "writer", (1, 2), rank, coverage, [key], [page]
        ) == [True]
    assert not cache._canonical_fragments
    assert cache.get(c.fingerprint, [key]) == [raw]
