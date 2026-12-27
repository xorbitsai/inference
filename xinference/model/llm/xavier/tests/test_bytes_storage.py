# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import pytest

from ..backends.bytes.storage import XavierBytesCacheActor
from ..contract import KVCacheContract


def contract():
    return KVCacheContract(
        *["0" * 64] * 4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=64,
        logical_dtype="float16",
    )


def store(capacity=2):
    c = contract()
    actor = XavierBytesCacheActor(capacity * c.layer_nbytes * c.num_layers)
    metadata = actor.configure(c.to_dict())
    assert metadata["capacity_pages"] == capacity and metadata["max_keys"] == 4096
    namespace = metadata["namespace"]
    page = bytes(c.layer_nbytes * c.num_layers)
    return actor, namespace, page


def test_capacity_geometry_and_contract():
    actor, namespace, page = store()
    keys = [str(i) * 64 for i in range(1, 4)]
    assert actor.put(namespace, keys, [page] * 3) == [False] * 3
    assert actor.get(namespace, keys) == []
    assert actor.put(namespace, keys[:2], [page] * 2) == [True] * 2
    assert actor.get_stats()["pages"] == 2
    with pytest.raises(ValueError, match="geometry"):
        actor.put(namespace, [keys[0]], [page[:-1]])
    with pytest.raises(ValueError, match="namespace"):
        actor.get("wrong", keys)
    metadata = contract().to_dict()
    metadata["weights_fingerprint"] = "1" * 64
    with pytest.raises(ValueError, match="weights_fingerprint"):
        actor.configure(metadata)
    with pytest.raises(ValueError, match="budget"):
        XavierBytesCacheActor(1).configure(contract().to_dict())


@pytest.mark.parametrize("touch", [False, True])
def test_eviction_preserves_chain_head_and_oversized_put_preserves_cache(touch):
    actor, namespace, page = store(3)
    keys = [str(i) * 64 for i in range(1, 5)]
    actor.put(namespace, keys[:3], [page] * 3)
    if touch:
        assert actor.get(namespace, keys[:3]) == [page] * 3
    actor.put(namespace, keys[3:], [page])
    assert actor.get(namespace, keys[:3]) == [page] * 2
    assert actor.get(namespace, keys[3:]) == [page]
    assert actor.put(namespace, keys, [page] * 4) == [False] * 4
    assert actor.get(namespace, keys[:3]) == [page] * 2


def test_put_reports_pages_that_survive_pinned_capacity_pressure():
    actor, namespace, page = store(3)
    keys = [str(i) * 64 for i in range(1, 5)]
    ticket = actor.prepare_handoff(namespace, keys[3:])
    actor.put(namespace, keys[3:], [page])
    assert actor.put(namespace, keys[:3], [page] * 3) == [True, True, False]
    assert actor.get(namespace, keys[:3]) == [page] * 2
    assert actor.get_handoff(namespace, keys[3:], ticket) == [page]


def test_suffix_publication_keeps_existing_chain_heads_newer_than_tails():
    actor, namespace, page = store(4)
    keys = [str(i) * 64 for i in range(1, 6)]
    actor.put(namespace, keys[:2], [page] * 2)
    assert actor.put(namespace, keys[:4], [page] * 2, start=2) == [True] * 4
    actor.put(namespace, keys[4:], [page])
    assert actor.get(namespace, keys[:4]) == [page] * 3
    with pytest.raises(ValueError, match="geometry"):
        actor.put(namespace, keys[:4], [page], start=2)


def test_suffix_publication_refreshes_aged_prefix_before_eviction():
    actor, namespace, page = store(4)
    keys = [str(i) * 64 for i in range(1, 7)]
    actor.put(namespace, keys[:2], [page] * 2)
    actor.put(namespace, keys[4:], [page] * 2)
    assert actor.put(namespace, keys[:4], [page] * 2, start=2) == [True] * 4
    assert actor.get(namespace, keys[:4]) == [page] * 4
    assert actor.get(namespace, keys[4:]) == []
    assert actor.get_stats()["evicted_pages"] == 2


def test_prepare_handoff_evicts_unpinned_pages_and_preserves_active_prefix():
    actor, namespace, page = store(3)
    keys = [str(i) * 64 for i in range(1, 6)]
    actor.put(namespace, keys[:3], [page] * 3)
    existing = actor.prepare_handoff(namespace, keys[:1])
    incoming = actor.prepare_handoff(namespace, keys[3:])
    assert actor.get_stats()["evicted_pages"] == 2
    assert actor.get_handoff(namespace, keys[:1], existing) == [page]
    assert not actor.handoff_ready(namespace, keys[3:], incoming)
    assert actor.put(namespace, keys[3:], [page] * 2) == [True] * 2
    assert actor.get_handoff(namespace, keys[3:], incoming) == [page] * 2
    assert actor.get_stats()["pages"] == 3


def test_leases_pin_absent_pages_and_handoff_is_consumed_once():
    actor, namespace, page = store()
    keys = ["1" * 64, "2" * 64]
    ticket = actor.prepare_handoff(namespace, keys)
    assert not actor.handoff_ready(namespace, keys, ticket)
    with pytest.raises(ValueError, match="incomplete"):
        actor.get_handoff(namespace, keys, ticket)
    assert actor.put(namespace, keys, [page, page]) == [True, True]
    assert actor.handoff_ready(namespace, keys, ticket)
    assert actor.put(namespace, ["3" * 64], [page]) == [False]
    with pytest.raises(RuntimeError, match="budget"):
        actor.prepare_handoff(namespace, ["3" * 64])
    with pytest.raises(ValueError, match="incomplete"):
        actor.get_handoff(namespace, [keys[0]], ticket)
    assert actor.get_handoff(namespace, keys, ticket) == [page, page]
    with pytest.raises(ValueError, match="consumed"):
        actor.handoff_ready(namespace, keys, ticket)
    with pytest.raises(ValueError, match="consumed"):
        actor.get_handoff(namespace, keys, ticket)
    actor.release_handoff(ticket)
    actor.release_handoff(ticket)
    assert actor.put(namespace, ["3" * 64], [page]) == [True]
    assert actor.get_stats()["active_handoffs"] == 0


def test_immutable_pages_expired_lease_and_empty_prefix():
    actor, namespace, page = store(1)
    key = "1" * 64
    actor.put(namespace, [key], [page])
    actor.put(namespace, [key], [b"x" * len(page)])
    assert actor.get(namespace, [key]) == [page]
    ticket = actor.prepare_handoff(namespace, [key])
    actor._handoffs[ticket]["deadline"] = 0
    assert actor.get_stats()["active_handoffs"] == 0
    ticket = actor.prepare_handoff(namespace, [])
    assert actor.get_handoff(namespace, [], ticket) == []
    actor.release_handoff(ticket)
    assert actor.get_stats()["handoff_reads"] == 1


def test_engine_specific_pages_check_layout_and_find_sparse_keys():
    actor = XavierBytesCacheActor(16)
    namespace = "layout-a"
    actor.configure_pages(namespace, 8)
    actor.configure_pages(namespace, 8)
    keys = ["1" * 64, "2" * 64, "3" * 64]
    assert actor.put(namespace, keys[1:], [b"abcdefgh", b"12345678"]) == [True, True]
    assert actor.contains(namespace, keys) == [False, True, True]
    assert actor.get(namespace, keys[1:]) == [b"abcdefgh", b"12345678"]
    with pytest.raises(ValueError, match="namespace"):
        actor.configure_pages("layout-b", 8)
    with pytest.raises(ValueError, match="namespace"):
        actor.configure_pages(namespace, 4)


def test_native_replica_handoff_pins_hits_and_missing_pages_together():
    from ..backends.bytes.storage import XavierReplicaCacheActor

    cache = XavierReplicaCacheActor(6)
    ns = "a" * 64
    cache.configure_pages(ns, 2)
    a, b, c, other = [str(i) * 64 for i in range(4)]
    cache.put(ns, [a], [b"aa"])
    cache.put(ns, [other], [b"--"])
    lease = cache.begin_scale_in()
    # One inventory may span multiple RPCs. Acknowledging it requires
    # actual residency, including the pages added by subsequent copies.
    assert cache.prepare_scale_in(ns, [a, b], lease)
    assert cache.prepare_scale_in(ns, [c], lease)
    assert cache.verified_pages(ns, [a, b, c]) == [True, False, False]
    assert not cache.reserve_scale_in(ns, [a, b], lease)
    assert cache.put(ns, [b, c], [b"bb", b"cc"]) == [True, True]
    assert cache.reserve_scale_in(ns, [a, b, c], lease)
    assert cache.renew_scale_in(lease)
    assert cache.put(ns, [other], [b"--"]) == [False]
    assert cache.get(ns, [a, b, c]) == [b"aa", b"bb", b"cc"]
    cache.release_scale_in(lease)
    cache.release_scale_in(lease)
    assert not cache.prepare_scale_in(ns, [a], lease)
    assert not cache.reserve_scale_in(ns, [a], lease)
    assert cache.put(ns, [other], [b"--"]) == [True]


def test_native_replica_capacity_and_expiry(monkeypatch):
    from ..backends.bytes import storage

    clock = 0
    monkeypatch.setattr(storage.time, "monotonic", lambda: clock)
    cache = storage.XavierReplicaCacheActor(4)
    ns = "a" * 64
    cache.configure_pages(ns, 2)
    a, b, c = [str(i) * 64 for i in range(3)]
    cache.put(ns, [a, b], [b"aa", b"bb"])
    first, second = cache.begin_scale_in(), cache.begin_scale_in()
    with pytest.raises(ValueError, match="namespace"):
        cache.prepare_scale_in("wrong", [a], first)
    assert not cache.prepare_scale_in(ns, [a, b, c], first)
    assert cache.get(ns, [a, b]) == [b"aa", b"bb"]
    assert cache.prepare_scale_in(ns, [a, b], first)
    assert cache.prepare_scale_in(ns, [b], second)
    assert not cache.prepare_scale_in(ns, [c], second)
    clock = 150
    assert cache.renew_scale_in(second)
    clock = 181
    assert not cache.renew_scale_in(first)
    assert not cache.reserve_scale_in(ns, [a], first)
    assert cache.prepare_scale_in(ns, [c], second)
    assert cache.put(ns, [c], [b"cc"]) == [True]
    assert cache.reserve_scale_in(ns, [b, c], second)
