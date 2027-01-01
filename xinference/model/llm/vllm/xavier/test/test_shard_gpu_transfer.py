# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
import asyncio
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from ....xavier.backends.torch import shard_gpu_transfer as module
from ....xavier.backends.torch.shard_gpu_transfer import (
    ShardGPUTransfer,
    ShardGPUTransferMixin,
)

# Two caches per rank: 2 x bfloat16 and 1 x float32, an 8-byte row.
LAYOUT = [
    ("a", (2,), torch.bfloat16, 0, 4),
    ("b", (1,), torch.float32, 4, 4),
]
ROW_BYTES = 8


def _caches(blocks=8):
    return {
        "a": torch.zeros(blocks, 2, dtype=torch.bfloat16),
        "b": torch.zeros(blocks, 1, dtype=torch.float32),
    }


def _row(key, shard):
    a = torch.tensor([key, -key], dtype=torch.bfloat16).view(torch.uint8)
    b = torch.tensor([key * 10 + shard], dtype=torch.float32).view(torch.uint8)
    return torch.cat([a, b])


class Network:
    """Replicas whose actor refs, buffer refs and copies stay in-process."""

    def __init__(self, monkeypatch):
        self.runtimes = {}
        self.copies = []
        self.peer_calls = []
        self.fail_send = None
        self.block_send = None
        network = self

        class Peer:
            def __init__(self, rank):
                self.rank = rank

            async def send_gpu_shards_v1(self, keys, refs, slab_class, expected_schema):
                network.peer_calls.append((self.rank, keys, slab_class))
                if network.block_send is not None:
                    await network.block_send.wait()
                if network.fail_send is not None and network.fail_send(keys):
                    raise ConnectionError("peer lost")
                return await network.runtimes[self.rank].send(keys, refs, slab_class)

            async def warm_gpu_shards_v1(self, refs, slab_class):
                return await network.runtimes[self.rank].warm(refs, slab_class)

        async def actor_ref(address, uid):
            return Peer(int(address))

        async def copy_to(buffers, refs):
            self.copies.append([b.numel() for b in buffers])
            for buffer, ref in zip(buffers, refs):
                assert buffer.numel() == ref.numel()
                ref.copy_(buffer)

        monkeypatch.setattr(module.xo, "actor_ref", actor_ref)
        monkeypatch.setattr(module.xo, "copy_to", copy_to)
        monkeypatch.setattr(module.xo, "buffer_ref", lambda address, buffer: buffer)
        monkeypatch.setattr(module, "PREWARM_ATTEMPTS", 0)

    def replica(self, rank, num_shards=2, register=True):
        actor = SimpleNamespace(
            address=f"nixl://replica-{rank}",
            _rank=rank,
            _kv_schema_v1=(16, {}, "auto"),
            _world_addresses=["0", "1", "2"],
            default_uid=lambda: "vllm-transfer-actor",
        )
        runtime = ShardGPUTransfer(actor, num_shards)
        self.runtimes[rank] = runtime
        if register:
            for shard in range(num_shards):
                runtime.register(shard, _caches(), LAYOUT, ROW_BYTES, {"a": 0, "b": 1})
        return runtime


async def _publish(runtime, keys):
    # The groups use different slots. Keep the matching shard's data in its
    # own engine cache and tell the actor only the indices, never the payload.
    group_a = list(range(len(keys)))
    group_b = group_a[::-1]
    for shard, entry in runtime.shards.items():
        for key, a, b in zip(keys, group_a, group_b):
            row = _row(key, shard)
            entry.caches["a"][a].copy_(row[:4].view(torch.bfloat16))
            entry.caches["b"][b].copy_(row[4:].view(torch.float32))
    assert await runtime.publish("offer", keys, {0: group_a, 1: group_b})
    if runtime.history_task is not None:
        await runtime.history_task


def _mapping(destinations):
    return {0: dict(destinations), 1: dict(destinations)}


def _assert_rows(runtime, shard, destinations):
    caches = runtime.shards[shard].caches
    for key, destination in destinations.items():
        row = torch.cat(
            [
                caches["a"][destination].view(torch.uint8),
                caches["b"][destination].view(torch.uint8),
            ]
        )
        assert torch.equal(row, _row(key, shard)), (shard, key)


@pytest.mark.asyncio
async def test_matching_ranks_load_cached_rows_and_report_misses(monkeypatch):
    network = Network(monkeypatch)
    source, consumer = network.replica(1), network.replica(2)
    await _publish(source, [11, 22])
    keys = [11, 22, 33]
    destinations = {11: 5, 22: 0, 33: 7}
    loaded = await asyncio.gather(
        *(
            consumer.load(shard, "lease", 1, keys, _mapping(destinations))
            for shard in range(2)
        )
    )
    assert loaded == [[11, 22], [11, 22]]
    _assert_rows(consumer, 0, {11: 5, 22: 0})
    _assert_rows(consumer, 1, {11: 5, 22: 0})
    assert not consumer.shards[1].caches["b"][7].any()
    # One copy carried both shards' slabs.
    assert len(network.copies) == 1 and len(network.copies[0]) == 2
    assert consumer.metrics["loaded_rows"] == 4
    assert consumer.metrics["missed_rows"] == 2


@pytest.mark.asyncio
async def test_gpu_history_survives_engine_reuse_and_obeys_replica_budget(monkeypatch):
    from ....xavier.block_tracker import BlockTracker

    network = Network(monkeypatch)
    tracker = BlockTracker()
    peer_ref = module.xo.actor_ref

    async def actor_ref(address, uid):
        if address == "tracker":
            return SimpleNamespace(
                publish_live_shard_rows=AsyncMock(
                    side_effect=tracker.publish_live_shard_rows
                ),
                revoke_live_shard_offers=AsyncMock(
                    side_effect=tracker.revoke_live_shard_offers
                ),
                replace_retained_shard_rows=AsyncMock(
                    side_effect=tracker.replace_retained_shard_rows
                ),
                update_retained_shard_rows=AsyncMock(
                    side_effect=tracker.update_retained_shard_rows
                ),
            )
        return await peer_ref(address, uid)

    monkeypatch.setattr(module.xo, "actor_ref", actor_ref)
    source = network.replica(1, num_shards=4, register=False)
    source.tracker_address = ("tracker", "tracker")
    budget = 4 * 2 * ROW_BYTES
    for shard in range(4):
        source.register(
            shard, _caches(), LAYOUT, ROW_BYTES, {"a": 0, "b": 1}, budget=budget
        )
    consumer = network.replica(2, num_shards=4)
    try:
        await _publish(source, [11, 22, 33])
        await source.revoke(["offer"])
        await source.update_directory(["offer"])
        for entry in source.shards.values():
            for cache in entry.caches.values():
                cache.fill_(999)
        locations, _ = tracker.query_live_shard_blocks(2, [(11, 0), (22, 1), (33, 2)])
        keys = sorted(key for key, _, _ in locations[1])
        assert keys == [11, 22]
        loaded = await asyncio.gather(
            *(
                consumer.load(
                    shard, "retained", 1, keys, _mapping({11: 0, 22: 1, 33: 2})
                )
                for shard in range(4)
            )
        )
        assert loaded == [[11, 22]] * 4
        for shard in range(4):
            _assert_rows(consumer, shard, {11: 0, 22: 1})
        assert source.stats()["history_bytes"] == budget
        assert not source.live_rows
        await _publish(source, [44, 55])
        locations, _ = tracker.query_live_shard_blocks(2, [(11, 0), (44, 1), (55, 2)])
        assert {key for key, _, _ in locations[1]} == {44, 55}
        assert source.stats()["history_bytes"] == budget
        assert all(list(entry.history) == [44, 55] for entry in source.shards.values())
    finally:
        await source.close()
        await consumer.close()
    assert source.stats()["history_bytes"] == 0


def _history_source(monkeypatch):
    from ....xavier.block_tracker import BlockTracker

    tracker = BlockTracker()
    rpc = SimpleNamespace(
        replace_retained_shard_rows=AsyncMock(
            side_effect=tracker.replace_retained_shard_rows
        ),
        update_retained_shard_rows=AsyncMock(
            side_effect=tracker.update_retained_shard_rows
        ),
    )
    source = Network(monkeypatch).replica(1, register=False)
    monkeypatch.setattr(module.xo, "actor_ref", AsyncMock(return_value=rpc))
    source.tracker_address = ("tracker", "blocks")
    for shard in range(2):
        source.register(
            shard,
            _caches(),
            LAYOUT,
            ROW_BYTES,
            {"a": 0, "b": 1},
            budget=2 * 6 * ROW_BYTES,
        )
    return source, tracker, rpc


async def _rotate(source, keys):
    await _publish(source, keys)
    await source.revoke(["offer"])


@pytest.mark.asyncio
async def test_history_rotation_only_visits_changed_rows(monkeypatch):
    class NoScan(OrderedDict):
        def __iter__(self):
            raise AssertionError("scanned a warm shard history")

    source, tracker, rpc = _history_source(monkeypatch)
    try:
        await _rotate(source, [11, 22, 33, 44, 55, 66])
        # Different LRU orders can evict different keys on different devices.
        source.shards[1].history.move_to_end(11)
        for shard in source.shards.values():
            shard.history = NoScan(shard.history)
        await _rotate(source, [77])
        await _rotate(source, [77])
        rpc.replace_retained_shard_rows.assert_awaited_once()
        rpc.update_retained_shard_rows.assert_awaited_once()
        rank, _, added, removed = rpc.update_retained_shard_rows.await_args.args
        assert rank == 1 and added == [77] and set(removed) == {11, 22}
        assert set(tracker._live_shard_masks) == {33, 44, 55, 66, 77}
    finally:
        await source.close()
    assert not tracker._live_shard_masks


@pytest.mark.asyncio
@pytest.mark.parametrize("applied", [False, True])
async def test_history_replaces_after_lost_reply_and_tracker_reset(
    monkeypatch, applied
):
    source, tracker, rpc = _history_source(monkeypatch)

    def lose_reply(*args):
        if applied:
            tracker.update_retained_shard_rows(*args)
        raise ConnectionError("lost reply")

    try:
        await _rotate(source, [11, 22, 33, 44, 55, 66])
        rpc.update_retained_shard_rows.side_effect = lose_reply
        await _rotate(source, [77])
        rpc.update_retained_shard_rows.side_effect = tracker.update_retained_shard_rows
        # Retry even when the next offer needs no copies.
        await _rotate(source, [77])
        assert rpc.replace_retained_shard_rows.await_count == 2
        assert set(tracker._live_shard_masks) == {22, 33, 44, 55, 66, 77}
        tracker.unregister_rank(1)
        tracker.register_rank(1)
        await _rotate(source, [88])
        assert rpc.update_retained_shard_rows.await_count == 2
        assert rpc.replace_retained_shard_rows.await_count == 3
        assert set(tracker._live_shard_masks) == {33, 44, 55, 66, 77, 88}
    finally:
        await source.close()


@pytest.mark.asyncio
async def test_history_partial_copy_failure_and_legacy_tracker(monkeypatch):
    source, tracker, rpc = _history_source(monkeypatch)
    original = source._retain

    def legacy(*args):
        tracker.replace_retained_shard_rows(*args)

    async def partial(shard, rows):
        if shard is source.shards[0]:
            # This eviction is never returned to the actor.
            shard.history.popitem(last=False)
            raise RuntimeError("failed to retain on one device")
        await original(shard, rows)

    try:
        rpc.replace_retained_shard_rows.side_effect = legacy
        await _rotate(source, [11, 22, 33, 44, 55, 66])
        source.shards[0].history.move_to_end(11)
        monkeypatch.setattr(source, "_retain", partial)
        await _rotate(source, [77])
        assert set(tracker._live_shard_masks) == {33, 44, 55, 66}
        monkeypatch.setattr(source, "_retain", original)
        await _rotate(source, [77])
        assert set(tracker._live_shard_masks) == {33, 44, 55, 66, 77}
        rpc.update_retained_shard_rows.assert_not_awaited()
    finally:
        await source.close()


@pytest.mark.asyncio
async def test_live_directory_updates_only_the_changed_ticket(monkeypatch):
    from ....xavier.block_tracker import BlockTracker

    source = Network(monkeypatch).replica(1)
    tracker = BlockTracker()
    rpc = SimpleNamespace(
        publish_live_shard_rows=AsyncMock(side_effect=tracker.publish_live_shard_rows),
        revoke_live_shard_offers=AsyncMock(
            side_effect=tracker.revoke_live_shard_offers
        ),
        replace_retained_shard_rows=AsyncMock(),
    )
    monkeypatch.setattr(module.xo, "actor_ref", AsyncMock(return_value=rpc))
    source.tracker_address = ("tracker", "tracker")
    try:
        for ticket, keys in (("first", [11, 22]), ("second", [33])):
            assert await source.publish(
                ticket, keys, {0: [0] * len(keys), 1: [0] * len(keys)}
            )
            await source.update_directory([ticket], keys)
        await source.revoke(["second"])
        await source.update_directory(["second"])
        assert rpc.publish_live_shard_rows.await_count == 2
        rpc.publish_live_shard_rows.assert_awaited_with(1, "second", [33])
        rpc.revoke_live_shard_offers.assert_awaited_once_with(1, ["second"])
        rpc.replace_retained_shard_rows.assert_not_awaited()
        found, _ = tracker.query_live_shard_blocks(2, [(11, 0), (22, 1), (33, 2)])
        assert {key for key, _, _ in found[1]} == {11, 22}
    finally:
        await source.close()


def test_live_and_retained_offers_are_removed_independently():
    from ....xavier.block_tracker import BlockTracker

    tracker = BlockTracker()
    tracker.publish_live_shard_rows(1, "live", [11, 22])
    tracker.replace_retained_shard_rows(1, [11, 22, 33])
    tracker.replace_retained_shard_rows(1, [22])
    keys = [(11, 0), (22, 1), (33, 2)]
    assert tracker.query_live_shard_blocks(2, keys)[0][1] == {(11, 11, 0), (22, 22, 1)}
    tracker.revoke_live_shard_offers(1, ["live"])
    assert tracker.query_live_shard_blocks(2, keys)[0][1] == {(22, 22, 1)}
    tracker.unregister_rank(1)
    assert not tracker.query_live_shard_blocks(2, keys)[0]


@pytest.mark.asyncio
async def test_each_rank_scatters_only_its_own_cache_groups(monkeypatch):
    network = Network(monkeypatch)
    source, consumer = network.replica(1), network.replica(2)
    await _publish(source, [11])
    # Cache "b" belongs to a group that did not accept the block.
    mappings = {0: {11: 3}, 1: {}}
    loaded = await asyncio.gather(
        *(consumer.load(shard, "lease", 1, [11], mappings) for shard in range(2))
    )
    assert loaded == [[11], [11]]
    for shard in range(2):
        caches = consumer.shards[shard].caches
        assert torch.equal(
            caches["a"][3], torch.tensor([11, -11], dtype=torch.bfloat16)
        )
        assert not caches["b"].any()


@pytest.mark.asyncio
async def test_registered_groups_share_one_mapping_per_load(monkeypatch):
    network = Network(monkeypatch)
    source = network.replica(1)
    consumer = network.replica(2, register=False)
    for shard in range(2):
        consumer.register(shard, _caches(), LAYOUT, ROW_BYTES, {"a": 0, "b": 0})
    await _publish(source, [11, 22])
    destinations = {11: 6, 22: 1}
    loaded = await asyncio.gather(
        *(consumer.load(s, "lease", 1, [11, 22], {0: destinations}) for s in range(2))
    )
    assert loaded == [[11, 22], [11, 22]]
    for shard in range(2):
        _assert_rows(consumer, shard, destinations)


@pytest.mark.asyncio
async def test_large_loads_take_several_rounds(monkeypatch):
    monkeypatch.setattr(module, "MAX_SLAB_ROWS", 2)
    network = Network(monkeypatch)
    source = network.replica(1)
    consumer = network.replica(2)
    keys = [1, 2, 3, 4, 5]
    await _publish(source, keys)
    destinations = {key: key + 1 for key in keys}
    loaded = await asyncio.gather(
        *(consumer.load(s, "lease", 1, keys, _mapping(destinations)) for s in range(2))
    )
    assert loaded == [keys, keys]
    assert [call[1] for call in network.peer_calls] == [
        [[1, 2], [1, 2]],
        [[3, 4], [3, 4]],
        [[5], [5]],
    ]
    for shard in range(2):
        _assert_rows(consumer, shard, destinations)


@pytest.mark.asyncio
async def test_repeated_small_loads_switch_to_a_persistent_small_view(monkeypatch):
    monkeypatch.setattr(module, "SMALL_SLAB_BYTES", 2 * ROW_BYTES)
    monkeypatch.setattr(module, "MAX_SLAB_ROWS", 8)
    network = Network(monkeypatch)
    source = network.replica(1)
    consumer = network.replica(2)
    assert consumer.class_rows == [[8, 8], [2, 2]]
    await _publish(source, [1, 2])
    for lease in ("first", "second", "third"):
        await asyncio.gather(
            *(consumer.load(s, lease, 1, [1], _mapping({1: 0})) for s in range(2))
        )
    assert [call[2] for call in network.peer_calls] == [0, 1, 1]
    assert network.copies == [[64, 64], [16, 16], [16, 16]]
    # The small class reuses one view per shard, keeping the registration.
    assert consumer.recv_refs[1][0] is consumer.recv_refs[1][0]
    assert (
        consumer.shards[0].recv[1].data_ptr() == consumer.shards[0].recv[0].data_ptr()
    )


@pytest.mark.asyncio
async def test_revoke_waits_for_the_gather_but_not_for_the_network(monkeypatch):
    network = Network(monkeypatch)
    source, dest = network.replica(1), network.replica(2)
    await _publish(source, [1, 2])

    gathering, allow_gather = asyncio.Event(), asyncio.Event()
    copying, allow_copy = asyncio.Event(), asyncio.Event()
    original_gather, original_copy = source._gather, module.xo.copy_to

    async def gather(*args):
        gathering.set()
        await allow_gather.wait()
        await original_gather(*args)

    async def copy(*args):
        copying.set()
        await allow_copy.wait()
        await original_copy(*args)

    monkeypatch.setattr(source, "_gather", gather)
    monkeypatch.setattr(module.xo, "copy_to", copy)
    send = asyncio.create_task(source.send([[1], [1]], dest.recv_refs[0], 0))
    await gathering.wait()
    revoke = asyncio.create_task(source.revoke(["offer"]))
    await asyncio.sleep(0)
    assert not revoke.done()
    allow_gather.set()
    await copying.wait()
    await revoke
    for shard in source.shards.values():
        shard.caches["a"].zero_()
        shard.caches["b"].zero_()
    assert not send.done()
    allow_copy.set()
    assert await send == [[1], [1]]
    for shard, slab in enumerate(dest.recv_refs[0]):
        assert torch.equal(slab[:ROW_BYTES], _row(1, shard))
    assert await source.send([[1], [1]], dest.recv_refs[0], 0) == [[], []]
    assert source.stats()["live_rows"] == 0


@pytest.mark.asyncio
async def test_a_missing_rank_times_out_and_the_lease_reads_from_cpu(monkeypatch):
    monkeypatch.setattr(module, "RENDEZVOUS_SECONDS", 0.01)
    network = Network(monkeypatch)
    source, consumer = network.replica(1), network.replica(2)
    await _publish(source, [1])
    assert await consumer.load(0, "lease", 1, [1], _mapping({1: 0})) == []
    # A rank arriving after the timeout does not start a partial transfer.
    assert await consumer.load(1, "lease", 1, [1], _mapping({1: 0})) == []
    assert network.peer_calls == []
    assert consumer.metrics["rendezvous_timeouts"] == 1
    assert not consumer.rendezvous


@pytest.mark.asyncio
async def test_unregistered_ranks_disable_the_gpu_path(monkeypatch):
    network = Network(monkeypatch)
    consumer = network.replica(2, register=False)
    consumer.register(0, _caches(), LAYOUT, ROW_BYTES)
    assert not consumer.ready
    assert await consumer.load(0, "lease", 1, [1], _mapping({1: 0})) == []
    assert network.peer_calls == []


@pytest.mark.asyncio
async def test_a_failed_round_reports_only_completed_rows(monkeypatch):
    monkeypatch.setattr(module, "MAX_SLAB_ROWS", 1)
    network = Network(monkeypatch)
    source, consumer = network.replica(1), network.replica(2)
    await _publish(source, [1, 2])
    network.fail_send = lambda keys: keys[0] == [2]
    loaded = await asyncio.gather(
        *(
            consumer.load(s, "lease", 1, [1, 2], _mapping({1: 0, 2: 1}))
            for s in range(2)
        )
    )
    assert loaded == [[1], [1]]
    assert consumer.metrics["failed_loads"] == 1
    assert "peer lost" in consumer.metrics["last_failure"]


@pytest.mark.asyncio
async def test_a_failed_scatter_waits_for_the_other_ranks_writes(monkeypatch):
    network = Network(monkeypatch)
    source, consumer = network.replica(1), network.replica(2)
    await _publish(source, [1])
    scatter, resume = consumer._scatter, asyncio.Event()

    async def failing_scatter(shard, keys, mappings, slab_class):
        if shard is consumer.shards[0]:
            raise RuntimeError("scatter failed")
        await resume.wait()
        return await scatter(shard, keys, mappings, slab_class)

    consumer._scatter = failing_scatter
    tasks = [
        asyncio.create_task(consumer.load(s, "lease", 1, [1], _mapping({1: 4})))
        for s in range(2)
    ]
    await asyncio.sleep(0.01)
    # Rank 1 still writes into its caches: neither rank may fall back yet.
    assert not any(task.done() for task in tasks)
    assert consumer.recv_lock.locked()
    resume.set()
    assert await asyncio.gather(*tasks) == [[], []]
    # The late write landed before the load returned, so the CPU fallback
    # that follows writes over it rather than the other way around.
    _assert_rows(consumer, 1, {1: 4})
    assert "scatter failed" in consumer.metrics["last_failure"]


def test_device_work_is_synchronized_when_it_fails(monkeypatch):
    synchronized = []
    shard = module._Shard(_caches(), LAYOUT, ROW_BYTES)
    try:
        monkeypatch.setattr(module.torch.cuda, "device", lambda device: _Noop())
        monkeypatch.setattr(module.torch.cuda, "stream", lambda stream: _Noop())
        shard.stream = SimpleNamespace(synchronize=lambda: synchronized.append(1))

        def enqueue_then_fail():
            raise RuntimeError("index out of range")

        with pytest.raises(RuntimeError, match="index out of range"):
            shard._call(enqueue_then_fail)
        assert synchronized == [1]
        assert shard._call(lambda: 7) == 7
        assert synchronized == [1, 1]
    finally:
        shard.stream = None
        shard.close()


class _Noop:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_cancelled_rank_waits_until_its_caches_are_written(monkeypatch):
    network = Network(monkeypatch)
    source, consumer = network.replica(1), network.replica(2)
    await _publish(source, [1])
    network.block_send = asyncio.Event()
    tasks = [
        asyncio.create_task(consumer.load(s, "lease", 1, [1], _mapping({1: 4})))
        for s in range(2)
    ]
    while not network.peer_calls:
        await asyncio.sleep(0)
    tasks[0].cancel()
    await asyncio.sleep(0.01)
    assert not tasks[0].done()  # The copy into its caches is still pending.
    network.block_send.set()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]
    assert await tasks[1] == [1]
    _assert_rows(consumer, 0, {1: 4})


@pytest.mark.asyncio
async def test_rank_cancelled_before_the_others_arrive_abandons_the_lease(
    monkeypatch,
):
    network = Network(monkeypatch)
    consumer = network.replica(2)
    waiting = asyncio.create_task(consumer.load(0, "lease", 1, [1], _mapping({1: 0})))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert await consumer.load(1, "lease", 1, [1], _mapping({1: 0})) == []
    assert network.peer_calls == []


@pytest.mark.asyncio
async def test_send_without_cached_rows_copies_nothing(monkeypatch):
    network = Network(monkeypatch)
    network.replica(1)
    consumer = network.replica(2)
    loaded = await asyncio.gather(
        *(consumer.load(s, "lease", 1, [9], _mapping({9: 0})) for s in range(2))
    )
    assert loaded == [[], []]
    assert network.copies == []


@pytest.mark.asyncio
async def test_send_rejects_mismatched_requests(monkeypatch):
    network = Network(monkeypatch)
    source = network.replica(1)
    refs = network.replica(2).recv_refs[0]
    with pytest.raises(ValueError, match="shard count"):
        await source.send([[1]], refs[:1], 0)
    with pytest.raises(ValueError, match="slab classes"):
        await source.send([[1], [1]], refs, 5)
    too_many = list(range(source.class_rows[0][0] + 1))
    with pytest.raises(ValueError, match="exceeds"):
        await source.send([too_many, []], refs, 0)


@pytest.mark.asyncio
async def test_registration_is_idempotent_and_rejects_changes(monkeypatch):
    network = Network(monkeypatch)
    runtime = network.replica(1)
    shard = runtime.shards[0]
    assert runtime.register(0, _caches(), LAYOUT, ROW_BYTES)
    assert runtime.shards[0] is shard
    with pytest.raises(ValueError, match="changed"):
        runtime.register(
            0, _caches(), LAYOUT[:1] + [("b", (1,), torch.int32, 4, 4)], 8, 8
        )
    with pytest.raises(ValueError, match="row size"):
        network.replica(3, register=False).register(0, _caches(), LAYOUT, 9, 8)


def test_requires_a_nixl_pool_and_tensor_parallelism():
    actor = SimpleNamespace(address="127.0.0.1:1234")
    with pytest.raises(RuntimeError, match="NIXL"):
        ShardGPUTransfer(actor, 2)
    with pytest.raises(ValueError, match="TP>1"):
        ShardGPUTransfer(SimpleNamespace(address="nixl://a"), 1)


@pytest.mark.asyncio
async def test_prewarm_copies_from_every_peer_replica(monkeypatch):
    network = Network(monkeypatch)
    monkeypatch.setattr(module, "PREWARM_ATTEMPTS", 2)
    monkeypatch.setattr(module, "PREWARM_INTERVAL_SECONDS", 0)
    source = network.replica(1)
    consumer = network.replica(2, register=False)
    for shard in range(2):
        consumer.register(shard, _caches(), LAYOUT, ROW_BYTES)
    await asyncio.gather(*list(consumer.tasks), *list(source.tasks))
    # Rank 0 is the collective manager and is never a source.
    assert consumer.prewarmed == {1: True}
    assert source.prewarmed == {2: True}
    assert len(network.copies) == 2


@pytest.mark.asyncio
async def test_actor_endpoints_map_caches_and_close(monkeypatch):
    network = Network(monkeypatch)

    class Actor(ShardGPUTransferMixin):
        address = "nixl://replica"
        _rank = 1
        _world_addresses = ["0", "1"]

        @staticmethod
        def default_uid():
            return "vllm-transfer-actor"

    actor = Actor()
    caches = _caches()
    monkeypatch.setattr(
        "torch.multiprocessing.reductions.rebuild_cuda_tensor",
        lambda name: caches[name],
    )
    descriptors = {name: (name,) for name in caches}
    assert actor.get_gpu_shard_stats_v1() == {}
    assert not actor.register_gpu_shard_v1(0, 2, descriptors, LAYOUT, ROW_BYTES)
    assert actor.register_gpu_shard_v1(1, 2, descriptors, LAYOUT, ROW_BYTES)
    assert actor.get_gpu_shard_stats_v1()["ready"]
    actor._kv_schema_v1 = (16, {"a": ((8,), torch.uint8)}, "auto")
    assert await actor.send_gpu_shards_v1(
        [[1], [1]], [None, None], 0, (32, {}, "auto")
    ) == [[], []]
    with pytest.raises(ValueError, match="shard count"):
        actor.register_gpu_shard_v1(0, 4, descriptors, LAYOUT, ROW_BYTES)
    network.runtimes[1] = actor._shard_gpu_transfer
    await actor.close_gpu_shards_v1()
    assert not actor.get_gpu_shard_stats_v1()["ready"]
    with pytest.raises(module.ShardGPUUnavailable):
        await actor.send_gpu_shards_v1([[], []], [None, None], 0, None)


@pytest.mark.asyncio
async def test_shutdown_keeps_engine_mappings_until_active_send_finishes(monkeypatch):
    network = Network(monkeypatch)
    source, dest = network.replica(1), network.replica(2)
    await _publish(source, [1])
    copying, allow_copy = asyncio.Event(), asyncio.Event()
    original_copy = module.xo.copy_to

    async def copy(*args):
        copying.set()
        await allow_copy.wait()
        await original_copy(*args)

    monkeypatch.setattr(module.xo, "copy_to", copy)
    send = asyncio.create_task(source.send([[1], [1]], dest.recv_refs[0], 0))
    await copying.wait()
    close = asyncio.create_task(source.close())
    await asyncio.sleep(0)
    assert not close.done()
    assert source.shards[0].caches
    allow_copy.set()
    assert await send == [[1], [1]]
    await close
    assert not source.shards[0].caches


@pytest.mark.asyncio
async def test_history_publication_is_async_but_slot_reuse_still_drains(monkeypatch):
    monkeypatch.setattr(module, "SMALL_SLAB_BYTES", ROW_BYTES)
    source = Network(monkeypatch).replica(1, register=False)
    for shard in range(2):
        source.register(
            shard, _caches(), LAYOUT, ROW_BYTES, {"a": 0, "b": 1}, budget=32
        )
    entered, release = asyncio.Event(), asyncio.Event()

    retained = []

    async def retain(shard, rows):
        retained.extend(rows)
        if 11 in rows:
            entered.set()
            await release.wait()

    monkeypatch.setattr(source, "_retain", retain)
    try:
        assert await source.publish("offer", [11, 22], {0: [0, 1], 1: [0, 1]})
        await entered.wait()
        revoke = asyncio.create_task(source.revoke(["offer"]))
        later = asyncio.create_task(source.publish("queued", [33], {0: [2], 1: [2]}))
        await asyncio.sleep(0)
        assert not revoke.done()
        release.set()
        await source.history_task
        await revoke
        assert await later
        assert set(source.live_rows) == {33}
        assert retained == [11, 11, 33, 33]
    finally:
        release.set()
        await source.close()
