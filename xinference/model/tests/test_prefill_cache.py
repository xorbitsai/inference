# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ..llm.vllm.prefill_cache import GPUBlocks, KVEvents, SnapshotPrefix
from ..llm.xavier.block_tracker import BlockTracker


def stored(**kwargs):
    return {
        "type": "BlockStored",
        "medium": "GPU",
        "group_idx": 0,
        "block_size": 2,
        "token_ids": [1, 2, 3, 4],
        "parent_block_hash": None,
        "block_hashes": [b"ab", b"cd"],
        "extra_keys": [["tenant"], None],
        **kwargs,
    }


def removed(*keys, group=0):
    return {
        "type": "BlockRemoved",
        "medium": "GPU",
        "group_idx": group,
        "block_hashes": list(keys),
    }


def test_gpu_chain_salt_eviction_and_gap():
    blocks = GPUBlocks()
    ids = [1, 2, 3, 4, 5]
    groups = {0: 2}
    blocks.apply(0, [stored()])
    assert blocks.match(ids, "tenant", groups) == 4
    assert blocks.match(ids[:-1], "tenant", groups) == 2
    assert blocks.match([1, 2, 9, 4, 5], "tenant", groups) == 2
    assert blocks.match([9, *ids[1:]], "tenant", groups) == 0
    assert blocks.match(ids, "stranger", groups) == 0
    assert blocks.match(ids, None, groups) == 0
    blocks.apply(1, [removed(b"ab")])
    assert blocks.match(ids, "tenant", groups) == 0
    blocks.apply(2, [stored(), removed(b"cd")])
    assert blocks.match(ids, "tenant", groups) == 2
    blocks.apply(
        4,
        [
            stored(
                token_ids=[3, 4],
                parent_block_hash=b"ab",
                block_hashes=[b"cd"],
                extra_keys=None,
            )
        ],
    )
    assert blocks.match(ids, "tenant", groups) == 0
    blocks.apply(5, [stored(extra_keys=None)])
    assert blocks.match(ids, None, groups) == 4
    assert blocks.match(ids, "tenant", groups) == 0
    blocks.apply(6, [{"type": "AllBlocksCleared"}])
    assert blocks.match(ids, None, groups) == 0


def test_all_groups_must_match_at_the_same_boundary():
    blocks = GPUBlocks()
    ids = [1, 2, 3, 4, 5]
    groups = {0: 2, 1: 4}
    blocks.apply(0, [stored()])
    assert blocks.match(ids, "tenant", groups) == 0
    blocks.apply(
        1,
        [
            stored(
                group_idx=1, block_size=4, block_hashes=[b"cd"], extra_keys=[["tenant"]]
            )
        ],
    )
    assert blocks.match(ids, "tenant", groups) == 4
    blocks.apply(2, [removed(b"cd", group=1)])
    assert blocks.match(ids, "tenant", groups) == 0
    assert blocks.match(ids, "tenant", {0: 2}) == 4


@pytest.mark.parametrize(
    "extra",
    [
        {"medium": "CPU"},
        {"locality": "REMOTE"},
        {"lora_name": "adapter"},
        {"lora_id": 1},
        {"lookahead_token_ids": [[1], [2]]},
        {"extra_keys": [[["image", 0]], None]},
        {"token_ids": [1, 2]},
        {"block_hashes": [b"cd"]},
        {"group_idx": None},
    ],
)
def test_skip_ambiguous_and_nonlocal_stores(extra):
    blocks = GPUBlocks()
    blocks.apply(0, [stored(**extra)])
    assert blocks.match([1, 2, 3, 4, 5], "tenant", {0: 2}) == 0


def test_installed_vllm_kv_events_config():
    pytest.importorskip("vllm", minversion="0.34.0")
    from vllm.config.kv_events import KVEventsConfig

    args = SimpleNamespace(kv_events_config=None)
    events = KVEvents.configure(args)
    assert events is not None
    try:
        config = args.kv_events_config
        assert isinstance(config, KVEventsConfig)
        assert config.enable_kv_cache_events and config.publisher == "zmq"
        assert config.endpoint == events.endpoint
        assert config.endpoint.startswith("ipc://")
        assert config.buffer_steps == 0
    finally:
        events.close()


@pytest.mark.asyncio
async def test_event_subscriber_lifecycle(monkeypatch):
    msgspec = pytest.importorskip("msgspec")
    zmq = pytest.importorskip("zmq")
    azmq = pytest.importorskip("zmq.asyncio")
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.kv_events",
        SimpleNamespace(KVEventsConfig=SimpleNamespace),
    )
    args = SimpleNamespace(kv_events_config=None)
    events = KVEvents.configure(args)
    assert events is not None
    assert args.kv_events_config.endpoint.startswith("ipc://")
    assert args.kv_events_config.buffer_steps == 0
    assert KVEvents.configure(args) is None
    metadata = AsyncMock(return_value=[{"group_idx": 0, "block_size": 2}])
    engine = SimpleNamespace(engine_core=SimpleNamespace(call_utility_async=metadata))

    async def match():
        return await events.match(engine, [1, 2, 3, 4, 5], "tenant")

    try:
        with azmq.Context.instance().socket(zmq.XPUB) as source:
            source.linger = 0
            source.bind(events.endpoint)
            events.start()
            assert await source.poll(3000)
            assert await source.recv() == b"\x01"
            assert await match() == 0
            for i, (event, count) in enumerate(
                [(stored(), 4), (removed(b"cd"), 2), (stored(), 4)]
            ):
                await source.send_multipart(
                    [
                        b"",
                        i.to_bytes(8, "big"),
                        msgspec.msgpack.encode([0.0, [event], 0]),
                    ]
                )
                for _ in range(200):
                    if await match() == count:
                        break
                    await asyncio.sleep(0.005)
                assert await match() == count
        assert await asyncio.to_thread(events._stop.wait, 3)
        assert await match() == 0
        metadata.assert_awaited_once_with("get_kv_cache_group_metadata")
    finally:
        events.close()


@pytest.mark.parametrize(
    "override",
    [
        {"enable_prefix_caching": False},
        {"data_parallel_size": 2},
        {"data_parallel_rank": 1},
    ],
)
def test_skip_unsupported_event_streams(override):
    args = SimpleNamespace(kv_events_config=None, **override)
    assert KVEvents.configure(args) is None
    assert args.kv_events_config is None


@pytest.mark.asyncio
async def test_snapshot_extends_local_only_across_contiguous_available_blocks():
    tracker = BlockTracker()
    proxy = SimpleNamespace(
        match_snapshot_prefix=AsyncMock(side_effect=tracker.match_snapshot_prefix)
    )
    config = {"world_size": 3, "rank": 1}
    request = SnapshotPrefix(list(range(19)), "org")
    hashes = request._build(4)
    assert len(hashes) == 4
    tracker.register_snapshot_blocks(0, hashes[1:], 2)
    assert await request.match(proxy, config, 4, 0) == 0
    assert await request.match(proxy, config, 4, 4) == 16
    assert (
        await SnapshotPrefix(list(range(19)), "other").match(proxy, config, 4, 4) == 4
    )
    tracker.unregister_blocks(0, 2, [hashes[2]])
    assert await request.match(proxy, config, 4, 4) == 8
    tracker.register_snapshot_blocks(0, hashes, 1)
    assert await request.match(proxy, config, 4, 0) == 0
    config["cache_backend"] = {"name": "lmcache"}
    assert await request.match(proxy, config, 4, 0) == 16
    tracker.unregister_rank(1)
    assert await request.match(proxy, config, 4, 0) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "world,budget,tp,pp,expected",
    [
        (2, 0, 1, 1, 16),
        (3, None, 1, 1, 16),
        (3, 0, 1, 1, 0),
        (3, 0, 2, 1, 16),
        (3, 0, 1, 2, 16),
    ],
)
async def test_lmcache_own_snapshots(world, budget, tp, pp, expected):
    tracker = BlockTracker()
    proxy = SimpleNamespace(
        match_snapshot_prefix=AsyncMock(side_effect=tracker.match_snapshot_prefix)
    )
    config = {
        "rank": 1,
        "world_size": world,
        "gpu_cache_bytes": budget,
        "cache_backend": {"name": "lmcache"},
    }
    parallel = SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp)
    request = SnapshotPrefix(list(range(17)), "org", parallel)
    tracker.register_snapshot_blocks(0, request._build(4), 1)
    assert await request.match(proxy, config, 4, 0) == expected
