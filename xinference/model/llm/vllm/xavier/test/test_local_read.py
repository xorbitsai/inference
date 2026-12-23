# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
import asyncio
import multiprocessing
import sys
import weakref
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from ..request_transfer import LayerRead
from ..transfer import TransferActor

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux tmpfs required")


def _copy_in_child(metadata, lease, queue):
    from ....xavier.backends.torch.local_read import LocalReadBuffer

    view = LocalReadBuffer.attach(metadata)
    queue.put(view.copy(lease, 8, pin_memory=False).tolist())
    view.close()


def test_shared_receive_is_leased_and_copied_before_slot_reuse():
    from ....xavier.backends.torch.local_read import LocalReadBuffer, SharedReadBuffer

    owner = SharedReadBuffer(64)
    view = LocalReadBuffer.attach(owner.metadata())
    try:
        lease, payload = owner.acquire(8)
        payload.copy_(torch.arange(8, dtype=torch.uint8))
        expected = view.copy(lease, 8, pin_memory=False)
        assert owner.acquire(8) is None
        owner.release(b"wrong")
        assert owner.acquire(8) is None
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        child = ctx.Process(
            target=_copy_in_child, args=(owner.metadata(), lease, queue)
        )
        child.start()
        assert queue.get(timeout=30) == list(range(8))
        child.join(30)
        assert child.exitcode == 0
        owner.release(lease)
        next_lease, replacement = owner.acquire(8)
        replacement.fill_(99)
        assert expected.tolist() == list(range(8))
        assert view.copy(next_lease, 8, pin_memory=False).tolist() == [99] * 8
        with pytest.raises(RuntimeError, match="lease"):
            view.copy(lease, 8, pin_memory=False)
        owner.release(next_lease)
        assert owner.acquire(65) is None
        assert owner.acquire(0) is None
        del payload, replacement
        owner.close()
        assert not view.valid()
    finally:
        view.close()
        owner.close()
    view.close()


def test_detaching_a_stale_lane_keeps_inflight_upload_mapped():
    from ....xavier.backends.torch.local_read import LocalReadBuffer, SharedReadBuffer

    owner = SharedReadBuffer(64)
    local = LocalReadBuffer.attach(owner.metadata())
    try:
        lease, payload = owner.acquire(8)
        payload.fill_(42)
        del payload
        upload = local.view(lease, 8)
        mapping = weakref.ref(local._data)
        owner.close()
        assert not local.valid()
        local.close()
        assert mapping() is not None and not mapping().closed
        assert upload.tolist() == [42] * 8
        del upload
        assert mapping() is None
    finally:
        local.close()
        owner.close()


@pytest.mark.parametrize("changed", ["boot_id", "token", "path", "capacity"])
def test_foreign_stale_or_invalid_receive_metadata_falls_back(changed):
    from ....xavier.backends.torch.local_read import LocalReadBuffer, SharedReadBuffer

    owner = SharedReadBuffer(64)
    try:
        metadata = owner.metadata()
        metadata[changed] = {
            "boot_id": "foreign",
            "token": bytes(16),
            "path": "/proc/0/fd/0",
            "capacity": 65,
        }[changed]
        assert LocalReadBuffer.attach(metadata) is None
    finally:
        owner.close()


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.asyncio
async def test_receive_failure_or_cancel_fences_native_write_before_release(cancel):
    from ....xavier.backends.torch.local_read import SharedReadBuffer

    owner = SharedReadBuffer(64)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def receive(*_, _buffer):
        entered.set()
        await finish.wait()
        _buffer.fill_(99)
        if not cancel:
            raise RuntimeError("receive failed")

    actor = SimpleNamespace(
        _rank=1,
        _shared_pack_ranks_v1={0: False},
        _local_read_buffer_v1=owner,
        _local_read_tasks_v1=set(),
        read_request_blocks_v1=receive,
    )
    reads = [LayerRead("K", [1], [2], (8,), torch.uint8)]
    task = asyncio.create_task(
        TransferActor.read_request_blocks_local_v1(actor, 0, reads, owner.token)
    )
    try:
        await entered.wait()
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
        assert owner.acquire(8) is None and not task.done()
        finish.set()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await task
        assert not actor._local_read_tasks_v1
        acquired = owner.acquire(8)
        assert acquired is not None and acquired[1].tolist() == [99] * 8
        owner.release(acquired[0])
        del acquired
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        owner.close()


@pytest.mark.parametrize("copy_failure", [False, True])
def test_connector_owns_receive_bytes_and_releases_even_on_copy_failure(
    connector, monkeypatch, copy_failure
):
    from ....xavier.backends.torch.local_read import LocalReadBuffer, SharedReadBuffer

    owner = SharedReadBuffer(64)
    actor = SimpleNamespace(_local_read_buffer_v1=owner)

    async def read_local(*_):
        acquired = owner.acquire(8)
        acquired[1].fill_(7)
        return acquired[0]

    transfer = SimpleNamespace(
        get_local_read_metadata_v1=AsyncMock(return_value=owner.metadata()),
        read_request_blocks_local_v1=AsyncMock(side_effect=read_local),
        release_local_read_v1=AsyncMock(
            side_effect=MethodType(TransferActor.release_local_read_v1, actor)
        ),
    )
    reads = [LayerRead("K", [1], [2], (8,), torch.uint8)]
    try:
        if copy_failure:
            monkeypatch.setattr(
                LocalReadBuffer,
                "copy",
                lambda *_, **__: (_ for _ in ()).throw(RuntimeError("copy failed")),
            )
            with pytest.raises(RuntimeError, match="copy failed"):
                connector._call(
                    connector._read_request_payload(
                        transfer, 0, reads, pin_memory=False
                    )
                )
        else:
            copied = connector._call(
                connector._read_request_payload(transfer, 0, reads, pin_memory=False)
            )
            assert copied.tolist() == [7] * 8
        transfer.release_local_read_v1.assert_awaited_once()
        lease, payload = owner.acquire(8)
        payload.fill_(99)
        if not copy_failure:
            assert copied.tolist() == [7] * 8
        owner.release(lease)
        del payload
    finally:
        connector.shutdown()
        owner.close()


def test_shared_receive_unavailable_uses_normal_tensor_rpc(connector, monkeypatch):
    from ....xavier.backends.torch import local_read

    monkeypatch.setattr(
        local_read,
        "SharedReadBuffer",
        lambda **kwargs: (_ for _ in ()).throw(OSError("no shared memory")),
    )
    assert TransferActor.get_local_read_metadata_v1(SimpleNamespace()) is None
    expected = torch.arange(8, dtype=torch.uint8)
    transfer = SimpleNamespace(
        get_local_read_metadata_v1=AsyncMock(return_value=None),
        read_request_blocks_v1=AsyncMock(return_value=expected),
    )
    result = connector._call(
        connector._read_request_payload(transfer, 0, [], pin_memory=False)
    )
    assert result is expected
    transfer.read_request_blocks_v1.assert_awaited_once_with(0, [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pinned_receive_retains_exact_bits_after_shared_slot_is_reused(dtype):
    from ....xavier.backends.torch.local_read import LocalReadBuffer, SharedReadBuffer

    owner = SharedReadBuffer(64)
    view = LocalReadBuffer.attach(owner.metadata())
    values = torch.tensor([1e30, -1e30, 3, -4]).to(dtype)
    bits = values.view(torch.uint8)
    try:
        lease, payload = owner.acquire(bits.numel())
        payload.copy_(bits)
        copied = view.copy(lease, bits.numel(), pin_memory=True)
        assert copied.is_pinned()
        owner.release(lease)
        new_lease, replacement = owner.acquire(bits.numel())
        replacement.zero_()
        result = copied.to("cuda", non_blocking=True).cpu()
        assert torch.equal(result, bits)
        owner.release(new_lease)
        del payload, replacement
    finally:
        view.close()
        owner.close()


def test_busy_receive_lease_warns_once_until_released(caplog):
    from ....xavier.backends.torch.local_read import SharedReadBuffer

    owner = SharedReadBuffer(64)
    try:
        lease, payload = owner.acquire(8)
        for _ in range(3):
            assert owner.acquire(8) is None
        assert caplog.text.count("Xavier shared receive lease is still held") == 1
        owner.release(lease)
        lease, payload = owner.acquire(8)
        assert owner.acquire(8) is None
        assert caplog.text.count("Xavier shared receive lease is still held") == 2
        owner.release(lease)
        del payload
    finally:
        owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("old_peer", [False, True])
async def test_plain_shared_read_fallback_requires_definite_refusal(
    monkeypatch, old_peer
):
    from .. import transfer as module

    peer = SimpleNamespace()
    if not old_peer:
        peer.pack_request_blocks_shared_v1 = AsyncMock(return_value=None)
    monkeypatch.setattr(module.xo, "actor_ref", AsyncMock(return_value=peer))
    actor = SimpleNamespace(
        _rank=1, _world_addresses=["peer"], read_request_blocks_v1=AsyncMock()
    )
    for name in ("_read_request_blocks_shared_v1", "_retire_local_read_buffer_v1"):
        setattr(actor, name, MethodType(getattr(TransferActor, name), actor))
    meta = TransferActor.get_local_read_metadata_v1(actor)
    try:
        job = TransferActor.read_request_blocks_local_v1(
            actor, 0, [LayerRead("K", [1], [2], (8,), torch.uint8)], meta["token"]
        )
        if old_peer:
            lease = await job
            actor.read_request_blocks_v1.assert_awaited_once()
            TransferActor.release_local_read_v1(actor, lease)
        else:
            with pytest.raises(RuntimeError, match="acknowledgement"):
                await job
            actor.read_request_blocks_v1.assert_not_awaited()
            assert actor._local_read_buffer_v1 is None
    finally:
        for owner in module._local_read_owners(actor):
            owner.close()


@pytest.mark.asyncio
async def test_active_shared_writer_survives_cache_shutdown(monkeypatch):
    from ....xavier.backends.torch.local_read import SharedReadBuffer

    owner = SharedReadBuffer(64)
    entered, finish = asyncio.Event(), asyncio.Event()
    actor = SimpleNamespace()

    async def write(self, reads, target, to_rank):
        entered.set()
        await finish.wait()
        target.fill_(23)

    monkeypatch.setattr(TransferActor, "_write_request_blocks_v1", write)
    lease, data = owner.acquire(8)
    task = asyncio.create_task(
        TransferActor.pack_request_blocks_shared_v1(
            actor,
            1,
            owner.metadata(),
            lease,
            [LayerRead("K", [1], [2], (8,), torch.uint8)],
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert not actor.__dict__.pop("_shared_pack_writers_v1")
        finish.set()
        assert await task
        assert data.tolist() == [23] * 8
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        del data
        owner.close()


@pytest.mark.asyncio
async def test_shutdown_waits_for_shared_read_falling_back_to_gloo():
    from unittest.mock import Mock

    probing, declined = asyncio.Event(), asyncio.Event()
    receiving, drained = asyncio.Event(), asyncio.Event()

    async def probe(*args):
        probing.set()
        await declined.wait()
        return False

    async def receive(*args, **kwargs):
        receiving.set()
        await drained.wait()

    actor = SimpleNamespace(
        _rank=1,
        _read_request_blocks_shared_v1=probe,
        read_request_blocks_v1=receive,
        close_gpu_caches_v1=AsyncMock(),
        _layer_send_tasks_v1=set(),
        _snapshot_store=None,
        _context=Mock(),
    )
    meta = TransferActor.get_local_read_metadata_v1(actor)
    owner = actor._local_read_buffer_v1
    read = asyncio.create_task(
        TransferActor.read_request_blocks_local_v1(
            actor, 0, [LayerRead("K", [1], [2], (8,), torch.uint8)], meta["token"]
        )
    )
    await asyncio.wait_for(probing.wait(), 5)
    shutdown = asyncio.create_task(TransferActor.__pre_destroy__(actor))
    try:
        await asyncio.sleep(0)
        declined.set()
        await asyncio.wait_for(receiving.wait(), 5)
        assert not shutdown.done()
        assert owner._payload is not None
    finally:
        declined.set()
        drained.set()
        await asyncio.gather(read, shutdown)
    assert owner._payload is None


@pytest.mark.asyncio
async def test_receive_pages_follow_pack_cpus_and_reuse_by_placement(monkeypatch):
    import os

    from ....xavier.backends.torch import local_read, request_transfer
    from .. import transfer

    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        pytest.skip("Two allowed CPUs required")
    first, second = allowed[:2]
    placements = {1: (first,), 2: (second,), 3: (first,)}
    actor = SimpleNamespace(
        _rank=0, _world_addresses=list(range(4)), _kv_schema_num_shards_v1=2
    )
    for name in ("get_local_read_metadata_v1", "_run_pack_job_v1"):
        setattr(actor, name, MethodType(getattr(TransferActor, name), actor))
    metadata = MethodType(TransferActor.get_placed_read_metadata_v1, actor)
    reserved = []
    reserve = local_read._reserve

    def record(fd, size):
        reserved.append(os.sched_getaffinity(0))
        return reserve(fd, size)

    async def peer(address, uid):
        return SimpleNamespace(
            get_pack_cpus_v1=AsyncMock(return_value=placements[address])
        )

    monkeypatch.setattr(transfer.xo, "actor_ref", peer)
    monkeypatch.setattr(request_transfer, "MAX_SHARED_BUFFER_BYTES", 4096)
    monkeypatch.setattr(local_read, "_reserve", record)
    try:
        one = await metadata(1, 0, 0)
        assert await metadata(3, 0, 0) == one
        assert (await metadata(2, 0, 0))["token"] != one["token"]
        assert await metadata(1, 0, 1) is None
        await metadata(1, 1, 0)
        assert await metadata(1, 0, 1)
        assert await metadata(2, 0, 1) is None
        assert reserved == [{first}, {second}, {first}, {first}]
        assert sorted(os.sched_getaffinity(0)) == allowed
    finally:
        for owner in transfer._local_read_owners(actor):
            owner.close()
        for pool in getattr(actor, "_pack_write_pools_v1", {}).values():
            pool.shutdown()


@pytest.mark.asyncio
async def test_receive_placement_falls_back_and_respects_shutdown(monkeypatch):
    from ....xavier.local_directory import _boot_id
    from .. import transfer

    store = SimpleNamespace(read_cpus=lambda: frozenset({4, 2}))
    actor = SimpleNamespace(
        _rank=1,
        _snapshot_store=store,
        _world_addresses=[0, 1, 2],
        get_local_read_metadata_v1=lambda shard, slot: (shard, slot),
    )
    get = MethodType(TransferActor.get_pack_cpus_v1, actor)
    assert get("foreign") == ()
    assert get(_boot_id()) == (2, 4)
    metadata = MethodType(TransferActor.get_placed_read_metadata_v1, actor)
    peer = SimpleNamespace(get_pack_cpus_v1=AsyncMock(return_value=(999999,)))
    monkeypatch.setattr(transfer.xo, "actor_ref", AsyncMock(return_value=peer))
    assert await metadata(2, 1, 0) == (1, 0)
    peer.get_pack_cpus_v1.side_effect = AttributeError("older peer")
    assert await metadata(2, 0, 1) == (0, 1)
    actor._local_reads_closing_v1 = True
    assert await metadata(2, 0, 0) is None


@pytest.mark.asyncio
async def test_placed_lane_cache_is_per_source_and_retries_secondary(connector):
    from ....xavier.backends.torch.local_read import SharedReadBuffer

    connector._place_local_reads = True
    connector._snapshot_shard = 0
    first, second = SharedReadBuffer(64), SharedReadBuffer(64)
    lookup = AsyncMock(side_effect=[None, first.metadata(), None, second.metadata()])
    transfer = SimpleNamespace(get_placed_read_metadata_v1=lookup)
    try:
        for _ in range(2):
            assert await connector._attach_local_read(transfer, rank=1) is None
        for _ in range(2):
            lane = await connector._attach_local_read(transfer, rank=2)
            assert lane.token == first.token
        assert await connector._attach_local_read(transfer, 1, rank=2) is None
        lane = await connector._attach_local_read(transfer, 1, rank=2)
        assert lane.token == second.token
        assert [call.args for call in lookup.await_args_list] == [
            (1, 0, 0),
            (2, 0, 0),
            (2, 0, 1),
            (2, 0, 1),
        ]
    finally:
        first.close()
        second.close()
