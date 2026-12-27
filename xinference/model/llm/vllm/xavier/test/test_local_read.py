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
        return True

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


@pytest.fixture
def packed_transfer(connector, connector_module, monkeypatch):
    """Two real shared mappings, with the peer RPC dispatched in process."""
    from ....xavier.backends.torch import local_read
    from ....xavier.backends.torch.request_transfer import PackedRead, pack_reads
    from .. import transfer as module
    from ..snapshot import KVSnapshotStore

    keys = [50, 51, 52, 53, 54]
    data = torch.arange(80, dtype=torch.uint8).reshape(5, 16)
    data[0, :4] = torch.tensor([255, 127, 0, 128], dtype=torch.uint8)
    layers = [("K", (4,), torch.bfloat16, 0, 8), ("V", (4,), torch.bfloat16, 8, 8)]
    store = KVSnapshotStore(8)
    for start in (0, 3):
        store.stage_packed_blocks(
            keys[start : start + 3],
            data[start : start + 3].clone(),
            layers,
            retain_storage=True,
        )
    store.publish(keys, {"K", "V"})
    store.reserve("1:test", keys)
    producer = SimpleNamespace(_snapshot_store=store, _rank=0)
    consumer = SimpleNamespace(
        _rank=1, _world_addresses=["peer"], _local_read_tasks_v1=set()
    )
    for name in ("pack_request_blocks_shared_v1", "pack_snapshot_rows_v1"):
        setattr(producer, name, MethodType(getattr(TransferActor, name), producer))
    for name in ("_read_request_blocks_shared_v1", "_retire_local_read_buffer_v1"):
        setattr(consumer, name, MethodType(getattr(TransferActor, name), consumer))
    monkeypatch.setattr(module.xo, "actor_ref", AsyncMock(return_value=producer))
    make = local_read.SharedReadBuffer
    monkeypatch.setattr(local_read, "SharedReadBuffer", lambda *a, **kw: make(32))
    reads = []

    async def read(rank, parts, token):
        reads.append((isinstance(parts[0], PackedRead), parts[0].keys, token))
        return await TransferActor.read_request_blocks_local_v1(
            consumer, rank, parts, token
        )

    transfer = SimpleNamespace(
        get_local_read_metadata_v1=AsyncMock(
            side_effect=MethodType(TransferActor.get_local_read_metadata_v1, consumer)
        ),
        get_packed_read_metadata_v1=AsyncMock(
            side_effect=MethodType(TransferActor.get_packed_read_metadata_v1, consumer)
        ),
        read_request_blocks_local_v1=read,
        release_local_read_v1=AsyncMock(
            side_effect=MethodType(TransferActor.release_local_read_v1, consumer)
        ),
        read_request_blocks_v1=AsyncMock(
            side_effect=lambda rank, reads: pack_reads(store, reads)
        ),
    )
    connector._get_transfer_ref = AsyncMock(return_value=transfer)
    connector._registered_kv_caches = {
        k: torch.zeros(8, 4, dtype=torch.bfloat16) for k in ("K", "V")
    }
    connector._layer_group_ids = {"K": 0, "V": 0}
    src = [3, 0, 4, 2, 1]
    dst = [5, 2, 7, 1, 6]
    mapping = {keys[i]: d for i, d in zip(src, dst)}
    req = connector_module.XavierLoadRequest(
        "r", {0: mapping}, local_transfers_by_group={0: {0: mapping}}
    )

    def verify():
        for l, cache in enumerate(connector._registered_kv_caches.values()):
            assert torch.equal(
                cache[dst].view(torch.uint8).cpu(), data[src, 8 * l : 8 * (l + 1)]
            )
            assert not cache[[0, 3, 4]].count_nonzero()
        assert not consumer._local_read_tasks_v1
        assert not getattr(consumer, "_packed_receipts_v1", {})
        assert all(slot._lease is None for slot in module._local_read_owners(consumer))

    try:
        yield SimpleNamespace(
            transfer=transfer,
            producer=producer,
            consumer=consumer,
            store=store,
            request=req,
            reads=reads,
            verify=verify,
            mapping=mapping,
        )
    finally:
        connector.shutdown()
        for owner in module._local_read_owners(consumer):
            owner.close()
        for writer in getattr(producer, "_shared_pack_writers_v1", {}).values():
            writer.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_packed_read_alternates_slots_and_preserves_bits(
    connector, packed_transfer, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    case = packed_transfer
    connector._registered_kv_caches = {
        k: t.to(device) for k, t in connector._registered_kv_caches.items()
    }
    connector._load_request_blocks(case.request)
    case.verify()
    assert [keys for packed, keys, _ in case.reads if packed] == [
        [53, 50],
        [54, 52],
        [51],
    ]
    a, b, c = [token for _, _, token in case.reads]
    assert a == c and a != b
    assert case.transfer.release_local_read_v1.await_count == 3
    slots = [connector._local_read, connector._prefetch_buffer]
    connector.shutdown()
    assert not any(slot.valid() for slot in slots)


def test_packed_read_reuses_single_slot_when_full(
    connector, packed_transfer, monkeypatch
):
    from ....xavier.backends.torch import local_read

    case = packed_transfer
    connector._call(connector._attach_local_read(case.transfer, packed=True))

    def full(*args, **kwargs):
        raise OSError("no shared memory")

    monkeypatch.setattr(local_read, "SharedReadBuffer", full)
    connector._load_request_blocks(case.request)
    case.verify()
    assert len(case.reads) == 3 and len({r[2] for r in case.reads}) == 1
    assert connector._prefetch_buffer is None


@pytest.mark.parametrize(
    "reason", ["legacy", "changed", "old_receiver", "different_groups"]
)
def test_packed_read_falls_back_to_layers(connector, packed_transfer, reason):
    case = packed_transfer
    if reason == "legacy":
        del case.producer.pack_snapshot_rows_v1
    elif reason == "changed":
        # Override only a row of the second batch. The first is already restored.
        block = case.store.blocks[54]
        block["K"] = block["K"].clone()
    elif reason == "old_receiver":
        del case.transfer.get_packed_read_metadata_v1
    else:
        connector._layer_group_ids["V"] = 1
        case.request.local_transfers_by_group[1] = {0: case.mapping}
    connector._load_request_blocks(case.request)
    case.verify()
    assert not case.reads[-1][0]
    assert case.reads[-1][1] == (
        [54, 52, 51] if reason == "changed" else list(case.mapping)
    )
    if reason in ("old_receiver", "different_groups"):
        assert not any(r[0] for r in case.reads)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_prefetch_drained_on_failure_or_repeated_cancel(
    connector, packed_transfer, monkeypatch, cancel
):
    from ....xavier.backends.torch.local_read import LocalReadBuffer

    case = packed_transfer
    started, complete = asyncio.Event(), asyncio.Event()
    read = case.transfer.read_request_blocks_local_v1

    async def delayed(*args):
        if case.reads:
            started.set()
            await complete.wait()
        return await read(*args)

    case.transfer.read_request_blocks_local_v1 = delayed

    def fail(*args, **kwargs):
        assert started.is_set()
        raise ValueError("host copy failed")

    if not cancel:
        monkeypatch.setattr(LocalReadBuffer, "copy", fail)
    task = asyncio.create_task(
        connector._load_packed_rows(
            case.transfer,
            case.request,
            0,
            connector._registered_kv_caches,
            case.mapping,
        )
    )
    try:
        await asyncio.wait_for(started.wait(), 5)
        if cancel:
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
        assert not task.done()
    finally:
        complete.set()
    with pytest.raises(asyncio.CancelledError if cancel else ValueError):
        await asyncio.wait_for(task, 5)
    assert case.transfer.release_local_read_v1.await_count == 2
    assert not case.consumer._local_read_tasks_v1
    assert case.consumer._local_read_buffer_v1._lease is None
    assert case.consumer._local_prefetch_buffer_v1._lease is None


def test_failed_prefetch_retires_only_its_slot(connector, packed_transfer):
    case = packed_transfer
    send = case.producer.pack_snapshot_rows_v1

    async def fail_second(*args):
        if len(case.reads) == 2:
            raise RuntimeError("ambiguous packed write")
        return await send(*args)

    case.producer.pack_snapshot_rows_v1 = fail_second
    with pytest.raises(RuntimeError, match="ambiguous packed write"):
        connector._load_request_blocks(case.request)
    primary = case.consumer._local_read_buffer_v1
    assert primary._lease is None
    assert case.consumer._local_prefetch_buffer_v1 is None
    assert not case.consumer._local_read_tasks_v1
    case.transfer.read_request_blocks_v1.assert_not_awaited()
    case.producer.pack_snapshot_rows_v1 = send
    connector._load_request_blocks(case.request)
    case.verify()
    assert case.consumer._local_read_buffer_v1 is primary
    assert case.reads[1][2] != case.reads[3][2]


def test_packed_read_retries_lost_release(connector, packed_transfer):
    case = packed_transfer
    release = case.transfer.release_local_read_v1

    async def lost(lease):
        if release.await_count == 1:
            raise ConnectionError("lost release")
        TransferActor.release_local_read_v1(case.consumer, lease)

    release.side_effect = lost
    connector._load_request_blocks(case.request)
    case.verify()
    assert release.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_shutdown", [False, True])
async def test_shutdown_drains_shared_slot_allocation(monkeypatch, cancel_shutdown):
    import threading
    from unittest.mock import Mock

    from ....xavier.backends.torch import local_read

    actor = SimpleNamespace(
        close_gpu_caches_v1=AsyncMock(),
        _layer_send_tasks_v1=set(),
        _snapshot_store=None,
        _context=Mock(),
    )
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    resume = threading.Event()
    make = local_read.SharedReadBuffer
    slots = []

    def reserve(**kwargs):
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(5)
        slots.append(make(32))
        return slots[-1]

    monkeypatch.setattr(local_read, "SharedReadBuffer", reserve)
    calls = [
        asyncio.create_task(TransferActor.get_packed_read_metadata_v1(actor))
        for _ in range(2)
    ]
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert len(actor._local_read_tasks_v1) == 1
        shutdown = asyncio.create_task(TransferActor.__pre_destroy__(actor))
        await asyncio.sleep(0)
        assert not shutdown.done()
        calls[0].cancel()
        if cancel_shutdown:
            shutdown.cancel()
            await asyncio.sleep(0)
    finally:
        resume.set()
    if cancel_shutdown:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(shutdown, 5)
    else:
        await asyncio.wait_for(shutdown, 5)
    actor._context.closeConnections.assert_called_once()
    with pytest.raises(asyncio.CancelledError):
        await calls[0]
    assert await calls[1] is None
    assert len(slots) == 1 and slots[0]._payload is None
    assert not actor._local_read_tasks_v1 and not actor._local_read_allocations_v1
    assert await TransferActor.get_packed_read_metadata_v1(actor) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_scatter_failure_drains_cuda_and_lookahead(
    connector, packed_transfer, monkeypatch
):
    case = packed_transfer
    connector._registered_kv_caches = {
        k: v.cuda() for k, v in connector._registered_kv_caches.items()
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    marker = torch.cuda.Event()
    original = torch.Tensor.__setitem__

    def fail_after_write(tensor, index, value):
        original(tensor, index, value)
        if tensor is connector._registered_kv_caches["K"]:
            marker.record()
            raise RuntimeError("partial scatter")

    monkeypatch.setattr(torch.Tensor, "__setitem__", fail_after_write)
    drain = connector._drain_shard_stream = AsyncMock(
        wraps=connector._drain_shard_stream
    )
    with (
        torch.cuda.stream(stream),
        pytest.raises(RuntimeError, match="partial scatter"),
    ):
        connector._load_request_blocks(case.request)
    drain.assert_awaited_once_with(stream)
    assert marker.query()
    assert case.transfer.release_local_read_v1.await_count == 2
    assert not case.consumer._local_read_tasks_v1
    assert case.consumer._local_read_buffer_v1._lease is None
    assert case.consumer._local_prefetch_buffer_v1._lease is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_failed_layer_fallback_drains_previous_packed_writes(
    connector, packed_transfer
):
    case = packed_transfer
    connector._registered_kv_caches = {
        k: v.cuda() for k, v in connector._registered_kv_caches.items()
    }
    block = case.store.blocks[54]
    block["K"] = block["K"].clone()
    case.transfer.read_request_blocks_v1.side_effect = RuntimeError("layer read failed")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    drain = connector._drain_shard_stream = AsyncMock(
        wraps=connector._drain_shard_stream
    )
    with (
        torch.cuda.stream(stream),
        pytest.raises(RuntimeError, match="layer read failed"),
    ):
        connector._load_request_blocks(case.request)
    assert case.reads[-1][:2] == (False, [54, 52, 51])
    drain.assert_awaited_once_with(stream)
    assert not case.consumer._local_read_tasks_v1
    assert case.consumer._local_read_buffer_v1._lease is None
    assert case.consumer._local_prefetch_buffer_v1._lease is None


def test_packed_read_lost_reply_does_not_pin_prefetch_slot(connector, packed_transfer):
    case = packed_transfer
    read = case.transfer.read_request_blocks_local_v1

    async def lose_reply(*args):
        lease = await read(*args)
        if len(case.reads) == 2:
            assert lease is not None
            raise ConnectionError("lost packed read reply")
        return lease

    case.transfer.read_request_blocks_local_v1 = lose_reply
    with pytest.raises(ConnectionError, match="lost packed read reply"):
        connector._load_request_blocks(case.request)
    assert case.consumer._local_prefetch_buffer_v1._lease is None
    case.transfer.read_request_blocks_local_v1 = read
    case.reads.clear()
    connector._load_request_blocks(case.request)
    case.verify()
    assert len(case.reads) == 3 and all(row for row, _, _ in case.reads)


@pytest.mark.asyncio
async def test_abandon_does_not_release_active_or_newer_packed_read(packed_transfer):
    from ....xavier.backends.torch.request_transfer import PackedRead

    case = packed_transfer
    transfer = case.transfer
    meta = await transfer.get_packed_read_metadata_v1()
    owner = case.consumer._local_read_buffer_v1
    started, finish = asyncio.Event(), asyncio.Event()
    send = case.producer.pack_snapshot_rows_v1

    async def held(*args):
        started.set()
        await finish.wait()
        return await send(*args)

    case.producer.pack_snapshot_rows_v1 = held
    layout = tuple((name, (4,), torch.bfloat16) for name in ("K", "V"))

    async def read(tag):
        return await transfer.read_request_blocks_local_v1(
            0, [PackedRead([50], layout, tag)], meta["token"]
        )

    task = asyncio.create_task(read(b"first"))
    try:
        await asyncio.wait_for(started.wait(), 5)
        await transfer.release_local_read_v1(b"first")
        assert owner._lease is not None
        assert await read(b"busy") is None
    finally:
        finish.set()
        await asyncio.wait_for(task, 5)
    assert task.result() is None
    assert owner._lease is None
    lease = await read(b"second")
    assert lease is not None
    await transfer.release_local_read_v1(b"first")
    assert owner._lease == lease
    await transfer.release_local_read_v1(lease)
    assert not case.consumer._packed_receipts_v1
    assert owner._lease is None


@pytest.mark.parametrize("full", [False, True])
def test_mixed_restore_keeps_background_slots_exclusive(
    connector, packed_transfer, monkeypatch, full
):
    from concurrent.futures import Future

    from ....xavier.backends.torch import local_read
    from ..transfer import _local_read_owners

    case = packed_transfer
    for prefetch in (False, True):
        connector._call(case.transfer.get_packed_read_metadata_v1(prefetch=prefetch))
    slots = _local_read_owners(case.consumer)
    leases = [slot.acquire(1)[0] for slot in slots]
    assert len(slots) == 2
    if full:

        def no_space(*args, **kwargs):
            raise OSError("no space")

        monkeypatch.setattr(local_read, "SharedReadBuffer", no_space)
    job = Future()
    connector._snapshot_jobs[job] = "background"
    try:
        connector._load_request_blocks(case.request)
        assert [s._lease for s in slots] == leases
        if full:
            assert not case.reads
            case.transfer.read_request_blocks_v1.assert_awaited()
        else:
            lane = connector._foreground_read
            assert {token for _, _, token in case.reads} == {lane.token}
            assert lane.token not in {s.token for s in slots}
            case.transfer.read_request_blocks_v1.assert_not_awaited()
    finally:
        for slot, lease in zip(slots, leases):
            slot.release(lease)
        job.set_result(True)
    case.verify()
    connector.shutdown()
    if not full:
        assert not lane.valid()
