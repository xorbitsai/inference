# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
import xoscar as xo
from xoscar.errors import ActorNotExist, ServerClosed

from ......core.model import ModelActor
from ....xavier import utils as xavier_utils
from ....xavier.backends.torch.gpu_transfer import GPUTransferMixin
from ....xavier.backends.torch.shard_gpu_transfer import ShardGPUTransferMixin
from ....xavier.backends.torch.snapshot import KVSnapshotStore
from ..transfer import TransferActor


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch):
    monkeypatch.setattr(xavier_utils, "PEER_RELEASE_RETRY_DELAY", 0)
    monkeypatch.setattr(xavier_utils, "PEER_RELEASE_RETAIN_DELAY", 0)


def _owner_gone(error):
    async def actor_ref(*args, **kwargs):
        raise error

    return actor_ref


@pytest.mark.parametrize(
    "error",
    [
        ActorNotExist("Actor b'vllm-transfer-actor-2' does not exist"),
        ConnectionRefusedError("refused"),
    ],
)
@pytest.mark.asyncio
async def test_snapshot_lease_of_removed_replica_is_skipped(monkeypatch, error):
    live = SimpleNamespace(release_blocks_v1=AsyncMock())

    async def actor_ref(address, uid):
        if address == "c":
            raise error
        return live

    monkeypatch.setattr(xo, "actor_ref", actor_ref)
    actor = SimpleNamespace(_world_addresses=["a", "b", "c"])

    await TransferActor.release_remote_blocks_v1(actor, "lease", {1: {1: 0}, 2: {2: 0}})
    # The live owner still gets its lease back.
    live.release_blocks_v1.assert_awaited_once_with("lease")


@pytest.mark.parametrize(
    "error", [ConnectionResetError("reset"), ServerClosed("closed"), TimeoutError()]
)
@pytest.mark.asyncio
async def test_ambiguous_release_error_is_retried(monkeypatch, error):
    # The first release may never have reached the live owner.
    remote = SimpleNamespace(release_blocks_v1=AsyncMock(side_effect=[error, None]))
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    actor = SimpleNamespace(_world_addresses=["a", "b", "c"])

    await TransferActor.release_remote_blocks_v1(actor, "lease", {2: {1: 0}})
    assert remote.release_blocks_v1.await_count == 2


@pytest.mark.asyncio
async def test_release_is_retained_until_the_peer_recovers(monkeypatch):
    owner, _ = _owner(monkeypatch)
    owner._snapshot_store.release = owner._snapshot_store.leases.pop
    assert owner.reserve_blocks_v1("1:lease", [5], SCHEMA)
    owner.fence_peer_leases_v1(30, "drain")
    # Every immediate attempt and the first background one are reset before
    # they reach the live owner.
    failures = xavier_utils.PEER_RELEASE_ATTEMPTS + 1

    async def release_blocks_v1(lease):
        nonlocal failures
        if failures:
            failures -= 1
            raise ConnectionResetError("reset")
        owner.release_blocks_v1(lease)

    remote = SimpleNamespace(release_blocks_v1=release_blocks_v1)
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    consumer = SimpleNamespace(_rank=1, _world_addresses=["a", "b", "c"])

    # The request path is not failed; the release continues in the background.
    await TransferActor.release_remote_blocks_v1(consumer, "1:lease", {2: {5: 0}})
    assert owner.fence_peer_leases_v1(30, "drain") == 1
    await asyncio.wait_for(
        asyncio.gather(*consumer._retained_peer_releases_v1.values()), 5
    )
    assert owner.fence_peer_leases_v1(30, "drain") == 0
    assert not consumer._retained_peer_releases_v1


@pytest.mark.asyncio
async def test_rollback_of_a_lost_reservation_reply_is_retained(monkeypatch):
    owner, _ = _owner(monkeypatch)
    owner._snapshot_store.release = owner._snapshot_store.leases.pop
    owner.fence_peer_leases_v1(30, "drain")
    owner.fence_peer_leases_v1(0, "drain")
    # Every immediate rollback attempt and the first background one are
    # reset before they reach the live owner.
    failures = xavier_utils.PEER_RELEASE_ATTEMPTS + 1

    async def reserve_blocks_v1(lease, keys, schema):
        assert owner.reserve_blocks_v1(lease, keys, schema)
        raise ConnectionResetError("reply lost")

    async def release_blocks_v1(lease):
        nonlocal failures
        if failures:
            failures -= 1
            raise ConnectionResetError("reset")
        owner.release_blocks_v1(lease)

    remote = SimpleNamespace(
        reserve_blocks_v1=reserve_blocks_v1, release_blocks_v1=release_blocks_v1
    )
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    consumer = TransferActor.__new__(TransferActor)
    consumer._rank = 1
    consumer._world_addresses = ["a", "b", "c"]
    consumer._kv_schema_v1 = SCHEMA
    consumer._snapshot_store = None

    # The consumer recomputes locally, but the owner accepted the lease.
    assert not await consumer.reserve_remote_blocks_v1("1:lease", {2: {5: 0}})
    assert owner.fence_peer_leases_v1(30, "drain") == 1
    await asyncio.wait_for(
        asyncio.gather(*consumer._retained_peer_releases_v1.values()), 5
    )
    assert owner.fence_peer_leases_v1(30, "drain") == 0


@pytest.mark.asyncio
async def test_rollback_during_prefetch_cancels_the_pending_pin(monkeypatch):
    owner, _ = _owner(monkeypatch)
    owner._snapshot_store.release = lambda lease: owner._snapshot_store.leases.pop(
        lease, None
    )
    owner._snapshot_tracker_v1 = None
    prefetching, resume = asyncio.Event(), asyncio.Event()

    async def prefetch(keys):
        prefetching.set()
        await resume.wait()
        return True

    owner._snapshot_store.prefetch = prefetch

    async def prefetch_and_reserve_blocks_v1(lease, keys, schema):
        owner_call = asyncio.ensure_future(
            owner.prefetch_and_reserve_blocks_v1(lease, keys, schema)
        )
        pending_calls.append(owner_call)
        await prefetching.wait()
        # The caller's channel closes while the owner is still prefetching.
        raise ServerClosed("closed")

    pending_calls = []
    remote = SimpleNamespace(
        prefetch_and_reserve_blocks_v1=prefetch_and_reserve_blocks_v1,
        release_blocks_v1=AsyncMock(side_effect=owner.release_blocks_v1),
    )
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    consumer = TransferActor.__new__(TransferActor)
    consumer._rank = 1
    consumer._world_addresses = ["a", "b", "c"]
    consumer._kv_schema_v1 = SCHEMA
    consumer._snapshot_store = None
    consumer._cache_backend = {"name": "lmcache"}

    # The rollback returns before the owner's prefetch finishes.
    assert not await consumer.reserve_remote_blocks_v1("1:lease", {2: {5: 0}})
    remote.release_blocks_v1.assert_awaited_once_with("1:lease")

    resume.set()
    assert await pending_calls[0] is False
    assert owner.fence_peer_leases_v1(30, "drain") == 0
    assert not owner._pending_reservations_v1


@pytest.mark.asyncio
async def test_consumer_rank_cleanup_cancels_only_its_pending_reservations(monkeypatch):
    owner, _ = _owner(monkeypatch)
    store = owner._snapshot_store = KVSnapshotStore(4)
    store.stage("row", [5], torch.ones(1, 2, dtype=torch.uint8))
    assert store.publish([5], {"row"}) == [5]
    prefetching = [asyncio.Event(), asyncio.Event()]
    resume = asyncio.Event()

    async def prefetch(keys):
        next(event for event in prefetching if not event.is_set()).set()
        await resume.wait()
        return await KVSnapshotStore.prefetch(store, keys)

    monkeypatch.setattr(store, "prefetch", prefetch)
    assert owner.reserve_blocks_v1("1:held", [5], SCHEMA)
    abandoned = asyncio.create_task(
        owner.prefetch_and_reserve_blocks_v1("1:pending", [5], SCHEMA)
    )
    other = asyncio.create_task(
        owner.prefetch_and_reserve_blocks_v1("3:pending", [5], SCHEMA)
    )
    try:
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in prefetching)), 5
        )
        owner.release_consumer_leases_v1(1)
        assert not store.leases
    finally:
        resume.set()
        results = await asyncio.gather(abandoned, other)

    assert results == [False, True]
    assert set(store.leases) == {"3:pending"}
    owner.release_consumer_leases_v1(3)
    assert owner.fence_peer_leases_v1(30, "drain") == 0


@pytest.mark.asyncio
async def test_retained_release_gives_up_on_a_removed_peer(monkeypatch):
    calls = []

    async def release():
        calls.append(len(calls))
        raise ConnectionResetError() if len(calls) == 1 else ActorNotExist("gone")

    actor = SimpleNamespace()
    xavier_utils.retain_peer_release(actor, "key", release)
    await asyncio.wait_for(actor._retained_peer_releases_v1["key"], 5)
    assert calls == [0, 1]


@pytest.mark.asyncio
async def test_snapshot_lease_release_reports_other_errors(monkeypatch):
    remote = SimpleNamespace(release_blocks_v1=AsyncMock(side_effect=ValueError("x")))
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    actor = SimpleNamespace(_world_addresses=["a", "b", "c"])

    with pytest.raises(ValueError):
        await TransferActor.release_remote_blocks_v1(actor, "lease", {2: {1: 0}})


@pytest.mark.asyncio
async def test_direct_lease_of_removed_replica_is_skipped(monkeypatch):
    actor = SimpleNamespace(
        _world_addresses=["a", "b", "c"], default_uid=lambda: "transfer"
    )
    monkeypatch.setattr(xo, "actor_ref", _owner_gone(ActorNotExist("gone")))
    await GPUTransferMixin.release_remote_direct_gpu_v1(actor, 2, "ticket")

    remote = SimpleNamespace(
        release_direct_gpu_v1=AsyncMock(side_effect=[ConnectionResetError(), None])
    )
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=remote))
    await GPUTransferMixin.release_remote_direct_gpu_v1(actor, 2, "ticket")
    assert remote.release_direct_gpu_v1.await_count == 2

    monkeypatch.setattr(xo, "actor_ref", _owner_gone(ValueError("x")))
    with pytest.raises(ValueError):
        await GPUTransferMixin.release_remote_direct_gpu_v1(actor, 2, "ticket")


def test_failed_lease_release_does_not_reach_the_scheduler(connector, connector_module):
    load = connector_module.XavierLoadRequest("r", {2: {1: 0}}, lease="lease")
    connector._leased_requests["r"] = load
    connector._release_load_request = AsyncMock(side_effect=RuntimeError("boom"))

    assert connector.request_finished(SimpleNamespace(request_id="r"), []) == (
        False,
        None,
    )
    connector._release_load_request.assert_awaited_once_with(load)
    assert not connector._leased_requests


def test_failed_direct_release_does_not_reach_the_scheduler(connector):
    transfer = SimpleNamespace(
        release_remote_direct_gpu_v1=AsyncMock(side_effect=ConnectionResetError())
    )
    connector._get_transfer_ref = AsyncMock(return_value=transfer)

    connector._release_direct_quietly(2, "ticket")
    transfer.release_remote_direct_gpu_v1.assert_awaited_once_with(2, "ticket")


SCHEMA = (16, {"row": ((2,), torch.uint8)}, "auto")


def _owner(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        "xinference.model.llm.xavier.peer_fence.time.monotonic", lambda: clock[0]
    )
    actor = TransferActor.__new__(TransferActor)
    actor._rank = 2
    actor._kv_schema_v1 = SCHEMA
    actor._snapshot_store = SimpleNamespace(
        leases={},
        reserve=Mock(
            side_effect=lambda lease, keys: actor._snapshot_store.leases.setdefault(
                lease, set(keys)
            )
            is not None
        ),
        prefetch=AsyncMock(return_value=True),
        take_evicted=Mock(return_value=[]),
    )
    return actor, clock


@pytest.mark.asyncio
async def test_fenced_replica_refuses_new_peer_leases(monkeypatch):
    actor, clock = _owner(monkeypatch)
    assert actor.reserve_blocks_v1("1:held", [5], SCHEMA)
    actor._snapshot_store.leases["_prefetch:1"] = {6}  # Not a peer lease.

    assert actor.fence_peer_leases_v1(30, "drain") == 1
    assert not actor.reserve_blocks_v1("1:new", [5], SCHEMA)
    assert not await actor.prefetch_and_reserve_blocks_v1("3:new", [5], SCHEMA)
    # The replica's own requests are not peer leases.
    assert actor.reserve_blocks_v1("2:own", [5], SCHEMA)
    assert actor.fence_peer_leases_v1(30) == 1

    actor._snapshot_store.leases.pop("1:held")
    assert actor.fence_peer_leases_v1(30) == 0

    clock[0] += 31  # An unrenewed fence expires.
    assert actor.reserve_blocks_v1("1:later", [5], SCHEMA)
    actor.fence_peer_leases_v1(30, "drain")
    actor.fence_peer_leases_v1(0, "drain")  # A cancelled drain lifts it at once.
    assert await actor.prefetch_and_reserve_blocks_v1("3:later", [5], SCHEMA)


def test_only_the_owning_drain_lifts_a_fence(monkeypatch):
    actor, _ = _owner(monkeypatch)
    actor.fence_peer_leases_v1(30, "old")
    actor.fence_peer_leases_v1(30, "new")  # A later drain takes the fence over.

    actor.fence_peer_leases_v1(0, "old")  # A late unlock of the earlier drain.
    actor.fence_peer_leases_v1(0)  # A capability probe.
    assert not actor.reserve_blocks_v1("1:new", [5], SCHEMA)

    actor.fence_peer_leases_v1(0, "new")
    assert actor.reserve_blocks_v1("1:new", [5], SCHEMA)


class _BlockedCopy:
    """A GPU runtime whose copy blocks in transport until released."""

    def __init__(self, result):
        self.result = result
        self.started = asyncio.Event()
        self.finish = asyncio.Event()
        self.calls = 0
        self.ready = True
        self.num_shards = 2

    async def copy(self, *args):
        self.calls += 1
        self.started.set()
        await self.finish.wait()
        return self.result

    async def run(self, fn, *args):
        return await fn(*args)

    send_direct = send = copy


@pytest.mark.asyncio
async def test_fence_waits_for_a_resident_prefix_send(monkeypatch):
    actor, _ = _owner(monkeypatch)
    actor._gpu_transfer = runtime = _BlockedCopy(True)

    send = asyncio.create_task(
        actor.send_direct_gpu_v1("1:ticket", [], "remote", 1 << 20)
    )
    await asyncio.wait_for(runtime.started.wait(), 5)
    # A copy that started before the fence keeps the target busy.
    assert actor.fence_peer_leases_v1(30, "drain") == 1
    # No new copy starts while fenced; the receiver recomputes.
    assert await actor.send_direct_gpu_v1("1:other", [], "remote", 1 << 20) is False
    assert runtime.calls == 1

    runtime.finish.set()
    assert await send is True
    assert actor.fence_peer_leases_v1(30, "drain") == 0


@pytest.mark.asyncio
async def test_fence_waits_for_a_tp_live_shard_send(monkeypatch):
    actor, _ = _owner(monkeypatch)
    actor._shard_gpu_transfer = runtime = _BlockedCopy([[1], [1]])

    send = asyncio.create_task(actor.send_gpu_shards_v1([[1], [1]], {}, 0, SCHEMA))
    await asyncio.wait_for(runtime.started.wait(), 5)
    assert actor.fence_peer_leases_v1(30, "drain") == 1
    # Fenced: no rows, so the peer loads them from elsewhere.
    assert await actor.send_gpu_shards_v1([[1], [1]], {}, 0, SCHEMA) == [[], []]
    assert runtime.calls == 1

    runtime.finish.set()
    assert await send == [[1], [1]]
    assert actor.fence_peer_leases_v1(30, "drain") == 0
    actor.fence_peer_leases_v1(0, "drain")
    runtime.finish.set()
    assert await actor.send_gpu_shards_v1([[1], [1]], {}, 0, SCHEMA) == [[1], [1]]
    assert issubclass(TransferActor, ShardGPUTransferMixin)


@pytest.mark.asyncio
async def test_replica_without_transfer_actor_has_no_peer_leases():
    assert await ModelActor.fence_peer_cache_leases(SimpleNamespace(), 30) == 0
    transfer = SimpleNamespace(fence_peer_leases_v1=AsyncMock(return_value=3))
    actor = SimpleNamespace(_transfer_ref=transfer)
    assert await ModelActor.fence_peer_cache_leases(actor, 30) == 3
    transfer.fence_peer_leases_v1.assert_awaited_once_with(30, None)


def test_scheduled_load_lease_is_released_only_by_the_worker(
    connector, connector_module
):
    load = connector_module.XavierLoadRequest("r", {2: {1: 0}}, lease="1:lease")
    connector._requests_need_load["r"] = load
    connector._leased_requests["r"] = load
    connector._release_load_request = AsyncMock()

    meta = connector_module.XavierConnectorMetadata()
    connector._build_load_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r")],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        ),
        meta,
    )
    assert meta.load_requests == [load]
    assert not connector._leased_requests

    # The worker released the lease after the read. Finishing the request,
    # possibly after the owner was removed, must not release it again.
    connector.request_finished(SimpleNamespace(request_id="r"), [])
    connector._release_load_request.assert_not_awaited()


def test_unscheduled_lease_is_released_when_the_request_finishes(
    connector, connector_module
):
    load = connector_module.XavierLoadRequest("r", {2: {1: 0}}, lease="1:lease")
    connector._requests_need_load["r"] = load
    connector._leased_requests["r"] = load
    connector._release_load_request = AsyncMock()

    connector.request_finished(SimpleNamespace(request_id="r"), [])
    connector._release_load_request.assert_awaited_once_with(load)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "addresses,reserved,local",
    [
        (["host:1", "host:2"], True, True),
        (["host:1", "other:2"], True, False),
        (["host:1", None], True, False),
        (["host:1"], False, False),
    ],
)
async def test_snapshot_reservation_checks_all_sources(addresses, reserved, local):
    actor = SimpleNamespace(
        _rank_address="host:3",
        _world_addresses=addresses,
        reserve_remote_blocks_v1=AsyncMock(return_value=reserved),
    )
    transfers = {0: {1: 0}, 1: {2: 1}}
    assert await TransferActor.reserve_snapshot_load_v1(actor, "lease", transfers) == (
        reserved,
        local,
    )
    actor.reserve_remote_blocks_v1.assert_awaited_once_with("lease", transfers)
