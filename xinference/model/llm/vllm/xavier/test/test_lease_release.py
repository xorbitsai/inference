# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
import xoscar as xo
from xoscar.errors import ActorNotExist, ServerClosed

from ......core.model import ModelActor
from ....xavier.backends.torch.gpu_transfer import GPUTransferMixin
from ..transfer import TransferActor


def _owner_gone(error):
    async def actor_ref(*args, **kwargs):
        raise error

    return actor_ref


@pytest.mark.parametrize(
    "error",
    [
        ActorNotExist("Actor b'vllm-transfer-actor-2' does not exist"),
        ServerClosed("closed"),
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


SCHEMA = (16, {"row": ((2,), torch.uint8)}, "auto")


def _owner(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        "xinference.model.llm.vllm.xavier.transfer.time.monotonic", lambda: clock[0]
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

    assert actor.fence_peer_leases_v1(30) == 1
    assert not actor.reserve_blocks_v1("1:new", [5], SCHEMA)
    assert not await actor.prefetch_and_reserve_blocks_v1("3:new", [5], SCHEMA)
    # The replica's own requests are not peer leases.
    assert actor.reserve_blocks_v1("2:own", [5], SCHEMA)
    assert actor.fence_peer_leases_v1(30) == 1

    actor._snapshot_store.leases.pop("1:held")
    assert actor.fence_peer_leases_v1(30) == 0

    clock[0] += 31  # An unrenewed fence expires.
    assert actor.reserve_blocks_v1("1:later", [5], SCHEMA)
    actor.fence_peer_leases_v1(30)
    actor.fence_peer_leases_v1(0)  # A cancelled drain lifts it at once.
    assert await actor.prefetch_and_reserve_blocks_v1("3:later", [5], SCHEMA)


@pytest.mark.asyncio
async def test_replica_without_transfer_actor_has_no_peer_leases():
    assert await ModelActor.fence_peer_cache_leases(SimpleNamespace(), 30) == 0
    transfer = SimpleNamespace(fence_peer_leases_v1=AsyncMock(return_value=3))
    actor = SimpleNamespace(_transfer_ref=transfer)
    assert await ModelActor.fence_peer_cache_leases(actor, 30) == 3
    transfer.fence_peer_leases_v1.assert_awaited_once_with(30)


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
