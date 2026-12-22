# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ..backends.torch.gpu_transfer import GPUTransferMixin
from ..backends.torch.parallel_gpu import GPUShardRef, ParallelGPUTransfer, _GPUShard
from ..parallel import drain_all
from ..peer_fence import active_peer_reads, peer_read, peer_reads_fenced, set_peer_fence


def runtime(topology=(2, 2)):
    owner = SimpleNamespace(
        address="nixl://127.0.0.1:1",
        _rank=1,
        _world_addresses={},
        _snapshot_store=SimpleNamespace(capacity=100),
    )
    result = ParallelGPUTransfer(owner, topology)
    for rank in range(topology[0] * topology[1]):
        device = Mock()
        device.caches = {f"layer{rank // topology[0]}@tp{rank}": object()}
        device.claim_direct.return_value = True
        device.poll_direct.return_value = set()
        result.shards[rank] = SimpleNamespace(_gpu_transfer=device)
    return result


@pytest.mark.parametrize("topology", [(2, 1), (1, 2), (2, 2), (4, 2)])
def test_ticket_covers_all_tensor_and_pipeline_ranks(topology):
    transfer = runtime(topology)
    blocks = {f"layer{stage}": [stage + 1] for stage in range(topology[1])}
    transfer.register_direct("ticket", "request", blocks, shared=True)
    for rank, endpoint in transfer.shards.items():
        name = next(iter(endpoint._gpu_transfer.caches))
        endpoint._gpu_transfer.register_direct.assert_called_once_with(
            "ticket",
            "request",
            {name: blocks[f"layer{rank // topology[0]}"]},
            None,
            shared=True,
        )


def test_no_ticket_published_until_every_rank_registers():
    transfer = runtime()
    del transfer.shards[3]
    with pytest.raises(RuntimeError, match="every TP and PP"):
        transfer.register_direct("ticket", "request", [1])
    assert all(
        not endpoint._gpu_transfer.register_direct.called
        for endpoint in transfer.shards.values()
    )


def test_registration_failure_rolls_back_only_new_ticket():
    transfer = runtime()
    transfer.shards[2]._gpu_transfer.register_direct.side_effect = ValueError(
        "bad blocks"
    )
    with pytest.raises(ValueError, match="bad blocks"):
        transfer.register_direct("ticket", "request", [1])
    for rank in (0, 1):
        transfer.shards[rank]._gpu_transfer.discard_direct.assert_called_once_with(
            "ticket"
        )
    assert not transfer.shards[3]._gpu_transfer.register_direct.called


def test_pipeline_groups_use_each_workers_layer_mapping():
    transfer = runtime()
    for rank, endpoint in transfer.shards.items():
        endpoint.layer_groups = {f"layer{rank // 2}@tp{rank}": rank // 2}
    transfer.register_grouped("ticket", "request", [[7], [13]], shared=True)
    for rank, endpoint in transfer.shards.items():
        endpoint._gpu_transfer.register_direct.assert_called_once_with(
            "ticket",
            "request",
            {f"layer{rank // 2}@tp{rank}": [7] if rank < 2 else [13]},
            None,
            shared=True,
        )


def test_failed_claim_releases_every_shard():
    transfer = runtime()
    transfer.shards[1]._gpu_transfer.claim_direct.return_value = False
    assert not transfer.claim_direct("ticket")
    for endpoint in transfer.shards.values():
        endpoint._gpu_transfer.release_direct.assert_called_once_with("ticket")


def test_history_hit_is_common_prefix_of_every_rank():
    transfer = runtime()
    for rank, endpoint in transfer.shards.items():
        endpoint._gpu_transfer.reserve_history.return_value = [11, 22, 33][
            : 3 - rank % 2
        ]
    assert transfer.reserve_history("lease", [11, 22, 33]) == [11, 22]
    transfer.shards[3]._gpu_transfer.reserve_history.return_value = []
    assert transfer.reserve_history("missing", [11, 22, 33]) == []
    for endpoint in transfer.shards.values():
        endpoint._gpu_transfer.release_history.assert_called_once_with("missing")


def test_history_lookup_is_a_miss_until_all_ranks_are_mapped():
    transfer = runtime()
    del transfer.shards[3]
    assert transfer.reserve_history("lease", [11, 22]) == []
    for endpoint in transfer.shards.values():
        endpoint._gpu_transfer.reserve_history.assert_not_called()


@pytest.mark.asyncio
async def test_gpu_shard_uses_reconnected_peer_address(monkeypatch):
    transfer = runtime()
    transfer.owner.default_uid = lambda: "transport"
    transfer.owner._world_addresses = ["old-address"]
    endpoint = _GPUShard(transfer.owner, 0, transfer.topology)
    transfer.owner._world_addresses = ["new-address"]
    actor_ref = AsyncMock()
    monkeypatch.setattr("xoscar.actor_ref", actor_ref)
    await endpoint.gpu_peer(0)
    actor_ref.assert_awaited_once_with(address="new-address", uid="transport-0")


@pytest.mark.asyncio
async def test_workers_poll_only_their_own_rank_completion():
    transfer = runtime()
    for rank in (0, 3):
        device = transfer.shards[rank]._gpu_transfer
        device.poll_direct.return_value = {"request"} if rank == 0 else set()
        endpoint = _GPUShard(transfer.owner, rank, (2, 2))
        endpoint._gpu_transfer = device
        transfer.shards[rank] = endpoint
    actor = SimpleNamespace(call_gpu_shard_v1=transfer.call)
    assert await GPUShardRef(actor, 0, (2, 2)).poll_direct_gpu_v1() == {"request"}
    transfer.shards[3]._gpu_transfer.poll_direct.assert_not_called()
    assert await GPUShardRef(actor, 3, (2, 2)).poll_direct_gpu_v1() == set()


def test_rank_reads_participate_in_replica_drain_fence():
    transfer = runtime()
    endpoint = _GPUShard(transfer.owner, 1, (2, 2))
    with peer_read(endpoint):
        assert active_peer_reads(transfer.owner) == 1
        set_peer_fence(transfer.owner, 10, "drain")
        assert peer_reads_fenced(endpoint)
    assert active_peer_reads(transfer.owner) == 0


@pytest.mark.asyncio
async def test_rank_rpc_does_not_release_other_ranks():
    transfer = runtime()
    # Use the real mixin method, so release stays local to one endpoint.
    endpoint = _GPUShard(transfer.owner, 2, (2, 2))
    endpoint._gpu_transfer = transfer.shards[2]._gpu_transfer
    transfer.shards[2] = endpoint
    await transfer.call(2, (2, 2), "release_direct_gpu_v1", ("ticket",))
    endpoint._gpu_transfer.release_direct.assert_called_once_with("ticket")
    for rank in (0, 1, 3):
        assert not transfer.shards[rank]._gpu_transfer.release_direct.called
    for topology in ((4, 1), (1, 4)):
        with pytest.raises(ValueError, match="Incompatible"):
            await transfer.call(2, topology, "release_direct_gpu_v1", ("ticket",))


@pytest.mark.asyncio
async def test_cancelled_revoke_waits_for_all_device_reads():
    blocked, drained = asyncio.Event(), asyncio.Event()

    async def read():
        await blocked.wait()
        drained.set()

    task = asyncio.create_task(drain_all([read()]))
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    blocked.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert drained.is_set()


def test_worker_proxy_has_no_scheduler_broadcast_operations():
    proxy = GPUShardRef(object(), 1, (2, 2))
    for operation in (
        "register_direct_gpu_v1",
        "release_remote_direct_gpu_v1",
        "__reduce__",
    ):
        # Dunder methods come from object; explicitly test the allowlist adapter.
        with pytest.raises(AttributeError):
            proxy.__getattr__(operation)


@pytest.mark.asyncio
async def test_first_lazy_rank_load_does_not_wait_for_siblings(monkeypatch):
    owner = runtime().owner
    mapped = []

    def map_caches(endpoint, descriptors, budget, direct):
        mapped.append((endpoint._snapshot_store.capacity, budget))
        endpoint._gpu_transfer = SimpleNamespace(
            run=AsyncMock(return_value={7}), load_direct=Mock()
        )

    monkeypatch.setattr(_GPUShard, "map_gpu_caches_v1", map_caches)
    GPUTransferMixin.map_gpu_shard_v1(owner, 0, (2, 2), {"layer": object()}, 1024, True)
    assert mapped == [(100, 256)]  # Block count stays full; byte budget is split.
    actor = SimpleNamespace(call_gpu_shard_v1=owner._gpu_transfer.call)
    assert await GPUShardRef(actor, 0, (2, 2)).load_direct_gpu_v1([{}], ["ticket"]) == {
        7
    }
    with pytest.raises(ValueError, match="topology"):
        GPUTransferMixin.map_gpu_shard_v1(owner, 1, (4, 1), {}, 1024, True)
