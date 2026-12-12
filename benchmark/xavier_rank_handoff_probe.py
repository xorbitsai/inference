"""Opt-in bitwise probe for Xavier GPU P/D, hybrid offers and TP/PP history.

Uses four logical ranks on two devices, and real CUDA IPC and NIXL copies.
This isolates transport correctness from model generation and GPU scaling.
"""

import argparse
import asyncio
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch
import xoscar as xo
from torch.multiprocessing.reductions import reduce_tensor
from xoscar.backends.allocate_strategy import ProcessIndex

from xinference.model.llm.xavier.backends.torch.gpu_transfer import GPUTransferMixin
from xinference.model.llm.xavier.backends.torch.shard_gpu_transfer import (
    ShardGPUTransferMixin,
)


class ProbeActor(xo.StatelessActor, GPUTransferMixin, ShardGPUTransferMixin):
    @classmethod
    def default_uid(cls):
        return "rank-probe"

    def __init__(self, rank):
        self._rank = rank
        self._world_addresses = {}
        self._snapshot_store = SimpleNamespace(capacity=64)
        self._kv_schema_v1 = (16, {}, "auto")

    def peers(self, peers):
        self._world_addresses.update(peers)

    async def retain_rows(self, ticket, keys):
        assert await self._shard_gpu_transfer.publish(ticket, keys, {0: [0, 1]})
        await self._shard_gpu_transfer.history_task

    async def __pre_destroy__(self):
        await self.close_gpu_caches_v1()


async def exercise(output):
    pool = await xo.create_actor_pool(
        "nixl://127.0.0.1:0", n_process=2, subprocess_start_method="spawn"
    )
    async with pool:
        refs = [
            await xo.create_actor(
                ProbeActor,
                rank,
                address=pool.external_address,
                uid=f"rank-probe-{rank}",
                allocate_strategy=ProcessIndex(rank),
            )
            for rank in (1, 2)
        ]
        for ref in refs:
            await ref.peers({1: refs[0].address, 2: refs[1].address})
        source, destination = [], []
        topology = (2, 2)
        for rank, gpu in enumerate((0, 1, 0, 1)):
            original = torch.arange(
                32, dtype=torch.int16, device=f"cuda:{gpu}"
            ).reshape(4, 8)
            original += 100 * rank
            target = torch.zeros_like(original)
            name = f"layer{rank // 2}@tp{rank}"
            source.append((name, original))
            destination.append((name, target))
            torch.cuda.synchronize(gpu)
            for ref, tensor in zip(refs, (original, target)):
                await ref.map_gpu_shard_v1(
                    rank, topology, {name: reduce_tensor(tensor)[1]}, 1 << 20, True
                )
        ticket = uuid.uuid4().hex
        await refs[0].register_direct_gpu_v1(ticket, "direct", [0, 1], [101, 102])
        assert await refs[1].claim_remote_direct_gpu_v1(1, ticket)
        for rank, (name, _) in enumerate(destination):
            invalid = await refs[1].call_gpu_shard_v1(
                rank,
                topology,
                "load_direct_gpu_v1",
                ([{1: {name: {0: 2, 1: 3}}}], [ticket]),
            )
            assert not invalid
        for (_, original), (_, target) in zip(source, destination):
            assert torch.equal(original[:2], target[2:])
        # GPU history retains source slots until its independent copy completes.
        pending = set(range(len(source)))
        for _ in range(100):
            for rank in tuple(pending):
                done = await refs[0].call_gpu_shard_v1(
                    rank, topology, "poll_direct_gpu_v1", ()
                )
                if "direct" in done:
                    pending.remove(rank)
            if not pending:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("Source ranks did not finish")
        lease = "history:" + uuid.uuid4().hex
        assert await refs[0].reserve_direct_history_v1(lease, [101, 102]) == [101, 102]
        for rank, (name, original) in enumerate(source):
            original[2:] = 0
            torch.cuda.synchronize(original.device)
            await refs[0].call_gpu_shard_v1(
                rank,
                topology,
                "load_direct_history_v1",
                ([{1: {name: {101: 2, 102: 3}}}], [lease]),
            )
            assert torch.equal(original[:2], original[2:])
        shared = uuid.uuid4().hex
        await refs[0].register_shared_prefix_v1(shared, {"layer0": [0], "layer1": [0]})
        for rank, (name, target) in enumerate(destination):
            assert await refs[1].call_gpu_shard_v1(
                rank, topology, "load_shared_prefix_v1", ({1: {name: {0: 1}}}, shared)
            )
            assert torch.equal(source[rank][1][0], target[1])
        await refs[0].revoke_shared_prefix_v1(shared)
        # Ordinary replicas retain packed rows under one replica-wide GPU
        # budget, independently of request-scoped P/D tickets above.
        expected = [tensor[:2].clone() for _, tensor in source]
        for rank in range(4):
            for ref, (name, tensor) in zip(refs, (source[rank], destination[rank])):
                await ref.register_gpu_shard_v1(
                    rank,
                    4,
                    {name: reduce_tensor(tensor)[1]},
                    [(name, (8,), torch.int16, 0, 16)],
                    16,
                    {name: 0},
                    budget=128,
                )
        # Probe the runtime directly; no production directory is needed for
        # this isolated CUDA/NIXL bitwise check.
        await refs[0].retain_rows("retained", [101, 102])
        await refs[0].revoke_live_shard_rows_v1(["retained"])
        for _, tensor in source:
            tensor.fill_(-1)
            torch.cuda.synchronize(tensor.device)
        await asyncio.gather(
            *(
                refs[1].load_gpu_shard_v1(
                    rank, "retained-read", 1, [101, 102], {0: {101: 0, 102: 1}}
                )
                for rank in range(4)
            )
        )
        for original, (_, tensor) in zip(expected, destination):
            assert torch.equal(original, tensor[:2])
        stats = await refs[0].get_gpu_shard_stats_v1()
        assert stats["history_bytes"] == stats["history_capacity_bytes"] == 128
        result = {
            "topology": {"tp": 2, "pp": 2},
            "placement": [0, 1, 0, 1],
            "direct_handoff_bitwise": True,
            "history_restore_bitwise": True,
            "shared_checkpoint_bitwise": True,
            "ordinary_retained_history_bitwise": True,
            "ordinary_retained_bytes": stats["history_bytes"],
        }
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
        for ref in refs:
            await xo.destroy_actor(ref)
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    asyncio.run(exercise(parser.parse_args().output))
