"""Opt-in CUDA IPC/NIXL probe for canonical TP/PP cross-engine fragments."""

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import xoscar as xo
from torch.multiprocessing.reductions import reduce_tensor
from xoscar.backends.allocate_strategy import ProcessIndex

from xinference.model.llm.sglang.xavier.directory import XavierPDDirectory
from xinference.model.llm.xavier.backends.torch.pd import CrossEngineGPUActor
from xinference.model.llm.xavier.contract import KVCacheContract
from xinference.model.llm.xavier.parallel import ParallelKV


async def exercise(output):
    model = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 4, 4, 8, 64, "float16"
    )
    plan = ParallelKV(2, 2)
    pool = await xo.create_actor_pool(
        "nixl://127.0.0.1:0", n_process=2, subprocess_start_method="spawn"
    )
    async with pool:
        directory = await xo.create_actor(
            XavierPDDirectory, address=pool.external_address, uid="canonical-directory"
        )
        await directory.configure(plan.namespace(model), model.to_dict())
        refs, pages = {}, {}
        for replica in (1, 2):
            for shard in range(plan.size):
                gpu = shard % 2
                local, coverage = plan.fragment(
                    model, shard, (0, 1) if shard < 2 else (2, 3)
                )
                rank = plan.replica_rank(replica, shard)
                caches = {
                    str(layer): torch.arange(
                        4 * 64 * local.num_kv_heads * local.head_dim,
                        dtype=torch.float16,
                        device=f"cuda:{gpu}",
                    ).reshape(4, 64, local.num_kv_heads, local.head_dim)
                    + shard * 10
                    + layer
                    for layer in range(local.num_layers * 2)
                }
                if replica == 2:
                    for cache in caches.values():
                        cache.zero_()
                pages[replica, shard] = caches
                torch.cuda.synchronize(gpu)
                ref = await xo.create_actor(
                    CrossEngineGPUActor,
                    SimpleNamespace(gpu_id=gpu, aux_item_lens=[]),
                    local,
                    directory,
                    plan.namespace(model),
                    rank,
                    ipc_descriptors={
                        name: reduce_tensor(cache)[1] for name, cache in caches.items()
                    },
                    allocate_strategy=ProcessIndex(replica),
                    address=pool.external_address,
                    uid=f"{CrossEngineGPUActor.default_uid()}-{rank}",
                )
                refs[replica, shard] = ref
                await directory.register_parallel_peer(
                    replica, shard, (2, 2), coverage, ref.address
                )
        room = 123456789
        for replica, role in ((1, "prefill"), (2, "decode")):
            await directory.prepare_parallel(
                room,
                plan.namespace(model),
                "same-prompt",
                role,
                replica,
                (2, 2),
                prompt_tokens=65,
            )
        for shard in range(plan.size):
            fragment = plan.room(room, shard)
            await refs[1, shard].register_prefill(
                fragment, f"request-{shard}", [0, 1], 42, 65
            )
        for shard in range(plan.size):
            invalid = await refs[2, shard].receive(plan.room(room, shard), [2], 0)
            assert not invalid
            for layer, target in pages[2, shard].items():
                assert torch.equal(pages[1, shard][layer][0], target[2])
            if shard < plan.size - 1:
                assert not await directory.parallel_control("check", room, (2, 2))
        assert await directory.parallel_control("check", room, (2, 2))
        stats = await directory.get_stats()
        assert (
            stats["completed_requests"] == 1 and stats["imported_tokens"] == 64
        ), stats
        result = {"tp": 2, "pp": 2, "canonical_fragments_bitwise": True, "stats": stats}
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        for ref in refs.values():
            await xo.destroy_actor(ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    asyncio.run(exercise(parser.parse_args().output))
