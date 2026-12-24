# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Measure a local Xavier TRT-LLM to vLLM page handoff on two reserved GPUs."""

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from contextlib import AsyncExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

LO_TX = Path("/sys/class/net/lo/statistics/tx_bytes")


def loopback_tx() -> int | None:
    try:
        return int(LO_TX.read_text())
    except (OSError, ValueError):
        return None


async def measure_receive(receiver, room: int, slots: list[int]) -> dict:
    before = loopback_tx()
    start = time.perf_counter_ns()
    invalid = await receiver.receive(room, slots, 0)
    elapsed = time.perf_counter_ns() - start
    after = loopback_tx()
    if invalid != set():
        raise RuntimeError(f"Invalid pages in room {room}: {invalid}")
    delta = None
    if before is not None and after is not None and after >= before:
        delta = after - before
    return dict(receive_ms=elapsed / 1e6, loopback_tx_bytes=delta)


def check_pages(source, target, src: list[int], dst: list[int]) -> None:
    import torch

    unused = sorted(set(range(len(next(iter(target.values()))))) - set(dst))
    for key, view in source.items():
        # Compare raw bits so that NaNs and signed zeros are unambiguous.
        expected = view[src].view(torch.int16).cpu()
        actual = target[key][dst].view(torch.int16).cpu()
        if not torch.equal(actual, expected):
            raise RuntimeError(f"Page mismatch in {key}")
        if target[key][unused].view(torch.int16).count_nonzero().item():
            raise RuntimeError(f"Unexpected write outside destination pages in {key}")


def summarize(samples: list[dict], payload: int, stats: dict) -> dict:
    # Directory counters include the one verified warmup.
    count = len(samples) + 1
    if (
        stats["completed_requests"] != count
        or stats["gpu_bytes"] != payload * count
        or stats["host_bytes"]
        or stats["active_handoffs"]
    ):
        raise RuntimeError(f"Incomplete or unexpected Xavier handoff: {stats}")
    deltas = [s["loopback_tx_bytes"] for s in samples]
    return dict(
        kv_bytes_per_receive=payload,
        receive_ms_p50=statistics.median(s["receive_ms"] for s in samples),
        loopback_tx_over_kv=(
            None if None in deltas else sum(deltas) / (len(samples) * payload)
        ),
        samples=samples,
    )


async def exercise(pages: int, repeats: int) -> dict:
    import torch
    import xoscar as xo
    from torch.multiprocessing.reductions import reduce_tensor
    from xoscar.backends.allocate_strategy import ProcessIndex

    from xinference.model.llm.sglang.xavier.directory import XavierPDDirectory
    from xinference.model.llm.trt_llm.cross_engine import (
        TRTCrossEngineGPUActor,
        canonical_trt_views,
    )
    from xinference.model.llm.trt_llm.gpu import export_pool
    from xinference.model.llm.xavier.backends.torch.pd import (
        CrossEngineGPUActor,
        canonical_vllm_views,
    )
    from xinference.model.llm.xavier.contract import KVCacheContract
    from xinference.model.llm.xavier.pd_contract import prompt_digest
    from xinference.model.llm.xavier.transport import gpu_pool_options

    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose exactly two reserved GPUs with CUDA_VISIBLE_DEVICES")
    options = gpu_pool_options("127.0.0.1", os.environ)
    if os.environ.get("UCX_NET_DEVICES") != "lo":
        raise ValueError("This local probe requires UCX_NET_DEVICES=lo")
    versions = {"torch": torch.__version__, "cuda": torch.version.cuda}
    for package in ("xoscar", "nixl", "nixl-cu12", "nixl-cu13"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 32, 8, 128, 64, "bfloat16"
    )
    # Eight MiB per BF16 page across 32 layers. Keep spare slots as sentinels.
    capacity = 16
    width = contract.num_kv_heads * contract.block_size * contract.head_dim
    cache = torch.randint(
        -32768,
        32768,
        (capacity, contract.num_layers, 2, width),
        generator=torch.Generator(device="cuda:0").manual_seed(42),
        device="cuda:0",
        dtype=torch.int16,
    ).view(torch.bfloat16)
    native = {
        f"model.layers.{layer}.self_attn.attn": torch.zeros(
            capacity,
            contract.block_size,
            contract.num_kv_heads,
            2 * contract.head_dim,
            device="cuda:1",
            dtype=torch.bfloat16,
        ).transpose(1, 2)
        for layer in range(contract.num_layers)
    }
    source = canonical_trt_views(cache, contract)
    target = canonical_vllm_views(native, capacity, contract)
    for device in (0, 1):
        torch.cuda.synchronize(device)
    async with AsyncExitStack() as stack:
        pool = await xo.create_actor_pool(
            options["external_address"],
            n_process=2,
            subprocess_start_method="spawn",
            modules=["xinference.core._trt_transfer_worker"],
        )
        await pool.start()
        stack.push_async_callback(pool.stop)
        directory = await xo.create_actor(
            XavierPDDirectory, address=pool.external_address
        )
        stack.push_async_callback(xo.destroy_actor, directory)
        await directory.configure(contract.fingerprint)

        def placement(rank: int) -> dict:
            return dict(
                address=pool.external_address,
                allocate_strategy=ProcessIndex(rank),
                uid=f"{CrossEngineGPUActor.default_uid()}-{rank}",
            )

        sender = await xo.create_actor(
            TRTCrossEngineGPUActor,
            export_pool(cache),
            0,
            contract,
            directory,
            1,
            **placement(1),
        )
        stack.push_async_callback(xo.destroy_actor, sender)
        torch.cuda.set_device(1)
        receiver = await xo.create_actor(
            CrossEngineGPUActor,
            SimpleNamespace(gpu_id=1, aux_item_lens=[]),
            contract,
            directory,
            contract.fingerprint,
            2,
            ipc_descriptors={k: reduce_tensor(v)[1] for k, v in target.items()},
            **placement(2),
        )
        stack.push_async_callback(xo.destroy_actor, receiver)
        rng = random.Random(42)
        tokens = contract.block_size * pages
        digest = prompt_digest(list(range(tokens)))
        samples = []
        for room in range(1, repeats + 2):
            src = rng.sample(range(capacity), pages)
            dst = rng.sample(range(capacity), pages)
            request = f"probe-{room}"
            for rank, role in enumerate(("prefill", "decode"), 1):
                await directory.prepare(
                    room,
                    contract.fingerprint,
                    digest,
                    role,
                    rank=rank,
                    prompt_tokens=tokens,
                )
            await sender.publish(room, request, src)
            await sender.finalize(room, 42)
            for tensor in native.values():
                tensor.zero_()
            torch.cuda.synchronize(1)
            sample = await measure_receive(receiver, room, dst)
            if await sender.poll_direct_gpu_v1() != {request}:
                raise RuntimeError(f"Missing transfer completion for {request}")
            check_pages(source, target, src, dst)
            if room > 1:
                samples.append(sample)

        payload = pages * contract.num_layers * contract.layer_nbytes
        stats, sent, received = await asyncio.gather(
            directory.get_stats(), sender.get_stats(), receiver.get_stats()
        )
        result = summarize(samples, payload, stats)
        if (
            stats["imported_tokens"] != (tokens - 1) * (repeats + 1)
            or sent["wire_bytes"] != stats["gpu_bytes"]
            or sent["useful_bytes"] != stats["gpu_bytes"]
            or received["gpu_batches"] != repeats + 1
            or sent["transfer_pid"] == received["transfer_pid"]
            or any(p["active_transfers"] or p["cpu_batches"] for p in (sent, received))
        ):
            raise RuntimeError("Unexpected transfer counters or worker placement")
    return dict(
        gpus=[torch.cuda.get_device_name(i) for i in (0, 1)],
        p2p_01_10=[torch.cuda.can_device_access_peer(i, 1 - i) for i in (0, 1)],
        ucx_tls=os.environ["UCX_TLS"],
        ucx_net_devices=os.environ["UCX_NET_DEVICES"],
        versions=versions,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, choices=(1, 8), default=8)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output.exists():
        parser.error("choose a new output file for each run")
    result = asyncio.run(exercise(args.pages, args.repeats))
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result))
