# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Exercise TP2 x PP2 KV handoff on two physical GPUs.

Run with CUDA_VISIBLE_DEVICES=0,1 python -m benchmark.kv_reload_tp_pp on
Linux with vLLM 0.34. Four independent processes per generation run attention
on devices [0,1,0,1]. Each stage reduces TP outputs over NCCL. The two
stages share devices, so PP transfers use Gloo on the host. This exercises
KV IPC and ownership without needing the native four-GPU launcher.
"""

import fcntl
import json
import multiprocessing
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from xinference.model.llm.vllm.kv_handoff import (
    KVPool,
    LivePartition,
    generation,
    read_slot,
    write_record,
    writer_lease,
)

SHAPE = (17, 2, 16, 64)
RANKS = range(4)
PREFIX = b"p" * 32


def rank_worker(path, rank, conn):
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    from torch.nn.functional import scaled_dot_product_attention

    from xinference.model.llm.xavier.backends.torch.cuda_ipc import (
        close_imports,
        import_caches,
    )

    stage, device = divmod(rank, 2)
    root = path.parent
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo",
        init_method=(path / "rendezvous").as_uri(),
        rank=rank,
        world_size=len(RANKS),
        timeout=timedelta(seconds=60),
    )
    # A single NCCL communicator must never contain a device twice.
    for ranks in ([0, 1], [2, 3]):
        group = dist.new_group(ranks, backend="nccl", timeout=timedelta(seconds=60))
        if rank in ranks:
            tp = group
    with writer_lease(root, read_slot(path), rank), (root / f"{rank}.ipc").open(
        "rb"
    ) as lease:
        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        size = int.from_bytes(lease.read(8), "little")
        descriptor = dict(
            handle=lease.read(),
            shape=SHAPE,
            offset=0,
            dtype="float16",
            allocation_bytes=size,
        )
        views, opened = import_caches({"kv": descriptor}, device)
        cache = views.pop("kv")
        try:
            write_record(
                path / f"{rank}.ready",
                dict(
                    rank=[stage, device, rank],
                    device=str(torch.cuda.get_device_properties(device).uuid),
                    layers=[f"layers.{stage}"],
                    layout=[list(cache.shape), list(cache.stride()), str(cache.dtype)],
                ),
            )
            conn.send(True)
            while True:
                command = conn.recv()
                if command is None:
                    break
                block, seed = command
                if seed is not None:
                    torch.manual_seed(seed + rank)
                    cache[block].normal_()
                query = torch.ones(SHAPE[-1], dtype=torch.float32)
                if stage:
                    dist.recv(query, src=rank - 2)
                q = query.to(cache).reshape(1, 1, 1, -1)
                out = (
                    scaled_dot_product_attention(
                        q, cache[block, 0][None, None], cache[block, 1][None, None]
                    )
                    .float()
                    .flatten()
                )
                dist.all_reduce(out, group=tp)
                result = out.cpu()
                if not stage:
                    dist.send(result, dst=rank + 2)
                conn.send(result.tolist())
        finally:
            torch.cuda.synchronize(device)
            del cache
            close_imports(opened)
            dist.destroy_process_group()


def receive(conn):
    if not conn.poll(120):
        raise TimeoutError("Rank did not respond")
    return conn.recv()


@contextmanager
def workers(path):
    ctx = multiprocessing.get_context("spawn")
    processes, clients = [], []
    try:
        for rank in RANKS:
            local, remote = ctx.Pipe()
            p = ctx.Process(target=rank_worker, args=(path, rank, remote))
            p.start()
            remote.close()
            processes.append(p)
            clients.append(local)
        assert all([receive(c) for c in clients])
        yield clients
    finally:
        for conn in clients:
            try:
                conn.send(None)
            except (EOFError, OSError):
                pass
            conn.close()
        for p in processes:
            p.join(20)
            if p.is_alive():
                p.terminate()
                p.join()
        assert all(p.exitcode == 0 for p in processes)


def run_pipeline(*batches):
    for clients, block, seed in batches:
        for conn in clients:
            conn.send((block, seed))
    outputs = []
    for clients, _, _ in batches:
        a, b, c, d = [receive(conn) for conn in clients]
        assert a == b and c == d and a != c
        outputs.append((a, c))
    return outputs


def exercise(root):
    from vllm.v1.core.block_pool import BlockPool

    geometry = dict(tp=2, pp=2, blocks=SHAPE[0], block_size=SHAPE[2])

    def partition(source=None):
        path = generation(root, {}, source)
        write_record(path / "ready.json", dict(geometry=geometry, minimum=3))
        return LivePartition(path, BlockPool(SHAPE[0], True, SHAPE[2]), geometry, 3)

    old = partition()
    new = partition(old.path.name)
    with ExitStack() as live:
        serving = live.enter_context(workers(old.path))
        prefix = old.pool.get_new_blocks(1)[0]
        expected = run_pipeline((serving, prefix.block_id, 10))
        old.pool._insert_block_hash(PREFIX + bytes(4), prefix, num_tokens=SHAPE[2])
        old.pool.free_blocks([prefix])
        with workers(new.path) as replacement:
            for rank in RANKS:
                record = new.path / f"{rank}.ready"
                layout = json.loads(record.read_text())
                write_record(record, dict(layout, rank=[0, 0, 4]))
                try:
                    old.lend(new.path.name)
                except ValueError as exc:
                    assert f"rank {rank}" in str(exc)
                else:
                    raise AssertionError("Accepted a changed TP/PP rank")
                write_record(record, layout)
            grant = old.lend(new.path.name)
            assert new.accept(grant) == 1
            hit = new.pool.get_cached_block(PREFIX, [0])[0]
            assert hit.block_id == prefix.block_id
            assert run_pipeline((replacement, hit.block_id, None)) == expected
            old_id = old.pool.get_new_blocks(1)[0].block_id
            new_id = new.pool.get_new_blocks(1)[0].block_id
            assert len({old_id, new_id, hit.block_id}) == 3
            a, b = run_pipeline((serving, old_id, 20), (replacement, new_id, 30))
            assert a != b and [a, b] == run_pipeline(
                (serving, old_id, None), (replacement, new_id, None)
            )
            assert run_pipeline((serving, prefix.block_id, None)) == expected
            try:
                new.reclaim()
            except BlockingIOError:
                pass
            else:
                raise AssertionError("Reclaimed while the old workers held leases")
        assert old.reclaim(new.path.name) == new.path.name
        assert run_pipeline((serving, prefix.block_id, None)) == expected
        old.pool.free_blocks([old.pool.blocks[old_id]])
        successor = partition(old.path.name)
        with workers(successor.path) as active:
            assert successor.accept(old.lend(successor.path.name)) == 1
            old.publish_retired_prefixes()
            assert run_pipeline((active, prefix.block_id, None)) == expected
            live.close()
            assert successor.reclaim() == old.path.name
            assert successor.pool.get_num_free_blocks() == SHAPE[0] - 1
            assert (
                successor.pool.get_cached_block(PREFIX, [0])[0].block_id
                == prefix.block_id
            )
            assert run_pipeline((active, prefix.block_id, None)) == expected
    print(
        json.dumps(
            dict(
                geometry=geometry,
                devices=[r % 2 for r in RANKS],
                tp_backend="nccl",
                pp_backend="gloo",
                rank_changes_rejected=4,
                shared_prefix=True,
                disjoint_writes=True,
                rollback=True,
                reclaimed=True,
            )
        )
    )


def main():
    import math

    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory)
        for stage in range(2):
            pool = KVPool(root / str(stage), 2)
            stack.callback(pool.close)
            pool._allocate([math.prod(SHAPE) * 2] * 2)
            for device in range(2):
                (root / f"{stage*2+device}.ipc").hardlink_to(
                    root / str(stage) / f"{device}.ipc"
                )
        exercise(root)


if __name__ == "__main__":
    main()
