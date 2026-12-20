# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Private, single-writer KV storage for sequential vLLM generations.

The stable model actor owns the allocations. A generation gets its own private
directory under the weight daemon's directory. Only its direct successor can
consume its closed rank records and scheduler index.
"""
import ctypes
import json
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, Optional

PROTOCOL = 1
MODULE = "xinference.model.llm.vllm.kv_handoff_engine"


def configure(config: Dict[str, Any], version: str) -> None:
    if sys.platform != "linux" or version.split("+")[0] != "0.34.0":
        raise ValueError("KV handoff requires Linux and vLLM 0.34.0")
    size = config.get("kv_cache_memory_bytes")
    if type(size) is not int or size <= 0 or size % 1024:
        raise ValueError(
            "KV handoff needs positive kv_cache_memory_bytes aligned to 1024 bytes"
        )
    for key, required in dict(
        enable_prefix_caching=True,
        enable_extensible_kv_cache=False,
        enforce_eager=True,
        async_scheduling=False,
        prefix_caching_hash_algo="sha256",
        distributed_executor_backend="mp",
    ).items():
        if config.setdefault(key, required) != required:
            raise ValueError(f"KV handoff requires {key}={required}")
    for key in (
        "worker_cls",
        "scheduler_cls",
        "worker_extension_cls",
        "kv_transfer_config",
        "kv_offloading_size",
        "speculative_config",
        "enable_sleep_mode",
        "enable_lora",
        "compilation_config",
        "kv_cache_dtype_skip_layers",
        "calculate_kv_scales",
        "device_ids",
    ):
        if config.get(key):
            raise ValueError(f"KV handoff is incompatible with {key}")
    if config.get("kv_cache_dtype", "auto") != "auto":
        raise ValueError("KV handoff requires unquantized KV cache")
    if any(
        config.get(k, 1) != 1
        for k in (
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
            "data_parallel_size",
        )
    ):
        raise ValueError("KV handoff supports only TP and PP")


def _cuda(result):
    if int(result[0]):
        raise RuntimeError(f"KV allocation CUDA error: {result[0]}")
    return result[1] if len(result) > 1 else None


class KVPool:
    def __init__(self, root: Path, ranks: int, size: int):
        import torch
        from cuda.bindings import runtime

        if torch.version.hip or torch.cuda.device_count() != ranks:
            raise ValueError(
                "KV handoff requires one visible NVIDIA GPU per TP/PP rank"
            )
        root.mkdir(mode=0o700)
        self._root = root
        self._allocations = []
        try:
            for rank in range(ranks):
                with torch.cuda.device(rank):
                    # A dedicated driver allocation never exposes a neighbouring
                    # tensor in the Torch allocator's segment through CUDA IPC.
                    pointer = _cuda(runtime.cudaMalloc(size))
                    self._allocations.append((rank, pointer))
                    _cuda(runtime.cudaMemset(pointer, 0, size))
                    _cuda(runtime.cudaDeviceSynchronize())
                    handle = _cuda(runtime.cudaIpcGetMemHandle(pointer))
                    (root / f"{rank}.ipc").write_bytes(
                        size.to_bytes(8, "little")
                        + ctypes.string_at(handle.getPtr(), 64)
                    )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        import fcntl

        import torch
        from cuda.bindings import runtime

        # Take every lease before freeing even one rank. A lost reply from a
        # generation is not evidence that its GPU mappings have been closed.
        with ExitStack() as stack:
            for device, _ in self._allocations:
                path = self._root / f"{device}.ipc"
                if path.exists():
                    lease = stack.enter_context(path.open("rb"))
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while self._allocations:
                device, pointer = self._allocations[-1]
                (self._root / f"{device}.ipc").unlink(missing_ok=True)
                with torch.cuda.device(device):
                    _cuda(runtime.cudaFree(pointer))
                self._allocations.pop()


def generation(root: Path, config: dict, previous: Optional[str]) -> Path:
    path = root / uuid.uuid4().hex
    path.mkdir(mode=0o700)
    if previous:
        source = root / uuid.UUID(hex=previous).hex
        # Never search for a "latest" index after a crash or a failed candidate.
        (path / "source").write_text(source.name)
    config["worker_cls"] = MODULE + ".HandoffWorker"
    config["scheduler_cls"] = MODULE + ".HandoffScheduler"
    config["additional_config"] = {
        **(config.get("additional_config") or {}),
        "xinference_kv_generation": str(path),
    }
    return path


def write_record(path: Path, value: Any) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, separators=(",", ":")))
    temp.replace(path)


def idle_blocks(pool) -> list:
    blocks = pool.free_block_queue.get_all_free_blocks()
    if len(blocks) != len(pool.blocks) - 1 or any(b.ref_cnt for b in blocks):
        raise RuntimeError("Cannot hand off active blocks")
    return blocks


def snapshot(pool, block_size: int) -> list:
    return [
        [b.block_id, b.block_hash.hex(), b.block_hash_num_tokens]
        for b in idle_blocks(pool)
        if b.block_hash is not None
        and b.block_hash_num_tokens
        and b.block_hash_num_tokens % block_size == 0
    ]


def restore(pool, entries: list, block_size: int) -> None:
    if any(b.block_hash is not None for b in idle_blocks(pool)):
        raise RuntimeError("Destination prefix cache is not empty")
    decoded = []
    seen = set()
    for index, encoded, tokens in entries:
        # vLLM 0.34 appends a four-byte group ID to the SHA-256 digest.
        key = bytes.fromhex(encoded)
        if (
            type(index) is not int
            or not 0 < index < len(pool.blocks)
            or index in seen
            or len(key) != 36
            or key[-4:] != bytes(4)
            or type(tokens) is not int
            or tokens <= 0
            or tokens % block_size
        ):
            raise ValueError("Invalid prefix block")
        seen.add(index)
        decoded.append((pool.blocks[index], key, tokens))
    # Restore the cache index and LRU order together. No caller can observe
    # partial publication because this only runs in scheduler construction.
    blocks = [b for b, _, _ in decoded]
    pool.touch(blocks)
    for block, key, tokens in decoded:
        pool._insert_block_hash(key, block, num_tokens=tokens)
    pool.free_blocks(blocks)


def validated_entries(path: Path, geometry: dict, tp: int, pp: int) -> list:
    source = path.parent / uuid.UUID(hex=(path / "source").read_text()).hex
    saved = json.loads((source / "index.json").read_text())
    if saved["geometry"] != geometry:
        raise ValueError("Incompatible KV block geometry or prefix key configuration")
    stages: set[str] = set()
    for stage in range(pp):
        layers = None
        for shard in range(tp):
            rank = stage * tp + shard
            closed = json.loads((source / f"{rank}.closed").read_text())
            current = json.loads((path / f"{rank}.ready").read_text())
            if closed != current or current["rank"] != [stage, shard, rank]:
                raise ValueError(f"KV layout or contents changed on rank {rank}")
            if layers is None:
                layers = current["layers"]
            if not layers or layers != current["layers"] or stages.intersection(layers):
                raise ValueError("Inconsistent TP/PP layer ownership")
        stages.update(layers or ())
    return saved["entries"]
