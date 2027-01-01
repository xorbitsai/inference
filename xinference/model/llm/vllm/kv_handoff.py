# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Private KV storage with one writer per physical block.

The stable model actor owns the allocations. A generation gets its own private
directory under the weight daemon's directory. Adjacent generations share immutable
prefixes and partition the remaining storage while both engines are serving.
"""
import ctypes
import hashlib
import hmac
import json
import logging
import secrets
import sys
import threading
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, Optional

SUPPORTED_VLLM_VERSIONS = ("0.34.0", "0.35.0", "0.36.0")
PROTOCOL = 5
MODULE = "xinference.model.llm.vllm.kv_handoff_engine"
GENERATION_KEY = "xinference_kv_generation"


def configure(config: Dict[str, Any], version: str) -> None:
    if sys.platform != "linux" or version.split("+")[0] not in SUPPORTED_VLLM_VERSIONS:
        versions = ", ".join(SUPPORTED_VLLM_VERSIONS)
        raise ValueError(
            f"KV handoff requires Linux and one of these vLLM versions: {versions}"
        )
    size = config.get("kv_cache_memory_bytes")
    if size is not None and (type(size) is not int or size <= 0 or size % 1024):
        raise ValueError(
            "KV handoff needs positive kv_cache_memory_bytes aligned to 1024 bytes"
        )
    for key, required in dict(
        enable_prefix_caching=True,
        prefix_caching_hash_algo="sha256",
        distributed_executor_backend="mp",
    ).items():
        if config.setdefault(key, required) != required:
            raise ValueError(f"KV handoff requires {key}={required}")
    for key in (
        "enable_extensible_kv_cache",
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
        raise ValueError("KV handoff requires kv_cache_dtype=auto")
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


def reset_retired_pool(root: Path) -> None:
    """Discard a crashed owner's records only after all importers have left."""
    import fcntl
    import shutil

    if not root.exists():
        return
    with ExitStack() as stack:
        for handle in root.glob("*.ipc"):
            lease = stack.enter_context(handle.open("rb"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # This private directory belongs to the retained daemon. No candidate
        # can start until the new public actor is registered and ready.
        shutil.rmtree(root)


class KVPool:
    def __init__(self, root: Path, ranks: int):
        import torch

        if torch.version.hip or torch.cuda.device_count() != ranks:
            raise ValueError(
                "KV handoff requires one visible NVIDIA GPU per TP/PP rank"
            )
        root.mkdir(mode=0o700)
        self._root = root
        self._ranks = ranks
        self._allocations: list[tuple[int, int]] = []
        self._provision_lock = threading.Lock()
        # Account for the owner's CUDA contexts before vLLM profiles each GPU.
        for rank in range(ranks):
            torch.cuda.mem_get_info(rank)

    def provision(self, path: Path, loading_thread) -> bool:
        """Allocate the per-rank byte sizes of vLLM's common block plan."""
        with self._provision_lock:
            return self._provision(path, loading_thread)

    def _provision(self, path: Path, loading_thread) -> bool:
        if self._allocations:
            return True
        plans = [path / f"{rank}.bytes" for rank in range(self._ranks)]
        while loading_thread.is_alive():
            if (path / "unsupported").exists():
                return False
            if all(record.exists() for record in plans):
                try:
                    sizes = [int(record.read_text()) for record in plans]
                    if min(sizes) <= 0:
                        raise ValueError(
                            "No GPU memory available for the shared KV pool"
                        )
                    self._allocate(sizes)
                    # Publish only after every IPC handle is complete.
                    (path / "pool_ready").touch()
                except BaseException:
                    (path / "allocation_failed").touch()
                    raise
                return True
            loading_thread.join(0.05)
        return False  # The caller propagates the original engine startup error.

    def _allocate(self, sizes: list[int]) -> None:
        import torch
        from cuda.bindings import runtime

        try:
            for rank, size in enumerate(sizes):
                with torch.cuda.device(rank):
                    # A dedicated driver allocation never exposes a neighbouring
                    # tensor in the Torch allocator's segment through CUDA IPC.
                    pointer = _cuda(runtime.cudaMalloc(size))
                    self._allocations.append((rank, pointer))
                    _cuda(runtime.cudaMemset(pointer, 0, size))
                    _cuda(runtime.cudaDeviceSynchronize())
                    handle = _cuda(runtime.cudaIpcGetMemHandle(pointer))
                    (self._root / f"{rank}.ipc").write_bytes(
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


def generation(
    root: Path, config: dict, previous: Optional[str], name: Optional[str] = None
) -> Path:
    path = root / (uuid.UUID(hex=name).hex if name else uuid.uuid4().hex)
    path.mkdir(mode=0o700)
    if previous:
        # The candidate uses the recorded size on each rank. Only the first
        # launch can fall back to native extensible storage.
        config["enable_extensible_kv_cache"] = False
        source = root / uuid.UUID(hex=previous).hex
        # Never search for a "latest" index after a crash or a failed candidate.
        (path / "source").write_text(source.name)
        slot = 1 - read_slot(source)
    else:
        slot = 0
    (path / "slot").write_text(str(slot))
    config["worker_cls"] = MODULE + ".HandoffWorker"
    config["scheduler_cls"] = MODULE + ".HandoffScheduler"
    config["additional_config"] = {
        **(config.get("additional_config") or {}),
        GENERATION_KEY: str(path),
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


def _complete_prefix(key: bytes, tokens: int, block_sizes: tuple[int, ...]) -> bool:
    # vLLM 0.34 appends a four-byte group ID to the SHA-256 digest.
    group = int.from_bytes(key[-4:], "big")
    return (
        len(key) == 36
        and group < len(block_sizes)
        and type(tokens) is int
        and tokens > 0
        and block_sizes[group] > 0
        and tokens % block_sizes[group] == 0
    )


def decode_entries(pool, entries, block_sizes):
    decoded = []
    seen = set()
    for index, encoded, tokens in entries:
        key = bytes.fromhex(encoded)
        if (
            type(index) is not int
            or not 0 < index < len(pool.blocks)
            or index in seen
            or not _complete_prefix(key, tokens, block_sizes)
        ):
            raise ValueError("Invalid prefix block")
        seen.add(index)
        decoded.append((pool.blocks[index], key, tokens))
    return decoded


def validate_ranks(source, path, tp, pp):
    stages: set[str] = set()
    for stage in range(pp):
        layers = None
        for shard in range(tp):
            rank = stage * tp + shard
            previous = json.loads((source / f"{rank}.ready").read_text())
            current = json.loads((path / f"{rank}.ready").read_text())
            if previous != current or current["rank"] != [stage, shard, rank]:
                raise ValueError(f"KV layout or contents changed on rank {rank}")
            if layers is None:
                layers = current["layers"]
            if not layers or layers != current["layers"] or stages.intersection(layers):
                raise ValueError("Inconsistent TP/PP layer ownership")
        stages.update(layers or ())


def read_slot(path: Path) -> int:
    slot = (path / "slot").read_text()
    if slot not in ("0", "1"):
        raise ValueError("Invalid KV writer slot")
    return int(slot)


def writer_lease(root: Path, slot: int, rank: int):
    import fcntl

    lock = (root / f"{slot}.{rank}.writer").open("a+b")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    return lock


class LivePartition:
    """Run only on the EngineCore scheduler thread, between scheduling steps.

    An extra BlockPool reference keeps a page off the allocator's free list.
    Full prefix hits can take additional read references on both engines.
    The two free lists are disjoint until all peer mappings are closed.
    """

    def __init__(self, path, pool, geometry, minimum):
        self.path = path
        self.pool = pool
        self.geometry = geometry
        sizes = [g[0] for g in geometry.get("groups", ())] or [geometry["block_size"]]
        # Keep vLLM's group IDs, but reject private state on both export
        # and import, even if a stale block carries a complete-looking hash.
        for group in geometry.get("private_groups", ()):
            sizes[group] = 0
        self._block_sizes = tuple(sizes)
        self.minimum = minimum
        self.peer = None
        self.pinned = []
        self._retained = {}
        self._return_key = None
        self._returnable = set()
        self._donated_hashes = {}
        self.active = not (path / "source").exists()

    def lend(
        self,
        candidate: str,
        readers=(),
        drain_blocks: int = 0,
        *,
        has_waiting: bool = False,
    ) -> dict:
        if not self.active or self.peer is not None:
            raise RuntimeError("KV pool is already partitioned")
        target = self.path.parent / uuid.UUID(hex=candidate).hex
        if (target / "source").read_text() != self.path.name or read_slot(
            target
        ) == read_slot(self.path):
            raise ValueError("Invalid KV successor")
        ready = json.loads((target / "ready.json").read_text())
        # The sliding-window admission cap depends on the batch limits,
        # which can change when the engine is replaced.
        target_minimum = ready["minimum"]
        if (
            ready["geometry"] != self.geometry
            or type(target_minimum) is not int
            or target_minimum <= 0
            or (len(self._block_sizes) == 1 and target_minimum != self.minimum)
        ):
            raise ValueError("Incompatible live KV geometry")
        validate_ranks(self.path, target, self.geometry["tp"], self.geometry["pp"])

        # Only free blocks can change writers. The scheduler can also
        # certify completed prefixes of active readers for read-only use.
        free = self.pool.free_block_queue.get_all_free_blocks()
        keep = len(free) - self.minimum - target_minimum
        if keep < 0:
            raise ValueError("Insufficient idle KV blocks for two full context windows")
        eligible = [
            b
            for b in free
            if b.block_hash is not None
            and _complete_prefix(
                b.block_hash, b.block_hash_num_tokens, self._block_sizes
            )
        ]
        # Preserve the most recently used complete prefixes.
        shared = eligible[-keep:] if keep else []
        shared_ids = {b.block_id for b in shared}
        private = [b for b in free if b.block_id not in shared_ids]
        surplus = len(private) - self.minimum - target_minimum
        balanced = target_minimum + surplus // 2
        if drain_blocks and ready.get("supports_writable_prefixes") is True:
            # The retiring engine still needs space for ongoing decodes. Give
            # it uncached pages first, then the oldest eviction candidates.
            # This is a placement hint only: both writers retain a full window.
            cached = {b.block_id for b in eligible}
            private = [b for b in private if b.block_id not in cached] + [
                b for b in private if b.block_id in cached
            ]
            reserve = min(drain_blocks, len(private) - target_minimum)
            count = len(private) - max(reserve, self.minimum)
            # Queued calls stay with this engine and have no decode estimate
            # yet. Preserve its share of the surplus for prefill admission.
            if has_waiting:
                count = min(count, balanced)
            donated = private[reserve : reserve + count]
        else:
            donated = private[:balanced]
        shared.extend(
            b
            for b in readers
            if _complete_prefix(
                b.block_hash, b.block_hash_num_tokens, self._block_sizes
            )
        )
        entries = [
            [b.block_id, b.block_hash.hex(), b.block_hash_num_tokens] for b in shared
        ]
        writable = [b.block_id for b in donated]
        writable_ids = set(writable)
        # A full pool can leave no room for read-only pins. The successor
        # can still cache the complete prefixes it will own exclusively.
        # Older receivers only count shared entries in the grant.
        writable_prefixes = []
        if len(eligible) > keep and ready.get("supports_writable_prefixes") is True:
            writable_prefixes = [
                [b.block_id, b.block_hash.hex(), b.block_hash_num_tokens]
                for b in eligible[: len(eligible) - keep]
                if b.block_id in writable_ids
            ]
        # Keep the potentially large index local. Only the digest and count
        # travel through EngineCore and the actors. Verify exactly the grant
        # the source pinned, including every writable block ID.
        manifest = json.dumps(
            dict(
                source=self.path.name,
                target=target.name,
                geometry=self.geometry,
                writable=writable,
                entries=entries,
                writable_prefixes=writable_prefixes,
            ),
            separators=(",", ":"),
        ).encode()
        (target / "partition.json").write_bytes(manifest)
        # Donated pages may carry partial or duplicate hashes. Remove every
        # alias on the source before granting write access to the successor.
        self.pool.evict_blocks(writable_ids)
        self.pinned = donated + shared
        self.pool.touch(self.pinned)
        self.peer = target
        grant = dict(
            digest=hashlib.sha256(manifest).hexdigest(),
            blocks=len(entries) + len(writable_prefixes),
        )
        if len(eligible) > keep and ready.get("supports_retired_prefixes") is True:
            # Only track complete, already fenced blocks left with this writer.
            # vLLM notifies before reuse, even if a later aborted batch puts
            # the exact same hash back on the same physical block.
            tracked = [
                b
                for b in eligible[: len(eligible) - keep]
                if b.block_id not in writable_ids
            ]
            retained = self._retained = {
                b.block_id: (b.block_hash, b.block_hash_num_tokens) for b in tracked
            }
            self.pool.touch(tracked)
            self.pool.unpin_blocks(tracked, lambda b: retained.pop(b.block_id, None))
            # The final list is unknown at lend time. Bind it to this grant
            # with a one-use key sent over the same RPC as the initial digest.
            self._return_key = secrets.token_bytes(32)
            grant["return_key"] = self._return_key.hex()
        return grant

    def publish_retired_prefixes(self) -> None:
        """Seal the lender's remaining prefixes before stopping the engine."""
        if not self._retained:
            return
        entries = []
        # Hits during the overlap can change the lender's eviction order.
        for block in self.pool.free_block_queue.get_all_free_blocks():
            retained = self._retained.get(block.block_id)
            if retained is None or block.ref_cnt:
                continue
            key, tokens = retained
            if block.block_hash == key and block.block_hash_num_tokens == tokens:
                entries.append([block.block_id, key.hex(), tokens])
        # Pin through shutdown. Even a late scheduling step must not write
        # a page that the successor will recover after the rank leases close.
        sealed = [self.pool.blocks[index] for index, _, _ in entries]
        self.pool.touch(sealed)
        self.pinned.extend(sealed)
        self._retained.clear()
        data = json.dumps(entries, separators=(",", ":")).encode()
        tag = hmac.digest(self._return_key, data, "sha256")
        temp = self.peer / "retired.tmp"
        temp.write_bytes(tag + data)
        temp.replace(self.peer / "retired")

    def _restore_retired_prefixes(self) -> None:
        try:
            record = (self.path / "retired").read_bytes()
            tag, data = record[:32], record[32:]
            if not hmac.compare_digest(
                tag, hmac.digest(self._return_key, data, "sha256")
            ):
                raise ValueError("Invalid retired KV index")
            entries = decode_entries(self.pool, json.loads(data), self._block_sizes)
            if any(
                b.block_id not in self._returnable
                or b.ref_cnt != 1
                or b.block_hash is not None
                for b, _, _ in entries
            ):
                raise ValueError("Retired KV block is not reserved")
        except FileNotFoundError:
            return  # A forced shutdown cannot certify any remaining prefixes.
        except (OSError, ValueError, TypeError):
            logging.getLogger(__name__).warning(
                "Ignoring invalid retired KV index", exc_info=True
            )
            return
        if not entries:
            return
        # Release the returned pages in lender order, ahead of the shared
        # pins. Physical ID order can evict a prefix head before its tail.
        restored = {b.block_id for b, _, _ in entries}
        self.pinned = [b for b, _, _ in entries] + [
            b for b in self.pinned if b.block_id not in restored
        ]
        for block, key, tokens in entries:
            self.pool._insert_block_hash(key, block, num_tokens=tokens)
        # Keep uncached pages and untouched donations at the front. Requeue
        # prefixes written by the successor after the older lender entries.
        recent = [
            b
            for b in self.pool.free_block_queue.get_all_free_blocks()
            if b.block_hash is not None
            and b.block_hash != self._donated_hashes.get(b.block_id)
        ]
        self.pool.touch(recent)
        self.pinned.extend(recent)

    def accept(self, grant: dict) -> int:
        if self.active or self.peer is not None:
            raise RuntimeError("KV successor has already accepted a partition")
        index = self.path / "partition.json"
        manifest = index.read_bytes()
        if (self.path / "revoked").exists() or hashlib.sha256(
            manifest
        ).hexdigest() != grant["digest"]:
            raise ValueError("Invalid live KV offer")
        source = (self.path / "source").read_text()
        offer = json.loads(manifest)
        writable_prefixes = offer.get("writable_prefixes", [])
        if (
            len(offer["entries"]) + len(writable_prefixes) != grant["blocks"]
            or offer["source"] != source
            or offer["target"] != self.path.name
            or offer["geometry"] != self.geometry
        ):
            raise ValueError("Invalid live KV offer")
        blocks = idle_blocks(self.pool)
        writable = set(offer["writable"])
        entries = decode_entries(self.pool, offer["entries"], self._block_sizes)
        donated = decode_entries(self.pool, writable_prefixes, self._block_sizes)
        if (
            len(writable) < self.minimum
            or len(writable) != len(offer["writable"])
            or any(
                type(i) is not int or not 0 < i < len(self.pool.blocks)
                for i in writable
            )
            or any(b.block_id in writable for b, _, _ in entries)
            or any(b.block_id not in writable for b, _, _ in donated)
            or any(b.block_hash is not None for b in blocks)
        ):
            raise ValueError("Invalid live KV partition")
        if "return_key" in grant:
            self._return_key = bytes.fromhex(grant["return_key"])
            if len(self._return_key) != 32:
                raise ValueError("Invalid KV retirement key")
        index.unlink()
        # Preserve eviction order when the peer retires and pins drop.
        hidden = writable | {b.block_id for b, _, _ in entries}
        self.pinned = [b for b in blocks if b.block_id not in hidden]
        if self._return_key is not None:
            self._returnable = {b.block_id for b in self.pinned}
            self._donated_hashes = {b.block_id: key for b, key, _ in donated}
        self.pinned.extend(b for b, _, _ in entries)
        self.pool.touch(self.pinned)
        for block, key, tokens in entries:
            self.pool._insert_block_hash(key, block, num_tokens=tokens)
        if donated:
            # Requeue in the lender's eviction order, behind uncached blocks.
            # No read pin survives here. vLLM removes the hash on reuse.
            cached = [b for b, _, _ in donated]
            self.pool.touch(cached)
            for block, key, tokens in donated:
                self.pool._insert_block_hash(key, block, num_tokens=tokens)
            self.pool.free_blocks(cached)
        self.peer = self.path.parent / uuid.UUID(hex=source).hex
        self.active = True
        return len(entries) + len(donated)

    def reclaim(self, failed: Optional[str] = None) -> Optional[str]:
        peer = self.peer
        if failed is not None:
            # A failed load may have created its directory before lend().
            candidate = self.path.parent / uuid.UUID(hex=failed).hex
            if candidate == self.path or (peer is not None and candidate != peer):
                raise ValueError("Unexpected KV generation during rollback")
            if (
                candidate.exists()
                and (candidate / "source").read_text() != self.path.name
            ):
                raise ValueError("Unexpected KV source during rollback")
            peer = candidate
        if peer is None:
            return None
        # Process exit, a lost reply or a missing directory alone cannot
        # prove that every rank has stopped writing. Fence late openers too.
        with ExitStack() as stack:
            other = 1 - read_slot(self.path)
            for rank in range(self.geometry["tp"] * self.geometry["pp"]):
                stack.enter_context(writer_lease(self.path.parent, other, rank))
            if peer.exists():
                (peer / "revoked").touch()
            if self.peer is not None:
                if self._returnable and failed is None:
                    self._restore_retired_prefixes()
                self._retained.clear()
                self._returnable.clear()
                self._donated_hashes.clear()
                self._return_key = None
                self.pool.free_blocks(self.pinned)
                self.pinned = []
                self.peer = None
            return peer.name
