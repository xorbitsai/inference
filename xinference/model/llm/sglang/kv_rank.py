# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""SGLang 0.5.23 dense KV layout, page ownership and radix tree transfer.

Each scheduler holds a rank-local writer lease for its entire process life.
The two generations address the same physical pages at different offsets so
that graph padding and startup requests have private scratch space. During
overlap, only pinned, complete radix pages can be read by both schedulers.
"""

import hashlib
import json
import os
import time
import uuid
from array import array
from pathlib import Path

from ..vllm.kv_handoff import read_slot, write_record, writer_lease
from .kv_handoff import GENERATION, PLUGIN, SCALE_IN, guard_pages, usable_pages


class UnsupportedLayout(ValueError):
    """A native first launch can still use this SRT buffer layout."""


def _rank():
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    return p.pp_rank, p.tp_rank, p.pp_rank * p.tp_size + p.tp_rank


def _budget(original, engine, *args, **kwargs):
    path = Path(os.environ[GENERATION])
    rank = _rank()[2]
    if (path / "source").exists():
        # A second profile would subtract the already allocated pool.
        source = path.parent / uuid.UUID(hex=(path / "source").read_text()).hex
        budget = int((source / f"{rank}.budget").read_text())
    else:
        budget = original(engine, *args, **kwargs)
    write_record(path / f"{rank}.budget", budget)
    return budget


class Rank:
    def __init__(self, path: Path, size: int, page: int):
        self.path = path
        self.slot = read_slot(path)
        self.staging = (path / "source").is_file()
        self.page = page
        self.guard = guard_pages(page)
        self.first = (2 - self.slot) * self.guard
        self.count = usable_pages(size, page)
        if size % page or not self.count:
            raise UnsupportedLayout("Insufficient SGLang KV pages for private warmup")
        self.peer = None
        self.pins: list[int] = []
        self.held = None
        self.initialized = False

    def reset(self, allocator):
        import torch

        if self.peer:
            raise RuntimeError("Cannot clear the KV allocator during handoff")
        first, count = (1, self.guard - 1) if self.staging else (self.first, self.count)
        allocator.free_pages = torch.arange(
            first, first + count, dtype=torch.int64, device=allocator.device
        )
        self.initialized = True

    def capacity(self, scheduler):
        pages = self.guard - 1 if self.staging else self.count
        if self.held is not None:
            pages -= self.held.numel()
        # Reserved pages are outside the set this scheduler must account for.
        scheduler.invariant_checker.max_total_num_tokens = pages * self.page

    def snapshot(self, core):
        import torch
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        entries = []
        nodes = []
        values = []
        stack = [(-1, child) for child in core.root_node.children.values()]
        while stack:
            parent, node = stack.pop()
            value = node.component(ComponentType.FULL).value
            if value is None:
                continue  # A HiCache-only path remains available via Xavier.
            key = node.key
            if (
                key.is_bigram
                or len(key) != value.numel()
                or not len(key)
                or len(key) % self.page
            ):
                raise ValueError("Unsupported or incomplete SGLang radix page")
            values.append(value)
            nodes.append(node.id)
            index = len(entries)
            entries.append(
                [
                    parent,
                    list(key.raw_token_ids()),
                    key.extra_key,
                    key.cache_salt,
                ]
            )
            stack.extend((index, c) for c in node.children.values())
        if not values:
            return entries
        # Transfer only the slot index, once for the entire tree. Per-node
        # device synchronizations would block decoding on a busy scheduler.
        pages = torch.cat(values).reshape(-1, self.page).cpu()
        indices = pages[:, 0] // self.page
        if self.page > 1 and not torch.equal(
            pages,
            indices[:, None] * self.page + torch.arange(self.page, device=pages.device),
        ):
            raise ValueError("Noncontiguous SGLang radix page")
        relative = (indices - self.first).tolist()
        pos = 0
        for entry in entries:
            end = pos + len(entry[1]) // self.page
            entry.append(relative[pos:end])
            pos = end
        # A leaf pin protects its entire path, even if a later request
        # splits one of the pinned edges.
        for index in leaves(entries):
            core.inc_full_pin(nodes[index])
            self.pins.append(nodes[index])
        return entries

    def lend(self, scheduler, peer):
        import torch
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        if self.peer or self.staging:
            raise RuntimeError("KV pool is already shared")
        target = self.path.parent / uuid.UUID(hex=peer).hex
        if (target / "source").read_text() != self.path.name or read_slot(
            target
        ) == self.slot:
            raise ValueError("Incorrect KV target")
        allocator = scheduler.token_to_kv_pool_allocator
        tree = scheduler.tree_cache
        if allocator.free_group is not None:
            raise RuntimeError("SGLang KV release is still in progress")
        # SRT requires input + output + one page < available + evictable.
        # Input + output is capped at max_req_len - 1. Reserve that budget
        # on both sides before pinning the tree. Concurrent long streams
        # can still be retracted and recomputed by SRT during overlap.
        minimum = (scheduler.max_req_len + self.page - 1) // self.page + 1
        deficit = 2 * minimum * self.page - allocator.available_size()
        if deficit > 0:
            if tree.evictable_size() < deficit:
                raise ValueError("Insufficient free SGLang KV pages for live handoff")
            # Reclaim returns capacity if handoff fails. Evicted prefixes
            # are ordinary cache misses because the peer can reuse their pages.
            tree.evict(EvictParams(num_tokens=deficit))
        count = allocator.available_size() // self.page // 2
        if count < minimum:
            raise ValueError("SGLang KV eviction did not release enough pages")
        self.peer = peer
        tokens = allocator.alloc(count * self.page)
        if tokens is None:
            raise RuntimeError("Failed to reserve SGLang KV pages")
        self.held = tokens[:: self.page] // self.page
        self.capacity(scheduler)
        entries = self.snapshot(tree.tree_core)
        torch.cuda.synchronize()
        offer = {
            "entries": entries,
            "free": (self.held - self.first).tolist(),
            "count": self.count,
            "page": self.page,
        }
        blocks = validate_offer(offer, self.count, self.page)
        if tree.protected_size() != blocks * self.page:
            raise RuntimeError("SGLang failed to pin all source KV pages")
        data = json.dumps(offer, separators=(",", ":")).encode()
        manifest = target / f"{_rank()[2]}.offer"
        temp = manifest.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(manifest)
        return dict(blocks=blocks, digest=hashlib.sha256(data).hexdigest())

    def accept(self, scheduler, peer):
        import torch
        from sglang.srt.mem_cache.radix_cache import RadixKey

        if not self.staging or self.peer or (self.path / "source").read_text() != peer:
            raise ValueError("Incorrect KV source")
        manifest = self.path / f"{_rank()[2]}.offer"
        data = manifest.read_bytes()
        offer = json.loads(data)
        manifest.unlink()
        blocks = validate_offer(offer, self.count, self.page)
        if not scheduler.flush_cache(empty_cache=False):
            raise RuntimeError("Replacement SGLang engine is not idle")
        tree = scheduler.tree_cache
        core = tree.tree_core
        allocator = scheduler.token_to_kv_pool_allocator
        device = allocator.device
        # Withhold everything the source may still write, even if a source
        # request completes while this tree is being reconstructed.
        self.peer = peer
        owned = set(offer["free"])
        for _, _, _, _, pages in offer["entries"]:
            owned.update(pages)
        self.held = (
            torch.tensor(
                sorted(set(range(self.count)) - owned), device=device, dtype=torch.int64
            )
            + self.first
        )
        allocator.free_pages = (
            torch.tensor(offer["free"], device=device, dtype=torch.int64) + self.first
        )
        self.staging = False
        self.capacity(scheduler)
        # The snapshot is a preorder of complete, disjoint edges. Use the
        # same dense node commit as SRT 0.5.23's _insert_commit_step, once per
        # edge. A normal insert from the root replays the shared prefix for
        # every leaf and can release the duplicate slots to the allocator.
        entries = offer["entries"]
        if core.root_node.children:
            raise RuntimeError("Replacement SGLang radix tree is not empty")
        pages = [p for entry in entries for p in entry[4]]
        ids = torch.tensor(pages, dtype=torch.int64, device=device) + self.first
        slots = (
            ids[:, None] * self.page + torch.arange(self.page, device=device)
        ).flatten()
        nodes = []
        offset = 0
        for parent, tokens, extra, salt, _ in entries:
            key = RadixKey(array("q", tokens), extra_key=extra, cache_salt=salt)
            end = offset + len(tokens)
            node = core._add_new_node(
                core.root_node if parent < 0 else nodes[parent], key, slots[offset:end]
            )
            nodes.append(node)
            offset = end
        for i in leaves(entries):
            core.inc_full_pin(nodes[i].id)
            self.pins.append(nodes[i].id)
        if (
            tree.protected_size() != blocks * self.page
            or allocator.available_size() != len(offer["free"]) * self.page
        ):
            raise RuntimeError("SGLang KV import changed page ownership")
        torch.cuda.synchronize()
        return dict(blocks=blocks, digest=hashlib.sha256(data).hexdigest())

    def reclaim(self, scheduler, peer):
        if self.peer is None:
            return {}
        if peer and peer != self.peer:
            raise ValueError("Cannot reclaim pages from a different generation")
        while self.pins:
            scheduler.tree_cache.tree_core.dec_full_pin(self.pins[-1])
            self.pins.pop()
        if self.held is not None:
            scheduler.token_to_kv_pool_allocator.free_page_ids(self.held)
            self.held = None
        retired, self.peer = self.peer, None
        self.capacity(scheduler)
        return {"peer": retired}


def leaves(entries):
    parents = {entry[0] for entry in entries}
    return (i for i in range(len(entries)) if i not in parents)


def offer_layout(path: Path, digest: str) -> tuple[int, int, set[bytes]]:
    """Compare scheduler-visible prefixes without requiring identical page IDs."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError("SGLang KV handoff manifest mismatch")
    offer = json.loads(data)
    # SRT schedules the same prefill length on every stage. Hash each path
    # incrementally so sibling order and edge splits do not affect the check.
    entries = offer["entries"]
    paths: list = []
    for parent, tokens, extra, salt, _ in entries:
        if parent == -1:
            key = hashlib.sha256(json.dumps([extra, salt]).encode())
        else:
            key = paths[parent].copy()
        key.update(array("q", tokens))
        paths.append(key)
    return (
        offer["page"],
        len(offer["free"]),
        {paths[i].digest() for i in leaves(entries)},
    )


def validate_offer(offer, count, page):
    if offer["count"] != count or offer["page"] != page or not offer["free"]:
        raise ValueError("Incompatible SGLang KV geometry")
    ids = list(offer["free"])
    children = set()
    for index, (parent, tokens, extra, salt, pages) in enumerate(offer["entries"]):
        if not (-1 <= parent < index) or not pages or len(tokens) != page * len(pages):
            raise ValueError("Invalid SGLang radix entry")
        if parent >= 0 and offer["entries"][parent][2:4] != [extra, salt]:
            raise ValueError("Inconsistent SGLang cache namespace")
        child = (parent, extra, salt, tuple(tokens[:page]))
        if child in children:
            raise ValueError("Duplicate SGLang radix edge")
        children.add(child)
        ids.extend(pages)
    if len(ids) != len(set(ids)) or any(
        type(i) is not int or not 0 <= i < count for i in ids
    ):
        raise ValueError("Overlapping or out-of-range KV pages")
    return len(ids) - len(offer["free"])


def _buffers(original, pool):
    import fcntl

    import torch

    from ..xavier.backends.torch.cuda_ipc import import_caches

    path = Path(os.environ[GENERATION])
    stage, shard, rank = _rank()
    try:
        state = Rank(path, pool.size, pool.page_size)
        if (
            pool.kv_cache_layout != "nhd"
            or pool.head_dim != pool.v_head_dim
            or pool.store_dtype not in (torch.float16, torch.bfloat16)
        ):
            raise UnsupportedLayout(
                "SGLang KV handoff requires dense FP16/BF16 NHD buffers"
            )
    except UnsupportedLayout:
        if (path / "source").exists():
            raise
        # No IPC allocation can start until every rank has posted its size.
        # An unsupported first launch keeps native buffers on every rank.
        (path / "unsupported").touch()
        return original(pool)
    device = torch.cuda.current_device()
    width = pool.head_num * pool.head_dim
    rows = pool.size + pool.page_size
    guard = state.guard * pool.page_size
    stride = rows * 2 + guard
    size = pool.layer_num * stride * width * pool.store_dtype.itemsize
    layout = dict(
        rank=[stage, shard, rank],
        layers=list(range(pool.start_layer, pool.start_layer + pool.layer_num)),
        shape=[pool.size, pool.page_size, pool.head_num, pool.head_dim],
        dtype=str(pool.dtype),
        device=str(torch.cuda.get_device_properties(device).uuid),
    )
    if state.staging:
        previous = path.parent / uuid.UUID(hex=(path / "source").read_text()).hex
        if json.loads((previous / f"{rank}.ready").read_text()) != layout:
            raise ValueError(f"SGLang KV layout changed on rank {rank}")
    else:
        write_record(path / f"{rank}.bytes", size)
        deadline = time.monotonic() + 180
        while not (path / "pool_ready").exists():
            if (path / "unsupported").exists():
                return original(pool)
            if time.monotonic() > deadline or (path / "allocation_failed").exists():
                raise RuntimeError("Cannot allocate shared SGLang KV pool")
            time.sleep(0.02)
    state.lease = (path.parent / f"{rank}.ipc").open("rb")
    fcntl.flock(state.lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
    state.writer = writer_lease(path.parent, state.slot, rank)
    if (
        not path.is_dir()
        or (path / "revoked").exists()
        or int.from_bytes(state.lease.read(8), "little") != size
    ):
        raise RuntimeError("Invalid SGLang KV pool lease")
    desc = dict(
        handle=state.lease.read(),
        offset=0,
        shape=[size],
        dtype="uint8",
        allocation_bytes=size,
    )
    tensors, state.imports = import_caches({"kv": desc}, device)
    raw = tensors["kv"]
    if raw.data_ptr() != int(state.imports[0]):
        raise RuntimeError("Expected a direct CUDA IPC view")
    # Offset both halves together to preserve the native K/V page stride.
    view = raw.view(pool.store_dtype).view(
        pool.layer_num, stride, pool.head_num, pool.head_dim
    )
    offset = state.slot * guard
    pool.k_buffer = list(view[:, offset : offset + rows].unbind())
    pool.v_buffer = list(view[:, rows + offset : 2 * rows + offset].unbind())
    pool._xinference_rank = state
    write_record(path / f"{os.getpid()}.startup", [0, size])
    write_record(path / f"{rank}.ready", layout)


def _clear(original, allocator):
    state = getattr(allocator._kvcache, "_xinference_rank", None)
    if state and state.peer:
        raise RuntimeError("Cannot clear a leased SGLang KV pool")
    original(allocator)
    if state:
        state.reset(allocator)


def _allocator(original, configurator, *args, **kwargs):
    allocator = original(configurator, *args, **kwargs)
    state = getattr(allocator._kvcache, "_xinference_rank", None)
    if state and not state.initialized:
        raise RuntimeError("SGLang KV allocator was not partitioned before warmup")
    return allocator


def _worker_info(original, worker):
    info = list(original(worker))
    state = getattr(worker.model_runner.token_to_kv_pool, "_xinference_rank", None)
    if state:
        # Report usable tokens before the scheduler builds its admission,
        # observer and metrics snapshots. Keep the physical slot range intact.
        info[0] = state.count * state.page
        limit = min(info[4], info[0] - 1)
        info[5] -= info[4] - limit
        info[4] = limit
    return tuple(info)


def _state(scheduler):
    return getattr(
        scheduler.token_to_kv_pool_allocator._kvcache, "_xinference_rank", None
    )


def _init(original, scheduler):
    original(scheduler)
    state = _state(scheduler)
    if state is None:
        return
    if scheduler.tree_cache.tree_core.__class__.__name__ != "UnifiedTreeCore":
        raise RuntimeError("SGLang KV handoff needs Python UnifiedTreeCore")
    state.capacity(scheduler)


def _flush(original, scheduler, *args, **kwargs):
    state = _state(scheduler)
    if state and state.peer:
        return False
    return original(scheduler, *args, **kwargs)


def _dispatch(original, scheduler, recv_req):
    from sglang.srt.managers.io_struct import SetInternalStateReqOutput

    if len(recv_req.server_args) != 1:
        return original(scheduler, recv_req)
    field = next(iter(recv_req.server_args))
    if not field.startswith(PLUGIN + "_"):
        return original(scheduler, recv_req)
    rank = _rank()[2]
    try:
        key = uuid.UUID(hex=field[len(PLUGIN) + 1 :]).hex
    except ValueError:
        return SetInternalStateReqOutput(updated=False)
    directory = os.environ.get(SCALE_IN)
    command = Path(directory) / key if directory else None
    scale_in = command is not None and command.is_file()
    if not scale_in:
        state = _state(scheduler)
        if state is None:
            return original(scheduler, recv_req)
        command = state.path / key
        if not command.is_file():
            return SetInternalStateReqOutput(updated=False)
    try:
        if scale_in:
            import fcntl

            from .xavier.scale_in import preserve

            with command.open() as marker:
                fcntl.flock(marker, fcntl.LOCK_SH)
                _, lease, deadline = json.load(marker)
                result = preserve(scheduler, lease, deadline, command)
        else:
            op, peer = json.loads(command.read_text())
            action = {
                "lend": state.lend,
                "accept": state.accept,
                "reclaim": state.reclaim,
            }[op]
            result = action(scheduler, peer)
    except Exception as exc:
        result = {"error": str(exc) or type(exc).__name__}
    reply = command.parent / f"{key}.{rank}.result"
    write_record(reply, result)
    if not command.exists():
        # A genuine watchdog expiry cancels commands still in transit.
        reply.unlink(missing_ok=True)
    return SetInternalStateReqOutput(updated="error" not in result)


HOOKS = {
    "mem_cache.kv_cache_configurator.KVCacheConfigurator._build_token_to_kv_pool_allocator": _allocator,
    "mem_cache.kv_cache_configurator.KVCacheConfigurator._profile_available_bytes": _budget,
    "mem_cache.memory_pool.MHATokenToKVPool._create_buffers_normal": _buffers,
    "mem_cache.allocator.token.TokenToKVPoolAllocator.clear": _clear,
    "mem_cache.allocator.paged.PagedTokenToKVPoolAllocator.clear": _clear,
    "managers.tp_worker.TpModelWorker.get_worker_info": _worker_info,
    "managers.scheduler.Scheduler.init_invariant_checker": _init,
    "managers.scheduler.Scheduler.set_internal_state": _dispatch,
    "managers.scheduler.Scheduler.flush_cache": _flush,
}
