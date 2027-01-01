# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""SGLang 0.5.23 KV layout, page ownership and radix tree transfer.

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
from dataclasses import replace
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
    def __init__(self, path: Path, size: int, page: int, *, paged_swa: bool = False):
        self.path = path
        self.slot = read_slot(path)
        self.staging = (path / "source").is_file()
        self.page = page
        # SWAPrefillBudget rounds even a one-token health probe up to
        # a page, adds another page, then tests strict inequality.
        self.guard = max(guard_pages(page), 4 if paged_swa else 0)
        self.first = (2 - self.slot) * self.guard
        self.count = usable_pages(size, page, guard=self.guard)
        if size % page or not self.count:
            raise UnsupportedLayout("Insufficient SGLang KV pages for private warmup")
        self.peer = None
        self.pins: list[int] = []
        self.held = None
        self.initialized = False
        self.window: Rank | None = None
        self.window_pins: list[tuple] = []

    def reset(self, allocator):
        import torch

        if self.peer:
            raise RuntimeError("Cannot clear the KV allocator during handoff")
        first, count = (1, self.guard - 1) if self.staging else (self.first, self.count)
        allocator.free_pages = torch.arange(
            first, first + count, dtype=torch.int64, device=allocator.device
        )
        self.initialized = True

    def tokens(self):
        pages = self.guard - 1 if self.staging else self.count
        if self.held is not None:
            pages -= self.held.numel()
        return pages * self.page

    def capacity(self, scheduler):
        # Reserved pages are outside the set this scheduler must account for.
        checker = scheduler.invariant_checker
        full = self.tokens()
        checker.max_total_num_tokens = full
        if self.window is None:
            return

        # Refresh both frozen snapshots without changing admission limits.
        swa = self.window.tokens()
        observer = replace(
            scheduler.pool_stats_observer,
            max_total_num_tokens=full,
            full_tokens_per_layer=full,
            swa_tokens_per_layer=swa,
        )
        scheduler.full_tokens_per_layer = checker.full_tokens_per_layer = full
        scheduler.swa_tokens_per_layer = checker.swa_tokens_per_layer = swa
        scheduler.pool_stats_observer = checker.pool_stats_observer = observer
        scheduler.load_inquirer = replace(
            scheduler.load_inquirer,
            pool_stats_observer=observer,
            max_total_num_tokens=full,
        )

    def snapshot(self, core, *, pin=True, window_nodes=None):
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
            if window_nodes is not None:
                window_nodes.append(node)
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
        if pin:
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
        pool = scheduler.token_to_kv_pool_allocator
        allocator = pool.full_attn_allocator if self.window else pool
        tree = scheduler.tree_cache
        if pool.free_group is not None:
            raise RuntimeError("SGLang KV release is still in progress")
        # SRT requires input + output + one page < available + evictable.
        # Input + output is capped at max_req_len - 1. Reserve that budget
        # on both sides before pinning the tree. Concurrent long streams
        # can still be retracted and recomputed by SRT during overlap.
        minimum = (scheduler.max_req_len + self.page - 1) // self.page + 1
        deficit = 2 * minimum * self.page - allocator.available_size()
        before = []
        if deficit > 0:
            if tree.evictable_size() < deficit:
                raise ValueError("Insufficient free SGLang KV pages for live handoff")
            # Eviction returns page IDs, leaving the bytes intact until the
            # next write. The scheduler cannot admit another request here.
            if self.window is None and (target / "writable_prefixes").is_file():
                before = self.snapshot(tree.tree_core, pin=False)
            tree.evict(EvictParams(num_tokens=deficit))
        window_nodes = None
        if self.window:
            from .kv_window import prepare

            prepare(scheduler, self.page)
            window_nodes = []
        available = allocator.available_size() // self.page
        if available < 2 * minimum:
            raise ValueError("SGLang KV eviction did not release enough pages")
        self.peer = peer
        entries = self.snapshot(tree.tree_core, window_nodes=window_nodes)
        shared = len(entries)
        count = available if before else available // 2
        tokens = allocator.alloc(count * self.page)
        if tokens is None:
            raise RuntimeError("Failed to reserve SGLang KV pages")
        self.held = tokens[:: self.page] // self.page
        free = (self.held - self.first).tolist()
        if before:
            # Until partitioning succeeds reclaim() owns the whole allocation.
            free, keep = recover_prefixes(before, entries, free, minimum, self.page)
            keep_ids = torch.tensor(keep, device=allocator.device, dtype=torch.int64)
            held = (
                torch.tensor(
                    free + [p for e in entries[shared:] for p in e[4]],
                    device=allocator.device,
                    dtype=torch.int64,
                )
                + self.first
            )
            allocator.free_page_ids(keep_ids + self.first)
            self.held = held
        offer = {
            "entries": entries,
            "free": free,
            "count": self.count,
            "page": self.page,
        }
        if shared != len(entries):
            offer["shared"] = shared
        if self.window:
            from .kv_window import lend

            offer["window"] = lend(self, scheduler, window_nodes)
        self.capacity(scheduler)
        torch.cuda.synchronize()
        blocks = validate_offer(offer, self.count, self.page)
        if tree.protected_size() != sum(len(e[1]) for e in entries[:shared]):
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
        if ("window" in offer) != bool(self.window):
            raise ValueError("Incompatible SGLang window layout")
        if "shared" in offer:
            writable_pages = sum(len(e[4]) for e in offer["entries"][offer["shared"] :])
            if (
                len(offer["free"]) + writable_pages - 1
            ) * self.page < scheduler.max_req_len:
                raise ValueError(
                    "Insufficient writable SGLang KV pages on the replacement"
                )
        if not scheduler.flush_cache(empty_cache=False):
            raise RuntimeError("Replacement SGLang engine is not idle")
        tree = scheduler.tree_cache
        core = tree.tree_core
        pool = scheduler.token_to_kv_pool_allocator
        allocator = pool.full_attn_allocator if self.window else pool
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
        shared = entries[: offer.get("shared", len(entries))]
        for i in leaves(shared):
            core.inc_full_pin(nodes[i].id)
            self.pins.append(nodes[i].id)
        if self.window:
            from .kv_window import accept

            accept(self, scheduler, offer["window"], nodes)
        self.capacity(scheduler)
        if (
            tree.protected_size() != sum(len(e[1]) for e in shared)
            or allocator.available_size() != len(offer["free"]) * self.page
        ):
            raise RuntimeError("SGLang KV import changed page ownership")
        if len(shared) != len(entries):
            writable = sum(len(e[1]) for e in entries[len(shared) :])
            if tree.evictable_size() != writable:
                raise RuntimeError("SGLang failed to restore evictable prefixes")
        torch.cuda.synchronize()
        return dict(blocks=blocks, digest=hashlib.sha256(data).hexdigest())

    def reclaim(self, scheduler, peer):
        if self.peer is None:
            return {}
        if peer and peer != self.peer:
            raise ValueError("Cannot reclaim pages from a different generation")
        allocator = scheduler.token_to_kv_pool_allocator
        if self.window:
            from .kv_window import reclaim

            reclaim(self, scheduler)
            allocator = allocator.full_attn_allocator
        while self.pins:
            scheduler.tree_cache.tree_core.dec_full_pin(self.pins[-1])
            self.pins.pop()
        if self.held is not None:
            allocator.free_page_ids(self.held)
            self.held = None
        retired, self.peer = self.peer, None
        self.capacity(scheduler)
        return {"peer": retired}


def recover_prefixes(before, entries, free, minimum, page):
    """Keep complete evicted paths exclusively writable by the successor."""
    # Match by physical page, never by token alone. Keep at least a full
    # admission window for the source even if eviction removed a long edge.
    remaining = set(free)
    budget = len(free) - minimum
    shared = {e[4][0]: i for i, e in enumerate(entries)}
    parents = {-1: -1}
    for i, (parent, tokens, extra, salt, pages) in enumerate(before):
        if parent not in parents:
            continue
        if pages[0] in shared:
            index = shared[pages[0]]
            if entries[index] == [parents[parent], tokens, extra, salt, pages]:
                parents[i] = index
            continue
        if not budget or not remaining.issuperset(pages):
            continue
        selected = pages[:budget]
        if len(selected) == len(pages):
            parents[i] = len(entries)
        entries.append(
            [parents[parent], tokens[: len(selected) * page], extra, salt, selected]
        )
        remaining.difference_update(selected)
        budget -= len(selected)
    unused = [p for p in free if p in remaining]
    # Split any surplus as usual when there are few recoverable pages.
    reserve = min(len(unused), len(free) - len(free) // 2)
    return unused[reserve:], unused[:reserve]


def leaves(entries):
    parents = {entry[0] for entry in entries}
    return (i for i in range(len(entries)) if i not in parents)


def offer_layout(path: Path, digest: str) -> tuple:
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
    window = offer.get("window")
    if window is not None:
        # A missing SWA window can shorten the prefix even with identical
        # full KV. Require agreement on each live span, ignoring local IDs.
        window = (
            window["count"],
            len(window["free"]),
            {
                (paths[i].digest(), len(edge))
                for i, edge in enumerate(window["pages"])
                if edge
            },
        )
    return (
        offer["page"],
        len(offer["free"]),
        {paths[i].digest() for i in leaves(entries)},
        {paths[i].digest() for i in leaves(entries[: offer.get("shared")])},
        window,
    )


def validate_offer(offer, count, page):
    entries = offer["entries"]
    shared = offer.get("shared", len(entries))
    if (
        offer["count"] != count
        or offer["page"] != page
        or type(shared) is not int
        or not 0 <= shared <= len(entries)
        or (not offer["free"] and shared == len(entries))
    ):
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


def _map_pool(state, rank, layout, size, device):
    import fcntl

    from ..xavier.backends.torch.cuda_ipc import import_caches

    path = state.path
    if state.staging:
        previous = path.parent / uuid.UUID(hex=(path / "source").read_text()).hex
        if json.loads((previous / f"{rank}.ready").read_text()) != layout:
            raise ValueError(f"SGLang KV layout changed on rank {rank}")
    else:
        write_record(path / f"{rank}.bytes", size)
        deadline = time.monotonic() + 180
        while not (path / "pool_ready").exists():
            if (path / "unsupported").exists():
                return None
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
    return raw


def _buffers(original, pool):
    import torch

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
    raw = _map_pool(state, rank, layout, size, device)
    if raw is None:
        return original(pool)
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
        if state.window:
            state.reset(allocator.full_attn_allocator)
            state.window.reset(allocator.swa_attn_allocator)
        else:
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
    "mem_cache.allocator.swa.SWATokenToKVPoolAllocator.clear": _clear,
    "managers.tp_worker.TpModelWorker.get_worker_info": _worker_info,
    # The load inquirer captures the startup limit after the checker is built.
    "managers.scheduler.Scheduler.init_load_inquirer": _init,
    "managers.scheduler.Scheduler.set_internal_state": _dispatch,
    "managers.scheduler.Scheduler.flush_cache": _flush,
}
