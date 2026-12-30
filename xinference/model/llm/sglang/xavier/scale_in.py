# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Snapshot an idle SGLang scheduler's dense HiCache radix tree."""

import hashlib
import logging
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def _inventory(root, page_size, full, check):
    pages = {}
    stack = list(root.children.values())
    while stack:
        node = stack.pop()
        data = node.component(full)
        host = data.host_value is not None
        indices = data.host_value if host else data.value
        hashes = node.hash_value
        if (
            indices is None
            or not hashes
            or len(hashes) * page_size != len(node.key)
            or indices.numel() != len(node.key)
        ):
            raise ValueError("Incomplete SGLang radix page during scale-in")
        for i, key in enumerate(hashes):
            if len(pages) % 4096 == 0:
                check()
            pages[key] = (host, indices[i * page_size : (i + 1) * page_size])
        stack.extend(node.children.values())
    return pages


def _read_page(pool, device, entry) -> bytes:
    host, indices = entry
    if host:
        page = pool.get_data_page(indices[0].item(), flat=True)
    else:
        # SRT's dense host layout is [K/V, layer, token, head, dim].
        # A write-back node may never have had a host slot. Copy it without
        # evicting any host-only paths or changing the donor's radix tree.
        layers = device.get_cpu_copy(indices)
        page = torch.stack(
            [
                torch.stack(
                    [torch.cat([chunk[k] for chunk in layer]) for layer in layers]
                )
                for k in (0, 1)
            ]
        )
    return page.contiguous().view(torch.uint8).numpy().tobytes()


def preserve(scheduler, lease: str, deadline: float, command: Path) -> dict:
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("SGLang KV handoff timed out")
        if not command.exists():
            raise RuntimeError("SGLang KV handoff was cancelled")

    def rpc(method, *args):
        check()
        result = storage._rpc(method, storage._namespace, *args, deadline=deadline)
        check()
        return result

    check()
    tree = scheduler.tree_cache
    if not scheduler.is_fully_idle():
        raise RuntimeError("SGLang has pending requests or HiCache transfers")
    storage = tree.cache_controller.storage_backend
    device = scheduler.token_to_kv_pool_allocator.get_kvcache()
    pages = _inventory(
        tree.tree_core.root_node, tree.page_size, ComponentType.FULL, check
    )
    logical = sorted(pages)
    keys = storage._page_keys([storage._entry("kv", key) for key in logical])
    native = storage._config["scale_in"] == "native"
    if native:
        for start in range(0, len(keys), 4096):
            if not rpc("prepare_scale_in", keys[start : start + 4096], lease):
                raise RuntimeError("Native Xavier cannot reserve all SGLang KV pages")
    copied = 0
    step = storage._batch_size
    for start in range(0, len(keys), step):
        batch = keys[start : start + step]
        found = rpc("verified_pages", batch)
        missing = {}
        for i, (key, hit) in enumerate(zip(batch, found, strict=True)):
            if not hit:
                # A synchronous device copy can consume the remaining budget.
                # Do not start another page after revocation or timeout.
                check()
                missing[key] = storage._replica_page(
                    _read_page(storage.mem_pool_host, device, pages[logical[start + i]])
                )
        copied += len(missing)
        while missing:
            saved = rpc("put", list(missing), list(missing.values()))
            missing = {
                k: missing[k] for k, ok in zip(missing, saved, strict=True) if not ok
            }
            if missing:
                if native:
                    raise RuntimeError("Native Xavier lost its KV reservation")
                time.sleep(max(0, min(0.1, deadline - time.monotonic())))
    # Confirm after filling all batches. Pinning an early LMCache L1 batch
    # before its disk write completes can starve later uploads of staging slots.
    for start in range(0, len(keys), 4096):
        if not rpc("reserve_scale_in", keys[start : start + 4096], lease):
            raise RuntimeError("Xavier could not reserve every SGLang KV page")
    check()
    logger.info(
        "Confirmed %d reusable KV blocks before scale-in (%d backfilled)",
        len(keys),
        copied,
    )
    return {
        "blocks": len(keys),
        "digest": hashlib.sha256("".join(logical).encode()).hexdigest(),
    }
