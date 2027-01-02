# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Snapshot an idle SGLang scheduler's HiCache radix tree."""

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def validate_mla_pools(storage, identity: dict) -> None:
    """Only accept SRT's replicated, page-addressable CUDA pool layouts."""
    kind = identity.get("mla_model")
    layouts = storage._layouts
    anchor = layouts["kv"]
    if kind in ("deepseek_v4", "deepseek_v41"):
        if (
            anchor["page_bytes"]
            or "swa" not in layouts
            or not any(f"deepseek_v4_c{n}" in layouts for n in (1, 2, 4, 128))
        ):
            raise ValueError(
                "DeepSeek V4 handoff requires compressed and paged SWA pools"
            )
    elif kind in ("deepseek_v2", "deepseek_v3", "glm_moe_dsa"):
        expected = {"kv", "indexer"} if kind == "glm_moe_dsa" else {"kv"}
        if set(layouts) != expected or not anchor["page_bytes"]:
            raise ValueError("Missing or unexpected SGLang MLA or DSA pools")
        if "indexer" in layouts:
            pool = storage._registered("indexer")
            types = identity.get("indexer_types")
            local = (
                types[pool.start_layer : pool.end_layer]
                if types
                else ["full"] * anchor["layer_num"]
            )
            live = [i for i, t in enumerate(local) if t != "shared"]
            if (
                len(local) != anchor["layer_num"]
                or not live
                or list(pool._live_target_layers) != live
                or len(live) != pool.layer_num
            ):
                raise ValueError("GLM indexer layers differ from the checkpoint")
    else:
        raise ValueError("Unsupported SGLang MLA model for replica handoff")
    for name, layout in layouts.items():
        pool = storage._registered(name)
        if (
            layout["layout"] != "layer_first"
            or layout["page_size"] != anchor["page_size"]
            or getattr(pool, "_is_dummy", False)
            or getattr(pool, "_layer_shard_enabled", False)
            or (name != "kv" and not layout["page_bytes"])
        ):
            raise ValueError(f"Unsupported SGLang replica handoff pool: {name}")


def _slot_fields(ple, conv_dtype, start, end):
    # SRT stores one short-convolution buffer per local PLE layer and a
    # single n-gram context on each stage owning any of those layers.
    if not ple:
        return []
    fields = [
        (conv_dtype, tuple(ple["shape"]))
        for layer in ple["layers"]
        if start <= layer < end
    ]
    if fields and ple["context"]:
        fields.append((torch.long, (ple["context"],)))
    return fields


def hybrid_layouts(storage, identity: dict) -> dict:
    """Describe the largest full and recurrent pools across all PP stages."""
    from sglang.srt.distributed.utils import get_pp_indices

    from .config import DEFAULT_PAGE_SIZE

    layers = identity["hybrid_layers"]
    spans = [
        get_pp_indices(len(layers), i, storage._pp_size)
        for i in range(storage._pp_size)
    ]
    identity["pipeline_layers"] = spans
    expected = {"kv", "mamba"}
    if identity["qsa"]:
        expected.add("indexer")
    if set(storage._layouts) != expected:
        raise ValueError("Missing or unexpected SGLang hybrid Qwen pools")
    state = storage._registered("mamba")
    # SRT flattens mixed dtypes to uint8. Keep the typed fields in the
    # namespace even if two configurations happen to require the same bytes.
    buffers = (state.buffer_info.temporal, *state.buffer_info.conv)
    identity["state_fields"] = [(str(b.dtype), b.shape[2:]) for b in buffers]
    fields = [
        _slot_fields(identity.get("ple"), state.buffer_info.conv[0].dtype, a, b)
        for a, b in spans
    ]
    local_fields = [(b.dtype, b.shape[1:]) for b in state.slot_state_device_tensors]
    if local_fields != fields[storage._pp_rank]:
        raise ValueError(
            "SGLang PLE checkpoint fields differ from the pipeline partition"
        )
    # Only the owning stage carries PLE bytes. The shared identity already
    # contains the global PLE schema, layer assignment and convolution dtype.
    slot_bytes = [
        sum(dtype.itemsize * math.prod(shape) for dtype, shape in stage)
        for stage in fields
    ]
    layouts = {}
    for name, layout in storage._layouts.items():
        recurrent = name == "mamba"
        kind = "linear_attention" if recurrent else "full_attention"
        counts = [layers[a:b].count(kind) for a, b in spans]
        local = counts[storage._pp_rank]
        size = layout["page_bytes"] - (slot_bytes[storage._pp_rank] if recurrent else 0)
        actual = state.num_mamba_layers if recurrent else layout["layer_num"]
        if (
            not all(counts)
            or actual != local
            or size <= 0
            or size % local
            or layout["layout"] != "page_first"
            or layout["page_size"] != (1 if recurrent else DEFAULT_PAGE_SIZE)
        ):
            raise ValueError(f"Invalid SGLang hybrid Qwen pipeline pool: {name}")
        width = size // local
        layouts[name] = dict(
            layout,
            layer_num=max(counts),
            page_bytes=max(
                width * count + (extra if recurrent else 0)
                for count, extra in zip(counts, slot_bytes)
            ),
        )
    return layouts


def _inventory(root, page_size, full, check, *, window=False, checkpoints=None):
    if checkpoints is not None:
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    pages = {}
    stack = list(root.children.values())
    while stack:
        node = stack.pop()
        data = node.component(full)
        host = data.host_value is not None
        indices = data.host_value if host else data.value
        hashes = node.hash_value
        stack.extend(node.children.values())
        if window:
            # SRT can evict an ancestor's SWA state while retaining FULL.
            # Like BACKUP_STORAGE, associate a live suffix with trailing keys.
            if indices is None:
                continue
            count, extra = divmod(indices.numel(), page_size)
            if not count or extra or not hashes or count > len(hashes):
                raise ValueError("Incomplete SGLang SWA page during scale-in")
            hashes = hashes[-count:]
        elif (
            indices is None
            or not hashes
            or len(hashes) * page_size != len(node.key)
            or indices.numel() != len(node.key)
        ):
            raise ValueError("Incomplete SGLang radix page during scale-in")
        if checkpoints is not None:
            # SRT backs up at most one checkpoint per radix node. A split or
            # evicted node can still own KV pages without a checkpoint.
            state = node.component(ComponentType.MAMBA)
            on_host = state.host_value is not None
            slots = state.host_value if on_host else state.value
            if slots is not None:
                if slots.numel() != 1:
                    raise ValueError("Invalid SGLang Mamba checkpoint slot")
                checkpoints[hashes[-1]] = (on_host, slots)
        for i, key in enumerate(hashes):
            if len(pages) % 4096 == 0:
                check()
            pages[key] = (host, indices[i * page_size : (i + 1) * page_size])
    return pages


def _mla_page(pool, entry) -> bytes:
    """Read exactly the rows SRT mirrors, without allocating or evicting host slots."""
    host, indices = entry
    slots = indices.tolist()
    start = slots[0]
    if (
        start < 0
        or start % pool.page_size
        or slots != list(range(start, start + pool.page_size))
    ):
        raise ValueError("SGLang MLA pages must be aligned and contiguous")
    if not pool.layer_num:
        return b""  # V4's logical FULL anchor owns no tensor.
    if host:
        page = pool.get_data_page(start, flat=True)
    elif hasattr(pool, "device_kv_buffers"):
        # MLA has one latent row per token. Preserve the native storage dtype.
        page = torch.stack(
            [buf[start : start + pool.page_size] for buf in pool.device_kv_buffers]
        )
    else:
        # DSA omits shared-top-k layers. V4 packs compressed KV, index and
        # ring-state buffers into rows addressed by FULL or SWA page number.
        if hasattr(pool, "packed_device_index_buffers"):
            buffers = pool.packed_device_index_buffers
        elif hasattr(pool, "device_page_views"):
            buffers = pool.device_page_views
        else:
            buffers = pool.device_buffers
        page = torch.stack([buf[start // pool.page_size] for buf in buffers])
    return page.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _checkpoint_page(pool, device, entry) -> bytes:
    host, indices = entry
    if host:
        slot = indices.item()
        if not 0 <= slot < pool.size:
            raise ValueError("Invalid SGLang host checkpoint slot")
        return pool.get_data_page(slot, flat=True).numpy().tobytes()
    slot = device._mamba_translate(indices).item()
    info = pool.buffer_info
    if not 0 <= slot < info.temporal.shape[1]:
        raise ValueError("Invalid SGLang device checkpoint slot")
    # Match MambaPoolHost._iter_page_tensors without allocating a host slot.
    fields = [b[:, slot] for b in (info.temporal, *info.conv)]
    fields.extend(b[slot : slot + 1] for b in pool.slot_state_device_tensors)
    return b"".join(
        field.contiguous().view(torch.uint8).cpu().numpy().tobytes() for field in fields
    )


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
        if pool.layout == "page_first":
            page = page.transpose(1, 2)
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
    identity = storage._config.get("identity", {})
    mla = identity.get("mla_model")
    hybrid = identity.get("hybrid_layers")
    root = tree.tree_core.root_node
    pages: dict[str, dict] = {}
    if hybrid:
        pages["mamba"] = {}
        full = _inventory(
            root, tree.page_size, ComponentType.FULL, check, checkpoints=pages["mamba"]
        )
    else:
        full = _inventory(root, tree.page_size, ComponentType.FULL, check)
    pages["kv"] = full
    if mla or hybrid:
        if "swa" in storage._layouts:
            pages["swa"] = _inventory(
                root,
                tree.page_size,
                ComponentType.SWA,
                check,
                window=True,
            )
        for spec in tree.sidecar_pool_specs:
            name, source = str(spec.pool_name), str(spec.indices_from_pool)
            expected = "swa" if name.endswith("_state") else "kv"
            if name in pages or source != expected or source not in pages:
                raise ValueError("Invalid SGLang HiCache sidecar mapping")
            pages[name] = pages[source]
        if pages.keys() != storage._layouts.keys():
            raise ValueError("Incomplete SGLang HiCache sidecar mapping")
    logical = sorted((name, key) for name, group in pages.items() for key in group)
    result = {
        "blocks": len(full),
        "digest": hashlib.sha256(json.dumps(logical).encode()).hexdigest(),
    }
    # SRT replicates MLA over TP. All ranks attest to the inventory, but
    # only lane zero per pipeline stage writes and reserves the shared bytes.
    if mla and storage._tp_rank:
        check()
        return result
    keys = storage._page_keys([storage._entry(name, key) for name, key in logical])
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
                name, prefix = logical[start + i]
                entry = pages[name][prefix]
                if name == "mamba":
                    page = _checkpoint_page(storage._registered(name), device, entry)
                elif mla or name == "indexer":
                    page = _mla_page(storage._registered(name), entry)
                else:
                    kv = device.full_kv_pool if hybrid else device
                    page = _read_page(storage.mem_pool_host, kv, entry)
                missing[key] = storage._replica_page(page, name)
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
        "Confirmed %d reusable KV blocks before scale-in (%d of %d pool pages backfilled)",
        result["blocks"],
        copied,
        len(keys),
    )
    return result
