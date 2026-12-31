# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Transfer SRT's paged sliding windows independently of the full radix pool."""


def _minimum(scheduler, page):
    from sglang.srt.mem_cache.prefill_budget import estimate_swa_kv_tokens

    limit = scheduler.chunked_prefill_size
    budget = estimate_swa_kv_tokens(
        (scheduler.max_req_len + page - 1) // page * page,
        0,
        sliding_window_size=scheduler.tree_cache.sliding_window_size,
        page_size=page,
        allocation_limit=limit if limit and limit > 0 else None,
    )
    # SRT admits only if needed < remaining_swa, including at a page boundary.
    return (budget // page + 1) * page


def prepare(scheduler, page):
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    tree = scheduler.tree_cache
    allocator = scheduler.token_to_kv_pool_allocator.swa_attn_allocator
    minimum = _minimum(scheduler, page)
    deficit = minimum * 2 - allocator.available_size()
    if deficit > 0:
        if tree.swa_evictable_size() < deficit:
            raise ValueError("Insufficient SGLang SWA pages for live handoff")
        tree.evict(EvictParams(swa_num_tokens=deficit))
        if allocator.available_size() < minimum * 2:
            raise ValueError("SGLang SWA eviction did not release enough pages")


def _pin(rank, core, node):
    from sglang.srt.mem_cache.base_prefix_cache import IncLockRefResult
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    # Full pins protect compressed KV and index pages, but SRT can evict SWA
    # independently. Keep each window's split-safe boundary receipt.
    component = core.components_by_type[ComponentType.SWA]
    receipt = component.acquire_component_lock(node, IncLockRefResult())
    rank.window_pins.append((node, receipt.to_dec_params()))


def _validate(window, offer, nodes):
    pages = offer["pages"]
    free = offer["free"]
    if offer["count"] != window.count or len(pages) != len(nodes) or not free:
        raise ValueError("Incompatible SGLang SWA geometry")
    ids = list(free)
    for edge, node in zip(pages, nodes):
        if edge and len(edge) * window.page != len(node.key):
            raise ValueError("Incomplete SGLang SWA edge")
        ids.extend(edge)
    if len(set(ids)) != len(ids) or any(
        type(i) is not int or not 0 <= i < window.count for i in ids
    ):
        raise ValueError("Overlapping or out-of-range SWA pages")
    return set(ids)


def lend(rank, scheduler, nodes):
    import torch
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    window = rank.window
    tree = scheduler.tree_cache
    allocator = scheduler.token_to_kv_pool_allocator
    swa = allocator.swa_attn_allocator
    count = swa.available_size() // window.page // 2
    tokens = swa.alloc(count * window.page)
    if tokens is None:
        raise RuntimeError("Failed to reserve SGLang SWA pages")
    window.held = tokens[:: window.page] // window.page
    # A missing window is a tombstone, not a mapping to page zero.
    edges = [[] for _ in nodes]
    live = []
    full = []
    values = []
    for i, node in enumerate(nodes):
        value = node.component(ComponentType.SWA).value
        if value is None:
            continue
        if len(node.key) != value.numel():
            raise ValueError("Incomplete SGLang SWA node")
        _pin(rank, tree.tree_core, node)
        live.append(i)
        full.append(node.component(ComponentType.FULL).value)
        values.append(value)
    if values:
        slots = torch.cat(values)
        if not torch.equal(
            allocator.translate_loc_from_full_to_swa(torch.cat(full)), slots
        ):
            raise ValueError("Stale SGLang SWA mapping")
        rows = slots.reshape(-1, window.page).cpu()
        ids = rows[:, 0] // window.page
        if not torch.equal(
            rows, ids[:, None] * window.page + torch.arange(window.page)
        ):
            raise ValueError("Noncontiguous SGLang SWA page")
        relative = (ids - window.first).tolist()
        offset = 0
        for i in live:
            end = offset + len(nodes[i].key) // window.page
            edges[i] = relative[offset:end]
            offset = end
    offer = dict(
        pages=edges, count=window.count, free=(window.held - window.first).tolist()
    )
    owned = _validate(window, offer, nodes)
    if tree.swa_protected_size() != (len(owned) - count) * window.page:
        raise RuntimeError("SGLang failed to pin all SWA pages")
    return offer


def accept(rank, scheduler, offer, nodes):
    import torch
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    window = rank.window
    owned = _validate(window, offer, nodes)
    # The target can have a different chunked prefill limit.
    if len(offer["free"]) * window.page < _minimum(scheduler, window.page):
        raise ValueError("Insufficient SGLang SWA pages on the replacement")
    allocator = scheduler.token_to_kv_pool_allocator
    swa = allocator.swa_attn_allocator
    tree = scheduler.tree_cache
    core = tree.tree_core

    def ids(relative):
        return (
            torch.tensor(relative, device=swa.device, dtype=torch.int64) + window.first
        )

    window.held = ids(sorted(set(range(window.count)) - owned))
    swa.free_pages = ids(offer["free"])
    window.staging = False
    pages = ids([p for edge in offer["pages"] for p in edge])
    slots = (
        pages[:, None] * window.page + torch.arange(window.page, device=swa.device)
    ).flatten()
    offset = 0
    for node, edge in zip(nodes, offer["pages"]):
        if not edge:
            continue
        end = offset + len(node.key)
        value = slots[offset:end]
        allocator.set_full_to_swa_mapping(
            node.component(ComponentType.FULL).value, value
        )
        core.set_component_device_value(node.id, ComponentType.SWA, value)
        _pin(rank, core, node)
        offset = end
    if (
        tree.swa_protected_size() != offset
        or swa.available_size() != len(offer["free"]) * window.page
    ):
        raise RuntimeError("SGLang SWA import changed page ownership")


def reclaim(rank, scheduler):
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    component = scheduler.tree_cache.tree_core.components_by_type[ComponentType.SWA]
    while rank.window_pins:
        node, receipt = rank.window_pins[-1]
        component.release_component_lock(node, receipt)
        rank.window_pins.pop()
    window = rank.window
    if window.held is not None:
        scheduler.token_to_kv_pool_allocator.swa_attn_allocator.free_page_ids(
            window.held
        )
        window.held = None
