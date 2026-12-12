# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Bounded assembly of canonical pages written by tensor/pipeline workers."""

import time
from collections import OrderedDict

import numpy as np

from ...parallel import ParallelKV


class CanonicalFragments:
    """Only complete model pages enter the existing immutable prefix store."""

    def put_fragment(
        self, namespace, writer, topology, shard, coverage, keys, pages, start=0
    ):
        model = self._canonical_contract
        plan = ParallelKV(*topology)
        local, expected = plan.fragment(model, shard, coverage.get("layers", ()))
        if (
            namespace != model.fingerprint
            or expected != coverage
            or not isinstance(writer, str)
            or not 0 < len(writer) <= 256
            or not isinstance(keys, (list, tuple))
            or len(keys) > 4096
            or len(set(keys)) != len(keys)
            or any(
                not isinstance(key, str)
                or len(key) != 64
                or any(c not in "0123456789abcdef" for c in key)
                for key in keys
            )
            or type(start) is not int
            or not 0 <= start <= len(keys)
            or len(pages) != len(keys) - start
            or any(
                type(page) is not bytes
                or len(page) != local.num_layers * local.layer_nbytes
                for page in pages
            )
        ):
            raise ValueError("Invalid canonical Xavier fragment geometry")
        pending = getattr(self, "_canonical_fragments", None)
        if pending is None:
            pending = self._canonical_fragments = OrderedDict()
        now = time.monotonic()
        if getattr(self, "_closed", False):
            return [False] * len(keys)
        for identity, entry in list(pending.items()):
            if entry["deadline"] <= now:
                del pending[identity]
        page_bytes = model.num_layers * model.layer_nbytes
        # An independent transfer arena, bounded like the existing RPC batches.
        capacity = max(page_bytes, min(32 << 20, self.capacity_bytes // 2))
        used = sum(entry["reserved"] for entry in pending.values())
        result = [True] * start
        for index, page in enumerate(pages, start):
            identity = writer, keys[index]
            entry = pending.get(identity)
            if entry is not None and entry["topology"] != tuple(topology):
                raise ValueError("Xavier fragment writer changed topology")
            if entry is None:
                while used + page_bytes > capacity:
                    _, evicted = pending.popitem(last=False)
                    used -= evicted["reserved"]
                entry = {
                    "topology": tuple(topology),
                    "parts": {},
                    "bytes": 0,
                    "reserved": page_bytes,
                    "deadline": now + 30,
                }
                used += page_bytes
            if shard not in entry["parts"]:
                duplicate = next(
                    (
                        raw
                        for previous, raw in entry["parts"].values()
                        if previous == coverage
                    ),
                    None,
                )
                if duplicate is not None and duplicate != page:
                    raise ValueError("Replicated Xavier KV heads disagree")
                size = len(page) if duplicate is None else 0
                if entry["bytes"] + size > entry["reserved"]:
                    raise ValueError("Xavier fragment coverage exceeds one model page")
                entry["parts"][shard] = coverage, (
                    page if duplicate is None else duplicate
                )
                entry["bytes"] += size
                pending[identity] = entry
            elif entry["parts"][shard][0] != coverage:
                raise ValueError("Xavier fragment writer changed layer coverage")
            if len(entry["parts"]) == plan.size:
                # Remove before publishing: no retry can observe partial bytes.
                del pending[identity]
                used -= entry["reserved"]
                full = self._assemble_fragments(model, entry["parts"])
                flags = self.put(namespace, keys[: index + 1], [full], index)
                result.append(bool(flags and all(flags)))
            else:
                result.append(True)  # staged, still invisible to prefix readers
        return result

    @staticmethod
    def _assemble_fragments(model, parts):
        data = np.empty(
            (model.num_layers, 2, model.block_size, model.num_kv_heads, model.head_dim),
            dtype="<u2",
        )
        covered = np.zeros((model.num_layers, model.num_kv_heads), dtype=bool)
        for coverage, raw in parts.values():
            layers = coverage["layers"]
            start, count = coverage["head_start"], coverage["heads"]
            values = np.frombuffer(raw, dtype="<u2").reshape(
                len(layers), 2, model.block_size, count, model.head_dim
            )
            overlap = covered[layers, start : start + count]
            previous = data[layers, :, :, start : start + count]
            if overlap.any() and not np.array_equal(
                np.moveaxis(previous, 3, 1)[overlap],
                np.moveaxis(values, 3, 1)[overlap],
            ):
                raise ValueError("Replicated Xavier KV heads disagree")
            data[layers, :, :, start : start + count] = values
            covered[layers, start : start + count] = True
        if not covered.all():
            raise ValueError("Xavier fragments do not cover the complete model page")
        return data.tobytes()


def select_fragment(page, model, coverage):
    data = np.frombuffer(page, dtype="<u2").reshape(
        model.num_layers, 2, model.block_size, model.num_kv_heads, model.head_dim
    )
    start, count = coverage["head_start"], coverage["heads"]
    return np.ascontiguousarray(
        data[coverage["layers"], :, :, start : start + count]
    ).tobytes()
