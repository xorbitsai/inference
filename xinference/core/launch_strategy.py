# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random
from abc import ABC, abstractmethod
from enum import Enum, auto
from itertools import combinations
from math import comb
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import xoscar as xo

if TYPE_CHECKING:
    from .supervisor import WorkerStatus


def unreserved_gpu_indices(alloc: Dict, devices: Iterable[int]) -> Set[int]:
    exclusive = {int(dev) for dev in alloc.get("exclusive") or ()}
    return {int(dev) for dev in devices} - exclusive


class GpuLocality(Enum):
    UNKNOWN = auto()
    LOCAL = auto()
    CROSS_NUMA = auto()


class GpuGroup(NamedTuple):
    devices: List[int]
    locality: GpuLocality
    links: Tuple[int, ...] = ()


def _numa_group(
    ranked: Sequence[Tuple[int, ...]], n_gpu: int, numa_nodes: Optional[Dict]
) -> GpuGroup:
    """Break load ties in favor of a known single-node group.

    Each tuple ends in the device ID. Keep all preceding sort keys, including
    the Worker's running-model count. Only ties at the cutoff can be swapped.
    """
    default = [rank[-1] for rank in ranked[:n_gpu]]
    if n_gpu < 2 or len(default) < n_gpu or not isinstance(numa_nodes, dict):
        return GpuGroup(default, GpuLocality.UNKNOWN)

    cutoff = ranked[n_gpu - 1][:-1]
    groups: Dict[int, List[int]] = {}
    required_nodes: Set[int] = set()
    for rank in ranked:
        load, dev = rank[:-1], rank[-1]
        if load > cutoff:
            break
        node = numa_nodes.get(dev, numa_nodes.get(str(dev)))
        if type(node) is not int or node < 0:
            return GpuGroup(default, GpuLocality.UNKNOWN)
        if load < cutoff:
            required_nodes.add(node)
        groups.setdefault(node, []).append(dev)

    for node, group in groups.items():
        if len(group) >= n_gpu and required_nodes.issubset({node}):
            return GpuGroup(group[:n_gpu], GpuLocality.LOCAL)
    return GpuGroup(default, GpuLocality.CROSS_NUMA)


def select_gpu_group(
    ranked: Sequence[Tuple[int, ...]],
    n_gpu: int,
    numa_nodes: Optional[Dict],
    links: Optional[Dict] = None,
) -> GpuGroup:
    """Compare weakest links first, then NUMA, preserving all load keys."""
    fallback = _numa_group(ranked, n_gpu, numa_nodes)
    if not isinstance(links, dict) or not links or n_gpu < 2 or n_gpu > len(ranked):
        return fallback
    cutoff = ranked[n_gpu - 1][:-1]
    required = [r[-1] for r in ranked if r[:-1] < cutoff]
    tied = [r[-1] for r in ranked if r[:-1] == cutoff]
    count = n_gpu - len(required)
    # Bound work on the Supervisor event loop even for large GPU fabrics.
    if (
        max(comb(len(required) + len(tied), 2), comb(len(tied), count) * comb(n_gpu, 2))
        > 65536
    ):
        return fallback

    eligible = required + tied
    strengths = {}
    rows = {dev: links.get(dev, links.get(str(dev))) for dev in eligible}
    for a, b in combinations(eligible, 2):
        row, reverse = rows[a], rows[b]
        if not isinstance(row, dict) or not isinstance(reverse, dict):
            return fallback
        strength = row.get(b, row.get(str(b)))
        if (
            type(strength) is not int
            or strength <= 0
            or strength != reverse.get(a, reverse.get(str(a)))
        ):
            return fallback
        strengths[a, b] = strength

    best = fallback
    for extra in combinations(tied, count):
        group = required + list(extra)
        score = tuple(sorted(strengths[pair] for pair in combinations(group, 2)))
        if score < best.links:
            continue
        locality = fallback.locality
        if locality is GpuLocality.LOCAL and numa_nodes:
            if len({numa_nodes.get(d, numa_nodes.get(str(d))) for d in group}) > 1:
                locality = GpuLocality.CROSS_NUMA
        if score > best.links or (
            locality is GpuLocality.LOCAL and best.locality is not locality
        ):
            best = GpuGroup(group, locality, score)
    return best


def reserve_gpu_slots(alloc: Dict, gpu_idx: Iterable[int]) -> None:
    """Record local GPU reservations while preserving string/int key conventions."""
    models = alloc.setdefault("models", {})
    for dev in gpu_idx:
        key: Union[int, str] = (
            dev if dev in models or str(dev) not in models else str(dev)
        )
        models.setdefault(key, [])
        models[key].append("__reserved__")


def reserve_free_gpu_slots(alloc: Dict, n_gpu: int) -> None:
    """Reserve free non-shared GPU slots in a local allocation snapshot."""
    if not alloc or alloc.get("allow_multi_replica_per_gpu", False) or n_gpu <= 0:
        return
    models = alloc.get("models") or {}
    user_specified = alloc.get("user_specified") or {}
    free_devs = [
        dev
        for dev in sorted(unreserved_gpu_indices(alloc, alloc.get("total") or ()))
        if not (
            models.get(dev)
            or models.get(str(dev))
            or user_specified.get(dev)
            or user_specified.get(str(dev))
        )
    ]
    if free_devs:
        selected = free_devs[:n_gpu]
        topology = alloc.get("scheduler_topology")
        if n_gpu > 1 and topology:
            selected = select_gpu_group(
                [(0, dev) for dev in free_devs],
                n_gpu,
                topology.get("numa_nodes"),
                topology.get("gpu_links"),
            ).devices
        reserve_gpu_slots(alloc, selected)


class LaunchStrategy(ABC):
    """
    Base class for model replica launch strategies.
    """

    @abstractmethod
    def select_worker(
        self, worker_candidates: List[Dict], n_gpu: Optional[int] = None
    ) -> Tuple[xo.ActorRefType, Optional[List[int]]]:
        """
        Pick a worker and the gpu_idx list for the next replica.

        Args:
            worker_candidates: List of dicts that contain at least `ref` (worker ref)
            `count` (current load), and optionally `alloc` (GPU allocation snapshot).
            n_gpu: Optional requested GPU count for this replica.

        Returns:
            worker_ref, gpu_idx list (None lets worker decide).
        """


class IdleFirstLaunchStrategy(LaunchStrategy):
    """
    Count-based scheduler: choose the (worker, gpu) slot with the fewest active models.
    Ignores memory; falls back to least-loaded worker if no GPU allocation snapshot is available.
    """

    def __init__(self, worker_status: Dict[str, "WorkerStatus"]):
        self._worker_status = worker_status
        self._fallback_load: Dict[str, int] = {}

    def _select_least_loaded_gpu(
        self, worker_candidates: List[Dict], n_gpu: int
    ) -> Optional[Tuple[xo.ActorRefType, List[int]]]:
        best = None
        choices = []
        # Only a Worker opting into placement publishes scheduler_topology.
        # Ignore older raw device metadata in mixed-version clusters.
        use_topology = n_gpu > 1 and any(
            (c.get("alloc") or {}).get("scheduler_topology") for c in worker_candidates
        )
        for candidate in worker_candidates:
            ref = candidate["ref"]
            alloc = candidate.get("alloc")
            if not alloc:
                continue
            total = alloc.get("total", [])
            models = alloc.get("models", {})
            user_specified = alloc.get("user_specified", {})
            allow_share = alloc.get("allow_multi_replica_per_gpu", True)
            if total:
                dev_iter = total
            else:
                dev_iter = []
                keys = set(models.keys())
                keys.update(user_specified.keys())
                for dev_key in keys:
                    try:
                        dev_iter.append(int(dev_key))
                    except Exception:
                        continue
            loads = []
            for dev in unreserved_gpu_indices(alloc, dev_iter):
                models_on_dev = models.get(dev, models.get(str(dev), []))
                load = len(models_on_dev)
                load += len(user_specified.get(dev, user_specified.get(str(dev), [])))
                if not allow_share and load > 0:
                    continue
                loads.append((load, dev))
            if len(loads) < n_gpu:
                continue
            loads.sort(key=lambda x: (x[0], x[1]))
            selected = loads[:n_gpu]
            score = (sum(load for load, _ in selected), ref.address)
            if use_topology:
                choices.append(
                    (score[0], loads, alloc.get("scheduler_topology") or {}, ref)
                )
            elif best is None or score < best[0]:
                best = (score, ref, [dev for _, dev in selected])
        if not use_topology:
            return (best[1], best[2]) if best else None
        if not choices:
            return None

        # Don't penalize a legacy Worker or let an unknown candidate make
        # pairwise comparisons depend on shuffle order.
        tied = []
        minimum = min(choice[0] for choice in choices)
        for load, loads, topology, ref in choices:
            if load != minimum:
                continue
            group = select_gpu_group(
                loads, n_gpu, topology.get("numa_nodes"), topology.get("gpu_links")
            )
            tied.append((group, ref))
        if all(group.links for group, _ in tied):
            strongest = max(group.links for group, _ in tied)
            tied = [c for c in tied if c[0].links == strongest]
        elif any(group.links for group, _ in tied):
            # Comparing an optimized cross-node group with an unreported
            # fabric could penalize the only worker that supplied links.
            tied = [
                (_numa_group(loads, n_gpu, topology.get("numa_nodes")), ref)
                for load, loads, topology, ref in choices
                if load == minimum
            ]
        if all(group.locality is not GpuLocality.UNKNOWN for group, _ in tied):
            tied = [c for c in tied if c[0].locality is GpuLocality.LOCAL] or tied
        group, ref = min(tied, key=lambda c: c[1].address)
        return ref, group.devices

    def _reserve_slot(
        self, worker_candidates: List[Dict], ref: xo.ActorRefType, dev: int
    ):
        """
        Update local snapshot so subsequent replicas see the reserved slot.
        """
        for candidate in worker_candidates:
            if candidate["ref"] != ref:
                continue
            reserve_gpu_slots(candidate.setdefault("alloc", {}), (dev,))
            break

    def select_worker(
        self, worker_candidates: List[Dict], n_gpu: Optional[int] = None
    ) -> Tuple[xo.ActorRefType, Optional[List[int]]]:
        random.shuffle(worker_candidates)

        # Use allocation snapshot to pick the least-loaded GPU slot.
        requested_gpu = n_gpu if isinstance(n_gpu, int) and n_gpu > 0 else 1
        gpu_choice = self._select_least_loaded_gpu(worker_candidates, requested_gpu)
        if gpu_choice is not None:
            ref, gpu_idx = gpu_choice
            # Update local snapshot to reflect the reservation.
            for dev in gpu_idx:
                self._reserve_slot(worker_candidates, ref, dev)
            return ref, gpu_idx

        # Fallback: least-loaded worker by count, stable by address.
        for candidate in worker_candidates:
            self._fallback_load.setdefault(candidate["ref"].address, 0)
        worker_candidates.sort(key=lambda x: (x["count"], x["ref"].address))
        min_count = worker_candidates[0]["count"]
        least_loaded = [c for c in worker_candidates if c["count"] == min_count]
        chosen = random.choice(least_loaded)
        self._fallback_load[chosen["ref"].address] += 1
        return chosen["ref"], None
