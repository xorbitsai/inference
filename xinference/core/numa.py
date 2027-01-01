"""Linux CUDA placement. Only the model subpool changes its own affinity."""

import ctypes
import logging
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Dict, FrozenSet, List, Optional, Tuple

if TYPE_CHECKING:
    from .gpu_topology import GpuLinks

logger = logging.getLogger(__name__)
_NODES = Path("/sys/devices/system/node")
_PCI = Path("/sys/bus/pci/devices")
_THREAD_STATUS = Path("/proc/thread-self/status")
_TASKS = Path("/proc/self/task")

NUMA_AWARE_ENV = "XINFERENCE_SCHEDULER_NUMA_AWARE"
NUMA_BIND_ENV = "XINFERENCE_SCHEDULER_NUMA_BIND"
RANK_NUMA_BIND_ENV = "XINFERENCE_SCHEDULER_XOSCAR_RANK_NUMA_BIND"
GPU_TOPOLOGY_ENV = "XINFERENCE_SCHEDULER_GPU_TOPOLOGY"

# Unversioned topology snapshots used a flat list of pending GPU indices.
GPU_RESERVATION_VERSION = 2


def topology_probe_needed(devices: List[int]) -> bool:
    """Binding can use a single device. Placement needs a choice of GPUs."""
    if sys.platform != "linux" or not devices:
        return False
    return (
        os.getenv(NUMA_BIND_ENV) == "1"
        or os.getenv(RANK_NUMA_BIND_ENV) == "1"
        or (
            len(devices) > 1
            and (os.getenv(NUMA_AWARE_ENV) == "1" or os.getenv(GPU_TOPOLOGY_ENV) == "1")
        )
    )


def can_use_numa_topology(
    options: Dict, envs: Optional[Dict[str, str]], cuda_device_order: Optional[str]
) -> bool:
    """Changing the visible group must not invalidate a per-rank engine map."""
    if any(
        options.get(key) is not None
        for key in ("numa_bind_nodes", "numa_bind_cpus", "numa_node")
    ):
        return False
    # Device numbers refer to the Worker's CUDA order, not the Supervisor's.
    return (envs or {}).get("CUDA_DEVICE_ORDER", cuda_device_order) == cuda_device_order


def parse_cpu_list(text: str) -> FrozenSet[int]:
    cpus: set = set()
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return frozenset(cpus)


def local_node_cpus(node: int, nodes: Path, status: Path) -> FrozenSet[int]:
    """Respect both the caller's CPU affinity and the container memory mask."""
    allowed = re.search(r"^Mems_allowed_list:[ \t]*(.*)$", status.read_text(), re.M)
    if not allowed or node not in parse_cpu_list(allowed[1]):
        return frozenset()
    cpus = parse_cpu_list((nodes / f"node{node}" / "cpulist").read_text())
    return cpus.intersection(os.sched_getaffinity(0))


def _cuda_pci_addresses() -> List[str]:
    """Run in a short-lived interpreter so cuInit never touches the Worker."""
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        return []
    addresses = []
    for index in range(count.value):
        device = ctypes.c_int()
        bus_id = ctypes.create_string_buffer(32)
        if driver.cuDeviceGet(
            ctypes.byref(device), index
        ) or driver.cuDeviceGetPCIBusId(bus_id, len(bus_id), device):
            return []
        addresses.append(bus_id.value.decode("ascii").lower())
    return addresses


def discover_gpu_topology(devices: List[int]) -> Tuple[Dict[int, int], "GpuLinks"]:
    """Probe once per Worker. CUDA and NVML ordinals can differ.

    Use the model's device numbering, including non-contiguous or reordered
    CUDA_VISIBLE_DEVICES. A missing or ambiguous mapping leaves placement alone.
    """
    nodes: Dict[int, int] = {}
    links: "GpuLinks" = {}
    if not topology_probe_needed(devices):
        return nodes, links
    probe_links = len(devices) > 1 and os.getenv(GPU_TOPOLOGY_ENV) == "1"
    try:
        online = parse_cpu_list((_NODES / "online").read_text())
    except (OSError, ValueError):
        online = frozenset()
    if not online and not probe_links:
        return nodes, links
    try:
        from ..device_utils import get_available_device_env_name

        if get_available_device_env_name() != "CUDA_VISIBLE_DEVICES":
            return nodes, links
        if len(online) == 1:
            # A single-node worker is just as local as a group on a larger host.
            nodes = dict.fromkeys(devices, next(iter(online)))
            if not probe_links:
                return nodes, links
        visible = ",".join(map(str, devices))
        output = subprocess.check_output(
            [sys.executable, "-IS", __file__],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        )
        addresses = output.splitlines()
        if len(addresses) != len(devices) or not all(
            re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", address)
            for address in addresses
        ):
            return nodes, links
        by_device = dict(zip(devices, addresses))
        if probe_links:
            from .gpu_topology import discover_gpu_links

            links = discover_gpu_links(by_device)
        if len(online) > 1:
            for dev, address in by_device.items():
                node = int((_PCI / address / "numa_node").read_text())
                if node in online:
                    nodes[dev] = node
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        logger.debug("GPU topology unavailable", exc_info=True)
    return nodes, links


def _prefer_memory(node: int) -> None:
    """Prefer local pages for future allocations without replacing a user policy."""
    numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
    policy = ctypes.c_int()
    if numa.get_mempolicy(ctypes.byref(policy), None, 0, None, 0) != 0:
        raise OSError(ctypes.get_errno(), "get_mempolicy failed")
    if policy.value != 0:  # MPOL_DEFAULT
        return

    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    mask = (ctypes.c_ulong * (node // bits + 1))()
    mask[node // bits] = 1 << (node % bits)
    # MPOL_PREFERRED permits fallback when the local node is full.
    if numa.set_mempolicy(1, mask, ctypes.c_ulong(len(mask) * bits + 1)) != 0:
        raise OSError(ctypes.get_errno(), "set_mempolicy failed")


def _bind_existing_threads(cpus: FrozenSet[int]) -> None:
    """Imports can start thread pools before Xoscar runs its preload hooks."""
    current = threading.get_native_id()
    try:
        tasks = list(_TASKS.iterdir())
    except OSError:
        logger.debug("Cannot enumerate model threads", exc_info=True)
        return
    for task in tasks:
        if not task.name.isdecimal():
            continue
        tid = int(task.name)
        if tid == current:
            continue
        try:
            allowed = os.sched_getaffinity(tid)
            target = cpus.intersection(allowed)
            if target and target != allowed:
                os.sched_setaffinity(tid, target)
        except ProcessLookupError:
            # The thread exited after enumeration.
            continue
        except OSError:
            logger.debug("Cannot bind model thread %d", tid, exc_info=True)


def bind_model_to_node(node: int) -> None:
    """Constrain this model's threads and prefer local memory for future allocations."""
    try:
        if len(parse_cpu_list((_NODES / "online").read_text())) < 2:
            return
        cpus = local_node_cpus(node, _NODES, _THREAD_STATUS)
        if not cpus:
            return
        os.sched_setaffinity(0, cpus)
    except (OSError, ValueError, AttributeError):
        logger.debug("Cannot bind model CPUs to NUMA node %d", node, exc_info=True)
        return
    _bind_existing_threads(cpus)
    try:
        _prefer_memory(node)
    except (OSError, AttributeError):
        # Containers can allow sched_setaffinity while denying memory policies.
        logger.debug("Cannot prefer NUMA node %d for model memory", node, exc_info=True)


if __name__ == "__main__":
    print("\n".join(_cuda_pci_addresses()))
