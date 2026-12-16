"""Find the CPUs next to a host allocation, and keep its pages in place.

Copying from memory on another NUMA node can be several times slower while the
GPUs are transferring. The kernel reports page placement in
``/proc/self/numa_maps``. Unlike ``move_pages``, reading it needs no capability,
so it also works under Docker's default seccomp profile.

Automatic NUMA balancing unmaps pages in turn to learn who uses them. Each page
of a long-lived cache then faults on its next use, and pinned pages cannot move
anyway. Reading 7 GB into such a cache took 1.7 million faults. The kernel skips
memory that has an explicit policy.
"""

import bisect
import ctypes
import logging
import mmap
import os
import platform
import re
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

# Smaller mappings are not worth recording.
_MIN_MAPPING_BYTES = 64 << 20
# Below this share on one node, the memory is spread and no node is preferable.
_MIN_NODE_SHARE = 0.8
_NODES = Path("/sys/devices/system/node")
_BALANCING = Path("/proc/sys/kernel/numa_balancing")
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}
_MPOL_BIND = 2
_MADV_DONTFORK = 10

logger = logging.getLogger(__name__)


def parse_cpu_list(text: str) -> FrozenSet[int]:
    cpus: set = set()
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return frozenset(cpus)


def parse_numa_maps(lines) -> List[Tuple[int, Optional[int]]]:
    """Each mapping's start address and its node, None if small or spread."""
    mappings = []
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        pages = {
            int(node): int(count) for node, count in re.findall(r"\bN(\d+)=(\d+)", line)
        }
        size = re.search(r"\bkernelpagesize_kB=(\d+)", line)
        total = sum(pages.values())
        node = None
        if total * int(size.group(1) if size else 4) * 1024 >= _MIN_MAPPING_BYTES:
            largest = max(pages, key=lambda key: pages[key])
            if pages[largest] >= _MIN_NODE_SHARE * total:
                node = largest
        mappings.append((int(fields[0], 16), node))
    return sorted(mappings, key=lambda mapping: mapping[0])


def _mbind(address: int, nbytes: int, nodes: FrozenSet[int]) -> None:
    number = _SYS_MBIND.get(platform.machine())
    if number is None:
        raise OSError("mbind is not known for this machine")
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    mask = (ctypes.c_ulong * (max(nodes) // bits + 1))()
    for node in nodes:
        mask[node // bits] |= 1 << (node % bits)
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(
        ctypes.c_long(number),
        ctypes.c_void_p(address),
        ctypes.c_ulong(nbytes),
        ctypes.c_int(_MPOL_BIND),
        mask,
        ctypes.c_ulong(len(mask) * bits + 1),
        ctypes.c_uint(0),
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def stop_numa_balancing(address: int, nbytes: int) -> bool:
    """Exempt memory from automatic NUMA balancing; False if it still applies.

    The policy allows every node, so it moves nothing and forbids nothing.
    """
    try:
        if _BALANCING.read_text().strip() == "0":
            return True
        nodes = parse_cpu_list((_NODES / "has_memory").read_text())
    except (OSError, ValueError):
        return True  # Not Linux, or a kernel without NUMA balancing.
    if len(nodes) < 2:
        return True
    start = address // mmap.PAGESIZE * mmap.PAGESIZE
    try:
        _mbind(start, address + nbytes - start, nodes)
    except OSError as error:
        logger.warning(
            "Cannot exempt the KV cache from automatic NUMA balancing (%s). Its "
            "reads and writes may be several times slower. Give the container "
            "CAP_SYS_NICE, or set kernel.numa_balancing=0 on the host.",
            error,
        )
        return False
    return True


def keep_from_children(address: int, nbytes: int) -> bool:
    """Leave memory out of forked children; False if they would still get it.

    Fork shares a private mapping by copying on write, but it copies pinned
    pages at once: a child would need as much memory as the whole cache.
    """
    if platform.system() != "Linux":
        return True
    page = mmap.PAGESIZE
    start = (address + page - 1) // page * page
    size = (address + nbytes) // page * page - start
    if size <= 0:
        return True
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.madvise(
        ctypes.c_void_p(start), ctypes.c_size_t(size), ctypes.c_int(_MADV_DONTFORK)
    ):
        logger.warning(
            "Forked children will get a copy of the KV cache (%s)",
            os.strerror(ctypes.get_errno()),
        )
        return False
    return True


class HostPlacement:
    """Where this process's memory was when the object was created.

    Walking the page tables of a large cache takes a while, so do it once,
    after the cache is allocated, and not on a request.
    """

    def __init__(self) -> None:
        self._mappings: List[Tuple[int, Optional[int]]] = []
        self._cpus: Dict[int, FrozenSet[int]] = {}
        try:
            nodes = {
                int(path.name[4:]): parse_cpu_list((path / "cpulist").read_text())
                for path in _NODES.glob("node[0-9]*")
            }
            if len(nodes) < 2:
                return
            allowed = os.sched_getaffinity(0)
            self._cpus = {node: cpus & allowed for node, cpus in nodes.items()}
            with open("/proc/self/numa_maps") as maps:
                self._mappings = parse_numa_maps(maps)
        except (AttributeError, OSError, ValueError):
            # Not Linux, or no NUMA information: leave threads unpinned.
            self._mappings = []
        self._starts = [start for start, _ in self._mappings]

    def cpus_near(self, address: int) -> Optional[FrozenSet[int]]:
        """CPUs on the node that holds ``address``, or None if unknown."""
        if not self._mappings:
            return None
        index = bisect.bisect_right(self._starts, address) - 1
        node = self._mappings[index][1] if index >= 0 else None
        return (self._cpus.get(node) or None) if node is not None else None
