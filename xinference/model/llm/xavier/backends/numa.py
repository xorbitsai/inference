"""Find the CPUs next to a host allocation.

Copying from memory on another NUMA node can be several times slower while the
GPUs are transferring. The kernel reports page placement in
``/proc/self/numa_maps``. Unlike ``move_pages``, reading it needs no capability,
so it also works under Docker's default seccomp profile.
"""

import bisect
import os
import re
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

# Smaller mappings are not worth recording.
_MIN_MAPPING_BYTES = 64 << 20
# Below this share on one node, the memory is spread and no node is preferable.
_MIN_NODE_SHARE = 0.8
_NODES = Path("/sys/devices/system/node")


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
