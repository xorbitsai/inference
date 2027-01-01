"""Optional NVIDIA interconnect discovery, keyed by Worker-visible CUDA IDs."""

import logging
import re
import subprocess
from itertools import combinations
from typing import Dict

logger = logging.getLogger(__name__)
GpuLinks = Dict[int, Dict[int, int]]

# Ordinal preferences, not bandwidth estimates. NV# includes NVSwitch fabrics.
_PCIE = {"SYS": 1, "NODE": 2, "PHB": 3, "PXB": 4, "PIX": 5}


def _strength(label: str) -> int:
    if re.fullmatch(r"NV[1-9][0-9]*", label):
        return len(_PCIE) + int(label[2:])
    return _PCIE[label]


def _pci_id(value: str) -> str:
    # nvidia-smi normally prints an eight-digit domain, CUDA prints four.
    domain, bus, device = value.lower().split(":")
    return f"{int(domain, 16):04x}:{bus}:{device}"


def parse_gpu_links(addresses: Dict[int, str], inventory: str, matrix: str) -> GpuLinks:
    """Match by PCI address. Never assume CUDA and management ordinals agree."""
    labels: Dict[str, str] = {}
    for line in inventory.splitlines():
        if not line.strip():
            continue
        index, pci = line.split(",")
        address = _pci_id(pci.strip())
        label = f"GPU{int(index)}"
        if address in labels or label in labels.values():
            raise ValueError("Ambiguous GPU inventory")
        labels[address] = label
    ids = {dev: labels[_pci_id(pci)] for dev, pci in addresses.items()}
    if len(set(ids.values())) != len(ids):
        raise ValueError("Ambiguous GPU identity")

    rows = [line.split() for line in matrix.splitlines() if line.strip()]
    header = rows[0]
    columns = {dev: header.index(label) + 1 for dev, label in ids.items()}
    by_label = {}
    for row in rows[1:]:
        label = row[0]
        if label in ids.values():
            if label in by_label or header.count(label) != 1:
                raise ValueError("Duplicate GPU in topology matrix")
            by_label[label] = row
    for dev, label in ids.items():
        if by_label[label][columns[dev]] != "X":
            raise ValueError("Inconsistent GPU topology matrix")
    links: GpuLinks = {dev: {} for dev in ids}
    for a, b in combinations(ids, 2):
        forward = by_label[ids[a]][columns[b]]
        if forward != by_label[ids[b]][columns[a]]:
            raise ValueError("Asymmetric GPU topology matrix")
        links[a][b] = links[b][a] = _strength(forward)
    return links


def discover_gpu_links(addresses: Dict[int, str]) -> GpuLinks:
    def query(*args: str) -> str:
        return subprocess.check_output(
            ["nvidia-smi", *args], timeout=5, stderr=subprocess.DEVNULL, text=True
        )

    try:
        inventory = query("--query-gpu=index,pci.bus_id", "--format=csv,noheader")
        return parse_gpu_links(addresses, inventory, query("topo", "-m"))
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        logger.debug("GPU interconnect topology unavailable", exc_info=True)
        return {}
