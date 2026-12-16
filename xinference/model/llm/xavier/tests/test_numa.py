import asyncio
import ctypes
import mmap
import os
import re
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ..backends import numa


def test_parse_cpu_list():
    assert numa.parse_cpu_list("0-2,8,10-11\n") == {0, 1, 2, 8, 10, 11}
    assert numa.parse_cpu_list("\n") == frozenset()


def test_numa_maps_report_one_node_only_for_large_unspread_mappings():
    lines = [
        "7f0000000000 default anon=40000 dirty=40000 N0=1000 N1=39000 kernelpagesize_kB=4",
        "7e0000000000 default anon=40000 N0=20000 N1=20000 kernelpagesize_kB=4",
        "7d0000000000 default anon=2 N0=2 kernelpagesize_kB=4",
        "7c0000000000 default file=/dev/nvidia0",
        "7b0000000000 default anon=64 N0=64 kernelpagesize_kB=2048",
        "",
    ]
    assert numa.parse_numa_maps(lines) == [
        (0x7B0000000000, 0),
        (0x7C0000000000, None),
        (0x7D0000000000, None),
        (0x7E0000000000, None),
        (0x7F0000000000, 1),
    ]


def test_cpus_near_uses_the_mapping_that_holds_the_address():
    placement = numa.HostPlacement.__new__(numa.HostPlacement)
    placement._mappings = [(100, 1), (200, None), (300, 0)]
    placement._starts = [100, 200, 300]
    # Node 0 has no CPU that this process may use.
    placement._cpus = {0: frozenset(), 1: frozenset({4, 5})}

    assert placement.cpus_near(99) is None
    assert placement.cpus_near(150) == {4, 5}
    assert placement.cpus_near(200) is None
    assert placement.cpus_near(300) is None


def test_placement_is_unknown_without_numa_nodes(monkeypatch, tmp_path):
    monkeypatch.setattr(numa, "_NODES", tmp_path)
    assert numa.HostPlacement().cpus_near(1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cpus", [None, frozenset({3, 4})])
@pytest.mark.parametrize("pin_error", [None, OSError("not allowed")])
async def test_pack_writes_run_next_to_their_source(monkeypatch, cpus, pin_error):
    pytest.importorskip("xoscar")
    from ...vllm.xavier.transfer import TransferActor

    pinned = {}

    def set_affinity(pid, value):
        pinned[threading.get_ident()] = value
        if pin_error is not None:
            raise pin_error

    monkeypatch.setattr(os, "sched_setaffinity", set_affinity, raising=False)
    actor = SimpleNamespace(_snapshot_store=SimpleNamespace(read_cpus=lambda: cpus))
    target = torch.zeros(4, dtype=torch.uint8)
    threads = []

    def write():
        threads.append(threading.get_ident())
        target.fill_(1)

    await asyncio.gather(
        *(TransferActor._start_pack_write_v1(actor, write) for _ in range(3))
    )

    assert target.tolist() == [1] * 4
    if cpus is None:
        assert not pinned
    else:
        assert set(threads) <= set(pinned)
        assert set(pinned.values()) == {cpus}
        (pool,) = actor._pack_write_pools_v1.values()
        pool.shutdown()


@pytest.fixture
def two_nodes(monkeypatch, tmp_path):
    (tmp_path / "has_memory").write_text("0-1\n")
    (tmp_path / "balancing").write_text("1\n")
    monkeypatch.setattr(numa, "_NODES", tmp_path)
    monkeypatch.setattr(numa, "_BALANCING", tmp_path / "balancing")
    bound = Mock()
    monkeypatch.setattr(numa, "_mbind", bound)
    return bound


def test_cache_memory_is_exempt_from_numa_balancing(two_nodes):
    page = mmap.PAGESIZE
    assert numa.stop_numa_balancing(5 * page + 64, 3 * page)
    # Every node stays allowed: the policy only tells the kernel to keep off.
    two_nodes.assert_called_once_with(5 * page, 3 * page + 64, {0, 1})


def test_numa_balancing_exemption_is_optional(two_nodes, tmp_path, caplog):
    two_nodes.side_effect = PermissionError(1, "Operation not permitted")
    assert not numa.stop_numa_balancing(0, 4096)
    assert "CAP_SYS_NICE" in caplog.text
    two_nodes.reset_mock()
    (tmp_path / "balancing").write_text("0\n")
    assert numa.stop_numa_balancing(0, 4096)
    (tmp_path / "balancing").write_text("1\n")
    (tmp_path / "has_memory").write_text("0\n")
    assert numa.stop_numa_balancing(0, 4096)
    (tmp_path / "balancing").unlink()
    assert numa.stop_numa_balancing(0, 4096)
    two_nodes.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="needs madvise(MADV_DONTFORK)")
def test_children_do_not_inherit_the_cache():
    page = mmap.PAGESIZE
    memory = mmap.mmap(-1, 4 * page, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
    # Only whole pages inside the range: its neighbours must still be inherited.
    assert numa.keep_from_children(address + 64, 3 * page)
    flags = {}
    with open("/proc/self/smaps") as maps:
        for line in maps:
            if re.match(r"[0-9a-f]+-[0-9a-f]+ ", line):
                start, end = (int(x, 16) for x in line.split()[0].split("-"))
            elif line.startswith("VmFlags:"):
                for at in range(4):
                    if start <= address + at * page < end:
                        flags[at] = "dc" in line.split()
    assert flags == {0: False, 1: True, 2: True, 3: False}
