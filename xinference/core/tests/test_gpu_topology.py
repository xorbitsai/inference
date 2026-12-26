# CI: linux
"""Interconnect placement tests without GPUs or NVIDIA tools."""

import itertools
import json
import random
from unittest.mock import AsyncMock

import pytest

from ..gpu_topology import parse_gpu_links
from ..launch_strategy import (
    IdleFirstLaunchStrategy,
    reserve_free_gpu_slots,
    select_gpu_group,
)
from .test_launch_strategy import DummyRef, DummySupervisor, DummyWorkerRef


def links_for(devices, default=1):
    return {a: {b: default for b in devices if b != a} for a in devices}


def test_matrix_uses_pci_identity_and_ignores_hidden_devices_and_nics():
    inventory = "0, 00000000:0a:00.0\n2, 00000001:0A:00.0\n3, 00000000:B2:00.0\n4, 00000000:33:00.0"
    matrix = """
        GPU0 GPU2 GPU3 GPU4 NIC0 CPU Affinity NUMA Affinity
    GPU0 X   SYS  PHB  SYS  PIX   0-3 0
    GPU2 SYS X    NV18 PXB  SYS   4-7 1
    GPU3 PHB NV18 X    PIX  SYS   4-7 1
    GPU4 SYS PXB  PIX  X    SYS   4-7 1
    NIC0 PIX SYS  SYS  SYS  X
    Legend:
      SYS = System
    """
    visible = {6: "0000:b2:00.0", 2: "0000:33:00.0", 1: "0001:0a:00.0"}
    links = parse_gpu_links(visible, inventory, matrix)
    assert set(links) == set(visible)
    assert links[6][1] > links[6][2] > links[2][1]
    assert links[1][6] == links[6][1]


@pytest.mark.parametrize(
    "a,b", [("NV4", "SYS"), ("N/A", "N/A"), ("PIX", ""), ("NV0", "NV0")]
)
def test_reject_unreliable_links(a, b):
    with pytest.raises((ValueError, KeyError, IndexError)):
        parse_gpu_links(
            {0: "0000:01:00.0", 1: "0000:02:00.0"},
            "0, 00000000:01:00.0\n1, 00000000:02:00.0",
            f"GPU0 GPU1\nGPU0 X {a}\nGPU1 {b} X",
        )


def test_link_priority_and_partial_snapshot_fallback():
    nodes = {0: 0, 1: 0, 2: 1}
    ranks = [(0, 0), (0, 1), (0, 2)]
    links = links_for(nodes)
    links[0][2] = links[2][0] = 9
    assert select_gpu_group(ranks, 2, nodes, json.loads(json.dumps(links))).devices == [
        0,
        2,
    ]
    assert select_gpu_group([(0, 0), (0, 1), (1, 2)], 2, nodes, links).devices == [0, 1]
    assert select_gpu_group(
        [(1, 0, 0), (1, 0, 1), (1, 1, 2)], 2, nodes, links
    ).devices == [0, 1]
    assert select_gpu_group(ranks, 2, None, links).devices == [0, 2]
    links[1].pop(2)
    assert select_gpu_group(ranks, 2, nodes, links).devices == [0, 1]
    links[1][2] = 5  # Stale or asymmetric data.
    assert select_gpu_group(ranks, 2, nodes, links).devices == [0, 1]


def test_mixed_workers_keep_numa_placement_when_one_lacks_links():
    nodes = {0: 0, 1: 0, 2: 1}
    links = links_for(nodes)
    links[0][2] = links[2][0] = 9
    candidates = [
        {
            "ref": DummyRef("a"),
            "alloc": {
                "total": list(nodes),
                "scheduler_topology": {"numa_nodes": nodes, "gpu_links": links},
            },
        },
        {
            "ref": DummyRef("b"),
            "alloc": {
                "total": list(nodes),
                "scheduler_topology": {"numa_nodes": nodes},
            },
        },
    ]
    ref, group = IdleFirstLaunchStrategy({}).select_worker(candidates, 2)
    assert (ref.address, group) == ("a", [0, 1])


def test_weakest_link_wins_even_when_sum_is_lower():
    links = links_for(range(4))
    for a, b, weight in [(0, 1, 23), (0, 2, 8), (1, 2, 1), (0, 3, 7), (2, 3, 7)]:
        links[a][b] = links[b][a] = weight
    group = select_gpu_group([(0, d) for d in range(4)], 3, None, links)
    assert group.devices == [0, 2, 3]
    assert group.links == (7, 7, 8)


def test_group_selection_matches_exhaustive_search():
    rng = random.Random(73)
    devices = range(7)
    nodes = {dev: dev % 2 for dev in devices}
    for _ in range(100):
        links = links_for(devices)
        for a, b in itertools.combinations(devices, 2):
            links[a][b] = links[b][a] = rng.choice([1, 2, 3, 4, 5, 7, 9])
        ranks = sorted((rng.randrange(2), rng.randrange(2), dev) for dev in devices)

        def score(group):
            ids = [r[-1] for r in group]
            edges = sorted(links[a][b] for a, b in itertools.combinations(ids, 2))
            return (
                [r[:-1] for r in group],
                [-v for v in edges],
                len({nodes[d] for d in ids}),
                ids,
            )

        for count in range(2, 6):
            expected = min(itertools.combinations(ranks, count), key=score)
            group = select_gpu_group(ranks, count, nodes, links)
            assert group.devices == [r[-1] for r in expected]


def test_large_group_has_bounded_fallback():
    ranks = [(0, i) for i in range(32)]
    nodes = {i: i % 2 for i in range(32)}
    group = select_gpu_group(ranks, 16, nodes, links_for(nodes))
    assert group.devices == list(range(0, 32, 2))
    assert not group.links


@pytest.mark.parametrize("legacy", [False, True])
def test_cross_worker_links_only_compare_known_equal_load(legacy):
    candidates = []
    for name, link in [("a", 2), ("b", 6), ("c", 10)]:
        alloc = {"total": [0, 1], "models": {0: ["busy"]} if name == "c" else {}}
        if not legacy or name != "a":
            alloc["scheduler_topology"] = {"gpu_links": links_for(range(2), link)}
        candidates.append({"ref": DummyRef(name), "alloc": alloc, "count": 0})
    worker, _ = IdleFirstLaunchStrategy({}).select_worker(candidates, 2)
    assert worker.address == ("a" if legacy else "b")


@pytest.mark.asyncio
@pytest.mark.parametrize("mapping", [False, True])
async def test_initial_launch_and_scale_up_respect_explicit_mapping(
    monkeypatch, mapping
):
    from ..supervisor import SupervisorActor

    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", "idlefirst"
    )
    worker = DummyWorkerRef("worker:1", 0, [])
    links = links_for(range(5))
    links[0][2] = links[2][0] = 7
    links[0][4] = links[4][0] = 9
    alloc = {
        "total": list(range(5)),
        "exclusive": [4],
        "allow_multi_replica_per_gpu": False,
        "scheduler_topology": {"gpu_links": links},
    }
    worker.get_gpu_allocation_status = AsyncMock(return_value=alloc)
    supervisor = DummySupervisor({worker.address: worker})
    args = {"numa_bind_nodes": [0, 1]} if mapping else {}
    await supervisor.launch_builtin_model(
        model_uid="demo",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine="vLLM",
        n_gpu=2,
        replica=2,
        **args,
    )
    expected = [[0, 1], [2, 3]] if mapping else [[0, 2], [1, 3]]
    assert [kw["gpu_idx"] for kw in worker.launch_kwargs] == expected
    assert await SupervisorActor._select_worker_for_scale_up(
        supervisor, 2, launch_args=args
    ) == (worker, expected[0])
    reserve_free_gpu_slots(alloc, 2)
    assert sorted(alloc["models"]) == [0, 2]
