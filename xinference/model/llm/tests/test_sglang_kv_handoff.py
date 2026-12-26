# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""SGLang KV sharing contracts. No SGLang installation or GPU is required."""

import json
import os
import sys
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ....core import model_generation
from ....core.model_reload import normalize_reload_config
from ..sglang import kv_handoff, kv_rank
from ..weight_cache import WeightCachedModel


def generation(root, slot):
    path = root / uuid.uuid4().hex
    path.mkdir()
    (path / "slot").write_text(str(slot))
    return path


def test_replacement_reuses_rank_budget(tmp_path, monkeypatch):
    source = generation(tmp_path, 0)
    target = generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    monkeypatch.setattr(kv_rank, "_rank", lambda: (1, 1, 3))
    profile = Mock(return_value=987654)
    for path in (source, target):
        monkeypatch.setenv(kv_handoff.GENERATION, str(path))
        assert kv_rank._budget(profile, None) == 987654
        assert (path / "3.budget").read_text() == "987654"
    profile.assert_called_once()


def test_startup_rejects_changed_pipeline_layout_and_restores_env(
    tmp_path, monkeypatch
):
    root = tmp_path / "sglang-kv"
    root.mkdir()
    source = generation(root, 0)
    monkeypatch.delenv(kv_handoff.GENERATION, raising=False)
    monkeypatch.setenv("SGLANG_PLUGINS", "other")
    model = SimpleNamespace(
        _weight_cache=SimpleNamespace(directory=tmp_path),
        _model_config=dict(tp_size=2, pp_size=2),
        _kv_source=source.name,
    )
    runtime = Mock()

    def launch():
        assert os.environ[kv_handoff.GENERATION] == str(model._kv_generation)
        assert kv_handoff.PLUGIN in os.environ["SGLANG_PLUGINS"]
        for rank in range(4):
            layout = dict(rank=[rank // 2, rank % 2, rank], layers=[rank // 2])
            kv_handoff.write_record(source / f"{rank}.ready", layout)
            if rank == 3:
                layout["layers"] = [0]
            kv_handoff.write_record(model._kv_generation / f"{rank}.ready", layout)
        return runtime

    with pytest.raises(ValueError, match="rank 3"):
        kv_handoff.start_runtime(model, launch)
    runtime.shutdown.assert_called_once()
    assert os.environ["SGLANG_PLUGINS"] == "other"
    assert kv_handoff.GENERATION not in os.environ


def test_shutdown_waits_for_last_mapping(monkeypatch):
    monkeypatch.setattr(kv_handoff.time, "sleep", Mock())
    pool = SimpleNamespace(close=Mock(side_effect=[BlockingIOError(), None]))
    kv_handoff.close_pool(pool)
    assert pool.close.call_count == 2


@pytest.mark.parametrize("page", [1, 16, 64])
@pytest.mark.parametrize("slot", [0, 1])
def test_partition_protects_peer_during_warmup_and_drain(tmp_path, page, slot):
    pytest.importorskip("torch")
    source = generation(tmp_path, slot)
    replacement = generation(tmp_path, 1 - slot)
    (replacement / "source").write_text(source.name)
    a, b = [kv_rank.Rank(directory, 8192, page) for directory in (source, replacement)]
    left, right = SimpleNamespace(device="cpu"), SimpleNamespace(device="cpu")
    a.reset(left)
    b.reset(right)

    def physical(rank, allocator):
        return set(i + rank.slot * rank.guard for i in allocator.free_pages.tolist())

    assert not physical(a, left) & physical(b, right)
    b.staging = False
    b.reset(right)
    assert physical(a, left) == physical(b, right)
    assert max(physical(a, left)) == 8192 // page
    a.peer = replacement.name
    a.held = left.free_pages[:3]
    a.pins = [1, 2]
    left.free_page_ids = Mock()
    unpin = Mock()
    scheduler = SimpleNamespace(
        invariant_checker=SimpleNamespace(),
        tree_cache=SimpleNamespace(tree_core=SimpleNamespace(dec_full_pin=unpin)),
        token_to_kv_pool_allocator=left,
    )
    a.capacity(scheduler)
    assert scheduler.invariant_checker.max_total_num_tokens == (a.count - 3) * page
    with pytest.raises(RuntimeError, match="Cannot clear"):
        a.reset(left)
    with pytest.raises(ValueError, match="different generation"):
        a.reclaim(scheduler, source.name)
    assert a.reclaim(scheduler, replacement.name) == {"peer": replacement.name}
    assert a.reclaim(scheduler, None) == {}
    assert unpin.call_count == 2
    left.free_page_ids.assert_called_once()
    assert scheduler.invariant_checker.max_total_num_tokens == a.count * page


def test_shared_prefix_and_namespace():
    entries = [
        [-1, [0, 1], None, "A", [0]],
        [0, [2, 3], None, "A", [1]],
        [0, [2, 4], None, "A", [2]],
        [-1, [0, 1], None, "B", [3]],
    ]
    offer = dict(page=2, count=8, free=[4, 5], entries=entries)
    assert list(kv_rank.leaves(entries)) == [1, 2, 3]
    assert kv_rank.validate_offer(offer, 8, 2)["blocks"] == 4
    for bad in ([0], [8], [-1], [4, 4], []):
        with pytest.raises(ValueError):
            kv_rank.validate_offer(dict(offer, free=bad), 8, 2)
    for bad in (
        [2, [1, 2], None, "A", [2]],
        [0, [2, 3], None, "A", [2]],
        [0, [2, 4], None, "B", [2]],
        [0, [2], None, "A", [2]],
    ):
        with pytest.raises(ValueError):
            kv_rank.validate_offer(dict(offer, entries=entries[:2] + [bad]), 8, 2)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA IPC")
def test_tp_pp_fences_all_writers_before_reclaim(tmp_path, monkeypatch):
    source = generation(tmp_path, 0)
    replacement = generation(tmp_path, 1)
    model = SimpleNamespace(_kv_generation=source, _device_count=4)
    send = Mock(return_value={})
    monkeypatch.setattr(kv_handoff, "_send", send)
    with kv_handoff.writer_lease(tmp_path, 1, 3):
        with pytest.raises(BlockingIOError):
            kv_handoff._reclaim(model, replacement.name)
    send.assert_not_called()
    kv_handoff._reclaim(model, replacement.name)
    assert (replacement / "revoked").is_file()
    send.assert_called_once_with(model, "reclaim", replacement.name)


def test_rank_agreement_and_partial_rollback(tmp_path, monkeypatch):
    import requests

    path = generation(tmp_path, 0)
    model = SimpleNamespace(
        _kv_generation=path,
        _device_count=4,
        _engine=SimpleNamespace(url="http://localhost"),
        _model_config={},
    )

    def post(url, **kwargs):
        key = next(iter(kwargs["json"]["server_args"])).split("_")[-1]
        for rank in range(4):
            kv_handoff.write_record(
                path / f"{key}.{rank}.result", {"peer": "failed"} if rank else {}
            )
        return Mock()

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(RuntimeError, match="ranks disagree"):
        kv_handoff._send(model, "lend", "failed")
    assert kv_handoff._send(model, "reclaim", "failed") == {"peer": "failed"}
    assert list(path.iterdir()) == [path / "slot"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA IPC")
def test_sglang_eligibility(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        kv_handoff,
        "entry_points",
        lambda **kw: [SimpleNamespace(name=kv_handoff.PLUGIN)],
    )
    config = {"tp_size": 2, "pp_size": 2, "enable_hierarchical_cache": True}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    assert kv_handoff.supported(str(tmp_path), config, "0.5.23")
    assert not kv_handoff.supported(str(tmp_path), config, "0.5.22")
    for unsupported in (
        dict(dp_size=2),
        dict(enable_lmcache=True),
        dict(disaggregation_mode="decode"),
        dict(disable_radix_cache=True),
        dict(speculative_algorithm="EAGLE"),
    ):
        assert not kv_handoff.supported(
            str(tmp_path), {**config, **unsupported}, "0.5.23"
        )
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "layer_types": ["sliding_attention"]})
    )
    assert not kv_handoff.supported(str(tmp_path), config, "0.5.23")


@pytest.mark.asyncio
async def test_sglang_preflight_requires_shared_runtime(monkeypatch):
    model = WeightCachedModel()
    model._weight_cache_engine = "sglang"
    model._enable_weight_cache = True
    model._reload_config = {}
    model._kv_handoff = True
    metadata = model.get_reload_config()
    assert "context_length" not in metadata["parameters"]
    assert "max_running_requests" in metadata["parameters"]
    protocol = model_generation.ModelGenerationMixin.sglang_kv_handoff_protocol
    metadata["kv_handoff_protocol"] = protocol
    assert normalize_reload_config(dict(metadata), worker_protocol=protocol)["enabled"]
    assert not normalize_reload_config(dict(metadata), worker_protocol=0)["enabled"]
    snapshot = dict(
        engine="sglang",
        kv_source="old",
        kv_handoff_protocol=protocol,
        python_executable=sys.executable,
        engine_version="0.5.23",
        torch_version="2.14",
        env={},
    )
    worker = SimpleNamespace(_model_uid_to_launch_args={"replica": {}})
    versions = dict(sglang="0.5.23", torch="2.14", kv_handoff_protocol=protocol)
    probe = AsyncMock(return_value=versions)
    monkeypatch.setattr(model_generation, "probe_environment", probe)

    async def prepare():
        return await model_generation._prepare_generation_environment(
            worker, "replica", snapshot, None
        )

    assert (await prepare())[2]
    for change in (
        dict(sglang="0.5.24"),
        dict(torch="2.13"),
        dict(kv_handoff_protocol=0),
    ):
        probe.return_value = {**versions, **change}
        with pytest.raises(ValueError, match="matching SGLang"):
            await prepare()
