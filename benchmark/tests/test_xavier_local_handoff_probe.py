# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

spec = importlib.util.spec_from_file_location(
    "xavier_local_handoff_probe",
    Path(__file__).parents[1] / "xavier_local_handoff_probe.py",
)
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.mark.parametrize(
    "after,expected", [("145", 45), ("100", 0), ("9", None), ("?", None)]
)
async def test_counter_only_spans_receive(tmp_path, monkeypatch, after, expected):
    counter = tmp_path / "tx_bytes"
    monkeypatch.setattr(probe, "LO_TX", counter)
    assert probe.loopback_tx() is None
    counter.write_text("100\n")

    async def receive(room, slots, index):
        assert (room, slots, index) == (2, [3], 0)
        counter.write_text(after)
        return set()

    receiver = AsyncMock()
    receiver.receive.side_effect = receive
    sample = await probe.measure_receive(receiver, 2, [3])
    assert sample["loopback_tx_bytes"] == expected
    assert sample["receive_ms"] >= 0
    receiver.receive.side_effect = None
    receiver.receive.return_value = {3}
    with pytest.raises(RuntimeError, match="Invalid pages"):
        await probe.measure_receive(receiver, 2, [3])


def test_summary_excludes_warmup_and_rejects_partial_counters():
    stats = dict(completed_requests=3, gpu_bytes=300, host_bytes=0, active_handoffs=0)
    samples = [
        dict(receive_ms=1, loopback_tx_bytes=190),
        dict(receive_ms=3, loopback_tx_bytes=20),
    ]
    result = probe.summarize(samples, 100, stats)
    assert result["receive_ms_p50"] == 2
    assert result["loopback_tx_over_kv"] == pytest.approx(1.05)
    samples[1]["loopback_tx_bytes"] = None
    assert probe.summarize(samples, 100, stats)["loopback_tx_over_kv"] is None
    for key in stats:
        with pytest.raises(RuntimeError, match="unexpected Xavier handoff"):
            probe.summarize(samples, 100, {**stats, key: stats[key] + 1})


def test_checks_raw_bits_and_untouched_slots_on_cpu():
    torch = pytest.importorskip("torch")
    # BF16 NaN and negative zero must survive a non-contiguous page mapping.
    source = torch.tensor([[0x7FC1], [123], [-32768]], dtype=torch.int16)
    target = torch.zeros_like(source)
    target[[2, 1]] = source[[0, 2]]

    def verify():
        probe.check_pages(
            {"k": source.view(torch.bfloat16)},
            {"k": target.view(torch.bfloat16)},
            [0, 2],
            [2, 1],
        )

    verify()
    target[0] = -32768
    with pytest.raises(RuntimeError, match="outside destination"):
        verify()
    target[0] = target[1] = 0
    with pytest.raises(RuntimeError, match="Page mismatch"):
        verify()
