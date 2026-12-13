# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import json
import logging
from types import SimpleNamespace

import pytest

from ..... import inference_diagnostics as diagnostics


@pytest.mark.parametrize("cached", [None, -1, 0, 1, 3])
def test_final_snapshot_and_tool_reply_link(monkeypatch, caplog, cached):
    caplog.set_level(logging.INFO, logger=diagnostics.__name__)
    metrics = SimpleNamespace(
        arrival_time=1700000000,
        queued_ts=1,
        scheduled_ts=1.05,
        first_token_ts=1.24,
        last_token_ts=1.75,
        first_token_latency=0.26,
    )
    output = SimpleNamespace(
        metrics=metrics,
        num_cached_tokens=cached,
        prompt_token_ids=[87124, 92305],
        outputs=[SimpleNamespace(token_ids=[23])],
    )
    monkeypatch.setattr(diagnostics, "ENABLED", False)
    diagnostics.record_vllm("private-id", 1, output)
    assert not caplog.records
    monkeypatch.setattr(diagnostics, "ENABLED", True)
    diagnostics.record_vllm("private-id", 1, output)
    diagnostics.record_reply("private-id", {"id": "chatprivate-id"})
    diagnostics.record_reply("private-id", {"id": "chatcmpl-tool"})
    event, link = [json.loads(r.getMessage().split(" ", 1)[1]) for r in caplog.records]
    assert event == {
        "inference_id": diagnostics.correlation_id("chatprivate-id"),
        "replica": 1,
        "stage": "engine",
        "input_tokens": 2,
        "output_tokens": 1,
        "engine_ttft_ms": 260,
        "queue_ms": 50,
        "prefill_ms": 190,
        "decode_ms": 510,
        **({"cached_tokens": cached} if cached in (0, 1) else {}),
    }
    assert link == {
        "stage": "reply",
        "inference_id": event["inference_id"],
        "response_id": diagnostics.correlation_id("chatcmpl-tool"),
    }
    for private in ("private-id", "chatcmpl-tool", "87124"):
        assert private not in caplog.text


def test_partial_and_legacy_timings():
    assert diagnostics.engine_timings(None) == {}
    invalid = SimpleNamespace(
        queued_ts=12, scheduled_ts=2, first_token_ts=0, first_token_latency=float("nan")
    )
    assert diagnostics.engine_timings(invalid) == {}
    old = SimpleNamespace(
        time_in_queue=0.125,
        first_scheduled_time=14,
        first_token_time=14.5,
        finished_time=14.5,
    )
    assert diagnostics.engine_timings(old) == {
        "queue_ms": 125,
        "prefill_ms": 500,
        "decode_ms": 0,
    }
