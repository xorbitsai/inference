# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import json
import logging
import sys
from types import SimpleNamespace

import pytest

from ..... import inference_diagnostics as diagnostics
from .. import core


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
    labels = {"engine": "vLLM", "replica_index": "1"}
    assert diagnostics.start_chat("private-id", labels, {}) is None
    monkeypatch.setattr(diagnostics, "ENABLED", True)
    sample = diagnostics.start_chat("private-id", labels, {})
    assert sample is not None
    sample.vllm_output(output, core.VLLMModel._get_completion_usage(output))
    sample.observe({"id": "chatcmpl-tool"}, stream=False)
    sample.finish()
    event, link = [json.loads(r.getMessage().split(" ", 1)[1]) for r in caplog.records]
    assert event.pop("actor_ms") >= 0
    assert event == {
        "name": "vLLM",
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


def test_zero_durations_are_valid_but_zero_timestamps_are_unset():
    metrics = SimpleNamespace(
        queued_ts=0,
        scheduled_ts=1,
        first_token_ts=1,
        first_token_latency=0,
        time_in_queue=0,
    )
    assert diagnostics.engine_timings(metrics) == {
        "prefill_ms": 0,
        "engine_ttft_ms": 0,
        "queue_ms": 0,
    }
    metrics.time_in_queue = -1
    assert "queue_ms" not in diagnostics.engine_timings(metrics)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_async_generate_records_final_engine_metrics(monkeypatch, stream):
    # The adapter filters kwargs by signature. SimpleNamespace exposes
    # different constructor parameters across Python versions.
    class SamplingParams:
        def __init__(self, *, max_tokens, n):
            self.max_tokens = max_tokens
            self.n = n

    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(SamplingParams=SamplingParams),
    )
    monkeypatch.setattr(core, "VLLM_INSTALLED", True)
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.34.0"))

    async def generate(prompt, sampling, request_id, **kwargs):
        assert (sampling.max_tokens, sampling.n) == (8, 1)
        yield SimpleNamespace(
            prompt_token_ids=[1, 2],
            num_cached_tokens=1,
            finished=True,
            metrics=SimpleNamespace(first_token_latency=0.012),
            outputs=[
                SimpleNamespace(index=0, text="ok", token_ids=[3], finish_reason="stop")
            ],
        )

    model = object.__new__(core.VLLMModel)
    model.model_uid = "demo"
    model.reasoning_parser = None
    model._nixl_config = model._xavier_config = None
    from ...prefill import PrefillAdmission, PrefillPolicy

    model._prefill = PrefillAdmission(PrefillPolicy())
    model._engine = SimpleNamespace(generate=generate)
    model._track_engine_request = lambda _, outputs: outputs
    config = {"stream": stream, "max_tokens": 8, "n": 1}
    sample = diagnostics.ChatDiagnostics("req", {"engine": "vLLM"}, config)
    token = diagnostics.current_chat.set(sample)
    try:
        result = await model.async_generate("test", config, request_id="req")
    finally:
        diagnostics.current_chat.reset(token)
    if stream:
        assert [chunk async for chunk in result]
    assert sample.fields["cached_tokens"] == 1
    assert sample.fields["engine_ttft_ms"] == 12
    assert sample.fields["prefill_class"] == "short"
    assert not sample.fields["xl_active_at_entry"]
    assert (
        sample.fields["local_first_output_ms"]
        >= sample.fields["local_admission_ms"]
        >= 0
    )
