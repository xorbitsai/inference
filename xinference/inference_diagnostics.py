# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Content-free records for joining chat diagnostics across processes."""

import hashlib
import json
import logging
import math
from typing import Any, Optional, TypeGuard

from .constants import parse_env_bool

ENABLED = parse_env_bool("XINFERENCE_AGENT_DIAGNOSTICS", default=True)
logger = logging.getLogger(__name__)


def correlation_id(value: str) -> str:
    # Hash the public chat completion ID. Never log the caller's request ID.
    return hashlib.sha256(value.encode(errors="replace")).hexdigest()[:32]


def record(stage: str, **fields: Any) -> None:
    try:
        logger.info(
            "agent_inference %s",
            json.dumps({"stage": stage, **fields}, allow_nan=False),
        )
    except Exception:
        logger.debug("Skipped inference diagnostics")


def record_reply(request_id: str, response: dict) -> None:
    """Tool parsers may issue a fresh chatcmpl UUID instead of chat<request_id>."""
    if not ENABLED:
        return
    try:
        reply = response.get("id")
        if isinstance(reply, str) and reply and reply != "chat" + request_id:
            record(
                "reply",
                inference_id=correlation_id("chat" + request_id),
                response_id=correlation_id(reply),
            )
    except Exception:
        logger.debug("Skipped chat reply diagnostics")


def _seconds(value: Any) -> TypeGuard[float]:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def engine_timings(metrics: Any) -> dict:
    """Use vLLM's own phase boundaries. Never subtract timestamps on different clocks."""
    times = {}
    for name, start, end in (
        ("queue_ms", "queued_ts", "scheduled_ts"),
        ("prefill_ms", "scheduled_ts", "first_token_ts"),
        ("decode_ms", "first_token_ts", "last_token_ts"),
        ("prefill_ms", "first_scheduled_time", "first_token_time"),
        ("decode_ms", "first_token_time", "finished_time"),
    ):
        a, b = getattr(metrics, start, None), getattr(metrics, end, None)
        if _seconds(a) and _seconds(b) and b >= a:
            times[name] = round((b - a) * 1000, 3)
    # In V1 arrival_time is wall clock, while first_token_ts is monotonic.
    latency = getattr(metrics, "first_token_latency", None)
    if _seconds(latency):
        times["engine_ttft_ms"] = round(latency * 1000, 3)
    queued = getattr(metrics, "time_in_queue", None)
    if (
        isinstance(queued, (int, float))
        and not isinstance(queued, bool)
        and math.isfinite(queued)
        and queued >= 0
    ):
        times.setdefault("queue_ms", round(queued * 1000, 3))
    return times


def record_vllm(request_id: str, replica: Optional[int], output: Any) -> None:
    if not ENABLED:
        return
    try:
        fields = engine_timings(getattr(output, "metrics", None))
        prompt = getattr(output, "prompt_token_ids", None)
        cached = getattr(output, "num_cached_tokens", None)
        if prompt is not None:
            fields["input_tokens"] = len(prompt)
            if type(cached) is int and 0 <= cached <= len(prompt):
                fields["cached_tokens"] = cached
        fields["output_tokens"] = sum(len(item.token_ids) for item in output.outputs)
        record(
            "engine",
            inference_id=correlation_id("chat" + request_id),
            replica=replica,
            **fields,
        )
    except Exception:
        # Optional engine diagnostics must never interrupt a generation.
        logger.debug("Skipped vLLM request diagnostics")
