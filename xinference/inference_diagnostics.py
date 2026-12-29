# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Content-free records for joining chat diagnostics across processes."""

import asyncio
import hashlib
import json
import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from typing import Any, Optional, TypeGuard

from .constants import parse_env_bool
from .core.exceptions import PrefillRedirect, RequestQueueFullError

ENABLED = parse_env_bool("XINFERENCE_AGENT_DIAGNOSTICS", default=True)
logger = logging.getLogger(__name__)


MM_ADMISSION = parse_env_bool("XINFERENCE_MM_PREFILL_ADMISSION", default=False)
MM_SHADOW = MM_ADMISSION or parse_env_bool(
    "XINFERENCE_MM_PREFILL_SHADOW", default=False
)
mm_preflight: ContextVar[Optional[dict]] = ContextVar("mm_preflight", default=None)
mm_handle: ContextVar[Optional[str]] = ContextVar("mm_handle", default=None)


def correlation_id(value: str) -> str:
    # Hash the public chat completion ID. Never log the caller's request ID.
    return hashlib.sha256(value.encode(errors="replace")).hexdigest()[:32]


def chat_inference_id(request_id: str) -> str:
    return correlation_id("chat" + request_id)


def record(stage: str, **fields: Any) -> None:
    if not logger.isEnabledFor(logging.INFO):
        return
    try:
        logger.info(
            "agent_inference %s",
            json.dumps({"stage": stage, **fields}, allow_nan=False),
        )
    except Exception:
        logger.debug("Skipped inference diagnostics")


# A single lazy writer keeps slow handlers off the actor's shared executor.
_redirect_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefill-log")
_redirect_slots = threading.BoundedSemaphore(64)


def record_redirect(**fields: Any) -> bool:
    """Queue only scalar fields. A full queue must never delay the handoff."""
    if not logger.isEnabledFor(logging.INFO):
        return True
    slots = _redirect_slots
    if not slots.acquire(blocking=False):
        return False
    try:
        future = _redirect_writer.submit(record, "prefill_redirect", **fields)
    except RuntimeError:
        slots.release()
        return False
    future.add_done_callback(lambda _: slots.release())
    return True


def _duration(value: Any) -> TypeGuard[float]:
    return type(value) in (int, float) and 0 <= value < math.inf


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
        if _duration(a) and _duration(b) and 0 < a <= b:
            times[name] = round((b - a) * 1000, 3)
    # In V1 arrival_time is wall clock, while first_token_ts is monotonic.
    latency = getattr(metrics, "first_token_latency", None)
    if _duration(latency):
        times["engine_ttft_ms"] = round(latency * 1000, 3)
    queued = getattr(metrics, "time_in_queue", None)
    if _duration(queued):
        times.setdefault("queue_ms", round(queued * 1000, 3))
    return times


class RoutingTimings:
    """Per-replica rolling service time, independent of client IDs or text."""

    def __init__(self):
        self.samples = 0
        self.updated = 0.0
        self.ms_per_token = self.ms_per_request = 0.0

    def observe(self, fields: dict, concurrency: int) -> None:
        prompt = fields.get("input_tokens")
        cached = fields.get("cached_tokens")
        prefill = fields.get("prefill_ms")
        queue = fields.get("queue_ms", 0)
        # Very short residual prefills are dominated by fixed overhead.
        if (
            type(prompt) is not int
            or type(cached) is not int
            or not 0 <= cached <= prompt - 256
            or not _duration(prefill)
            or not 0 < prefill <= 60000
            or not _duration(queue)
            or queue > 60000
        ):
            return
        now = time.monotonic()
        if now - self.updated > 60:
            self.samples = 0
        self.samples += 1
        alpha = 1 / min(8, self.samples)
        self.ms_per_token += alpha * (prefill / (prompt - cached) - self.ms_per_token)
        # Amortise observed time to first token over concurrent work at arrival.
        service = (queue + prefill) / max(1, concurrency)
        self.ms_per_request += alpha * (service - self.ms_per_request)
        self.updated = now

    def snapshot(self) -> Optional[tuple[float, float]]:
        if self.samples >= 3 and time.monotonic() - self.updated <= 60:
            return self.ms_per_request, self.ms_per_token
        return None


class ChatDiagnostics:
    """One chat invocation. Retain scalar observations only, never response objects."""

    def __init__(self, request_id: str, labels: dict, config: Any):
        self.routing: Optional[RoutingTimings] = None
        self.concurrency = 1
        self.started = time.perf_counter()
        self.key = chat_inference_id(request_id)
        self.reply_key: Optional[str] = None
        self.prefill_started: Optional[float] = None
        self._finished = False
        self.fields: dict = {"name": labels.get("engine", "unknown")}
        replica = labels.get("replica_index")
        if isinstance(replica, str) and replica.isdecimal():
            self.fields["replica"] = int(replica)
        transfer = (
            config.get("_pd_kv_transfer_params") if isinstance(config, dict) else None
        )
        self.stage = "engine"
        if isinstance(transfer, dict):
            # Both halves share the public ID. Only decode returns a client reply.
            if transfer.get("do_remote_decode"):
                self.stage = "pd_prefill"
            elif transfer.get("do_remote_prefill"):
                self.fields["pd_role"] = "decode"

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 3)

    def usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        prompt = usage.get("prompt_tokens")
        generated = usage.get("completion_tokens")
        if type(prompt) is int and prompt >= 0:
            if prompt != self.fields.get("input_tokens"):
                self.fields.pop("cached_tokens", None)
            self.fields["input_tokens"] = prompt
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if type(cached) is int and 0 <= cached <= prompt:
                self.fields["cached_tokens"] = cached
        if type(generated) is int and generated >= 0:
            self.fields["output_tokens"] = generated

    def llama_output(self, response: dict) -> None:
        """Read xllamacpp timings before chat conversion strips native fields."""
        self.usage(response.get("usage"))
        timings = response.get("timings")
        if isinstance(timings, dict):
            for source, target in (
                ("prompt_ms", "prefill_ms"),
                ("predicted_ms", "decode_ms"),
            ):
                value = timings.get(source)
                if _duration(value):
                    self.fields[target] = round(value, 3)

    def vllm_output(self, output: Any, usage: dict) -> None:
        self.usage(usage)
        try:
            self.fields.update(engine_timings(getattr(output, "metrics", None)))
        except Exception:
            logger.debug("Skipped vLLM timings")

    def observe(self, response: Any, *, stream: bool) -> None:
        if not isinstance(response, dict):
            return
        try:
            if self.reply_key is None:
                reply = response.get("id")
                if isinstance(reply, str) and reply:
                    self.reply_key = correlation_id(reply)
            self.usage(response.get("usage"))
            if stream and "actor_first_delta_ms" not in self.fields:
                for choice in response.get("choices") or ():
                    delta = choice.get("delta") or {}
                    if (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("tool_calls")
                    ):
                        self.fields["actor_first_delta_ms"] = self.elapsed_ms()
                        break
        except Exception:
            logger.debug("Skipped chat response diagnostics")

    def interrupted(self, exc: BaseException) -> None:
        """Preserve partial prefill timings without training the routing estimator."""
        if self._finished or isinstance(exc, PrefillRedirect):
            return
        if self.prefill_started is None and "xl_handoff_ms" not in self.fields:
            return
        if isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
            outcome = "cancelled"
        elif isinstance(exc, RequestQueueFullError):
            outcome = "timeout" if str(exc).endswith("timed out") else "rejected"
        elif isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            outcome = "timeout"
        else:
            outcome = "error"
        if self.prefill_started is not None and "local_admission_ms" not in self.fields:
            self.fields["local_admission_ms"] = round(
                (time.monotonic() - self.prefill_started) * 1000, 3
            )
        self._finish(outcome)

    def finish(self) -> None:
        self._finish("completed")

    def _finish(self, outcome: str) -> None:
        if self._finished:
            return
        self._finished = True
        if self.prefill_started is not None or "xl_handoff_ms" in self.fields:
            self.fields["outcome"] = outcome
        if (
            outcome == "completed"
            and self.routing is not None
            and self.stage == "engine"
            and "pd_role" not in self.fields
        ):
            self.routing.observe(self.fields, self.concurrency)
        self.fields["actor_ms"] = self.elapsed_ms()
        record(self.stage, inference_id=self.key, **self.fields)
        if self.stage == "engine" and self.reply_key and self.reply_key != self.key:
            record("reply", inference_id=self.key, response_id=self.reply_key)


# The adapter captures this during dispatch. Stream iteration may later move
# to another task or worker thread, so explicitly carry the object on the stream.
current_chat: ContextVar[Optional[ChatDiagnostics]] = ContextVar(
    "chat_diagnostics", default=None
)


def start_chat(request_id: Any, labels: dict, config: Any) -> Optional[ChatDiagnostics]:
    if not ENABLED or not isinstance(request_id, str) or not request_id:
        return None
    return ChatDiagnostics(request_id, labels, config)
