# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Completed prompt chunks from the replica's local vLLM V1 scheduler."""

import asyncio
import json
import logging
import os
import queue
import re
import secrets
import socket
import struct
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)
_KEY = "_xinference_chunk_ticket"
_TRACE = "_xinference_mm_trace_id"
_ROW = struct.Struct("!16sII")


def _path(endpoint):
    # KVEvents owns a private temporary directory per engine generation.
    return endpoint.removeprefix("ipc://").removesuffix("/events") + "/done"


def _ignore():
    pass


class ChunkProgress:
    @classmethod
    def configure(cls, args, events, *, step_limits=False):
        if (
            events is None
            or getattr(args, "scheduler_cls", False) is not None
            or not hasattr(socket, "AF_UNIX")
        ):
            return None
        try:
            stream = cls(_path(events.endpoint))
        except OSError:
            logger.warning("Prefill chunk feedback unavailable", exc_info=True)
            return None
        stream.step_limits = step_limits
        scheduler = "StepScheduler" if step_limits else "ProgressScheduler"
        args.scheduler_cls = f"{__name__}.{scheduler}"
        return stream

    def __init__(self, path: str) -> None:
        self.step_limits = False
        self.trace = os.environ.get("XINFERENCE_MM_STEP_TRACE") == "1"
        self.pending: dict = {}
        self.tickets: dict = {}
        self.loop: Any = None
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self.sock.setblocking(False)
            self.sock.bind(path)
        except OSError:
            self.sock.close()
            raise

    def watch(self, request_id: str, callback):
        if self.sock.fileno() < 0 or request_id in self.tickets:
            return _ignore
        if self.loop is None:
            try:
                loop = asyncio.get_running_loop()
                loop.add_reader(self.sock, self._receive)
                self.loop = loop
            except (NotImplementedError, RuntimeError, OSError):
                return _ignore
        # The native request ID may be rewritten by vLLM. Never use the
        # external ID as a cross-process key, even within one generation.
        key = secrets.token_bytes(16)
        self.tickets[request_id] = key
        self.pending[key] = (callback, 0, None)

        def unwatch():
            self.pending.pop(key, None)
            if self.tickets.get(request_id) == key:
                self.tickets.pop(request_id)

        return unwatch

    def tag(self, request_id: str, params: Any, policy=None, shadow=None) -> None:
        if self.trace:
            from ....inference_diagnostics import chat_inference_id

            # vLLM can rewrite the internal request ID. A private digest also
            # links controls that deliberately bypass chunk feedback.
            params.extra_args = {
                **(params.extra_args or {}),
                _TRACE: chat_inference_id(request_id)[:16],
            }
        key = self.tickets.get(request_id)
        if self.step_limits:
            from .mm_step import STEP_KEY

            # Derive the class only from the final local admission, including
            # any reprice. Never trust a caller-supplied scheduling hint.
            extra = dict(params.extra_args or {})
            extra.pop(STEP_KEY, None)
            if key and shadow and "hot_work_tokens" in shadow and policy:
                extra[STEP_KEY] = [
                    shadow["hot_work_tokens"],
                    policy.mm_step_hot_requests or 0,
                    policy.mm_step_cold_tokens or 0,
                    policy.mm_step_cold_min_tokens or 0,
                ]
                ready = policy.mm_step_cold_ready or 0
                age = policy.mm_step_cold_age_ms or 0
                if ready or age:
                    # Both processes share the replica's monotonic clock.
                    waited = int(shadow.get("admission_wait_ms", 0))
                    since = max(0, int(time.monotonic() * 1000) - waited)
                    extra[STEP_KEY].extend((ready, age, since))
            params.extra_args = extra or None
        if key is not None:
            params.extra_args = {**(params.extra_args or {}), _KEY: key.hex()}

    def _receive(self) -> None:
        # Bound work per event-loop turn. When a datagram is lost we retain
        # the missing credit until the ordinary first-output/finally path.
        for _ in range(16):
            try:
                packet = self.sock.recv(65536)
            except OSError:
                return
            if len(packet) % _ROW.size:
                continue
            for key, chunk, remaining in _ROW.iter_unpack(packet):
                entry = self.pending.get(key)
                if entry is None or not chunk:
                    continue
                callback, done, previous = entry
                if previous is not None and remaining + chunk > previous:
                    continue
                self.pending[key] = (callback, done + chunk, remaining)
                try:
                    callback(done + chunk, remaining)
                except Exception:
                    self.pending.pop(key, None)
                    logger.warning("Prefill progress callback failed", exc_info=True)

    def close(self) -> None:
        self.pending.clear()
        self.tickets.clear()
        if self.loop is not None and not self.loop.is_closed():
            self.loop.remove_reader(self.sock)
        self.loop = None
        self.sock.close()


def _offsets(step):
    cached = step.scheduled_cached_reqs
    offsets = dict(zip(cached.req_ids, cached.num_computed_tokens))
    offsets.update((r.req_id, r.num_computed_tokens) for r in step.scheduled_new_reqs)
    return offsets


def _step_rows(requests, step, result):
    # Use completed step offsets, never the live (async) computed cursor.
    # Decode counts describe scheduled work and can include rejected drafts.
    rows = []
    kv = result.kv_connector_output
    if kv and (kv.failed_recving or kv.invalid_block_ids):
        return rows
    offsets = _offsets(step)
    for rid in result.req_ids:
        request = requests.get(rid)
        if (
            request is None
            or rid not in offsets
            or rid not in step.num_scheduled_tokens
            or request.is_finished()
            or request.num_preemptions
            or request.num_stale_output_tokens
        ):
            continue
        tag = (getattr(request.sampling_params, "extra_args", None) or {}).get(_TRACE)
        if not isinstance(tag, str) or not re.fullmatch("[0-9a-f]{16}", tag):
            continue
        start = offsets[rid]
        count = step.num_scheduled_tokens[rid]
        prompt = min(count, max(0, request.num_prompt_tokens - start))
        rows.append((tag, start, prompt, count - prompt))
    return rows


class _StepTrace:
    """Opt-in, bounded diagnostics. Sequence gaps identify dropped records."""

    def __init__(self):
        self.seq = 0
        self.events: queue.Queue = queue.Queue(maxsize=256)
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.writer.start()

    def emit(self, rows, scheduled, limits=None):
        self.seq += 1
        try:
            self.events.put_nowait(
                dict(
                    seq=self.seq,
                    ns=time.monotonic_ns(),
                    rows=rows,
                    excluded=scheduled - len(rows),
                    limits=limits or {},
                )
            )
        except queue.Full:
            pass

    def _write(self):
        path = os.environ.get("XINFERENCE_MM_STEP_FILE")
        stream = None
        try:
            if path:
                stream = open(path, "x", buffering=1, encoding="utf-8")
            while (event := self.events.get()) is not None:
                line = json.dumps(event, separators=(",", ":"))
                if stream is None:
                    logger.info("mm_step %s", line)
                else:
                    stream.write(line + "\n")
        except OSError:
            logger.warning("Prefill step diagnostics unavailable")
        finally:
            if stream is not None:
                stream.close()

    def close(self):
        try:
            self.events.put(None, timeout=0.2)
        except queue.Full:
            return
        self.writer.join(timeout=0.5)


def _chunks(requests, step, result):
    # In async mode the live computed cursor can be several steps ahead.
    # Only this SchedulerOutput contains the offsets of the completed step.
    kv = result.kv_connector_output
    if kv and (kv.failed_recving or kv.invalid_block_ids):
        return
    offsets = _offsets(step)
    for rid in result.req_ids:
        request = requests.get(rid)
        if (
            request is None
            or request.is_finished()
            or request.num_preemptions
            or request.num_stale_output_tokens
        ):
            continue
        start = offsets.get(rid)
        if start is None or start >= request.num_prompt_tokens:
            continue
        ticket = (getattr(request.sampling_params, "extra_args", None) or {}).get(_KEY)
        if ticket:
            left = request.num_prompt_tokens - start
            chunk = min(left, step.num_scheduled_tokens[rid])
            yield _ROW.pack(bytes.fromhex(ticket), chunk, left - chunk)


class _CompletedChunks:
    def __init__(self, *, vllm_config, **kwargs):
        super().__init__(vllm_config=vllm_config, **kwargs)
        self._trace = None
        if os.environ.get("XINFERENCE_MM_STEP_TRACE") == "1":
            try:
                self._trace = _StepTrace()
            except RuntimeError:
                logger.warning("Prefill step diagnostics unavailable")
        self._chunk_socket = None
        sock = None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.setblocking(False)
            sock.connect(_path(vllm_config.kv_events_config.endpoint))
            self._chunk_socket = sock
        except OSError:
            if sock is not None:
                sock.close()
            logger.warning("Prefill progress sender unavailable", exc_info=True)

    def shutdown(self):
        if self._trace is not None:
            self._trace.close()
        if self._chunk_socket is not None:
            self._chunk_socket.close()
        return super().shutdown()

    def update_from_output(self, scheduler_output, model_runner_output):
        # Snapshot before vLLM frees finished requests. No credit leaves the
        # scheduler until the model result has been successfully processed.
        packet = b""
        if self._chunk_socket is not None:
            try:
                packet = b"".join(
                    _chunks(self.requests, scheduler_output, model_runner_output)
                )
            except Exception:
                logger.debug("Prefill progress unavailable", exc_info=True)
        rows = []
        scheduled = 0
        if self._trace is not None:
            try:
                scheduled = len(scheduler_output.num_scheduled_tokens)
                rows = _step_rows(self.requests, scheduler_output, model_runner_output)
            except Exception:
                logger.debug("Prefill step snapshot unavailable", exc_info=True)
        output = super().update_from_output(scheduler_output, model_runner_output)
        if packet:
            try:
                self._chunk_socket.send(packet)
            except OSError:
                pass  # An overloaded or stopped actor must never stall the GPU.
        if self._trace is not None:
            limits = getattr(self, "_mm_plans", {}).pop(id(scheduler_output), None)
            self._trace.emit(rows, scheduled, limits)
        return output


class ProgressScheduler:
    """Let vLLM resolve automatic async scheduling before choosing the base."""

    step_limits = False

    def __new__(cls, *, vllm_config, **kwargs):
        if vllm_config.scheduler_config.async_scheduling:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler as Base
        else:
            from vllm.v1.core.sched.scheduler import Scheduler as Base

        if cls.step_limits:
            from .mm_step import StepLimits

            class Scheduler(StepLimits, _CompletedChunks, Base):
                pass

        else:

            class Scheduler(_CompletedChunks, Base):
                pass

        return Scheduler(vllm_config=vllm_config, **kwargs)


class StepScheduler(ProgressScheduler):
    step_limits = True
