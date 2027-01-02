# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Agent cache measurements in the API and Xavier service processes."""

import json
import logging
import os
import threading
from contextlib import suppress
from functools import lru_cache

from .otel import is_otel_initialized, setup_otel

logger = logging.getLogger(__name__)
_setup_lock = threading.Lock()
_setup_pid: int | None = None


def service_metrics_enabled() -> bool:
    """A Xavier service actor can live outside the supervisor process."""
    from ..constants import XINFERENCE_ENABLE_OTEL

    global _setup_pid
    if XINFERENCE_ENABLE_OTEL and not is_otel_initialized():
        # setup_otel can log and return after installing only some providers.
        # Do not register them again on every model launch in this process.
        with _setup_lock:
            if _setup_pid != os.getpid() and not is_otel_initialized():
                _setup_pid = os.getpid()
                with suppress(Exception):
                    setup_otel(instrument_app=False, register_worker_metrics=False)
    return is_otel_initialized()


@lru_cache(maxsize=16)
def _counter(name: str):
    from opentelemetry import metrics

    return metrics.get_meter("xinference.agent").create_counter(
        "xinference.agent.cache." + name
    )


def warmup_delta(changes: dict) -> None:
    # The log snapshot is cumulative. OTEL counters must receive deltas only.
    if not is_otel_initialized():
        return
    with suppress(Exception):
        for name, value in changes.items():
            # A first read with no later demand has a real zero numerator.
            if value or (name == "reread_pages" and changes.get("read_pages")):
                _counter("warmup." + name).add(value)


class CacheResume:
    """One confirmed waiting -> chat transition, including streaming replies."""

    def __init__(self, window: str):
        self.attributes = {"window": window}
        self.usage: tuple[int, int] | None = None
        self.span = None
        with suppress(Exception):
            _counter("resumes").add(1, self.attributes)
        with suppress(Exception):
            from opentelemetry import trace

            self.span = trace.get_current_span()
            self.span.set_attribute("xinference.cache.window", window)

    def observe(self, item) -> None:
        # Observe before the API hides usage on choice chunks. Keep only
        # numeric counts. Never retain a response or parse ordinary deltas.
        try:
            if isinstance(item, (bytes, bytearray)):
                if b'"cached_tokens"' not in item:
                    return
                item = json.loads(item.removeprefix(b"data:"))
            elif isinstance(item, str):
                if '"cached_tokens"' not in item:
                    return
                item = json.loads(item.removeprefix("data:"))
            if not isinstance(item, dict) or not isinstance(item.get("usage"), dict):
                return
            usage = item["usage"]
            prompt = usage.get("prompt_tokens")
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if type(prompt) is int and type(cached) is int and 0 <= cached <= prompt:
                self.usage = (prompt, cached)
        except Exception:
            logger.debug("Skipped unreadable cache usage")

    def finish(self) -> None:
        if self.usage is None:
            return
        prompt, cached = self.usage
        self.usage = None
        with suppress(Exception):
            _counter("measured_resumes").add(1, self.attributes)
            _counter("input_tokens").add(prompt, self.attributes)
            _counter("cached_tokens").add(cached, self.attributes)
        if self.span is not None:
            with suppress(Exception):
                self.span.set_attribute("xinference.cache.input_tokens", prompt)
                self.span.set_attribute("xinference.cache.cached_tokens", cached)
