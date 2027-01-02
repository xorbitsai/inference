"""Prometheus text-format metrics, written by hand (no client library).

The server records requests, time to first audio and audio seconds; the engine pushes decode-step times and row
counts through ``observe_step`` / ``add_rows`` (it receives this object as ``Engine.load(metrics=...)``); gauges are
read from ``engine.stats()`` when ``/metrics`` is scraped. All methods are thread-safe.
"""

from __future__ import annotations

import bisect
import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

TTFA_BUCKETS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 2.0, 5.0)
STEP_BUCKETS = (0.002, 0.004, 0.006, 0.008, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.05, 0.1)


class Histogram:
    def __init__(self, buckets: Sequence[float]):
        self.buckets = tuple(buckets)
        self.counts = [0] * (len(self.buckets) + 1)
        self.sum = 0.0

    def observe(self, v: float) -> None:
        self.counts[bisect.bisect_left(self.buckets, v)] += 1
        self.sum += v

    def lines(self, name: str) -> list[str]:
        out, acc = [], 0
        for le, c in zip(self.buckets, self.counts):
            acc += c
            out.append(f'{name}_bucket{{le="{le:g}"}} {acc}')
        acc += self.counts[-1]
        out += [f'{name}_bucket{{le="+Inf"}} {acc}', f"{name}_sum {self.sum:.6f}", f"{name}_count {acc}"]
        return out


def _label(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str], int] = defaultdict(int)
        self.ttfa = Histogram(TTFA_BUCKETS)
        self.step = Histogram(STEP_BUCKETS)
        self.audio_seconds = 0.0
        self.rows: dict[str, int] = defaultdict(int)

    # server side
    def count_request(self, route: str, status: int | str) -> None:
        with self._lock:
            self.requests[(route, str(status))] += 1

    def observe_ttfa(self, seconds: float) -> None:
        with self._lock:
            self.ttfa.observe(seconds)

    def add_audio(self, seconds: float) -> None:
        with self._lock:
            self.audio_seconds += seconds

    # engine side (zonos3.server.MetricsSink)
    def observe_step(self, seconds: float) -> None:
        with self._lock:
            self.step.observe(seconds)

    def add_rows(self, kind: str, n: int) -> None:
        with self._lock:
            self.rows[kind] += n

    def render(self, stats: Mapping[str, Any]) -> str:
        with self._lock:
            lines = ["# HELP zonos3_requests_total HTTP requests and WebSocket sessions by route and status.",
                     "# TYPE zonos3_requests_total counter"]
            lines += [f'zonos3_requests_total{{route="{_label(r)}",status="{_label(s)}"}} {n}'
                      for (r, s), n in sorted(self.requests.items())]
            lines += ["# HELP zonos3_ttfa_seconds Time from request arrival to the first audio chunk.",
                      "# TYPE zonos3_ttfa_seconds histogram", *self.ttfa.lines("zonos3_ttfa_seconds"),
                      "# HELP zonos3_step_seconds Decode step time.",
                      "# TYPE zonos3_step_seconds histogram", *self.step.lines("zonos3_step_seconds"),
                      "# HELP zonos3_audio_seconds_total Seconds of audio returned to clients.",
                      "# TYPE zonos3_audio_seconds_total counter",
                      f"zonos3_audio_seconds_total {self.audio_seconds:.3f}",
                      "# HELP zonos3_rows_total LM rows processed.",
                      "# TYPE zonos3_rows_total counter"]
            lines += [f'zonos3_rows_total{{kind="{k}"}} {self.rows.get(k, 0)}'
                      for k in sorted({"prefill", "decode", *self.rows})]
        lines += ["# HELP zonos3_active_streams Streams holding an engine slot.", "# TYPE zonos3_active_streams gauge",
                  f"zonos3_active_streams {int(stats.get('active_streams', 0))}",
                  "# HELP zonos3_queue_depth Requests waiting for admission.", "# TYPE zonos3_queue_depth gauge",
                  f"zonos3_queue_depth {int(stats.get('queue_depth', 0))}",
                  "# HELP zonos3_gpu_memory_bytes GPU memory allocated per device.",
                  "# TYPE zonos3_gpu_memory_bytes gauge"]
        lines += [f'zonos3_gpu_memory_bytes{{device="{_label(d)}"}} {int(b)}'
                  for d, b in sorted((stats.get("gpu_memory_bytes") or {}).items())]
        return "\n".join(lines) + "\n"
