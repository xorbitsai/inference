"""Request-scoped telemetry for routed chat. Never retain bodies or provider credentials."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from urllib.parse import quote

from .. import constants
from .streaming_outcome import StreamOutcome, StreamState

logger = logging.getLogger(__name__)

ROUTER_HEADERS = (
    "X-Xinference-Router-Strategy",
    "X-Xinference-Router-Backend",
    "X-Xinference-Router-Provider",
    "X-Xinference-Router-Reason",
    "X-Xinference-Router-Attempts",
)


@dataclass
class RouteAttempt:
    target: str
    result: str = "rejected"
    provider: str | None = None


@dataclass
class ChatRouteTrace:
    """Only authorized, eligible targets enter the trace, at most eight per route."""

    route: str
    strategy: str
    stream: bool
    attempts: list[RouteAttempt] = field(default_factory=list)

    def start(self, uid: str) -> RouteAttempt:
        attempt = RouteAttempt(uid)
        self.attempts.append(attempt)
        return attempt

    @property
    def selected(self) -> RouteAttempt | None:
        if self.attempts and self.attempts[-1].result == "selected":
            return self.attempts[-1]
        return None

    @property
    def reason(self) -> str:
        if self.selected is None:
            return self.attempts[-1].result if self.attempts else "rejected"
        return self.attempts[-2].result if len(self.attempts) > 1 else "primary"

    def headers(self) -> dict[str, str]:
        selected = self.selected
        if selected is None:
            return {}
        # Only expose the public model UID or alias and optional display name.
        # Both local UIDs and provider names can contain non-ASCII characters.
        headers = {
            "X-Xinference-Router-Strategy": self.strategy,
            "X-Xinference-Router-Backend": quote(selected.target, safe=":/"),
            "X-Xinference-Router-Reason": self.reason,
            "X-Xinference-Router-Attempts": str(len(self.attempts)),
        }
        if selected.provider:
            headers["X-Xinference-Router-Provider"] = quote(
                selected.provider, safe=":/"
            )
        return headers

    def finish(
        self,
        request_id: str,
        status: int,
        elapsed: float,
        stream_outcome: StreamOutcome | None,
    ) -> None:
        if stream_outcome and stream_outcome.state is not StreamState.COMPLETED:
            outcome = stream_outcome.state.value
        elif status == 499:
            outcome = "cancelled"
        else:
            outcome = "success" if status < 400 else "failed"
        selected = self.selected
        kind = "none"
        if selected:
            kind = "external" if selected.target.startswith("external:") else "local"
        if logger.isEnabledFor(logging.INFO):
            self._log_event(request_id, status, elapsed, outcome)
        if not constants.is_metrics_disabled():
            self._record_metrics(kind, outcome, elapsed)
        if constants.XINFERENCE_ENABLE_OTEL:
            self._record_span(request_id, outcome)

    def _log_event(
        self, request_id: str, status: int, elapsed: float, outcome: str
    ) -> None:
        selected = self.selected
        event = {
            "request_id": request_id,
            "route": self.route,
            "strategy": self.strategy,
            "stream": self.stream,
            "backend": selected.target if selected else None,
            "provider": selected.provider if selected else None,
            "reason": self.reason,
            "attempts": [
                {"target": a.target, "result": a.result, "provider": a.provider}
                for a in self.attempts
            ],
            "status_code": status,
            "outcome": outcome,
            "elapsed_ms": round(elapsed * 1000, 3),
        }
        logger.info("routed_chat %s", json.dumps(event, ensure_ascii=True))

    def _record_metrics(self, kind: str, outcome: str, elapsed: float) -> None:
        from ..core import metrics

        # Keep IDs, user-defined names and error text out of metric labels.
        labels = {
            "strategy": self.strategy,
            "target_type": kind,
            "stream": str(self.stream).lower(),
        }
        metrics.routed_chat_requests_total.inc({**labels, "outcome": outcome})
        metrics.routed_chat_duration_seconds.observe(labels, elapsed)
        for attempt in self.attempts[:-1]:
            metrics.routed_chat_fallbacks_total.inc(
                {"strategy": self.strategy, "reason": attempt.result}
            )

    def _record_span(self, request_id: str, outcome: str) -> None:
        from opentelemetry.trace import get_current_span

        span = get_current_span()
        if not span.is_recording():
            return
        span.set_attribute("xinference.router.request_id", request_id)
        span.set_attribute("xinference.router.strategy", self.strategy)
        span.set_attribute("xinference.router.reason", self.reason)
        span.set_attribute("xinference.router.outcome", outcome)
        selected = self.selected
        if selected:
            span.set_attribute("xinference.router.backend", selected.target)
            if selected.provider:
                span.set_attribute("xinference.router.provider", selected.provider)
        for attempt in self.attempts:
            span.add_event(
                "xinference.router.attempt",
                {"target": attempt.target, "result": attempt.result},
            )
