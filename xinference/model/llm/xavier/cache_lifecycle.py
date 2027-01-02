# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Bounded agent lifecycle hints and soft eviction ordering for free KV blocks."""

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable

CACHE_SESSION_ARG = "_xinference_cache_session"
CACHE_SESSION_TTL = 300.0
# vLLM refreshes retention on admissions, so it can miss the entire window.
WAIT_LEAD_SECONDS = 0.5
WAIT_GRACE_SECONDS = 1.0
MAX_EXPECTED_WAIT_MS = int((CACHE_SESSION_TTL - WAIT_GRACE_SECONDS) * 1000)
MAX_CACHE_SESSIONS = 4096
MAX_CACHE_SESSIONS_PER_SCOPE = 1024
MAX_SESSION_PREFIX_KEYS = 4096

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheSessionTag:
    """Credential-scoped metadata created at the authenticated API boundary."""

    id: str
    revision: int
    phase: str = "active"
    scope: str = ""
    expected_wait_ms: int | None = None
    wait_window_ms: list[int] | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.expected_wait_ms is None:
            del data["expected_wait_ms"]
        if self.wait_window_ms is None:
            del data["wait_window_ms"]
        return data


def validate_cache_session(value: Any, *, control: bool = False) -> dict:
    if not isinstance(value, dict):
        raise ValueError("cache_session must be an object")
    session_id = value.get("id")
    revision = value.get("revision")
    if (
        not isinstance(session_id, str)
        or not session_id.strip()
        or len(session_id) > 128
    ):
        raise ValueError(
            "cache_session.id must be a non-blank string of at most 128 characters"
        )
    if type(revision) is not int or not 0 <= revision < 2**63:
        raise ValueError(
            "cache_session.revision must be a non-negative integer below 2**63"
        )
    phase = value.get("phase") if control else "active"
    if phase not in ("active", "waiting", "finished"):
        raise ValueError("cache_session.phase must be active, waiting, or finished")
    data = {"id": session_id, "revision": revision, "phase": phase}
    wait = value.get("expected_wait_ms") if control else None
    if wait is not None:
        if (
            phase != "waiting"
            or type(wait) is not int
            or not 0 <= wait <= MAX_EXPECTED_WAIT_MS
        ):
            raise ValueError(
                "cache_session.expected_wait_ms requires phase waiting and "
                f"an integer from 0 to {MAX_EXPECTED_WAIT_MS}"
            )
        data["expected_wait_ms"] = wait
    window = value.get("wait_window_ms") if control else None
    if window is not None:
        if (
            wait is None
            or not isinstance(window, list)
            or len(window) != 2
            or any(type(ms) is not int for ms in window)
            or not 0 <= window[0] <= wait <= window[1] <= 300_000
            or window[0] == window[1]
        ):
            raise ValueError(
                "cache_session.wait_window_ms must bracket expected_wait_ms within "
                "0..300000 and end after it starts"
            )
        data["wait_window_ms"] = list(window)
    return data


class CacheSessionRegistry:
    """Expire crashed clients' hints and ignore delayed older transitions."""

    def __init__(
        self,
        capacity: int = MAX_CACHE_SESSIONS,
        ttl: float = CACHE_SESSION_TTL,
        clock: Callable[[], float] = time.monotonic,
        scope_capacity: int = MAX_CACHE_SESSIONS_PER_SCOPE,
    ):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self.states: OrderedDict[str, tuple[int, str, float]] = OrderedDict()
        self.scope_capacity = min(scope_capacity, capacity)
        self.scopes: Dict[str, OrderedDict[str, None]] = {}
        self.session_scopes: Dict[str, str] = {}
        self.wait_windows: Dict[str, tuple[float, float]] = {}

    def _remove(self, session_id: str) -> None:
        self.states.pop(session_id)
        self.wait_windows.pop(session_id, None)
        scope = self.session_scopes.pop(session_id)
        sessions = self.scopes[scope]
        sessions.pop(session_id)
        if not sessions:
            del self.scopes[scope]

    def update(self, session: dict) -> bool | str:
        # A chat may ask for a private observation in the existing reply.
        # Control updates, bindings and older callers still receive a bool.
        accepted: bool | str = True
        now = self.clock()
        while self.states and next(iter(self.states.values()))[2] <= now:
            self._remove(next(iter(self.states)))
        session_id, revision, phase = (
            session["id"],
            session["revision"],
            session["phase"],
        )
        previous = self.states.get(session_id)
        if previous is not None:
            if (
                revision < previous[0]
                or revision == previous[0]
                and phase != previous[1]
            ):
                return False
            if (
                phase == "active"
                and previous[1] == "waiting"
                and revision == previous[0] + 1
                and ("diagnostic_id" in session or session.get("report_resume"))
            ):
                from .... import inference_diagnostics

                bounds = self.wait_windows.get(session_id)
                arrival = "untimed"
                if bounds is not None:
                    start, end = bounds
                    arrival = (
                        "early" if now < start else "late" if now > end else "within"
                    )
                if session.get("report_resume"):
                    accepted = arrival
                if inference_diagnostics.ENABLED and "diagnostic_id" in session:
                    inference_diagnostics.record(
                        "cache_resume",
                        inference_id=session["diagnostic_id"],
                        window=arrival,
                    )
        # A retry or heartbeat extends the TTL, never the estimated return.
        if previous is None or revision > previous[0]:
            if phase == "waiting" and session.get("expected_wait_ms") is not None:
                window = session.get("wait_window_ms")
                if window is None:
                    deadline = now + session["expected_wait_ms"] / 1000
                    start, end = (
                        deadline - WAIT_LEAD_SECONDS,
                        deadline + WAIT_GRACE_SECONDS,
                    )
                else:
                    start, end = now + window[0] / 1000, now + window[1] / 1000
                self.wait_windows[session_id] = (start, end)
            else:
                self.wait_windows.pop(session_id, None)
        self.states[session_id] = revision, phase, now + self.ttl
        self.states.move_to_end(session_id)
        scope = session.get("scope", "")
        sessions = self.scopes.setdefault(scope, OrderedDict())
        sessions[session_id] = None
        sessions.move_to_end(session_id)
        self.session_scopes[session_id] = scope
        if len(sessions) > self.scope_capacity:
            self._remove(next(iter(sessions)))
        if len(self.states) > self.capacity:
            self._remove(next(iter(self.states)))
        return accepted

    def get(
        self, session_ids: Iterable[str], *, for_retention: bool = False
    ) -> Dict[str, str]:
        now = self.clock()
        phases = {
            session_id: state[1]
            for session_id in session_ids
            if (state := self.states.get(session_id)) is not None and state[2] > now
        }
        if for_retention and self.wait_windows:
            for session_id in phases:
                window = self.wait_windows.get(session_id)
                if window is not None and not window[0] <= now <= window[1]:
                    # Keep the chain tracked, without giving it eviction preference.
                    phases[session_id] = "deferred"
        return phases


class SessionPrefixPolicy:
    """Engine-independent, bounded soft retention of immutable prefix keys.

    Waiting prefixes are touched tail first so their causal heads survive
    longest. Nothing is pinned: allocation, active reads and P/D leases win.
    Finished or expired sessions immediately lose this preference, without
    deleting pages another session may still use.
    """

    def __init__(self):
        self.registry = CacheSessionRegistry()
        self.prefixes: OrderedDict[str, list[str]] = OrderedDict()
        self.key_count = 0

    def bind(self, session: dict, keys: list[str]) -> bool:
        if (
            not isinstance(keys, (list, tuple))
            or len(keys) > MAX_SESSION_PREFIX_KEYS
            or any(
                not isinstance(key, str)
                or len(key) != 64
                or any(c not in "0123456789abcdef" for c in key)
                for key in keys
            )
        ):
            raise ValueError("Invalid Xavier session prefix keys")
        if not self.registry.update(session):
            return False
        previous = self.prefixes.pop(session["id"], [])
        self.key_count -= len(previous)
        # Batches can arrive independently, including during vLLM offload.
        keys = list(dict.fromkeys([*previous, *keys]))[:MAX_SESSION_PREFIX_KEYS]
        self.prefixes[session["id"]] = keys
        self.key_count += len(keys)
        self._prune_prefixes()
        while self.key_count > MAX_SESSION_PREFIX_KEYS:
            _, dropped = self.prefixes.popitem(last=False)
            self.key_count -= len(dropped)
        return True

    def _prune_prefixes(self) -> Dict[str, str]:
        phases = self.registry.get(self.prefixes, for_retention=True)
        for session_id in list(self.prefixes):
            if session_id not in phases or phases[session_id] == "finished":
                self.key_count -= len(self.prefixes.pop(session_id))
        return phases

    def waiting_keys(self, session_ids: set[str] | None = None) -> list[str]:
        phases = self._prune_prefixes()
        positions: Dict[str, int] = {}
        for session_id, keys in self.prefixes.items():
            if phases[session_id] == "waiting" and (
                session_ids is None or session_id in session_ids
            ):
                for position, key in enumerate(keys):
                    positions[key] = max(position, positions.get(key, -1))
        return sorted(positions, key=positions.__getitem__, reverse=True)


async def bind_cache_session(config: dict, session: Any, keys: list[str]) -> None:
    """Best-effort metadata RPC, never part of model correctness or KV ownership."""
    if not isinstance(session, CacheSessionTag) or config.get("role"):
        return
    import xoscar as xo

    async def bind():
        ref = await xo.actor_ref(address=config["address"], uid=config["uid"])
        await ref.bind_cache_session(session.to_dict(), keys[:MAX_SESSION_PREFIX_KEYS])

    try:
        await asyncio.wait_for(bind(), timeout=0.5)
    except Exception:
        logger.debug(
            "Agent prefix binding unavailable; continuing inference", exc_info=True
        )
