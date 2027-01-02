"""Result streams handed to library callers and the server.

A ``Stream`` is filled by engine threads and consumed either synchronously (``for ev in stream``) or
asynchronously (``async for ev in stream``). Events: ``Audio(pcm)`` (float32 mono @ 44.1 kHz), ``Text(delta)``,
``Logprob(token, logprob, top)`` (when asked for), ``Done(finish_reason, usage)`` (always last). Errors raised inside the engine are re-raised in the consumer.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .config import SAMPLE_RATE


class EngineError(RuntimeError):
    """Base class of request errors raised by the engine."""


class PromptTooLong(EngineError):
    pass


class Overloaded(EngineError):
    pass


class InvalidAudio(EngineError):
    pass


class EngineFailure(EngineError):
    """The engine failed internally (not the request's fault); the server answers 500, which clients retry."""


@dataclass
class Audio:
    pcm: torch.Tensor  # float32 [n] @ 44100 Hz


@dataclass
class Text:
    delta: str


@dataclass
class Logprob:
    """A generated text token (its bytes; a token can end inside a UTF-8 character), its log-probability and the
    likeliest alternatives ``[(token bytes, log-probability)]``, most likely first. It precedes the ``Text`` event that
    holds the token's text."""

    token: bytes
    logprob: float
    top: list = field(default_factory=list)


@dataclass
class Done:
    finish_reason: str
    usage: dict = field(default_factory=dict)


@dataclass
class _Error:
    error: BaseException


class Stream:
    """Events of one request. Thread-safe producer side (``_put``), one consumer."""

    def __init__(self, request_id: str, on_cancel: Callable[["Stream"], None] | None = None):
        self.request_id = request_id
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._on_cancel = on_cancel
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._waiter: asyncio.Future | None = None
        self._finished = False
        self.cancelled = False
        # backpressure accounting (read by the scheduler)
        self.undelivered_events = 0
        self.undelivered_samples = 0
        self.ttfa: float | None = None
        self.created: float | None = None

    # ------------------------------------------------------------------------------------------- producer
    def _put(self, ev: Any) -> None:
        with self._lock:
            self.undelivered_events += 1
            if isinstance(ev, Audio):
                self.undelivered_samples += int(ev.pcm.numel())
            self._q.put(ev)
            loop, waiter = self._loop, self._waiter
            self._waiter = None
        if waiter is not None and loop is not None:
            loop.call_soon_threadsafe(_wake, waiter)

    def _fail(self, error: BaseException) -> None:
        self._put(_Error(error))

    # ------------------------------------------------------------------------------------------- consumer
    def _take(self, ev: Any) -> Any:
        with self._lock:
            self.undelivered_events -= 1
            if isinstance(ev, Audio):
                self.undelivered_samples -= int(ev.pcm.numel())
        if isinstance(ev, _Error):
            self._finished = True
            raise ev.error
        if isinstance(ev, Done):
            self._finished = True
        return ev

    def __iter__(self):
        return self

    def __next__(self):
        if self._finished:
            raise StopIteration
        return self._take(self._q.get())

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._finished:
            raise StopAsyncIteration
        while True:
            try:
                return self._take(self._q.get_nowait())
            except queue.Empty:
                pass
            loop = asyncio.get_running_loop()
            with self._lock:
                if not self._q.empty():
                    continue
                self._loop = loop
                self._waiter = loop.create_future()
                waiter = self._waiter
            await waiter

    def cancel(self) -> None:
        if not self.cancelled and not self._finished:
            self.cancelled = True
            if self._on_cancel is not None:
                self._on_cancel(self)

    # ------------------------------------------------------------------------------------------- helpers
    def audio(self) -> torch.Tensor:
        """Block until done; the concatenated audio."""
        chunks = [ev.pcm for ev in self if isinstance(ev, Audio)]
        return torch.cat(chunks) if chunks else torch.zeros(0)

    def text(self) -> str:
        """Block until done; the concatenated text."""
        return "".join(ev.delta for ev in self if isinstance(ev, Text))

    @property
    def undelivered_seconds(self) -> float:
        return self.undelivered_samples / SAMPLE_RATE


def _wake(fut: asyncio.Future) -> None:
    if not fut.done():
        fut.set_result(None)
