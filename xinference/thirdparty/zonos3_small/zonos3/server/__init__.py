"""OpenAI-compatible HTTP + WebSocket server for ``zonos3`` (``create_app`` in ``zonos3.server.app``).

This module only states what the server needs from the engine (``EngineAPI``) so that the server, its tests and the
engine agree without importing each other; it has no third-party imports.

Contract
--------
* Every generation method enqueues the request and returns a ``zonos3.stream.Stream`` at once (the server still
  calls it from a worker thread, so a method that tokenises or encodes before returning does not block the event
  loop). Admission failures raise ``Overloaded``; prompt/audio problems raise ``PromptTooLong``/``InvalidAudio``
  (any ``EngineError``/``ValueError`` maps to HTTP 400, ``Overloaded`` to 429, ``EngineFailure`` (an internal
  failure, raised or ending a stream) to 500).
* A ``Stream`` yields ``Audio(pcm float32 [n] @ 44.1 kHz)`` / ``Text(delta)`` events (and, for ``chat`` with
  ``top_logprobs``, a ``Logprob`` before the text of each token) and ends with exactly one
  ``Done(finish_reason, usage)``, ``usage = {"input_tokens", "output_tokens", "total_tokens"}``. ``cancel()`` (called
  on client disconnect) must make the stream end promptly (``Done("cancelled")`` or end of iteration).
* ``sampling`` is ``None`` or a ``dict`` holding only the fields the client set, a subset of ``temperature``,
  ``top_k``, ``top_p``, ``repetition_penalty``, ``seed``; the engine applies them over its per-task defaults
  (e.g. ``dataclasses.replace(default_sampling, **sampling)``).
* Voices are objects with ``codes`` (int16 ``[F, 10]``), ``transcript`` (``str | None``) and ``save(path)``; the server
  loads stored voices with ``Settings.load_voice`` (default ``zonos3.engine.Voice.load``).
* Stored voices live in ``Settings.voices_dir`` (the shared catalog at the top, client ``c``'s private voices under
  ``clients/<c>/``) and are read on demand. Several servers may share the directory (``Settings.voices_sync``,
  ``VoicesSync`` below): each pulls on a missed voice name, before listings and writes, and every
  ``Settings.voices_refresh_interval`` seconds.
* Chat turns are ``ChatTurn(role, parts)`` with ``role`` in {"user", "assistant"} and ``parts`` a list of ``str`` or
  ``(wave float32 [n], sample_rate)``.
* Metrics: ``serve.py`` passes the server's ``zonos3.server.metrics.Metrics`` to ``Engine.load(metrics=...)``; the
  engine calls ``metrics.observe_step(seconds)`` after every decode step and ``metrics.add_rows(kind, n)``
  (``kind`` = "prefill" | "decode") for every batch of rows it runs (``MetricsSink`` below). Gauges come from
  ``stats()``. Request counts, time to first audio and audio seconds are measured by the server.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, Protocol, runtime_checkable


class ChatTurn(NamedTuple):
    role: str  # "user" | "assistant"
    parts: list  # str | (wave float32 [n], sample_rate)


class HistoryTurn(NamedTuple):
    """One earlier dialogue turn given to ``speak(history=...)`` as context: its text, its 1-based speaker index and
    its codec codes (int16 ``[F, 10]``) or ``None`` (text only)."""

    text: str
    speaker: int
    codes: Any


@runtime_checkable
class VoiceLike(Protocol):
    codes: Any  # torch.Tensor int16 [F, 10]
    transcript: str | None

    def save(self, path: str) -> None: ...


@runtime_checkable
class FedStreamLike(Protocol):
    """A ``Stream`` whose text is supplied incrementally (``Engine.speak_stream``). ``feed``/``end``/``cancel`` are
    called on the server's event-loop thread: they must be thread-safe and must not block."""

    def feed(self, text: str) -> None: ...
    def end(self) -> None: ...
    def cancel(self) -> None: ...


@runtime_checkable
class AudioFedStreamLike(Protocol):
    """A ``Stream`` whose audio is supplied in chunks (``Engine.transcribe_stream``). ``feed`` encodes the chunk: the
    server calls it from a worker thread."""

    def feed(self, wave, sample_rate: int, final: bool = False) -> None: ...
    def end(self) -> None: ...
    def cancel(self) -> None: ...


class MetricsSink(Protocol):
    def observe_step(self, seconds: float) -> None: ...
    def add_rows(self, kind: str, n: int) -> None: ...


class VoicesSync(Protocol):
    """Shares ``Settings.voices_dir`` between servers (e.g. a shared network volume mounted by every replica). ``pull`` makes
    the changes other servers published visible under the directory; ``push`` publishes this server's. Called from a
    worker thread while no voice file is open."""

    def pull(self) -> None: ...
    def push(self) -> None: ...


@runtime_checkable
class EngineAPI(Protocol):
    """The subset of ``zonos3.engine.Engine`` the server uses (plan step 11)."""

    def speak(self, text: str, *, voices: Sequence[VoiceLike] = (), instructions: str | None = None,
              pauses: bool = True, history: Sequence[HistoryTurn] = (),
              sampling: Mapping[str, Any] | None = None, max_seconds: float | None = None,
              language: str | None = None, reference_cfg: float | None = 1.4,
              instruction_cfg: float | None = 2.0, tag_cfg: float | None = 1.5): ...

    def speak_stream(self, *, voices: Sequence[VoiceLike] = (), instructions: str | None = None,
                     pauses: bool = True, sampling: Mapping[str, Any] | None = None,
                     max_seconds: float | None = None, language: str | None = None, lookahead: int = 1,
                     reference_cfg: float | None = 1.4, instruction_cfg: float | None = 2.0,
                     tag_cfg: float | None = 1.5) -> FedStreamLike: ...

    def transcribe_stream(self, *, instructions: Sequence[str] = (), sampling: Mapping[str, Any] | None = None,
                          max_seconds: float | None = None) -> AudioFedStreamLike: ...

    def transcribe(self, wave, sample_rate: int, *, instructions: Sequence[str] = (), context: str | None = None,
                   speaker_labels: bool = False, pauses: bool = False, sampling: Mapping[str, Any] | None = None,
                   max_tokens: int | None = None): ...

    def translate(self, wave, sample_rate: int, *, language: str = "English",
                  sampling: Mapping[str, Any] | None = None, max_tokens: int | None = None): ...

    def chat(self, turns: Sequence[ChatTurn], *, task: str = "chat", system: str | None = None,
             sampling: Mapping[str, Any] | None = None, max_tokens: int = 1024,
             top_logprobs: int | None = None): ...

    def generate_audio(self, prompt: str, *, sampling: Mapping[str, Any] | None = None,
                       max_seconds: float = 30): ...

    def continue_audio(self, wave, sample_rate: int, *, sampling: Mapping[str, Any] | None = None,
                       max_seconds: float = 30): ...

    def complete_text(self, text: str, *, sampling: Mapping[str, Any] | None = None, max_tokens: int = 256): ...

    def voice(self, wave, sample_rate: int, transcript: str | None = None) -> VoiceLike:
        """Encode a reference (blocking; raises ``InvalidAudio`` below 1 s)."""

    def encode(self, wave, sample_rate: int):
        """Codec codes int16 ``[F, 10]`` (blocking)."""

    def register_voice(self, name: str, voice: VoiceLike) -> None:
        """Called for every stored voice at startup and on upload: prefill + snapshot the reference prefix so the
        first request with this voice hits the prefix cache (blocking)."""

    def unregister_voice(self, name: str) -> None:
        """Drop the cached prefix of a deleted voice."""

    def stats(self) -> Mapping[str, Any]:
        """At least: ``ready`` (bool: all replicas warm), ``active_streams`` (int), ``queue_depth`` (int),
        ``gpu_memory_bytes`` (``{device: allocated bytes}``)."""

    def health(self) -> str | None:
        """Why the engine can no longer serve (e.g. a dead or stalled worker thread, a broken device), or None;
        ``/health`` answers 503 ``{"status": "failed", "reason": ...}`` while it is set."""


__all__ = ["AudioFedStreamLike", "ChatTurn", "EngineAPI", "FedStreamLike", "HistoryTurn", "MetricsSink", "VoiceLike", "VoicesSync"]
