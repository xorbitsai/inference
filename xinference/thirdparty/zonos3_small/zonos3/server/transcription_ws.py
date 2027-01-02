"""``WS /v1/audio/transcriptions/stream``: transcription of audio that arrives while it is spoken.

Client → server:
  ``{"type": "session.config", sample_rate? (16000), chunk_seconds? (2.0, 0.5-10), instructions?, max_seconds?,
  sampling fields}`` — first message; may be sent again between recordings.
  binary frames — the recording as signed 16-bit little-endian mono PCM at ``sample_rate``, cut anywhere.
  ``{"type": "input.done"}`` — ends the recording; the connection stays open for the next one.
  ``{"type": "session.close"}`` — cancels any running transcription and closes.
Server → client:
  ``{"type": "session.configured", "session_id", "sample_rate", "chunk_seconds"}``;
  ``{"type": "transcript.text.delta", "delta"}`` as the text of each chunk is written;
  ``{"type": "transcript.text.done", "text", "usage", "finish_reason"}`` when the recording's transcript is
  complete; ``{"type": "session.done"}`` after it; ``{"type": "error", "error": {...}}``.

A recording is one ``engine.transcribe_stream``, in the trained ``⟨asr⟩⟨stream⟩`` layout: the model is given the audio
``chunk_seconds`` at a time and writes each chunk's text before the next one. The audio left at ``input.done`` is the
final chunk.
"""

from __future__ import annotations

import asyncio
import json
import uuid

import torch
from pydantic import ValidationError

from zonos3.config import FRAME_RATE
from zonos3.stream import Done, EngineError, Text

from .app import APIError, _validation_message, engine_error, submit
from .schemas import TranscriptionSessionConfig
from .speech_ws import SpeechSession, _Closed

MIN_CHUNK_SECONDS = 0.1   # shortest chunk the engine takes (``engine.MIN_STREAM_CHUNK_SECONDS``)


class TranscriptionSession(SpeechSession):
    def __init__(self, ws, *, engine, settings):
        super().__init__(ws, engine=engine, settings=settings, resolve_voices=None)
        self.session_id = f"transcription_ws_{uuid.uuid4().hex}"
        self.buffer = bytearray()

    async def receive(self, timeout: float) -> tuple[dict, int]:
        """The next message; a binary frame comes back as ``{"type": "input.audio", "audio": bytes}``."""
        message = await asyncio.wait_for(self.ws.receive(), timeout)
        if message["type"] == "websocket.disconnect":
            raise _Closed
        data = message.get("bytes")
        if data is not None:
            if len(data) > self.settings.ws_max_audio_bytes:
                raise APIError(413, f"audio frame exceeds {self.settings.ws_max_audio_bytes} bytes",
                               code="request_too_large")
            return {"type": "input.audio", "audio": data}, len(data)
        text = message.get("text") or ""
        if len(text.encode()) > self.settings.ws_max_config_bytes:
            raise APIError(413, f"message exceeds {self.settings.ws_max_config_bytes} bytes", code="request_too_large")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as e:
            raise APIError(400, f"invalid JSON: {e}") from e
        if not isinstance(payload, dict):
            raise APIError(400, "messages must be JSON objects")
        return payload, len(text)

    async def configure(self, payload: dict) -> None:
        raw = payload.get("session")
        fields = raw if isinstance(raw, dict) else {k: v for k, v in payload.items() if k != "type"}
        try:
            cfg = TranscriptionSessionConfig.model_validate(fields)
        except ValidationError as e:
            msg, param = _validation_message(e.errors())
            raise APIError(400, msg, param=param) from e
        self.config = cfg
        await self.send_json({"type": "session.configured", "session_id": self.session_id,
                              "sample_rate": cfg.sample_rate, "chunk_seconds": cfg.chunk_seconds})

    async def loop(self) -> None:
        while True:
            try:
                payload, _ = await self.receive(self.settings.ws_idle_timeout)
            except asyncio.TimeoutError:
                await self.send_error(APIError(400, "idle timeout", code="idle_timeout"))
                return
            except APIError as e:
                await self.send_error(e)
                if e.status_code == 413:
                    return
                continue
            kind = payload.get("type")
            try:
                if kind == "input.audio":
                    await self.input_audio(payload["audio"])
                elif kind == "input.done":
                    await self.input_done()
                elif kind == "session.config":
                    if self.fed is not None or self.buffer:
                        raise APIError(400, "session.config is only accepted between recordings", param="type")
                    await self.configure(payload)
                elif kind == "session.close":
                    return
                else:
                    raise APIError(400, f"unsupported message type {kind!r}", param="type")
            except APIError as e:
                await self.send_error(e)
            except EngineError as e:
                await self.send_error(engine_error(e))

    def _samples(self, seconds: float) -> int:
        """``seconds`` in samples of the client's audio, as a whole number of the model's 15 Hz frames (training cut
        the audio between frames)."""
        frames = max(1, round(seconds * FRAME_RATE))
        return int(round(frames * self.config.sample_rate / FRAME_RATE))

    async def _feed(self, count: int, final: bool) -> None:
        """Give the engine the first ``count`` buffered samples as one chunk."""
        cfg = self.config
        data, self.buffer = bytes(self.buffer[:2 * count]), self.buffer[2 * count:]
        wave = torch.frombuffer(bytearray(data), dtype=torch.int16).float() / 32768.0
        if self.fed is None:
            kwargs = {"max_seconds": cfg.max_seconds} if cfg.max_seconds is not None else {}
            self.fed = await submit(self.engine.transcribe_stream,
                                    instructions=(cfg.instructions,) if cfg.instructions else (),
                                    sampling=cfg.sampling(), **kwargs)
            self.pump = asyncio.create_task(self.run_pump(self.fed))
        if not self.pump.done():
            await submit(self.fed.feed, wave, cfg.sample_rate, final)

    async def input_audio(self, data: bytes) -> None:
        self.buffer += data
        chunk, least = self._samples(self.config.chunk_seconds), int(MIN_CHUNK_SECONDS * self.config.sample_rate) + 1
        # a chunk is cut only when what stays can be a chunk too: the audio left at input.done is the final chunk
        while len(self.buffer) // 2 >= chunk + least:
            await self._feed(chunk, False)

    async def input_done(self) -> None:
        left = len(self.buffer) // 2
        if left > MIN_CHUNK_SECONDS * self.config.sample_rate:
            await self._feed(left, True)
        elif self.fed is not None:
            self.fed.end()
        self.buffer.clear()
        if self.pump is not None:
            await asyncio.gather(self.pump, return_exceptions=True)
        else:
            await self.send_json({"type": "transcript.text.done", "text": "", "usage": None, "finish_reason": "stop"})
        await self.send_json({"type": "session.done"})
        self.fed, self.pump = None, None

    async def run_pump(self, fed) -> None:
        text = []
        try:
            async for ev in fed:
                if isinstance(ev, Text):
                    text.append(ev.delta)
                    await self.send_json({"type": "transcript.text.delta", "delta": ev.delta})
                elif isinstance(ev, Done):
                    await self.send_json({"type": "transcript.text.done", "text": "".join(text),
                                          "usage": ev.usage, "finish_reason": ev.finish_reason})
        except EngineError as e:
            await self.send_error(engine_error(e))
        except Exception:  # the socket closed under us: stop generating
            fed.cancel()
            raise
