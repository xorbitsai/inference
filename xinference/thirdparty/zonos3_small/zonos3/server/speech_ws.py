"""``WS /v1/audio/speech/stream``: incremental-text TTS.

Wire protocol (that of vLLM-Omni ``serving_speech_stream.py`` and sglang-omni ``speech_ws.py``):

Client → server (JSON text frames):
  ``{"type": "session.config", voice?, references?, ref_audio?, ref_text?, instructions?, response_format?
  (pcm default | wav | mp3 | opus | aac | flac), sample_rate?, max_seconds?, lookahead? (0-3 words previewed after
  each chunk of text, default 1), reference_cfg?, instruction_cfg?, tag_cfg? (guidance scales, 1-5), sampling fields}`` — first message
  (within ``ws_config_timeout``, ≤ ``ws_max_config_bytes``; fields may also sit under a ``session`` key); may be sent
  again between utterances.
  ``{"type": "input.text", "text": ...}`` (≤ ``ws_max_text_bytes``) — appends text to the current utterance.
  ``{"type": "input.done"}`` — ends the utterance; the connection stays open.
  ``{"type": "session.close"}`` — cancels any running utterance and closes.
Server → client:
  ``{"type": "session.configured", "session_id", "response_format", "sample_rate"}``;
  ``{"type": "audio.start", "utterance_index", "format", "sample_rate"}`` right before the first binary frame;
  binary frames of encoded audio; ``{"type": "audio.done", "utterance_index", "usage", "finish_reason"}`` when the
  utterance's audio ends; ``{"type": "session.done", "utterance_index"}`` after ``input.done`` once the audio is
  complete; ``{"type": "error", "error": {"message", "type", "param", "code"}}``.
No message for ``ws_idle_timeout`` seconds → error + close.

Unlike both reference servers the text is not cut into independent sentence requests: an utterance is one
``engine.speak_stream`` fed as text arrives, using the trained ``⟨stream⟩/⟨more⟩/⟨eot⟩`` layout.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import HTTPException, WebSocket
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect, WebSocketState

from zonos3 import audio
from zonos3.config import FRAME_RATE, SAMPLE_RATE
from zonos3.stream import Audio, Done, EngineError

from .app import APIError, Settings, _validation_message, engine_error, error_body, submit
from .schemas import SessionConfig

log = logging.getLogger("zonos3.server.ws")


class _Closed(Exception):
    """The client went away."""


class SpeechSession:
    def __init__(self, ws: WebSocket, *, engine, settings: Settings,
                 resolve_voices: Callable[..., Awaitable[list]]):
        self.ws, self.engine, self.settings, self.resolve_voices = ws, engine, settings, resolve_voices
        self.session_id = f"speech_ws_{uuid.uuid4().hex}"
        self.config: SessionConfig | None = None
        self.voices: list = []
        self.utterance = 0
        self.fed = None  # engine stream of the current utterance
        self.pump: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()

    # ------------------------------------------------------------------ transport

    async def send_json(self, payload: dict) -> None:
        async with self._send_lock:
            await self.ws.send_text(json.dumps(payload, ensure_ascii=False))

    async def send_bytes(self, data: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(data)

    async def send_error(self, e: HTTPException) -> None:
        body = e.body() if isinstance(e, APIError) else error_body(str(e.detail), "invalid_request_error")
        await self.send_json({"type": "error", **body})

    async def receive(self, timeout: float) -> tuple[dict, int]:
        message = await asyncio.wait_for(self.ws.receive(), timeout)
        if message["type"] == "websocket.disconnect":
            raise _Closed
        text = message.get("text")
        if text is None:
            raise APIError(400, "binary frames are not accepted; send JSON text frames")
        size = len(text.encode())
        if size > self.settings.ws_max_config_bytes:
            raise APIError(413, f"message exceeds {self.settings.ws_max_config_bytes} bytes",
                           code="request_too_large")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as e:
            raise APIError(400, f"invalid JSON: {e}") from e
        if not isinstance(payload, dict):
            raise APIError(400, "messages must be JSON objects")
        return payload, size

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.ws.client_state == WebSocketState.CONNECTED:
            try:
                await self.ws.close(code=code, reason=reason)
            except (RuntimeError, WebSocketDisconnect):
                pass

    # ------------------------------------------------------------------ session

    async def run(self) -> None:
        await self.ws.accept()
        try:
            try:
                payload, size = await self.receive(self.settings.ws_config_timeout)
                if payload.get("type") != "session.config":
                    raise APIError(400, "the first message must be session.config", param="type")
                await self.configure(payload)
            except asyncio.TimeoutError:
                await self.send_error(APIError(400, "session.config was not received in time", code="timeout"))
                return await self.close(1008)
            except APIError as e:
                await self.send_error(e)
                return await self.close(1008)
            await self.loop()
        except (_Closed, WebSocketDisconnect):
            pass
        finally:
            await self.stop_utterance()
            await self.close()

    async def loop(self) -> None:
        while True:
            try:
                payload, size = await self.receive(self.settings.ws_idle_timeout)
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
                if kind == "input.text":
                    if size > self.settings.ws_max_text_bytes:
                        raise APIError(413, f"input.text exceeds {self.settings.ws_max_text_bytes} bytes",
                                       code="request_too_large", param="text")
                    await self.input_text(payload.get("text"))
                elif kind == "input.done":
                    await self.input_done()
                elif kind == "session.config":
                    if self.fed is not None:
                        raise APIError(400, "session.config is only accepted between utterances", param="type")
                    await self.configure(payload)
                elif kind == "session.close":
                    return
                else:
                    raise APIError(400, f"unsupported message type {kind!r}", param="type")
            except APIError as e:
                await self.send_error(e)

    async def configure(self, payload: dict) -> None:
        raw = payload.get("session")
        fields = raw if isinstance(raw, dict) else {k: v for k, v in payload.items() if k != "type"}
        try:
            cfg = SessionConfig.model_validate(fields)
        except ValidationError as e:
            msg, param = _validation_message(e.errors())
            raise APIError(400, msg, param=param) from e
        self.voices = await self.resolve_voices(cfg.voice, cfg.ref_audio, cfg.ref_text, cfg.references)
        self.config = cfg
        rate = audio.Encoder(cfg.response_format, cfg.sample_rate).sample_rate
        await self.send_json({"type": "session.configured", "session_id": self.session_id,
                              "response_format": cfg.response_format, "sample_rate": rate})

    # ------------------------------------------------------------------ utterances

    async def input_text(self, text) -> None:
        if not isinstance(text, str):
            raise APIError(400, "input.text needs a string 'text'", param="text")
        if not text:
            return
        if self.fed is None:
            cfg = self.config
            kwargs = {}
            if cfg.max_seconds is not None:
                kwargs["max_seconds"] = cfg.max_seconds
            elif cfg.max_new_tokens:
                kwargs["max_seconds"] = cfg.max_new_tokens / FRAME_RATE
            self.fed = await submit(self.engine.speak_stream, voices=self.voices, instructions=cfg.instructions,
                                    pauses=cfg.pauses, sampling=cfg.sampling(), language=cfg.language,
                                    lookahead=cfg.lookahead, **cfg.guidance(), **kwargs)
            self.pump = asyncio.create_task(self.run_pump(self.fed, self.utterance, time.monotonic()))
        if not self.pump.done():
            self.fed.feed(text)

    async def input_done(self) -> None:
        if self.fed is not None:
            self.fed.end()
            await asyncio.gather(self.pump, return_exceptions=True)
        await self.send_json({"type": "session.done", "utterance_index": self.utterance})
        self.fed, self.pump = None, None
        self.utterance += 1

    async def stop_utterance(self) -> None:
        if self.fed is not None:
            self.fed.cancel()
        if self.pump is not None:
            await asyncio.gather(self.pump, return_exceptions=True)
        self.fed = self.pump = None

    async def run_pump(self, fed, index: int, t0: float) -> None:
        """Forward one utterance's audio: ``audio.start`` + binary frames, then ``audio.done``."""
        cfg = self.config
        enc = audio.Encoder(cfg.response_format, cfg.sample_rate)
        started = False
        metrics = self.settings.metrics

        async def out(data: bytes) -> None:
            nonlocal started
            if not data:
                return
            if not started:
                started = True
                metrics.observe_ttfa(time.monotonic() - t0)
                await self.send_json({"type": "audio.start", "utterance_index": index,
                                      "format": enc.fmt, "sample_rate": enc.sample_rate})
            await self.send_bytes(data)

        try:
            async for ev in fed:
                if isinstance(ev, Audio):
                    metrics.add_audio(ev.pcm.numel() / SAMPLE_RATE)
                    await out(enc.feed(ev.pcm))
                elif isinstance(ev, Done):
                    await out(enc.close())
                    u = ev.usage or {}
                    i, o = int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
                    await self.send_json({"type": "audio.done", "utterance_index": index,
                                          "usage": {"input_tokens": i, "output_tokens": o,
                                                    "total_tokens": int(u.get("total_tokens", i + o))},
                                          "finish_reason": ev.finish_reason})
        except EngineError as e:
            await self.send_error(engine_error(e))
        except Exception:  # the socket closed under us: stop generating
            fed.cancel()
            raise
