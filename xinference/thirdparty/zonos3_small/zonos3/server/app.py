"""FastAPI application: OpenAI-compatible routes over a ``zonos3`` engine (contract: ``zonos3.server.EngineAPI``).

Routes (all but ``/health`` require ``Authorization: Bearer <key>`` when API keys are configured):

=======  ===============================  ================================================================
GET      /health                          200 ``{"status":"ok"}`` (and ``"build"`` when set) when warm, else 503
GET      /metrics                         Prometheus text
GET      /v1/models                       the served model id
POST     /v1/audio/speech                 TTS (JSON; ``pauses``, ``history`` context turns); audio body or SSE
GET      /v1/audio/voices                 registered voices
POST     /v1/audio/voices                 register a voice (multipart ``audio_sample``, ``name``, ``consent``)
DELETE   /v1/audio/voices/{name}          delete a voice
POST     /v1/audio/transcriptions         ASR (multipart); JSON, text or SSE
POST     /v1/audio/translations           speech translation (multipart)
POST     /v1/chat/completions             chat / caption / audio QA (text + ``input_audio`` parts)
POST     /v1/completions                  raw text continuation
POST     /v1/audio/generations            sound generation from a prompt (JSON)
POST     /v1/audio/continuations          raw audio continuation (multipart ``file``)
WS       /v1/audio/speech/stream          incremental-text TTS (``zonos3.server.speech_ws``)
=======  ===============================  ================================================================

Clients: an API key entry ``client:key`` names its client (a bare key belongs to the unnamed client ""). Each named
client registers private voices and also reads the shared voice catalog, which the ``admin`` client, the unnamed
client and an auth-off server write. ``Settings.client_max_concurrency`` caps the requests one client has in progress
on a server (429 ``concurrency_limit_exceeded``) and ``Settings.max_voices_per_client`` the voices per namespace.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import collections
import functools
import hmac
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from zonos3 import audio, safetensors
from zonos3.config import FRAME_RATE, SAMPLE_RATE
from zonos3.stream import Audio, Done, EngineError, EngineFailure, Logprob, Overloaded, Text

from . import ChatTurn, EngineAPI, HistoryTurn, VoiceLike, VoicesSync
from .metrics import Metrics
from .schemas import (
    AudioGenerationRequest, ChatCompletionRequest, CompletionRequest, ContinuationForm, SpeechReference,
    SpeechRequest, TranscriptionForm, TranslationForm, VoiceForm,
)

log = logging.getLogger("zonos3.server")
request_id: ContextVar[str | None] = ContextVar("zonos3_request_id", default=None)
_RID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


# ----------------------------------------------------------------------------------------------- settings / state


def _default_voice_loader(path: str) -> VoiceLike:
    from zonos3.engine import Voice

    return Voice.load(path)


@dataclass
class Settings:
    model_id: str = "zyphra/ZONOS3-Small"
    voices_dir: Path = Path("voices")
    api_keys: Mapping[str, str] = field(default_factory=dict)  # key -> client ("" unnamed); empty: auth off
    metrics: Metrics = field(default_factory=Metrics)
    load_voice: Callable[[str], VoiceLike] = _default_voice_loader
    voices_sync: VoicesSync | None = None  # set when several servers share voices_dir
    voices_refresh_interval: float = 30.0  # seconds between background rescans of voices_dir; <= 0 disables them
    voices_pull_interval: float = 1.0  # minimum seconds between two voices_sync.pull() calls
    client_max_concurrency: int = 0  # requests one client may have in progress on this server; 0: unlimited
    max_voices_per_client: int = 0  # voices per namespace (a client's, or the shared catalog); 0: unlimited
    build: str = ""  # /health reports it as "build" when set, e.g. the deployed commit
    max_body_bytes: int = 25 << 20
    ws_config_timeout: float = 10.0
    ws_idle_timeout: float = 30.0
    ws_max_config_bytes: int = 4 << 20
    ws_max_text_bytes: int = 128 << 10
    ws_max_audio_bytes: int = 4 << 20  # one binary frame of the transcription socket


class ServerState:
    def __init__(self):
        self.draining = False
        self.inflight = 0
        self.client_inflight: collections.Counter[str] = collections.Counter()
        self.created = int(time.time())


ADMIN = "admin"  # the client that writes the shared voice catalog
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # client and voice names


def load_api_keys(path: str | None, env: str | None) -> dict[str, str]:
    """``{key: client}`` from ``--api-keys-file`` (one entry per line, ``#`` comments) and ``ZONOS3_API_KEYS`` (comma
    list). An entry is ``client:key`` or a bare ``key`` (client "")."""
    entries: list[str] = []
    if path:
        with open(path) as f:
            entries += [s for line in f if (s := line.split("#", 1)[0].strip())]
    if env:
        entries += [s for k in env.split(",") if (s := k.strip())]
    keys: dict[str, str] = {}
    for entry in entries:
        client, sep, key = entry.partition(":")
        if not sep:
            client, key = "", entry
        elif not NAME.fullmatch(client) or not key:
            raise ValueError(f"API key entry for {client!r}: expected client:key with a client name of 1-64 "
                             "letters, digits, '_' or '-'")
        keys[key] = client
    return keys


def client_of(authorization: str | None, keys: Mapping[str, str]) -> str | None:
    """The client an ``Authorization: Bearer <key>`` header authenticates: its name ("" for a bare key, and for
    everyone when no keys are configured), or None when the key is missing or unknown."""
    if not keys:
        return ""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    token_b = token.strip().encode()
    client = None
    for key, name in keys.items():  # no early exit: timing does not reveal which key matched
        if hmac.compare_digest(token_b, key.encode()):
            client = name
    return client


# ----------------------------------------------------------------------------------------------- errors / logging


class APIError(HTTPException):
    """An OpenAI-style error: ``{"error": {"message", "type", "param", "code"}}``."""

    def __init__(self, status: int, message: str, *, type: str | None = None, code: str | None = None,
                 param: str | None = None, headers: dict[str, str] | None = None):
        super().__init__(status, message, headers=headers)
        self.type = type or ("invalid_request_error" if status < 500 else "server_error")
        self.code = code
        self.param = param

    def body(self) -> dict:
        return error_body(self.detail, self.type, self.code, self.param)


def error_body(message: str, type: str, code: str | None = None, param: str | None = None) -> dict:
    return {"error": {"message": message, "type": type, "param": param, "code": code}}


_STATUS_CODES = {401: "invalid_api_key", 404: "not_found", 405: "method_not_allowed", 413: "request_too_large",
                 429: "rate_limit_exceeded", 503: "server_unavailable"}


def _error_response(exc: StarletteHTTPException) -> JSONResponse:
    if isinstance(exc, APIError):
        body = exc.body()
    else:
        status = exc.status_code
        body = error_body(str(exc.detail), "invalid_request_error" if status < 500 else "server_error",
                          _STATUS_CODES.get(status))
    return JSONResponse(body, status_code=exc.status_code, headers=getattr(exc, "headers", None))


def _validation_message(errors: Iterable[dict]) -> tuple[str, str | None]:
    errors = list(errors)
    if not errors:
        return "invalid request", None
    e = errors[0]
    loc = [str(p) for p in e.get("loc", ()) if p != "body"]
    param = ".".join(loc) or None
    msg = e.get("msg", "invalid value").removeprefix("Value error, ")
    return (f"{param}: {msg}" if param else msg), param


def engine_error(e: BaseException) -> APIError:
    if isinstance(e, Overloaded):
        return APIError(429, str(e) or "server overloaded, retry later", type="rate_limit_error",
                        code="rate_limit_exceeded", headers={"Retry-After": "1"})
    if isinstance(e, EngineFailure):
        return APIError(500, str(e) or "engine failure", type="server_error", code="engine_failure")
    return APIError(400, str(e) or type(e).__name__)


class JsonFormatter(logging.Formatter):
    """One JSON object per line; carries the current ``request_id`` and any ``extra`` fields."""

    _STD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
               "msg": record.getMessage()}
        rid = getattr(record, "request_id", None) or request_id.get()
        if rid:
            out["request_id"] = rid
        out.update({k: v for k, v in vars(record).items() if k not in self._STD and k != "request_id"})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers[:] = []
        logging.getLogger(name).propagate = True
    logging.getLogger("uvicorn.access").disabled = True  # replaced by our access line


# ----------------------------------------------------------------------------------------------- middleware


class _Context:
    """Request id, ``x-request-id`` header, body limit, drain gate, in-flight count, request metrics, access log."""

    def __init__(self, app, server: ServerState, settings: Settings):
        self.app, self.server, self.settings = app, server, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = scope["headers"]
        rid = next((v.decode("latin-1") for k, v in headers if k == b"x-request-id"), "")
        rid = rid if _RID.match(rid) else f"req_{uuid.uuid4().hex}"
        client = client_of(next((v.decode("latin-1") for k, v in headers if k == b"authorization"), None),
                           self.settings.api_keys)
        token = request_id.set(rid)
        scope.setdefault("state", {}).update(request_id=rid, t0=time.monotonic(), client=client)
        try:
            if scope["type"] == "websocket":
                if self.server.draining:
                    return await send({"type": "websocket.close", "code": 1013, "reason": "server draining"})
                if not self._acquire(scope, client):
                    self.settings.metrics.count_request(scope["path"], 429)
                    return await send({"type": "websocket.close", "code": 1013,
                                       "reason": "too many concurrent requests for this API key"})
                self.server.inflight += 1
                try:
                    return await self.app(scope, receive, send)
                finally:
                    self.server.inflight -= 1
                    self._release(scope, client)
            return await self._http(scope, receive, send, rid, client)
        finally:
            request_id.reset(token)

    def _limited(self, scope, client: str | None) -> bool:
        return bool(self.settings.client_max_concurrency) and client is not None and scope["path"] != "/health"

    def _acquire(self, scope, client: str | None) -> bool:
        """Take one of the client's ``Settings.client_max_concurrency`` slots on this server (True when unlimited)."""
        if not self._limited(scope, client):
            return True
        if self.server.client_inflight[client] >= self.settings.client_max_concurrency:
            return False
        self.server.client_inflight[client] += 1
        return True

    def _release(self, scope, client: str | None) -> None:
        if self._limited(scope, client):
            self.server.client_inflight[client] -= 1

    async def _http(self, scope, receive, send, rid: str, client: str | None):
        t0 = scope["state"]["t0"]
        status = 500
        header = (b"x-request-id", rid.encode())

        async def send_wrapped(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = [*message.get("headers", []), header]
            await send(message)

        limit = self.settings.max_body_bytes
        if self.server.draining and scope["path"] != "/health":
            resp = JSONResponse(error_body("server is shutting down", "server_error", "server_draining"), 503)
            await resp(scope, receive, send_wrapped)
            return self._done(scope, status, t0)
        length = next((v for k, v in scope["headers"] if k == b"content-length"), None)
        if length is not None and length.isdigit() and int(length) > limit:
            resp = JSONResponse(error_body(f"request body exceeds {limit} bytes", "invalid_request_error",
                                           "request_too_large"), 413)
            await resp(scope, receive, send_wrapped)
            return self._done(scope, status, t0)
        if not self._acquire(scope, client):
            n = self.settings.client_max_concurrency
            resp = JSONResponse(error_body(f"this API key already has {n} requests in progress on this server; "
                                           "retry later", "rate_limit_error", "concurrency_limit_exceeded"),
                                429, headers={"Retry-After": "1"})
            await resp(scope, receive, send_wrapped)
            return self._done(scope, status, t0)
        seen = 0

        async def receive_limited():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise APIError(413, f"request body exceeds {limit} bytes", code="request_too_large")
            return message

        self.server.inflight += 1
        try:
            await self.app(scope, receive_limited, send_wrapped)
        finally:
            self.server.inflight -= 1
            self._release(scope, client)
            self._done(scope, status, t0)

    def _done(self, scope, status: int, t0: float) -> None:
        route = getattr(scope.get("route"), "path", None) or "unmatched"
        self.settings.metrics.count_request(route, status)
        if status == 200 and scope["path"] == "/health":
            return  # liveness probes would flood the log
        log.info("request", extra={"method": scope.get("method"), "path": scope["path"], "status": status,
                                   "duration_ms": round((time.monotonic() - t0) * 1e3, 1)})


# ----------------------------------------------------------------------------------------------- voices


def voice_namespaces(client: str) -> tuple[str | None, ...]:
    """The voice namespaces ``client`` reads, in lookup order; it writes the first. ``None`` is the shared catalog,
    written by ``ADMIN``, the unnamed client and an auth-off server; every other client owns a private namespace and
    reads the shared catalog after it."""
    return (None,) if client in ("", ADMIN) else (client, None)


def engine_voice_name(ns: str | None, name: str) -> str:
    return name if ns is None else f"{ns}/{name}"


class VoiceStore:
    """Registered voices, one ``<name>.safetensors`` each (written by ``Voice.save``, read by ``Settings.load_voice``):
    the shared catalog in ``<root>/``, client ``c``'s private voices in ``<root>/clients/<c>/``.

    The directory is the source of truth, read on demand so that startup time and memory do not grow with the number
    of voices: ``find`` stats a voice's file and (re)loads it when it changed, keeping the ``cache_size`` most recently
    used voices, and ``list`` reads file headers only. With ``sync`` (servers sharing the directory, e.g. a shared
    volume), ``pull`` runs on a miss, before listings and writes, and periodically (``create_app``); ``push`` follows
    every write. File access and pulls hold ``_io`` (a pull fails while a file is open); writes also hold ``lock``.
    Methods other than ``dir`` and ``path`` block: call them from a worker thread."""

    def __init__(self, root: Path, load: Callable[[str], VoiceLike], sync: VoicesSync | None = None,
                 pull_interval: float = 1.0, cache_size: int = 1024):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._load, self._sync, self._pull_interval, self._cache_size = load, sync, pull_interval, cache_size
        # path -> ((st_size, whole-second st_mtime) of the file it came from, value); whole seconds because a sync may
        # change the sub-second mtime of an unchanged file
        self._voices: collections.OrderedDict[Path, tuple[tuple[int, int], VoiceLike]] = collections.OrderedDict()
        self._infos: dict[Path, tuple[tuple[int, int], dict]] = {}
        self._pulled = float("-inf")
        self._io = threading.Lock()
        self.lock = asyncio.Lock()

    def dir(self, ns: str | None) -> Path:
        return self.root if ns is None else self.root / "clients" / ns

    def path(self, ns: str | None, name: str) -> Path:
        if not NAME.fullmatch(name):  # names come from requests: none may leave its namespace
            raise ValueError(f"invalid voice name {name!r}")
        return self.dir(ns) / f"{name}.safetensors"

    def pull(self) -> None:
        """Make the changes other servers pushed visible (at most every ``pull_interval`` s)."""
        if self._sync is None or time.monotonic() - self._pulled < self._pull_interval:
            return
        with self._io:
            self._pulled = time.monotonic()
            try:
                self._sync.pull()
            except Exception:
                log.warning("voices pull failed", exc_info=True)

    def find(self, namespaces: Sequence[str | None], name: str) -> VoiceLike | None:
        """Voice ``name`` from the first of ``namespaces`` holding it; a miss pulls and looks again."""
        if not NAME.fullmatch(name):
            return None
        voice = self._find(namespaces, name)
        if voice is None and self._sync is not None:
            self.pull()
            voice = self._find(namespaces, name)
        return voice

    def _find(self, namespaces: Sequence[str | None], name: str) -> VoiceLike | None:
        for ns in namespaces:
            if (voice := self._get(self.path(ns, name))) is not None:
                return voice
        return None

    def _get(self, p: Path) -> VoiceLike | None:
        with self._io:
            try:
                s = p.stat()
            except FileNotFoundError:
                self._voices.pop(p, None)
                return None
            seen = (s.st_size, int(s.st_mtime))
            hit = self._voices.get(p)
            if hit is not None and hit[0] == seen:
                self._voices.move_to_end(p)
                return hit[1]
            try:
                voice = self._load(str(p))
            except Exception:
                log.exception("voice file unreadable", extra={"path": str(p)})
                return None
            self._voices[p] = (seen, voice)
            if len(self._voices) > self._cache_size:
                self._voices.popitem(last=False)
            return voice

    def exists(self, ns: str | None, name: str) -> bool:
        with self._io:
            return self.path(ns, name).is_file()

    def count(self, ns: str | None) -> int:
        with self._io:
            try:
                return sum(1 for e in os.scandir(self.dir(ns)) if e.name.endswith(".safetensors") and e.is_file())
            except FileNotFoundError:
                return 0

    def info(self, ns: str | None, name: str) -> dict | None:
        with self._io:
            return self._info(self.path(ns, name))

    def list(self, namespaces: Sequence[str | None]) -> list[dict]:
        """``info`` plus ``shared`` of every voice visible through ``namespaces`` (earlier ones shadow later ones),
        sorted by name."""
        self.pull()
        out: dict[str, dict] = {}
        with self._io:
            for ns in namespaces:
                try:
                    entries = [e.name.removesuffix(".safetensors") for e in os.scandir(self.dir(ns))
                               if e.name.endswith(".safetensors") and e.is_file()]  # not the writer's .partial files
                except FileNotFoundError:
                    continue
                for name in entries:
                    if name not in out and NAME.fullmatch(name) and (info := self._info(self.path(ns, name))):
                        out[name] = {**info, "shared": ns is None}
        return [out[n] for n in sorted(out)]

    def _info(self, p: Path) -> dict | None:
        """``name``, ``created_at``, ``duration_s`` and ``ref_text`` from the file's header (caller holds ``_io``)."""
        try:
            s = p.stat()
            seen = (s.st_size, int(s.st_mtime))
            hit = self._infos.get(p)
            if hit is not None and hit[0] == seen:
                return hit[1]
            with safetensors.open(p) as f:
                frames, ref_text = f.info("codes").shape[0], f.metadata.get("transcript") or None
        except FileNotFoundError:
            self._infos.pop(p, None)
            return None
        except Exception:
            log.exception("voice file unreadable", extra={"path": str(p)})
            return None
        info = {"name": p.name.removesuffix(".safetensors"), "created_at": int(s.st_mtime),
                "duration_s": round(frames / FRAME_RATE, 3), "ref_text": ref_text}
        self._infos[p] = (seen, info)
        return info

    def add(self, ns: str | None, name: str, voice: VoiceLike) -> None:
        p = self.path(ns, name)
        with self._io:
            p.parent.mkdir(parents=True, exist_ok=True)
            voice.save(str(p))
            if self._sync is not None:
                try:
                    self._sync.push()
                except BaseException:
                    p.unlink(missing_ok=True)
                    raise
            s = p.stat()
            self._voices[p] = ((s.st_size, int(s.st_mtime)), voice)

    def remove(self, ns: str | None, name: str) -> None:
        p = self.path(ns, name)
        with self._io:
            p.unlink(missing_ok=True)
            self._voices.pop(p, None)
            self._infos.pop(p, None)
            if self._sync is not None:
                self._sync.push()


# ----------------------------------------------------------------------------------------------- helpers


async def submit(fn: Callable, *args, **kwargs):
    """Call an engine entry point in a worker thread, mapping engine errors to API errors."""
    try:
        return await run_in_threadpool(fn, *args, **kwargs)
    except (EngineError, ValueError) as e:
        raise engine_error(e) from e


async def decode_audio_bytes(data: bytes, param: str) -> tuple[Any, int]:
    if not data:
        raise APIError(400, "empty audio", param=param)
    try:
        wave, sr = await run_in_threadpool(audio.decode_any, data)
    except ValueError as e:
        raise APIError(400, f"could not decode audio: {e}", param=param) from e
    if wave.numel() == 0:
        raise APIError(400, "audio holds no samples", param=param)
    return wave, sr


async def decode_audio_b64(s: str, param: str) -> tuple[Any, int]:
    """base64 or ``data:<mime>;base64,<...>``; URLs are refused (the server never fetches)."""
    s = s.strip()
    if s.startswith(("http://", "https://", "file:")):
        raise APIError(400, "audio URLs are not accepted; send base64 or a data: URL", param=param)
    if s.startswith("data:"):
        head, _, s = s.partition(",")
        if ";base64" not in head:
            raise APIError(400, "data: URLs must be base64-encoded", param=param)
    try:
        data = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as e:
        raise APIError(400, "invalid base64 audio", param=param) from e
    return await decode_audio_bytes(data, param)


def parse(model: type[BaseModel], data: dict) -> Any:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        msg, param = _validation_message(e.errors())
        raise APIError(400, msg, param=param) from e


async def read_form(request: Request, files: tuple[str, ...]) -> tuple[dict[str, str | list[str]], dict[str, bytes]]:
    try:
        form = await request.form()
    except HTTPException:
        raise
    except Exception as e:  # malformed multipart
        raise APIError(400, f"invalid multipart body: {e}") from e
    fields: dict[str, str | list[str]] = {}
    blobs: dict[str, bytes] = {}
    for key in form.keys():
        values = form.getlist(key)
        if key in files:
            v = values[0]
            blobs[key] = await v.read() if isinstance(v, UploadFile) else str(v).encode()
        elif not any(isinstance(v, UploadFile) for v in values):
            fields[key] = values[0] if len(values) == 1 else list(values)
    for key in files:
        if key not in blobs:
            raise APIError(400, f"missing file field '{key}'", param=key)
    return fields, blobs


async def watch_disconnect(request: Request, stream) -> None:
    """Cancel ``stream`` when the client goes away (pattern of sglang-omni ``speech_audio_response``)."""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            stream.cancel()
            return


async def events(request: Request, stream) -> AsyncIterator[Any]:
    """The stream's events; cancels it on client disconnect and whenever the consumer stops early."""
    watcher = asyncio.create_task(watch_disconnect(request, stream))
    try:
        async for ev in stream:
            yield ev
    finally:
        watcher.cancel()
        stream.cancel()


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def usage_of(ev: Done) -> dict:
    u = ev.usage or {}
    i, o = int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
    return {"input_tokens": i, "output_tokens": o, "total_tokens": int(u.get("total_tokens", i + o))}


def usage_headers(ev: Done) -> dict[str, str]:
    """Usage and finish reason of a buffered response as headers (a streamed body sends its headers first)."""
    return {**{f"x-usage-{k.replace('_', '-')}": str(v) for k, v in usage_of(ev).items()},
            "x-finish-reason": ev.finish_reason}


async def started(request: Request, stream) -> AsyncIterator[Any]:
    """The stream's events with the first one already awaited, so an engine error raised before it becomes an HTTP
    error (no status line sent yet); later errors surface while iterating."""
    it = events(request, stream)
    try:
        head = await anext(it)
    except StopAsyncIteration:
        head = None
    except EngineError as e:
        raise engine_error(e) from e

    async def chain():
        if head is not None:
            yield head
        async for ev in it:
            yield ev

    return chain()


# ----------------------------------------------------------------------------------------------- app


def create_app(engine: EngineAPI, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    server = ServerState()
    metrics = settings.metrics
    voices = VoiceStore(settings.voices_dir, settings.load_voice, settings.voices_sync, settings.voices_pull_interval)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Pull ``voices_dir`` every ``voices_refresh_interval`` s: lookups trust this server's view of the directory
        until a pull, so this is how a deletion on another server reaches one that never misses the name."""
        async def refresh_loop():
            while True:
                await asyncio.sleep(settings.voices_refresh_interval)
                try:
                    await run_in_threadpool(voices.pull)
                except Exception:
                    log.exception("voice refresh failed")

        task = asyncio.create_task(refresh_loop()) if settings.voices_refresh_interval > 0 else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(title="zonos3", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.engine, app.state.settings, app.state.server, app.state.voices = engine, settings, server, voices
    app.add_middleware(_Context, server=server, settings=settings)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        return _error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        msg, param = _validation_message(exc.errors())
        return JSONResponse(error_body(msg, "invalid_request_error", None, param), 400)

    @app.exception_handler(Exception)
    async def _internal(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(error_body("internal server error", "server_error"), 500)

    async def auth(request: Request) -> None:
        if request.state.client is None:
            raise APIError(401, "invalid or missing API key", code="invalid_api_key",
                           headers={"WWW-Authenticate": "Bearer"})

    def check_model(model: str | None) -> None:
        if model is not None and model != settings.model_id:
            raise APIError(404, f"model '{model}' does not exist; this server serves '{settings.model_id}'",
                           code="model_not_found", param="model")

    api = APIRouter(dependencies=[Depends(auth)])

    @app.get("/health")
    async def health():
        if server.draining:
            return JSONResponse({"status": "draining"}, 503)
        if reason := engine.health():
            return JSONResponse({"status": "failed", "reason": reason}, 503)
        if not engine.stats().get("ready", False):
            return JSONResponse({"status": "loading"}, 503)
        return {"status": "ok", "build": settings.build} if settings.build else {"status": "ok"}

    @api.get("/metrics")
    async def metrics_route():
        return PlainTextResponse(metrics.render(engine.stats()), media_type="text/plain; version=0.0.4")

    @api.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": settings.model_id, "object": "model", "created": server.created,
                                            "owned_by": "zyphra"}]}

    # ------------------------------------------------------------------ audio out

    async def registered_voice(client: str, name: str, param: str) -> VoiceLike:
        voice = await run_in_threadpool(voices.find, voice_namespaces(client), name)
        if voice is None:
            raise APIError(400, f"voice '{name}' is not registered", param=param)
        return voice

    async def resolve_voices(client: str, voice: str | None, ref_audio: str | None, ref_text: str | None,
                             references: list[SpeechReference] | None) -> list[VoiceLike]:
        """Speaker k = entry k-1: the ``voice``/``ref_audio`` speaker (if any), then ``references``; registered names
        resolve in ``client``'s namespaces."""
        out: list[VoiceLike] = []
        if voice and voice != "default":
            if ref_audio:
                raise APIError(400, "give either a registered 'voice' or 'ref_audio', not both", param="ref_audio")
            out.append(await registered_voice(client, voice, "voice"))
        elif ref_audio:
            wave, sr = await decode_audio_b64(ref_audio, "ref_audio")
            out.append(await submit(engine.voice, wave, sr, ref_text))
        for i, ref in enumerate(references or ()):
            param = f"references.{i}"
            if ref.voice is not None:
                out.append(await registered_voice(client, ref.voice, f"{param}.voice"))
            else:
                wave, sr = await decode_audio_b64(ref.audio, f"{param}.audio")
                out.append(await submit(engine.voice, wave, sr, ref.text))
        return out

    async def audio_response(request: Request, stream, fmt: str, streaming: bool, stream_format: str,
                             sample_rate: int | None) -> Response:
        t0 = request.state.t0
        evs = await started(request, stream)
        enc = audio.Encoder(fmt, sample_rate, stream=streaming)
        first_audio = True

        def on_audio(ev: Audio) -> bytes:
            nonlocal first_audio
            if first_audio:
                first_audio = False
                metrics.observe_ttfa(time.monotonic() - t0)
            metrics.add_audio(ev.pcm.numel() / SAMPLE_RATE)
            return enc.feed(ev.pcm)

        headers = {"x-sample-rate": str(enc.sample_rate)}
        if not streaming:
            parts, done = [], None
            try:
                async for ev in evs:
                    if isinstance(ev, Audio):
                        parts.append(on_audio(ev))
                    elif isinstance(ev, Done):
                        done = ev
            except EngineError as e:
                raise engine_error(e) from e
            parts.append(enc.close())
            return Response(b"".join(parts), media_type=enc.content_type, headers={**headers, **usage_headers(done)})

        if stream_format == "sse":
            def delta(data: bytes) -> str:
                return sse({"type": "speech.audio.delta", "audio": base64.b64encode(data).decode()})

            async def body_sse():
                try:
                    async for ev in evs:
                        if isinstance(ev, Audio):
                            if data := on_audio(ev):
                                yield delta(data)
                        elif isinstance(ev, Done):
                            if data := enc.close():
                                yield delta(data)
                            yield sse({"type": "speech.audio.done", "usage": usage_of(ev),
                                       "finish_reason": ev.finish_reason})
                except EngineError as e:
                    yield sse({"type": "error", **engine_error(e).body()})

            return StreamingResponse(body_sse(), media_type="text/event-stream",
                                     headers={**headers, "cache-control": "no-cache"})

        async def body_audio():
            try:
                async for ev in evs:
                    if isinstance(ev, Audio):
                        if data := on_audio(ev):
                            yield data
                    elif isinstance(ev, Done):
                        if data := enc.close():
                            yield data
            except EngineError as e:  # status already sent: end the body early
                log.warning("stream failed after headers were sent: %s", e)

        return StreamingResponse(body_audio(), media_type=enc.content_type, headers=headers)

    def max_seconds(max_new_tokens: int | None, max_seconds: float | None = None) -> dict:
        if max_seconds is not None:
            return {"max_seconds": max_seconds}
        return {"max_seconds": max_new_tokens / FRAME_RATE} if max_new_tokens else {}

    @api.post("/v1/audio/speech")
    async def speech(request: Request, body: SpeechRequest):
        check_model(body.model)
        vs = await resolve_voices(request.state.client, body.voice, body.ref_audio, body.ref_text, body.references)
        hist: list[HistoryTurn] = []
        for i, h in enumerate(body.history or ()):
            codes = None
            if h.audio:
                wave, sr = await decode_audio_b64(h.audio, f"history.{i}.audio")
                codes = await submit(engine.encode, wave, sr)
            hist.append(HistoryTurn(h.text, h.speaker, codes))
        stream = await submit(engine.speak, body.input, voices=vs, instructions=body.instructions,
                              pauses=body.pauses, history=hist, sampling=body.sampling(), language=body.language,
                              **body.guidance(), **max_seconds(body.max_new_tokens))
        return await audio_response(request, stream, body.response_format, body.stream, body.stream_format,
                                    body.sample_rate)

    @api.post("/v1/audio/generations")
    async def generations(request: Request, body: AudioGenerationRequest):
        check_model(body.model)
        stream = await submit(engine.generate_audio, body.prompt, sampling=body.sampling(),
                              **max_seconds(body.max_new_tokens, body.max_seconds))
        return await audio_response(request, stream, body.response_format, body.stream, body.stream_format,
                                    body.sample_rate)

    @api.post("/v1/audio/continuations")
    async def continuations(request: Request):
        fields, blobs = await read_form(request, ("file",))
        p = parse(ContinuationForm, fields)
        check_model(p.model)
        wave, sr = await decode_audio_bytes(blobs["file"], "file")
        stream = await submit(engine.continue_audio, wave, sr, sampling=p.sampling(),
                              **max_seconds(p.max_new_tokens, p.max_seconds))
        return await audio_response(request, stream, p.response_format, p.stream, p.stream_format, p.sample_rate)

    # ------------------------------------------------------------------ voices

    @api.get("/v1/audio/voices")
    async def list_voices(request: Request):
        infos = await run_in_threadpool(voices.list, voice_namespaces(request.state.client))
        return {"voices": ["default", *(v["name"] for v in infos)], "uploaded_voices": infos}

    @api.post("/v1/audio/voices")
    async def create_voice(request: Request):
        fields, blobs = await read_form(request, ("audio_sample",))
        p = parse(VoiceForm, fields)
        if p.name == "default":
            raise APIError(400, "'default' is reserved", param="name")
        client = request.state.client
        ns, cap = voice_namespaces(client)[0], settings.max_voices_per_client
        async with voices.lock:
            await run_in_threadpool(voices.pull)
            if await run_in_threadpool(voices.exists, ns, p.name):
                raise APIError(409, f"voice '{p.name}' already exists", code="voice_exists", param="name")
            if cap and await run_in_threadpool(voices.count, ns) >= cap:
                raise APIError(400, f"this API key already has {cap} voices; delete one first",
                               code="voice_limit_reached", param="name")
            wave, sr = await decode_audio_bytes(blobs["audio_sample"], "audio_sample")
            voice = await submit(engine.voice, wave, sr, p.ref_text)
            await run_in_threadpool(voices.add, ns, p.name, voice)
            try:  # prefill and cache the voice's prompt prefix here; other servers do it on first use
                await submit(engine.register_voice, engine_voice_name(ns, p.name), voice)
            except BaseException:
                voices.remove(ns, p.name)
                raise
            info = await run_in_threadpool(voices.info, ns, p.name)
        log.info("voice registered", extra={"voice": p.name, "client": client})
        return {"name": p.name, "created_at": info["created_at"], "duration_s": info["duration_s"]}

    @api.delete("/v1/audio/voices/{name}")
    async def delete_voice(request: Request, name: str):
        ns = voice_namespaces(request.state.client)[0]
        async with voices.lock:
            await run_in_threadpool(voices.pull)
            if not NAME.fullmatch(name) or not await run_in_threadpool(voices.exists, ns, name):
                raise APIError(404, f"voice '{name}' not found", code="voice_not_found", param="name")
            await run_in_threadpool(voices.remove, ns, name)
            await submit(engine.unregister_voice, engine_voice_name(ns, name))
        return {"name": name, "deleted": True}

    # ------------------------------------------------------------------ audio in, text out

    async def collect_text(request: Request, stream, logprobs: list | None = None) -> tuple[str, Done | None]:
        parts, done = [], None
        try:
            async for ev in await started(request, stream):
                if isinstance(ev, Text):
                    parts.append(ev.delta)
                elif isinstance(ev, Logprob) and logprobs is not None:
                    logprobs.append(logprob_entry(ev))
                elif isinstance(ev, Done):
                    done = ev
        except EngineError as e:
            raise engine_error(e) from e
        return "".join(parts), done

    def logprob_entry(ev: Logprob) -> dict:
        """An OpenAI ``logprobs.content`` entry: the token, its log-probability and the likeliest alternatives."""
        def item(token: bytes, logprob: float) -> dict:
            return {"token": token.decode("utf-8", "replace"), "logprob": logprob, "bytes": list(token)}

        return {**item(ev.token, ev.logprob), "top_logprobs": [item(t, lp) for t, lp in ev.top]}

    async def transcript_response(request: Request, stream, response_format: str, streaming: bool) -> Response:
        if streaming:
            evs = await started(request, stream)

            async def body():
                text = []
                try:
                    async for ev in evs:
                        if isinstance(ev, Text):
                            text.append(ev.delta)
                            yield sse({"type": "transcript.text.delta", "delta": ev.delta})
                        elif isinstance(ev, Done):
                            yield sse({"type": "transcript.text.done", "text": "".join(text),
                                       "usage": {"type": "tokens", **usage_of(ev)}})
                except EngineError as e:
                    yield sse({"type": "error", **engine_error(e).body()})

            return StreamingResponse(body(), media_type="text/event-stream", headers={"cache-control": "no-cache"})
        text, done = await collect_text(request, stream)
        if response_format == "text":
            return PlainTextResponse(text)
        out: dict[str, Any] = {"text": text}
        if done is not None:
            out["usage"] = {"type": "tokens", **usage_of(done)}
        return JSONResponse(out)

    @api.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        fields, blobs = await read_form(request, ("file",))
        if any(k.startswith("timestamp_granularities") for k in fields):
            raise APIError(400, "timestamp_granularities is not supported", param="timestamp_granularities")
        p = parse(TranscriptionForm, fields)
        check_model(p.model)
        wave, sr = await decode_audio_bytes(blobs["file"], "file")
        stream = await submit(engine.transcribe, wave, sr, instructions=(p.instructions,) if p.instructions else (),
                              context=p.prompt or None, speaker_labels=p.speaker_labels, pauses=p.pauses,
                              sampling=p.sampling(), max_tokens=p.max_new_tokens)
        return await transcript_response(request, stream, p.response_format, p.stream)

    @api.post("/v1/audio/translations")
    async def translations(request: Request):
        fields, blobs = await read_form(request, ("file",))
        p = parse(TranslationForm, fields)
        check_model(p.model)
        wave, sr = await decode_audio_bytes(blobs["file"], "file")
        stream = await submit(engine.translate, wave, sr, language=p.language, sampling=p.sampling(),
                              max_tokens=p.max_new_tokens)
        return await transcript_response(request, stream, p.response_format, False)

    # ------------------------------------------------------------------ text out (chat / completions)

    def openai_usage(done: Done) -> dict:
        u = usage_of(done)
        return {"prompt_tokens": u["input_tokens"], "completion_tokens": u["output_tokens"],
                "total_tokens": u["total_tokens"]}

    async def text_route(request: Request, stream, *, chat: bool, streaming: bool, include_usage: bool,
                         logprobs: bool = False):
        """``chat.completion`` / ``text_completion`` objects, or SSE chunks ending with ``data: [DONE]``. With
        `logprobs` a chat choice carries ``logprobs.content``, one entry per generated token; streamed, each chunk
        carries the entries of the tokens generated since the chunk before."""
        cid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}"
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        if not streaming:
            entries: list = []
            text, done = await collect_text(request, stream, entries)
            finish = done.finish_reason if done else "stop"
            if chat:
                choices = [{"index": 0, "message": {"role": "assistant", "content": text},
                            "logprobs": {"content": entries} if logprobs else None, "finish_reason": finish}]
            else:
                choices = [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}]
            out = {"id": cid, "object": obj, "created": created, "model": settings.model_id, "choices": choices}
            if done is not None:
                out["usage"] = openai_usage(done)
            return JSONResponse(out)

        evs = await started(request, stream)

        waiting: list = []                      # entries of tokens whose chunk has not been sent yet

        def chunk(text: str | None, finish: str | None, *, first: bool = False, usage: dict | None = None) -> str:
            if usage is not None:
                choices = []
            elif chat:
                delta = {"role": "assistant", "content": ""} if first else ({"content": text} if text else {})
                choices = [{"index": 0, "delta": delta, "finish_reason": finish}]
                if logprobs:
                    choices[0]["logprobs"] = {"content": waiting[:]} if waiting else None
                    waiting.clear()
            else:
                choices = [{"index": 0, "text": text or "", "logprobs": None, "finish_reason": finish}]
            out = {"id": cid, "object": f"{obj}.chunk" if chat else obj, "created": created,
                   "model": settings.model_id, "choices": choices}
            if usage is not None:
                out["usage"] = usage
            return sse(out)

        async def body():
            try:
                if chat:
                    yield chunk(None, None, first=True)
                async for ev in evs:
                    if isinstance(ev, Text) and ev.delta:
                        yield chunk(ev.delta, None)
                    elif isinstance(ev, Logprob) and logprobs:
                        waiting.append(logprob_entry(ev))
                    elif isinstance(ev, Done):
                        yield chunk(None, ev.finish_reason)
                        if include_usage:
                            yield chunk(None, None, usage=openai_usage(ev))
            except EngineError as e:
                yield sse(engine_error(e).body())
            yield "data: [DONE]\n\n"

        return StreamingResponse(body(), media_type="text/event-stream", headers={"cache-control": "no-cache"})

    @api.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: ChatCompletionRequest):
        check_model(body.model)
        if body.modalities and any(m != "text" for m in body.modalities):
            raise APIError(400, "only text output is supported on this route; use /v1/audio/speech for audio",
                           param="modalities")
        system: list[str] = []
        turns: list[ChatTurn] = []
        for i, msg in enumerate(body.messages):
            if msg.role in ("system", "developer"):
                if turns:
                    raise APIError(400, f"{msg.role} messages must come before the conversation",
                                   param=f"messages.{i}.role")
                if body.task != "chat":
                    raise APIError(400, f"{msg.role} messages go with task 'chat' only", param=f"messages.{i}.role")
                if isinstance(msg.content, str):
                    system.append(msg.content)
                    continue
                for j, part in enumerate(msg.content):
                    if part.type != "text":
                        raise APIError(400, "audio is only accepted in user messages",
                                       param=f"messages.{i}.content.{j}")
                    system.append(part.text)
                continue
            parts: list = []
            if isinstance(msg.content, str):
                parts.append(msg.content)
            else:
                for j, part in enumerate(msg.content):
                    if part.type == "text":
                        parts.append(part.text)
                    elif msg.role != "user":
                        raise APIError(400, "audio is only accepted in user messages",
                                       param=f"messages.{i}.content.{j}")
                    else:
                        parts.append(await decode_audio_b64(part.input_audio.data,
                                                            f"messages.{i}.content.{j}.input_audio.data"))
            if not parts or all(isinstance(p, str) and not p.strip() for p in parts):
                raise APIError(400, "message content is empty", param=f"messages.{i}.content")
            turns.append(ChatTurn(msg.role, parts))
        if not turns or turns[-1].role != "user":
            raise APIError(400, "the last message must be a user message", param="messages")
        max_tokens = body.max_completion_tokens or body.max_tokens or 1024
        asked = {"top_logprobs": body.top_logprobs or 0} if body.logprobs else {}
        stream = await submit(engine.chat, turns, task=body.task,
                              system="\n\n".join(s.strip() for s in system if s.strip()) or None,
                              sampling=body.sampling(temperature=1.0, top_p=1.0), max_tokens=max_tokens, **asked)
        include = bool(body.stream_options and body.stream_options.include_usage)
        return await text_route(request, stream, chat=True, streaming=body.stream, include_usage=include,
                                logprobs=body.logprobs)

    @api.post("/v1/completions")
    async def completions(request: Request, body: CompletionRequest):
        check_model(body.model)
        kwargs = {"max_tokens": body.max_tokens} if body.max_tokens else {}
        stream = await submit(engine.complete_text, body.prompt, sampling=body.sampling(), **kwargs)
        include = bool(body.stream_options and body.stream_options.include_usage)
        return await text_route(request, stream, chat=False, streaming=body.stream, include_usage=include)

    app.include_router(api)

    from .speech_ws import SpeechSession

    @app.websocket("/v1/audio/speech/stream")
    async def speech_stream(websocket: WebSocket):
        client = websocket.state.client
        if client is None:
            metrics.count_request("/v1/audio/speech/stream", 401)
            await websocket.close(code=1008, reason="invalid or missing API key")
            return
        metrics.count_request("/v1/audio/speech/stream", 101)
        await SpeechSession(websocket, engine=engine, settings=settings,
                            resolve_voices=functools.partial(resolve_voices, client)).run()

    from .transcription_ws import TranscriptionSession

    @app.websocket("/v1/audio/transcriptions/stream")
    async def transcription_stream(websocket: WebSocket):
        if websocket.state.client is None:
            metrics.count_request("/v1/audio/transcriptions/stream", 401)
            await websocket.close(code=1008, reason="invalid or missing API key")
            return
        metrics.count_request("/v1/audio/transcriptions/stream", 101)
        await TranscriptionSession(websocket, engine=engine, settings=settings).run()

    return app
