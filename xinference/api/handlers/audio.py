# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Audio embeddings, transcription, translation and speech streaming."""

import asyncio
import logging
import re
import uuid
from typing import Any, AsyncIterator, Dict, Mapping, Optional

import anyio
from fastapi import File, Form, HTTPException, Request, Response, UploadFile
from starlette.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from ...core.exceptions import (
    InvalidAudioInputError,
    InvalidModelRequestError,
    RequestIdConflictError,
)
from ..dependencies import APIHost, get_model
from ..model_request_logging import InferenceRequestRejected
from ..schemas import SpeechRequest
from ..streaming import (
    _close_async_iterator,
    _release_model_stream,
    _run_non_streaming_request,
)
from ..streaming_outcome import (
    FailureOrigin,
    StreamState,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
)
from ..transcription import model_response_format, transcription_response
from .common import _parse_kwargs

logger = logging.getLogger("xinference.api.restful_api")


async def _close_speech_stream(model, iterator) -> None:
    """Keep speech admission until remote native abort acknowledgement."""

    async def close():
        try:
            await _close_async_iterator(iterator)
        finally:
            await _release_model_stream(model, iterator)

    cleanup = asyncio.create_task(close())
    cancellation = None
    with anyio.CancelScope(shield=True):
        while True:
            try:
                await asyncio.shield(cleanup)
                break
            except asyncio.CancelledError as exc:
                cancellation = exc
                if cleanup.cancelled():
                    raise
    if cancellation is not None:
        raise cancellation


class _SpeechStreamResponse(StreamingResponse):
    """Send raw speech bytes and release the model when streaming stops."""

    def __init__(self, request: Request, model: Any, iterator: AsyncIterator[bytes]):
        self._request = request
        self._model = model
        self._iterator = iterator
        self._released = False
        super().__init__(
            self._stream_audio(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def _release(self) -> None:
        if not self._released:
            self._released = True
            await _close_speech_stream(self._model, self._iterator)

    async def _stream_audio(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in observe_stream(
                self._iterator,
                get_stream_outcome_reporter(self._request),
                failure_origin=FailureOrigin.MODEL_GENERATOR,
            ):
                yield chunk
        finally:
            await self._release()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with anyio.create_task_group() as group:

                def disconnect() -> None:
                    report_client_disconnect(self._request)
                    group.cancel_scope.cancel()

                async def send_audio(message: Message) -> None:
                    try:
                        await send(message)
                    except OSError:
                        disconnect()
                        await anyio.lowlevel.checkpoint()

                async def stream() -> None:
                    await self.stream_response(send_audio)
                    group.cancel_scope.cancel()

                group.start_soon(stream)
                # Listen even when the ASGI server can signal disconnects on send.
                # A model can be waiting to produce its first chunk.
                await self.listen_for_disconnect(receive)
                disconnect()
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await _close_async_iterator(self.body_iterator)
                finally:
                    # Closing an unstarted generator does not run its finally.
                    await self._release()
        if self.background is not None:
            await self.background()


def _guard_speech_stream_failure(request: Request, response: Response) -> Response:
    """Do not let BaseHTTPMiddleware finalize failed PCM as a successful body."""
    iterator = getattr(response, "body_iterator", None)
    if request.url.path != "/v1/audio/speech" or iterator is None:
        return response
    if not response.headers.get("content-type", "").startswith(
        "application/octet-stream"
    ):
        return response

    async def body():
        async for chunk in iterator:
            yield chunk
        if get_stream_outcome_reporter(request).outcome.state is StreamState.FAILED:
            raise RuntimeError("Speech stream did not complete")

    setattr(response, "body_iterator", body())
    return response


_AUDIO_RESPONSE_MEDIA_TYPES = {
    "aac": "audio/aac",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "pcm": "audio/pcm",
    "wav": "audio/wav",
    "wave": "audio/wav",
    "webm": "audio/webm",
}


def _audio_response_media_type(response_format: Optional[str]) -> str:
    normalized_format = (response_format or "mp3").lower().lstrip(".")
    return _AUDIO_RESPONSE_MEDIA_TYPES.get(
        normalized_format, "application/octet-stream"
    )


def _apply_groovamusic_options(
    body: SpeechRequest, fields: Mapping[str, Any], kwargs: Dict[str, Any]
) -> None:
    # SpeechRequest accepts coerced strings and booleans for legacy TTS clients.
    if not isinstance(fields["input"], str):
        raise InvalidModelRequestError("GroovaMusic input must be a lyrics string.")
    if not isinstance(fields.get("stream", False), bool):
        raise InvalidModelRequestError("GroovaMusic stream must be a boolean.")
    if fields.get("response_format") is None:
        body.response_format = "wav"
    for name in ("instruct", "cot"):
        if name in fields:
            if name in kwargs:
                raise InvalidModelRequestError(
                    f"Provide {name} either at the top level or in kwargs, only once."
                )
            kwargs[name] = fields[name]


async def create_audio_embedding(
    api: APIHost,
    request: Request,
    model: str = Form(...),
    file: UploadFile = File(media_type="application/octet-stream"),
) -> Response:
    model_uid = model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("audio")
    api._check_model_access(request, model_uid, "audio")
    model_ref = await get_model(api, model_uid)

    try:
        embedding = await model_ref.create_audio_embedding(
            audio=await file.read(), model_uid=model_uid
        )
        return Response(content=embedding, media_type="application/json")
    except (InvalidAudioInputError, InvalidModelRequestError) as e:
        logger.warning("Invalid audio embedding request for model %s: %s", model_uid, e)
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except Exception as e:
        e = await api._get_model_last_error(model_ref.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))


async def create_transcriptions(
    api: APIHost,
    request: Request,
    model: str = Form(...),
    file: UploadFile = File(media_type="application/octet-stream"),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
    temperature: Optional[float] = Form(0),
    kwargs: Optional[str] = Form(None),
) -> Response:
    form = await request.form()
    timestamp_granularities = form.getlist("timestamp_granularities[]") or None
    model_uid = model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("audio")
    api._check_model_access(request, model_uid, "audio")
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    try:
        transcription = await model_ref.transcriptions(
            audio=await file.read(),
            language=language,
            prompt=prompt,
            response_format=model_response_format(
                response_format, timestamp_granularities
            ),
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            **parsed_kwargs,
        )
        return transcription_response(transcription, response_format)
    except (InvalidAudioInputError, InvalidModelRequestError) as e:
        logger.warning("Invalid transcription request for model %s: %s", model_uid, e)
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except Exception as e:
        e = await api._get_model_last_error(model_ref.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))


async def create_translations(
    api: APIHost,
    request: Request,
    model: str = Form(...),
    file: UploadFile = File(media_type="application/octet-stream"),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
    temperature: Optional[float] = Form(0),
    kwargs: Optional[str] = Form(None),
) -> Response:
    form = await request.form()
    timestamp_granularities = form.getlist("timestamp_granularities[]") or None
    model_uid = model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("audio")
    api._check_model_access(request, model_uid, "audio")
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    try:
        translation = await model_ref.translations(
            audio=await file.read(),
            language=language,
            prompt=prompt,
            response_format=model_response_format(
                response_format, timestamp_granularities
            ),
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            **parsed_kwargs,
        )
        return transcription_response(translation, response_format)
    except (InvalidAudioInputError, InvalidModelRequestError) as e:
        logger.warning("Invalid translation request for model %s: %s", model_uid, e)
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except Exception as e:
        e = await api._get_model_last_error(model_ref.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))


async def create_speech(
    api: APIHost,
    request: Request,
    prompt_speech: Optional[UploadFile] = File(
        None, media_type="application/octet-stream"
    ),
    prompt_latent: Optional[UploadFile] = File(
        None, media_type="application/octet-stream"
    ),
) -> Response:
    content_type = request.headers.get("content-type", "").split(";", 1)[0]
    media_type = content_type.strip().lower()
    try:
        if media_type == "multipart/form-data":
            if prompt_speech is None and prompt_latent is None:
                raise HTTPException(
                    status_code=400,
                    detail="Upload a prompt_speech or prompt_latent file",
                )
            f = await request.form()
        elif media_type == "application/x-www-form-urlencoded":
            raise HTTPException(
                status_code=415,
                detail="Expected application/json or multipart/form-data",
            )
        else:
            f = await request.json()
        body = SpeechRequest.parse_obj(f)
    except RecursionError:
        # A body nested past the decoder's depth limit raises RecursionError.
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON"
        ) from None
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    model_uid = body.model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("audio")
    api._check_model_access(request, model_uid, "audio")
    parsed_kwargs = _parse_kwargs(body.kwargs)
    if body.seed is not None:
        if "seed" in parsed_kwargs:
            raise HTTPException(
                status_code=400,
                detail="seed is specified in both the top-level field and kwargs; provide only one.",
            )
        seed = body.seed
        if media_type == "multipart/form-data":
            if not isinstance(seed, str) or not re.fullmatch(r"-?[0-9]+", seed):
                raise HTTPException(status_code=400, detail="Seed must be an integer")
            try:
                seed = int(seed)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid seed") from exc
        parsed_kwargs["seed"] = seed
    parsed_kwargs.pop("_speech_call_id", None)
    for name in ("input", "voice", "speed", "stream", "response_format"):
        if name in parsed_kwargs:
            raise HTTPException(
                status_code=400, detail=f"Provide {name} at the top level."
            )
    for field in ("source_audio_path", "prompt_audio_path"):
        if field in f or field in parsed_kwargs:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{field} is not allowed in speech requests. "
                    "Upload reference audio with prompt_speech instead."
                ),
            )
    model = await get_model(api, model_uid)

    try:
        if (
            "instruct" in f
            or "cot" in f
            or (
                "instruct" in parsed_kwargs
                and (
                    f.get("response_format") is None
                    or not isinstance(f["input"], str)
                    or not isinstance(f.get("stream", False), bool)
                )
            )
        ):
            description = await (await api._get_supervisor_ref()).describe_model(
                model_uid, selected_replica_uid=model.uid.decode()
            )
            if description.get("model_family") == "groovamusic":
                _apply_groovamusic_options(body, f, parsed_kwargs)
        if prompt_speech is not None:
            parsed_kwargs["prompt_speech"] = await prompt_speech.read()
        if prompt_latent is not None:
            parsed_kwargs["prompt_latent"] = await prompt_latent.read()

        async def generate() -> Response:
            out = await model.speech(
                input=body.input,
                voice=body.voice,
                response_format=body.response_format,
                speed=body.speed,
                stream=body.stream,
                **parsed_kwargs,
            )
            if body.stream:
                return _SpeechStreamResponse(request, model, out)
            return Response(
                media_type=_audio_response_media_type(body.response_format),
                content=out,
            )

        if body.stream:
            return await generate()

        # A disconnect can race ahead of actor admission. Never abort a
        # public ID that may still belong to another caller.
        call_id = f"speech-{uuid.uuid4().hex}"
        if parsed_kwargs.get("request_id"):
            parsed_kwargs["request_id"] = str(parsed_kwargs["request_id"])
            parsed_kwargs["_speech_call_id"] = call_id
        else:
            parsed_kwargs["request_id"] = call_id
        return await _run_non_streaming_request(
            request, model, call_id, "speech", generate()
        )
    except RequestIdConflictError as e:
        raise InferenceRequestRejected(
            409, e.client_message, reason="request_id_conflict"
        ) from e
    except (InvalidAudioInputError, InvalidModelRequestError) as e:
        logger.warning("Invalid speech request for model %s: %s", model_uid, e)
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except Exception as e:
        e = await api._get_model_last_error(model.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))
