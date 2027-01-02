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

from __future__ import annotations

import base64
import binascii
import math
import time
import uuid
from contextlib import ExitStack, closing
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Generator, Iterator, List, Optional, Tuple

from ...core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from .zonos3_mini import (
    LANGUAGE_ALIASES,
    LANGUAGES,
    SAMPLE_RATE,
    _decode_reference,
    _encode_audio,
    _reference_file,
)

if TYPE_CHECKING:
    import numpy as np

    from .core import AudioModelFamilyV2

MAX_REFERENCE_SECONDS = 240
MAX_INPUT_AUDIO_SECONDS = 600
DEFAULT_VOICES = frozenset({"", "default", "alloy"})

TRANSLATION_LANGUAGE_MAP = {
    "ar": "Arabic",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "cmn": "Chinese",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "en_gb": "English",
    "en_us": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "fr_fr": "French",
    "gu": "Gujarati",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ka": "Georgian",
    "kn": "Kannada",
    "ko": "Korean",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "or": "Odia",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "pt_br": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sr": "Serbian",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
    "zh_cn": "Chinese",
    "zh_tw": "Traditional Chinese",
}


def _decode_audio_bytes(
    data: bytes,
    *,
    max_seconds: int = MAX_INPUT_AUDIO_SECONDS,
    error_label: str = "audio",
) -> "Tuple[np.ndarray, int]":
    """Decode WAV/FLAC/OGG via soundfile, falling back to PyAV for MP3/M4A/etc."""
    try:
        return _decode_reference(data, max_seconds=max_seconds, error_label=error_label)
    except InvalidAudioInputError as soundfile_error:
        try:
            import av
            import numpy as np
        except ImportError:
            raise soundfile_error

        try:
            with av.open(BytesIO(data)) as container:
                stream = next((s for s in container.streams if s.type == "audio"), None)
                if stream is None:
                    raise InvalidAudioInputError(
                        f"Unable to decode {error_label} audio."
                    ) from soundfile_error
                rate = stream.rate or SAMPLE_RATE
                max_samples = max_seconds * rate
                chunks = []
                total = 0
                for frame in container.decode(stream):
                    arr = frame.to_ndarray()
                    if arr.ndim == 2:
                        # PyAV planar audio is (channels, samples), packed is (1, samples*ch).
                        if frame.format.is_planar:
                            arr = arr.astype(np.float32).mean(axis=0)
                        else:
                            channels = max(1, frame.layout.nb_channels)
                            arr = (
                                arr.reshape(-1, channels)
                                .astype(np.float32)
                                .mean(axis=1)
                            )
                    else:
                        arr = arr.astype(np.float32).reshape(-1)
                    if np.issubdtype(frame.to_ndarray().dtype, np.integer):
                        info = np.iinfo(frame.to_ndarray().dtype)
                        scale = float(max(abs(info.min), info.max))
                        if scale > 0:
                            arr = arr / scale
                    remaining = max_samples - total
                    if remaining <= 0:
                        break
                    if arr.size > remaining:
                        arr = arr[:remaining]
                    chunks.append(arr)
                    total += arr.size
                if not chunks:
                    raise InvalidAudioInputError(
                        f"{error_label} must contain finite audio samples."
                    ) from soundfile_error
                samples = np.concatenate(chunks).astype(np.float32, copy=False)
                if not samples.size or not np.isfinite(samples).all():
                    raise InvalidAudioInputError(
                        f"{error_label} must contain finite audio samples."
                    ) from soundfile_error
                return samples, int(rate)
        except InvalidAudioInputError:
            raise
        except Exception as exc:
            raise InvalidAudioInputError(
                f"Unable to decode {error_label} audio."
            ) from exc


def _normalize_tts_language(language: Optional[str]) -> Optional[str]:
    if language is None:
        return None
    if not isinstance(language, str):
        raise InvalidModelRequestError("ZONOS3-Small language must be a string.")
    normalized = language.strip().lower().replace("-", "_")
    if normalized in {"", "auto"}:
        return None
    normalized = LANGUAGE_ALIASES.get(normalized, normalized)
    if normalized not in LANGUAGES:
        raise InvalidModelRequestError(f"Unsupported ZONOS3-Small language: {language}")
    return normalized


def _resolve_target_language(language: Optional[str]) -> str:
    if language is None:
        return "English"
    if not isinstance(language, str):
        raise InvalidModelRequestError("ZONOS3-Small language must be a string.")
    cleaned = language.strip()
    if not cleaned:
        return "English"
    key = cleaned.lower().replace("-", "_")
    return TRANSLATION_LANGUAGE_MAP.get(key, cleaned)


def _merge_instructions(
    instruct: Optional[str], instructions: Optional[str]
) -> Optional[str]:
    for field_name, value in (("instruct", instruct), ("instructions", instructions)):
        if value is not None and not isinstance(value, str):
            raise InvalidModelRequestError(
                f"ZONOS3-Small {field_name} must be a string."
            )
    a = instruct.strip() if isinstance(instruct, str) and instruct.strip() else None
    b = (
        instructions.strip()
        if isinstance(instructions, str) and instructions.strip()
        else None
    )
    if a is not None and b is not None and a != b:
        raise InvalidModelRequestError(
            "Provide only one of instruct or instructions for ZONOS3-Small."
        )
    return b if b is not None else a


def _validate_numeric(
    name: str,
    value: Any,
    *,
    integer_only: bool,
    minimum: float,
    maximum: float,
    exclusive_min: bool = False,
) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidModelRequestError(f"Invalid ZONOS3-Small {name}: {value!r}")
    if integer_only and not isinstance(value, int):
        raise InvalidModelRequestError(f"Invalid ZONOS3-Small {name}: {value!r}")
    try:
        numeric = float(value)
    except (OverflowError, ValueError) as exc:
        raise InvalidModelRequestError(
            f"Invalid ZONOS3-Small {name}: {value!r}"
        ) from exc
    if not math.isfinite(numeric):
        raise InvalidModelRequestError(f"Invalid ZONOS3-Small {name}: {value!r}")
    if (
        numeric <= minimum if exclusive_min else numeric < minimum
    ) or numeric > maximum:
        raise InvalidModelRequestError(f"Invalid ZONOS3-Small {name}: {value!r}")
    return value


def _speech_options(options: Dict[str, Any]) -> Dict[str, Any]:
    validated: Dict[str, Any] = {}
    numeric_specs = {
        "seed": (True, 0, 2**32 - 1, False),
        "max_new_tokens": (True, 1, 32768, False),
        "top_k": (True, 0, 4098, False),
        "top_p": (False, 0.0, 1.0, False),
        "temperature": (False, 0.0, 5.0, False),
        "repetition_penalty": (False, 0.0, 10.0, True),
        "reference_cfg": (False, 1.0, 5.0, False),
        "instruction_cfg": (False, 1.0, 5.0, False),
        "tag_cfg": (False, 1.0, 5.0, False),
    }
    for name, value in options.items():
        if value is None:
            continue
        if name in numeric_specs:
            integer_only, minimum, maximum, exclusive_min = numeric_specs[name]
            validated[name] = _validate_numeric(
                name,
                value,
                integer_only=integer_only,
                minimum=minimum,
                maximum=maximum,
                exclusive_min=exclusive_min,
            )
        elif name == "pauses":
            if not isinstance(value, bool):
                raise InvalidModelRequestError("ZONOS3-Small pauses must be a boolean.")
            validated[name] = value
        elif name == "task":
            if not isinstance(value, str) or value not in {"tts", "generate"}:
                raise InvalidModelRequestError(
                    f"Unsupported ZONOS3-Small speech task: {value!r}"
                )
            validated[name] = value
        else:
            raise InvalidModelRequestError(f"Unsupported ZONOS3-Small argument: {name}")
    return validated


def _asr_options(options: Dict[str, Any]) -> Dict[str, Any]:
    validated: Dict[str, Any] = {}
    numeric_specs = {
        "seed": (True, 0, 2**32 - 1, False),
        "max_new_tokens": (True, 1, 32768, False),
        "top_k": (True, 0, 4098, False),
        "top_p": (False, 0.0, 1.0, False),
    }
    for name, value in options.items():
        if value is None:
            continue
        if name in numeric_specs:
            integer_only, minimum, maximum, exclusive_min = numeric_specs[name]
            validated[name] = _validate_numeric(
                name,
                value,
                integer_only=integer_only,
                minimum=minimum,
                maximum=maximum,
                exclusive_min=exclusive_min,
            )
        elif name in {"speaker_labels", "pauses"}:
            if not isinstance(value, bool):
                raise InvalidModelRequestError(
                    f"ZONOS3-Small {name} must be a boolean."
                )
            validated[name] = value
        else:
            raise InvalidModelRequestError(
                f"Unsupported ZONOS3-Small transcription argument: {name}"
            )
    if validated.get("speaker_labels") and validated.get("pauses"):
        raise InvalidModelRequestError(
            "ZONOS3-Small speaker_labels and pauses cannot both be enabled."
        )
    return validated


def _decode_base64_audio(payload: str) -> bytes:
    raw = payload.strip()
    if raw.startswith("data:"):
        header, sep, b64 = raw.partition(",")
        if not sep or ";base64" not in header.lower():
            raise InvalidAudioInputError(
                "Only base64-encoded data URLs are supported for audio chat input."
            )
        raw = b64
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidAudioInputError(
            "Invalid base64 audio payload in chat message."
        ) from exc
    if not decoded:
        raise InvalidAudioInputError("Audio payload in chat message cannot be empty.")
    return decoded


def _parse_chat_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise InvalidModelRequestError(
            "ZONOS3-Small chat requires a non-empty list of messages."
        )
    parsed: List[Dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise InvalidModelRequestError("Each chat message must be an object.")
        role = message.get("role")
        if role not in {"system", "developer", "user", "assistant"}:
            raise InvalidModelRequestError(f"Unsupported chat message role: {role!r}")
        content = message.get("content")
        parts: List[Dict[str, Any]] = []
        if isinstance(content, str):
            parts.append({"type": "text", "text": content})
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    raise InvalidModelRequestError(
                        "Chat content items must be objects."
                    )
                item_type = item.get("type")
                if item_type == "text":
                    text = item.get("text", "")
                    if not isinstance(text, str):
                        raise InvalidModelRequestError("Text content must be a string.")
                    parts.append({"type": "text", "text": text})
                elif item_type == "input_audio":
                    input_audio = item.get("input_audio")
                    if not isinstance(input_audio, dict) or not isinstance(
                        input_audio.get("data"), str
                    ):
                        raise InvalidAudioInputError(
                            "input_audio must contain a base64 'data' string."
                        )
                    parts.append(
                        {
                            "type": "audio",
                            "audio_bytes": _decode_base64_audio(input_audio["data"]),
                            "format": input_audio.get("format") or "wav",
                        }
                    )
                elif item_type == "audio_url":
                    audio_url = item.get("audio_url")
                    url = (
                        audio_url.get("url")
                        if isinstance(audio_url, dict)
                        else audio_url
                    )
                    if not isinstance(url, str) or not url.startswith("data:"):
                        raise InvalidAudioInputError(
                            "ZONOS3-Small audio_url only accepts base64 data: URLs."
                        )
                    parts.append(
                        {
                            "type": "audio",
                            "audio_bytes": _decode_base64_audio(url),
                            "format": "wav",
                        }
                    )
                else:
                    raise InvalidModelRequestError(
                        f"Unsupported ZONOS3-Small chat content type: {item_type!r}"
                    )
        else:
            raise InvalidModelRequestError(
                "Chat message content must be a string or a list of content parts."
            )
        parsed.append({"role": role, "parts": parts})
    return parsed


def _make_chat_completion(model_uid: str, text: str) -> Dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_uid,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def _make_chat_stream(
    model_uid: str, chunks: Iterator[str]
) -> Generator[Dict[str, Any], None, None]:
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    first = True
    try:
        for piece in chunks:
            delta: Dict[str, Any] = {"content": piece}
            if first:
                delta["role"] = "assistant"
                first = False
            yield {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_uid,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
    finally:
        close = getattr(chunks, "close", None)
        if callable(close):
            close()
    yield {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_uid,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }


class Zonos3SmallModel:
    """Shared validation, audio I/O and task dispatch for ZONOS3-Small engines."""

    supports_streaming = False
    supports_chat = True

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        device: Optional[str] = None,
        **kwargs: Any,
    ):
        self.model_family = self._model_spec = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        self._kwargs = kwargs

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    def _validate_engine_speech_request(
        self,
        language: Optional[str],
        instructions: Optional[str],
        prompt_text: Optional[str],
        options: Dict[str, Any],
    ) -> None:
        pass

    def _generate_speech(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> "np.ndarray":
        raise NotImplementedError

    def _generate_speech_stream(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> Generator["np.ndarray", None, None]:
        raise NotImplementedError

    def _transcribe(
        self,
        audio_path: Path,
        prompt: Optional[str],
        instructions: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        raise NotImplementedError

    def _translate(
        self,
        audio_path: Path,
        target_language: str,
        prompt: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        raise NotImplementedError

    def _chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        task: str,
        options: Dict[str, Any],
        stream: bool,
    ) -> Any:
        raise InvalidModelRequestError(
            "This ZONOS3-Small engine does not support audio chat."
        )

    def speech(
        self,
        input: str,
        voice: Optional[str] = None,
        response_format: Optional[str] = "mp3",
        speed: Optional[float] = 1.0,
        stream: Optional[bool] = False,
        *,
        prompt_speech: Optional[bytes] = None,
        prompt_text: Optional[str] = None,
        language: Optional[str] = None,
        instruct: Optional[str] = None,
        instructions: Optional[str] = None,
        **kwargs: Any,
    ):
        if not isinstance(input, str) or not input.strip():
            raise InvalidModelRequestError("ZONOS3-Small input must be non-empty text.")
        if speed is not None and speed != 1.0:
            raise InvalidModelRequestError("ZONOS3-Small only supports speed=1.0.")
        if response_format is None:
            response_format = "mp3"
        if not isinstance(response_format, str):
            raise InvalidModelRequestError(
                "ZONOS3-Small response_format must be a string."
            )
        response_format = response_format.lower()
        if response_format not in {"mp3", "wav", "flac", "ogg", "pcm"}:
            raise InvalidModelRequestError(
                f"Unsupported response format: {response_format}"
            )
        if stream and (not self.supports_streaming or response_format != "pcm"):
            raise InvalidModelRequestError(
                "ZONOS3-Small streaming requires a streaming engine and response_format=pcm."
            )
        if voice is not None:
            if not isinstance(voice, str):
                raise InvalidModelRequestError("ZONOS3-Small voice must be a string.")
            if voice.strip().lower() not in DEFAULT_VOICES:
                raise InvalidModelRequestError(
                    f"ZONOS3-Small has no built-in preset voices (got voice={voice!r}); "
                    "leave voice empty or 'default', and use prompt_speech for voice cloning "
                    "or instruct/instructions for voice design."
                )
        if prompt_speech is not None and (
            not isinstance(prompt_speech, bytes) or not prompt_speech
        ):
            raise InvalidAudioInputError(
                "prompt_speech must contain non-empty audio bytes."
            )
        if prompt_text is not None:
            if not isinstance(prompt_text, str):
                raise InvalidModelRequestError(
                    "ZONOS3-Small prompt_text must be a string."
                )
            prompt_text = prompt_text.strip() or None
            if prompt_text is not None and prompt_speech is None:
                raise InvalidModelRequestError(
                    "ZONOS3-Small prompt_text requires prompt_speech."
                )

        merged_instructions = _merge_instructions(instruct, instructions)
        normalized_language = _normalize_tts_language(language)
        options = _speech_options(kwargs)
        self._validate_engine_speech_request(
            normalized_language, merged_instructions, prompt_text, options
        )

        text = input.strip()
        reference = (
            None
            if prompt_speech is None
            else _decode_audio_bytes(
                prompt_speech,
                max_seconds=MAX_REFERENCE_SECONDS,
                error_label="prompt_speech",
            )
        )
        if stream:
            return self._stream_speech(
                text,
                reference,
                prompt_text,
                normalized_language,
                merged_instructions,
                options,
            )
        with _reference_file(reference) as reference_path:
            audio = self._generate_speech(
                text,
                reference_path,
                prompt_text,
                normalized_language,
                merged_instructions,
                options,
            )
        return _encode_audio(audio, response_format)

    def _stream_speech(
        self,
        text: str,
        reference: "Optional[Tuple[np.ndarray, int]]",
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> Iterator[bytes]:
        with _reference_file(reference) as reference_path:
            with closing(
                self._generate_speech_stream(
                    text,
                    reference_path,
                    prompt_text,
                    language,
                    instructions,
                    options,
                )
            ) as chunks:
                for chunk in chunks:
                    pcm = _encode_audio(chunk, "pcm")
                    if pcm:
                        yield pcm

    def _validate_asr_common(
        self,
        audio: bytes,
        prompt: Optional[str],
        response_format: Optional[str],
        temperature: Optional[float],
        timestamp_granularities: Optional[List[str]],
    ) -> Tuple[Optional[str], float]:
        if not isinstance(audio, bytes) or not audio:
            raise InvalidAudioInputError("audio must contain non-empty audio bytes.")
        if timestamp_granularities:
            raise InvalidModelRequestError(
                "ZONOS3-Small does not support timestamp_granularities."
            )
        fmt = (response_format or "json").lower()
        if fmt not in {"json", "verbose_json"}:
            raise InvalidModelRequestError(
                f"Unsupported ZONOS3-Small transcription response_format: {response_format!r}"
            )
        if prompt is not None and not isinstance(prompt, str):
            raise InvalidModelRequestError("ZONOS3-Small prompt must be a string.")
        temp = (
            0.0
            if temperature is None
            else float(
                _validate_numeric(
                    "temperature",
                    temperature,
                    integer_only=False,
                    minimum=0.0,
                    maximum=5.0,
                )
            )
        )
        return (prompt.strip() or None) if isinstance(prompt, str) else None, temp

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        *,
        instruct: Optional[str] = None,
        instructions: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        cleaned_prompt, temp = self._validate_asr_common(
            audio, prompt, response_format, temperature, timestamp_granularities
        )
        merged_instructions = _merge_instructions(instruct, instructions)
        options = _asr_options(kwargs)
        decoded = _decode_audio_bytes(
            audio, max_seconds=MAX_INPUT_AUDIO_SECONDS, error_label="audio"
        )
        with _reference_file(decoded) as audio_path:
            assert audio_path is not None
            text = self._transcribe(
                audio_path, cleaned_prompt, merged_instructions, temp, options
            )
        return {"text": text}

    def translations(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        cleaned_prompt, temp = self._validate_asr_common(
            audio, prompt, response_format, temperature, timestamp_granularities
        )
        target_language = _resolve_target_language(language)
        options = _asr_options(kwargs)
        if options.get("speaker_labels") or options.get("pauses"):
            raise InvalidModelRequestError(
                "ZONOS3-Small translations cannot be combined with speaker_labels or pauses."
            )
        decoded = _decode_audio_bytes(
            audio, max_seconds=MAX_INPUT_AUDIO_SECONDS, error_label="audio"
        )
        with _reference_file(decoded) as audio_path:
            assert audio_path is not None
            text = self._translate(
                audio_path, target_language, cleaned_prompt, temp, options
            )
        return {"text": text}

    def chat(
        self,
        messages: List[Dict[str, Any]],
        generate_config: Optional[Dict[str, Any]] = None,
    ):
        config = dict(generate_config or {})
        stream = bool(config.get("stream", False))
        template_kwargs = config.get("chat_template_kwargs")
        task = config.get("task")
        if task is None and isinstance(template_kwargs, dict):
            task = template_kwargs.get("task")
        task = (task or "chat").lower() if isinstance(task, str) else "chat"
        if task not in {"chat", "caption"}:
            raise InvalidModelRequestError(
                f"Unsupported ZONOS3-Small chat task: {task!r}; expected 'chat' or 'caption'."
            )

        options: Dict[str, Any] = {}
        if config.get("max_tokens") is not None:
            options["max_new_tokens"] = _validate_numeric(
                "max_tokens",
                config["max_tokens"],
                integer_only=True,
                minimum=1,
                maximum=16384,
            )
        if config.get("temperature") is not None:
            options["temperature"] = float(
                _validate_numeric(
                    "temperature",
                    config["temperature"],
                    integer_only=False,
                    minimum=0.0,
                    maximum=5.0,
                )
            )
        if config.get("top_p") is not None:
            options["top_p"] = float(
                _validate_numeric(
                    "top_p",
                    config["top_p"],
                    integer_only=False,
                    minimum=0.0,
                    maximum=1.0,
                )
            )
        if config.get("top_k") is not None:
            options["top_k"] = _validate_numeric(
                "top_k",
                config["top_k"],
                integer_only=True,
                minimum=0,
                maximum=4098,
            )
        if config.get("seed") is not None:
            options["seed"] = _validate_numeric(
                "seed",
                config["seed"],
                integer_only=True,
                minimum=0,
                maximum=2**32 - 1,
            )

        parsed = _parse_chat_messages(messages)
        if not self.supports_chat:
            return self._chat(parsed, task=task, options=options, stream=stream)

        # Decode any inline audio parts to temp WAV files for uniform backend consumption.
        with ExitStack() as stack:
            prepared_messages: List[Dict[str, Any]] = []
            for message in parsed:
                prepared_parts = []
                for part in message["parts"]:
                    if part["type"] == "audio":
                        decoded = _decode_audio_bytes(
                            part["audio_bytes"],
                            max_seconds=MAX_INPUT_AUDIO_SECONDS,
                            error_label="input_audio",
                        )
                        wav_path = stack.enter_context(_reference_file(decoded))
                        prepared_parts.append(
                            {
                                "type": "audio",
                                "audio_path": wav_path,
                                "audio_array": decoded[0],
                                "sample_rate": decoded[1],
                                "audio_bytes": part["audio_bytes"],
                                "format": part["format"],
                            }
                        )
                    else:
                        prepared_parts.append(part)
                prepared_messages.append(
                    {"role": message["role"], "parts": prepared_parts}
                )
            result = self._chat(
                prepared_messages, task=task, options=options, stream=stream
            )
            if stream:
                # Materialize chunks while temp audio files remain open if needed.
                if isinstance(result, str):
                    return _make_chat_stream(self._model_uid, iter([result]))
                chunks = list(result)
                return _make_chat_stream(self._model_uid, iter(chunks))
            return _make_chat_completion(self._model_uid, str(result))
