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


"""Microsoft VibeVoice streaming ASR using the official PyTorch step API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ...core.exceptions import InvalidModelRequestError
from ...core.realtime.protocol import RealtimeError
from ...device_utils import get_available_device
from ..realtime import RealtimeSession
from .realtime import PCM_FORMAT, validate_config

if TYPE_CHECKING:
    from ...core.realtime.runtime import RealtimeRuntime
    from ...thirdparty.vibevoice import VibeVoiceASRForConditionalGeneration
    from .core import AudioModelFamilyV2


def _window_sizes(model_path: str) -> tuple[int, int]:
    with (Path(model_path) / "preprocessor_config.json").open(encoding="utf-8") as f:
        config = json.load(f)
    if config.get("target_sample_rate") != 24000:
        raise ValueError("VibeVoice streaming ASR requires a 24 kHz checkpoint")
    for name in ("speech_tok_compress_ratio", "chunk_frames", "lookahead_frames"):
        value = config.get(name)
        if type(value) is not int or value < (0 if name == "lookahead_frames" else 1):
            raise ValueError(f"Invalid {name} in preprocessor_config.json")
    frame = config["speech_tok_compress_ratio"]
    chunk = config["chunk_frames"] * frame
    return chunk, chunk + config["lookahead_frames"] * frame


class VibeVoiceASRStreamingModel:
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: AudioModelFamilyV2,
        device: Optional[str] = None,
        attn_implementation: str = "sdpa",
        **kwargs,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        self._attn_implementation = attn_implementation
        self._model: Optional[VibeVoiceASRForConditionalGeneration] = None

    @property
    def model_ability(self):
        return self.model_family.model_ability

    def load(self) -> None:
        import torch
        from soxr import ResampleStream

        from ...thirdparty.vibevoice import (
            VibeVoiceASRForConditionalGeneration,
            VibeVoiceASRTextTokenizerFast,
        )

        self._resampler_factory = ResampleStream
        self.chunk_samples, self.window_samples = _window_sizes(self._model_path)
        self._tokenizer = VibeVoiceASRTextTokenizerFast.from_pretrained(
            self._model_path, local_files_only=True
        )
        if self._tokenizer.text_chunk_end_id is None:
            raise ValueError("VibeVoice streaming tokenizer lacks <|text_chunk_end|>")
        device = torch.device(self._device or get_available_device())
        self._model = VibeVoiceASRForConditionalGeneration.from_pretrained(
            self._model_path,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation=self._attn_implementation,
            device_map=device,
            local_files_only=True,
        ).eval()

    def get_realtime_capabilities(self) -> dict[str, Any]:
        if self._model is None:
            return {}
        return {
            "protocol_versions": [1],
            "tasks": {
                "audio.transcription": {
                    "input_modalities": ["audio"],
                    "output_modalities": ["text"],
                    "input_formats": [PCM_FORMAT.copy()],
                    "partial_results": True,
                    "streaming_only": True,
                    "execution_mode": "streaming",
                }
            },
        }

    def create_realtime_session(
        self, config: dict[str, Any], runtime: RealtimeRuntime
    ) -> VibeVoiceASRStreamingSession:
        if self._model is None:
            raise ValueError("VibeVoice streaming ASR is not loaded")
        return VibeVoiceASRStreamingSession(self, config, runtime)

    def transcriptions(self, *args, **kwargs):
        raise InvalidModelRequestError(
            "VibeVoice-ASR-Streaming requires WS /v1/models/{model_uid}/realtime"
        )


class VibeVoiceASRStreamingSession(RealtimeSession):
    def __init__(
        self,
        owner: VibeVoiceASRStreamingModel,
        config: dict[str, Any],
        runtime: RealtimeRuntime,
    ):
        super().__init__(runtime.limits.output_queue_size)
        parameters = validate_config(config)

        self._owner = owner
        self._runtime = runtime
        self._context_info = ",".join(parameters["hotwords"]) or None
        self._stream = None
        self._resampler = owner._resampler_factory(16000, 24000, 1, dtype="float32")
        self._pending = b""
        self._audio = np.empty(0, dtype=np.float32)
        self._samples = 0
        self._offset = 0
        self._sentences: list[dict[str, Any]] = []
        self._ended = False

    def _step(self, window: np.ndarray) -> str:
        import torch

        model = self._owner._model
        assert model is not None
        tokenizer = self._owner._tokenizer
        with torch.inference_mode():
            if self._stream is None:
                self._stream = model.init_streaming_state(
                    tokenizer, context_info=self._context_info
                )
            audio = torch.from_numpy(window).to(model.device)
            features = model.encode_speech(audio.unsqueeze(0))
            text, self._stream = model.streaming_generate_step(
                audio_features=features,
                streaming_state=self._stream,
                tokenizer=tokenizer,
            )
        return text

    async def _drain(self, pcm: bytes, final: bool) -> None:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        self._samples += len(samples)
        if self._samples > self._runtime.limits.max_duration * 16000:
            raise RealtimeError("duration_exceeded", "Maximum audio duration exceeded")
        resampled = self._resampler.resample_chunk(samples, last=final)
        if resampled.size:
            self._audio = np.concatenate((self._audio, resampled))

        chunk, window = self._owner.chunk_samples, self._owner.window_samples
        while len(self._audio) >= window or (final and self._audio.size):
            audio = self._audio[:window]
            if len(audio) < window:
                audio = np.pad(audio, (0, window - len(audio)))
            text = await self._runtime.invoke(self._step, audio)
            if self._closed:
                return
            # Advance only by the chunk. The lookahead begins the next window,
            # including when input.end leaves a second, short padded window.
            start = self._offset
            self._offset += min(chunk, len(self._audio))
            self._audio = self._audio[chunk:]
            if text:
                if not final:
                    await self.emit(
                        {
                            "sentences": list(self._sentences),
                            "partial": text,
                            "is_final": False,
                            "duration_ms": self._samples // 16,
                        }
                    )
                self._sentences.append(
                    {"start": start // 24, "end": self._offset // 24, "text": text}
                )

    async def receive_input(self, frame: bytes) -> None:
        if self._closed or self._ended:
            raise RealtimeError("invalid_state", "Input has ended")
        pcm = self._pending + frame
        size = len(pcm) // 2 * 2
        self._pending = pcm[size:]
        if size:
            await self._drain(pcm[:size], False)

    async def finish_input(self) -> None:
        if self._closed or self._ended:
            raise RealtimeError("invalid_state", "Input has ended")
        self._ended = True
        if self._pending:
            raise RealtimeError("invalid_audio", "Incomplete PCM16 sample at input.end")
        await self._drain(b"", True)
        if self._closed:
            return
        await self.emit(
            {
                "sentences": list(self._sentences),
                "partial": "",
                "text": "".join(item["text"] for item in self._sentences),
                "is_final": True,
                "duration_ms": self._samples // 16,
            }
        )
        await self.end_outputs()

    async def close(self, reason: str) -> None:
        await super().close(reason)
        self._stream = None
        self._resampler = None
        self._pending = b""
        self._audio = np.empty(0, dtype=np.float32)
        self._sentences.clear()
        self._context_info = None
