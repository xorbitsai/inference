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

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, closing
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Generator, Optional

from ...core.exceptions import InvalidModelRequestError
from .music_stream import MUSIC_CODECS, MusicStreamEncoder
from .native_async import settle_request


def _validate_checkpoint(root: Path) -> None:
    # Producer opens these fixed paths directly, without reading the root manifest.
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or config.get("model_type") != "groovamusic"
        or config.get("sampling_rate") != 48000
        or config.get("audio_channels") != 2
    ):
        raise ValueError("Expected a 48 kHz stereo GroovaMusic checkpoint")
    components = {
        "groova": {
            "config": "groova/config.json",
            "weights": "groova/model.safetensors",
            "tokenizer": "groova/tokenizer.json",
            "tokenizer_config": "groova/tokenizer_config.json",
        },
        "msvae": {
            "config": "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
            "weights": "msvae/model.safetensors",
        },
    }
    for component, files in components.items():
        manifest = config.get(component)
        for key, path in files.items():
            if not isinstance(manifest, dict) or manifest.get(key) != path:
                raise ValueError(f"Expected {component}.{key} to reference {path}")
            if not (root / path).is_file():
                raise FileNotFoundError(f"Missing GroovaMusic file: {root / path}")


def _validate_prompt_budget(producer, lyrics: str, style: str, cot: bool) -> None:
    # Mirror Producer's boundary tokens before HTTP starts a streaming response.
    ids = producer.text_tokenizer.encode(lyrics).ids
    text_length = len(ids) + 1  # audio_start
    if not ids or ids[0] != producer.lyrics_start_token:
        text_length += 1
    if not ids or ids[-1] != producer.lyrics_end_token:
        text_length += 1
    if cot:
        # The pinned _generate_core reserves 3000 score tokens plus ABC boundaries.
        text_length += 3000 + 2
    try:
        producer._validate_audio_budget(text_length, style, producer.DEFAULT_MAX_LEN)
    except ValueError as exc:
        if "exceeds combined max_length" not in str(exc):
            raise
        raise InvalidModelRequestError(str(exc)) from exc


class GroovaMusicModel:
    """Official GroovaMusic Producer with one shared autoregressive cache."""

    backend = "native"
    allow_batch = True
    realtime_native_async = True
    _cancel_async_request_on_abort = True

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec,
        device: Optional[str] = None,
        **kwargs: Any,
    ):
        self._model_uid = model_uid
        self.model_family = self.model_spec = model_spec
        self._path = Path(model_path)
        self._device = device or "cuda"
        if kwargs.get("backend", self.backend) != self.backend:
            raise ValueError(
                f"Selected GroovaMusic engine requires backend={self.backend}"
            )
        self._model: Any = None
        self._shutdown: Optional[Callable[[], None]] = None
        self._worker: Optional[ThreadPoolExecutor] = None
        self._active: Optional[Generator[bytes, None, None]] = None
        self._lock = asyncio.Lock()

    @property
    def model_ability(self):
        return self.model_spec.model_ability

    def load(self) -> None:
        if self._worker is not None:
            return
        _validate_checkpoint(self._path)
        # Only create the executor in the model actor, after serialization.
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="groovamusic"
        )
        try:
            self._worker.submit(self._load).result()
        except BaseException:
            self.stop()
            raise

    def _load(self) -> None:
        from .groovamusic_runtime import ensure_groova_runtime

        ensure_groova_runtime()
        from groova import GroovaMusic

        if self.backend == "sglang":
            from groova.runtime import sglang

            # Initializing the paged KV pool can fail after NCCL starts.
            self._shutdown = sglang.shutdown
        self._model = GroovaMusic(self._path, device=self._device, backend=self.backend)
        if self.backend == "sglang":
            from .groovamusic_runtime import bind_sglang_attention

            bind_sglang_attention(self._model)

    def _close_stream(self) -> None:
        active, self._active = self._active, None
        if active is not None:
            active.close()

    def _release(self) -> None:
        try:
            self._close_stream()
        finally:
            self._model = None
            shutdown, self._shutdown = self._shutdown, None
            if shutdown is not None:
                shutdown()

    def stop(self) -> None:
        worker, self._worker = self._worker, None
        if worker is not None:
            with worker:
                worker.submit(self._release).result()

    async def async_speech(
        self,
        input: str,
        voice: Optional[str] = None,
        response_format: str = "wav",
        speed: float = 1.0,
        stream: bool = False,
        *,
        instruct: Optional[str] = None,
        cot: bool = False,
        **kwargs: Any,
    ):
        if not isinstance(input, str) or not input.strip():
            raise InvalidModelRequestError("Provide non-empty lyrics in input")
        if not isinstance(instruct, str) or not instruct.strip():
            raise InvalidModelRequestError("Provide a music description in instruct")
        if not isinstance(cot, bool) or not isinstance(stream, bool):
            raise InvalidModelRequestError("cot and stream must be booleans")
        if (
            voice not in (None, "", "default")
            or isinstance(speed, bool)
            or speed != 1.0
        ):
            raise InvalidModelRequestError(
                "Describe vocals in instruct and use speed=1.0"
            )
        if not isinstance(response_format, str) or response_format.lower() not in (
            *MUSIC_CODECS,
            "pcm",
        ):
            raise InvalidModelRequestError("Choose wav, flac, mp3 or pcm")
        if kwargs:
            raise InvalidModelRequestError(
                f"Unsupported GroovaMusic options: {sorted(kwargs)}"
            )

        model = self._model
        if model is not None:
            await asyncio.to_thread(
                _validate_prompt_budget, model.model, input, instruct, cot
            )
        options = dict(lyrics=input, style_prompt=instruct, cot=cot)
        chunks = self._generate(options, response_format.lower(), stream)
        if stream:
            return chunks
        async with aclosing(chunks):
            return b"".join([data async for data in chunks])

    speech = async_speech

    async def _generate(
        self, options: dict, fmt: str, stream: bool
    ) -> AsyncGenerator[bytes, None]:
        # A cancelled read may still be running on CUDA. Queue close() on the
        # same thread before letting the next request reuse either LM cache.
        async with self._lock:
            worker = self._worker
            if worker is None:
                raise RuntimeError("GroovaMusic is not loaded")
            loop = asyncio.get_running_loop()
            chunks = self._active = self._chunks(options, fmt, stream)
            try:
                while True:
                    if worker is not self._worker:
                        raise RuntimeError("GroovaMusic stopped during generation")
                    data = await loop.run_in_executor(worker, next, chunks, None)
                    if data is None:
                        return
                    yield data
            finally:
                if worker is self._worker:
                    await settle_request(
                        loop.run_in_executor(worker, self._close_stream)
                    )

    def _chunks(
        self, options: dict, fmt: str, stream: bool
    ) -> Generator[bytes, None, None]:
        from groova import Msvae

        if not stream:
            pcm = Msvae.encode(self._model.generate(**options), normalize=True)
            if fmt == "wav":
                yield Msvae(pcm).to_wav_bytes()
                return
            with closing(MusicStreamEncoder(fmt)) as encoder:
                yield encoder.encode_pcm(pcm) + encoder.finish()
            return

        with (
            closing(MusicStreamEncoder(fmt)) as encoder,
            closing(self._model.generate_stream(**options)) as audio,
        ):
            final = False
            for waveform, final in audio:
                pcm = Msvae.encode(waveform, normalize=False)
                data = encoder.encode_pcm(pcm)
                if data:
                    yield data
            if not final:
                raise RuntimeError("GroovaMusic stream ended without final audio")
            tail = encoder.finish()
            if tail:
                yield tail
