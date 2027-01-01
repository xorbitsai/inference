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
import functools
import itertools
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from ...core.exceptions import InvalidModelRequestError
from ...utils import dependency_import_guard, dependency_import_message
from .utils import MLXModelThreadMixin, decode_audio, resolve_whisper_timestamps

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)


class WhisperMLXModel(MLXModelThreadMixin):
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        device: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._model_spec = model_spec
        self._device = device
        self._model = None
        self._kwargs = kwargs
        self._use_lighting = False

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    def load(self):
        self._run_on_mlx_thread(self._load)

    def _load(self):
        use_lightning = self._kwargs.get("use_lightning", "auto")
        if use_lightning not in ("auto", True, False, None):
            raise ValueError("use_lightning can only be True, False, None or auto")

        if use_lightning == "auto" or use_lightning is True:
            try:
                import mlx.core as mx
                from lightning_whisper_mlx.transcribe import ModelHolder
            except ImportError as exc:
                if use_lightning == "auto":
                    use_lightning = False
                else:
                    raise ImportError(
                        dependency_import_message("lightning_whisper_mlx", exc)
                    ) from exc
            else:
                use_lightning = True
        if not use_lightning:
            with dependency_import_guard("mlx_whisper"):
                import mlx.core as mx  # noqa: F811
                from mlx_whisper.transcribe import ModelHolder  # noqa: F811
            use_lightning = False

        logger.info(
            "Loading MLX whisper from %s, use lightning: %s",
            self._model_path,
            use_lightning,
        )
        self._use_lighting = use_lightning
        self._model = ModelHolder.get_model(self._model_path, mx.float16)

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
    ):
        return self._call(
            audio,
            language=language,
            prompt=prompt,
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            task="transcribe",
        )

    def translations(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
    ):
        if not self._model_spec.multilingual:
            raise InvalidModelRequestError(
                f"Model {self._model_spec.model_name} is not suitable for translations."
            )
        return self._call(
            audio,
            language=language,
            prompt=prompt,
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            task="translate",
        )

    def _call(
        self,
        audio: bytes,
        *,
        response_format: str,
        timestamp_granularities: Optional[List[str]],
        **kwargs,
    ):
        granularity = resolve_whisper_timestamps(
            response_format, timestamp_granularities
        )
        return self._run_on_mlx_thread(
            self._call_impl, audio, granularity=granularity, **kwargs
        )

    def _call_impl(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        granularity: Optional[str] = None,
        temperature: float = 0,
        task: str = "transcribe",
    ):
        if self._use_lighting:
            from lightning_whisper_mlx.transcribe import transcribe_audio

            transcribe = functools.partial(
                transcribe_audio, batch_size=self._kwargs.get("batch_size", 12)
            )
        else:
            from mlx_whisper import transcribe  # type: ignore

        # The decoder opens the path independently. Finish writing and close
        # the file first so even uploads smaller than the buffer are visible.
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio"
            audio_path.write_bytes(audio)

            kwargs = {"task": task}
            if granularity == "word":
                kwargs["word_timestamps"] = True  # type: ignore

            result = transcribe(
                str(audio_path),
                path_or_hf_repo=self._model_path,
                language=language,
                temperature=temperature,
                initial_prompt=prompt,
                **kwargs,
            )
            text = result["text"]
            segments = result["segments"]
            language = result["language"]

            if granularity is None:
                return {"text": text}
            duration = len(decode_audio(audio, 16000)) / 16000
            if granularity == "segment":
                return {
                    "task": task,
                    "language": language,
                    "duration": duration,
                    "text": text,
                    "segments": segments,
                }

            def _extract_word(word: dict) -> dict:
                return {
                    "start": float(word["start"]),
                    "end": float(word["end"]),
                    "word": word["word"],
                }

            words = [
                _extract_word(w)
                for w in itertools.chain(*[s["words"] for s in segments])
            ]
            return {
                "task": task,
                "language": language,
                "duration": duration,
                "text": text,
                "words": words,
            }
