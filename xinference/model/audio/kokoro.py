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
import logging
import math
import os
from io import BytesIO
from typing import TYPE_CHECKING, Optional

import numpy as np

from ...core.exceptions import InvalidModelRequestError
from ...device_utils import get_available_device, is_device_available

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)


def check_kokoro_speed(speed) -> float:
    """Reject a speed Kokoro cannot use as a client error.

    Kokoro divides the predicted durations by ``speed``: 0 fails inside the
    model and a negative value collapses every phoneme to one frame.
    """
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise InvalidModelRequestError(
            f"speed must be a positive number, got {speed!r}"
        )
    if not math.isfinite(speed) or speed <= 0:
        raise InvalidModelRequestError(
            f"speed must be a positive number, got {speed!r}"
        )
    return float(speed)


def encode_kokoro_audio(audio, response_format: str) -> bytes:
    """Encode Kokoro's 24 kHz mono float samples as ``response_format``."""
    import soundfile

    fmt = response_format.lower()
    options = {"format": fmt.upper()}
    if fmt == "pcm":
        # SoundFile has no "PCM" container; OpenAI's pcm is raw s16le.
        options.update(format="RAW", subtype="PCM_16", endian="LITTLE")
    with BytesIO() as out:
        with soundfile.SoundFile(out, "w", 24000, 1, **options) as f:
            f.write(audio)
        return out.getvalue()


class KokoroModel:
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        device: Optional[str] = None,
        **kwargs,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._model_spec = model_spec
        self._device = device
        self._model = None
        self._kwargs = kwargs

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    def _resolve_voice(self, voice: str) -> str:
        if voice.endswith(".pt"):
            return voice

        local_voice = os.path.join(self._model_path, "voices", f"{voice}.pt")
        if os.path.isfile(local_voice):
            return local_voice
        return voice

    def load(self):
        if self._device is None:
            self._device = get_available_device()
        else:
            if not is_device_available(self._device):
                raise ValueError(f"Device {self._device} is not available!")

        from kokoro import KModel, KPipeline

        config_path = os.path.join(self._model_path, "config.json")
        model_path = os.path.join(self._model_path, "kokoro-v1_0.pth")
        # LANG_CODES = dict(
        #     # pip install misaki[en]
        #     a='American English',
        #     b='British English',
        #
        #     # espeak-ng
        #     e='es',
        #     f='fr-fr',
        #     h='hi',
        #     i='it',
        #     p='pt-br',
        #
        #     # pip install misaki[ja]
        #     j='Japanese',
        #
        #     # pip install misaki[zh]
        #     z='Mandarin Chinese',
        # )
        lang_code = self._kwargs.get("lang_code", "a")
        logger.info("Launching Kokoro model with language code: %s", lang_code)
        self._model = KPipeline(
            lang_code=lang_code,
            model=KModel(config=config_path, model=model_path).to(self._device),
            device=self._device,
        )

    def speech(
        self,
        input: str,
        voice: str,
        response_format: str = "mp3",
        speed: float = 1.0,
        stream: bool = False,
        **kwargs,
    ):
        speed = check_kokoro_speed(speed)

        from .utils import apply_audio_seed

        if stream:
            raise Exception("Kokoro does not support stream mode.")
        apply_audio_seed(kwargs)
        assert self._model is not None
        if not voice:
            voice = "af_alloy"
            logger.info("Auto select speaker: %s", voice)
        elif voice.endswith(".pt"):
            logger.info("Using custom voice pt: %s", voice)
        else:
            logger.info("Using voice: %s", voice)
        logger.info("Speech kwargs: %s", kwargs)
        voice = self._resolve_voice(voice)
        generator = self._model(text=input, voice=voice, speed=speed, **kwargs)
        results = list(generator)
        audio = np.concatenate([r[2] for r in results])
        return encode_kokoro_audio(audio, response_format)
