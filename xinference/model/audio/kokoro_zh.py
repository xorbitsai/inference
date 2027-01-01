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
import os
from typing import TYPE_CHECKING, Optional

import numpy as np

from ...core.exceptions import InvalidModelRequestError
from ...device_utils import get_available_device, is_device_available
from .kokoro import check_kokoro_speed, encode_kokoro_audio

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)

REPO_ID = "hexgrad/Kokoro-82M-v1.1-zh"


class KokoroZHModel:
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
        self._en_pipeline = None

    def _en_callable(self, text):
        """
        Fixing the issue of English words being skipped in the Chinese model.
        from https://hf-mirror.com/hexgrad/Kokoro-82M-v1.1-zh/blob/main/samples/make_zh.py
        """
        if text == "Kokoro":
            return "kˈOkəɹO"
        elif text == "Sol":
            return "sˈOl"
        return next(self._en_pipeline(text)).phonemes

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    def _resolve_voice(self, voice: str) -> str:
        # KPipeline downloads a bare voice name from the Hugging Face Hub;
        # use the copy bundled with the model, like KokoroModel does, so
        # ModelScope and offline deployments work.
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

        import os

        from kokoro import KModel, KPipeline

        self._en_pipeline = KPipeline(lang_code="a", repo_id=REPO_ID, model=False)

        config_path = os.path.join(self._model_path, "config.json")
        model_path = os.path.join(self._model_path, "kokoro-v1_1-zh.pth")
        lang_code = self._kwargs.get("lang_code", "z")
        logger.info("Launching Kokoro model with language code: %s", lang_code)

        self._model = KPipeline(
            lang_code=lang_code,
            model=KModel(config=config_path, model=model_path).to(self._device),
            repo_id=REPO_ID,
            en_callable=self._en_callable,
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
            raise InvalidModelRequestError("Kokoro does not support stream mode.")
        apply_audio_seed(kwargs)
        assert self._model is not None
        if not voice:
            voice = "zf_001"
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
