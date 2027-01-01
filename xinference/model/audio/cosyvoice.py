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
import io
import logging
import math
from typing import TYPE_CHECKING, Optional

from ...core.exceptions import InvalidModelRequestError
from ..utils import allow_trust_remote_code, set_all_random_seed

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)


class CosyVoiceModel:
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
        self._is_cosyvoice2 = False

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    @staticmethod
    def _check_model_trust(model_spec: "AudioModelFamilyV2") -> None:
        if not allow_trust_remote_code(model_spec):
            raise ValueError(
                "Loading a custom CosyVoice model or an explicit model_path can "
                "execute Python code from its configuration. Set "
                "XINFERENCE_TRUST_REMOTE_CODE=1 on the worker before startup "
                "only if you trust this model source."
            )

    def load(self):
        self._check_model_trust(self.model_family)

        import os
        import sys

        import torch

        # The yaml config loaded from model has hard-coded the import paths. please refer to: load_hyperpyyaml
        thirdparty_dir = os.path.join(os.path.dirname(__file__), "../../thirdparty")
        sys.path.insert(0, thirdparty_dir)

        kwargs = {}
        if "CosyVoice2" in self._model_spec.model_name:
            from cosyvoice.cli.cosyvoice import CosyVoice2 as CosyVoice

            self._is_cosyvoice2 = True
        else:
            from cosyvoice.cli.cosyvoice import CosyVoice

            self._is_cosyvoice2 = False

        # Unify this configuration name as 'compile' to be compatible with the name 'load_jit'.
        load_jit = self._kwargs.get("load_jit", False) or self._kwargs.get(
            "compile", False
        )
        logger.info("Loading CosyVoice model, compile=%s...", load_jit)
        self._model = CosyVoice(self._model_path, load_jit=load_jit, **kwargs)
        if self._is_cosyvoice2:
            spk2info_file = os.path.join(thirdparty_dir, "cosyvoice/bin/spk2info.pt")
            self._model.frontend.spk2info = torch.load(
                spk2info_file, map_location=self._device
            )

    def _speech_handle(
        self,
        stream,
        input,
        instruct_text,
        prompt_speech,
        prompt_text,
        voice,
        response_format,
        speed,
    ):
        if prompt_speech:
            from cosyvoice.utils.file_utils import load_wav

            with io.BytesIO(prompt_speech) as prompt_speech_io:
                prompt_speech_16k = load_wav(prompt_speech_io, 16000)

            if prompt_text:
                logger.info("CosyVoice inference_zero_shot")
                output = self._model.inference_zero_shot(
                    input, prompt_text, prompt_speech_16k, stream=stream, speed=speed
                )
            elif instruct_text:
                assert self._is_cosyvoice2
                logger.info("CosyVoice inference_instruct")
                output = self._model.inference_instruct2(
                    input,
                    instruct_text=instruct_text,
                    prompt_speech_16k=prompt_speech_16k,
                    stream=stream,
                    speed=speed,
                )
            else:
                logger.info("CosyVoice inference_cross_lingual")
                output = self._model.inference_cross_lingual(
                    input, prompt_speech_16k, stream=stream, speed=speed
                )
        else:
            available_speakers = self._model.list_available_spks()
            if not voice:
                voice = available_speakers[0]
                logger.info("Auto select speaker: %s", voice)
            elif voice not in available_speakers:
                raise InvalidModelRequestError(
                    f"Invalid voice {voice}, CosyVoice available speakers: "
                    f"{available_speakers}"
                )
            if instruct_text:
                logger.info("CosyVoice inference_instruct")
                output = self._model.inference_instruct(
                    input,
                    voice,
                    instruct_text=instruct_text,
                    stream=stream,
                    speed=speed,
                )
            else:
                logger.info("CosyVoice inference_sft")
                output = self._model.inference_sft(
                    input, voice, stream=stream, speed=speed
                )

        import torch

        from .utils import audio_stream_generator, audio_to_bytes

        return (
            audio_stream_generator(
                response_format=response_format,
                sample_rate=self._model.sample_rate,
                output_generator=output,
                output_chunk_transformer=lambda c: torch.transpose(
                    c["tts_speech"], 0, 1
                ),
            )
            if stream
            else audio_to_bytes(
                response_format=response_format,
                sample_rate=self._model.sample_rate,
                tensor=torch.cat([o["tts_speech"] for o in output], dim=1),
            )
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
        # CosyVoice resizes the mel spectrogram to its length / speed, so zero
        # divides by zero and a negative speed gives a negative size.
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not math.isfinite(speed)
            or speed <= 0
        ):
            raise InvalidModelRequestError("speed must be a positive number")

        prompt_speech: Optional[bytes] = kwargs.pop("prompt_speech", None)
        prompt_text: Optional[str] = kwargs.pop("prompt_text", None)
        instruct_text: Optional[str] = kwargs.pop("instruct_text", None)
        seed: Optional[int] = kwargs.pop("seed", 0)

        if "SFT" in self._model_spec.model_name:
            # inference_sft
            if prompt_speech is not None:
                raise InvalidModelRequestError(
                    "CosyVoice SFT model does not support prompt_speech"
                )
            if prompt_text is not None:
                raise InvalidModelRequestError(
                    "CosyVoice SFT model does not support prompt_text"
                )
            if instruct_text is not None:
                raise InvalidModelRequestError(
                    "CosyVoice SFT model does not support instruct_text"
                )
        elif "Instruct" in self._model_spec.model_name:
            # inference_instruct
            if prompt_speech is not None:
                raise InvalidModelRequestError(
                    "CosyVoice Instruct model does not support prompt_speech"
                )
            if prompt_text is not None:
                raise InvalidModelRequestError(
                    "CosyVoice Instruct model does not support prompt_text"
                )
        elif self._is_cosyvoice2:
            pass
        else:
            # inference_zero_shot
            # inference_cross_lingual
            if prompt_speech is None:
                raise InvalidModelRequestError("CosyVoice model expect a prompt_speech")
            if instruct_text is not None:
                raise InvalidModelRequestError(
                    "CosyVoice model does not support instruct_text"
                )

        assert self._model is not None

        if stream and speed != 1.0:
            # The vendored CosyVoice asserts that speed only changes in
            # non-stream mode (see CosyVoiceModel.token2wav).
            logger.warning(
                "CosyVoice only supports speed in non-stream mode, ignoring: %s",
                speed,
            )
            speed = 1.0

        set_all_random_seed(seed)

        return self._speech_handle(
            stream,
            input,
            instruct_text,
            prompt_speech,
            prompt_text,
            voice,
            response_format,
            speed,
        )
