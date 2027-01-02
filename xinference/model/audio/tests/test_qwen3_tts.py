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

# CI: linux

from types import SimpleNamespace

import pytest

from ....core.exceptions import InvalidModelRequestError


@pytest.mark.parametrize(
    "seed",
    ["not_a_number", -2, 99999999999999],
)
def test_invalid_seed_raises_invalid_model_request_error(tmp_path, seed):
    """Invalid seeds should raise InvalidModelRequestError, not raw ValueError."""
    from ..qwen3_tts import Qwen3TTSModel

    spec = SimpleNamespace(model_ability=["text2audio"])
    model = Qwen3TTSModel("qwen3-tts", str(tmp_path), spec, device="cpu")
    # _prepare_speech asserts self._model is not None before seed validation;
    # set a mock so the assertion passes.  The seed check runs before any
    # real model call, so the mock is never exercised.
    model._model = SimpleNamespace()

    with pytest.raises(InvalidModelRequestError, match="Seed"):
        model.speech("Hello", voice="default", seed=seed)


@pytest.mark.parametrize(
    "voice, language",
    [("Vivian", "Chinese"), ("vivian", "chinese"), ("VIVIAN", "Auto")],
)
def test_case_of_names_is_ignored(tmp_path, voice, language):
    """The model card writes "Vivian" and "Chinese", qwen-tts lists them in lower case."""
    from ..qwen3_tts import Qwen3TTSModel

    spec = SimpleNamespace(
        model_name="Qwen3-TTS-12Hz-0.6B-CustomVoice", model_ability=["text2audio"]
    )
    model = Qwen3TTSModel("qwen3-tts", str(tmp_path), spec, device="cpu")
    calls = []
    model._model = SimpleNamespace(
        get_supported_languages=lambda: ["auto", "chinese", "english"],
        get_supported_speakers=lambda: ["ryan", "vivian"],
        generate_custom_voice=lambda **kwargs: calls.append(kwargs) or ([[0.0]], 24000),
    )

    assert model.speech("Hello", voice, response_format="pcm", language=language)
    assert (calls[0]["speaker"], calls[0]["language"]) == (voice, language)


def test_pcm_response_format_returns_raw_s16le(tmp_path):
    import numpy as np

    from ..qwen3_tts import Qwen3TTSModel

    spec = SimpleNamespace(
        model_name="Qwen3-TTS-12Hz-0.6B-CustomVoice", model_ability=["text2audio"]
    )
    model = Qwen3TTSModel("qwen3-tts", str(tmp_path), spec, device="cpu")
    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5], dtype=np.float32)
    model._model = SimpleNamespace(
        get_supported_languages=lambda: ["chinese", "english"],
        get_supported_speakers=lambda: ["Vivian"],
        generate_custom_voice=lambda **kwargs: ([samples], 24000),
    )

    output = model.speech("Hello", voice="Vivian", response_format="pcm")

    assert np.frombuffer(output, dtype="<i2").tolist() == [
        0,
        16384,
        -16384,
        32767,
        -32768,
        32767,
        -32768,
    ]
