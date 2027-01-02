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

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from ....core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ..indextts2 import Indextts2, _resolve_duration_factor


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (None, 1.0),
        (0.5, 2.0),
        (1.0, 1.0),
        (2.0, 0.5),
    ],
)
def test_resolve_duration_factor_from_speed(speed, expected):
    assert _resolve_duration_factor(speed, None) == pytest.approx(expected)


@pytest.mark.parametrize(
    "speed",
    [0.0, 0.49, 2.01, float("-inf"), float("inf"), float("nan")],
)
def test_resolve_duration_factor_rejects_invalid_speed(speed):
    with pytest.raises(ValueError, match="speed must be between 0.5 and 2.0"):
        _resolve_duration_factor(speed, None)


@pytest.mark.parametrize("duration_factor", [0.5, 1.0, 2.0])
def test_resolve_duration_factor_accepts_explicit_value(duration_factor):
    assert _resolve_duration_factor(2.0, duration_factor) == pytest.approx(
        duration_factor
    )


@pytest.mark.parametrize(
    "duration_factor",
    [0.0, 0.49, 2.01, float("-inf"), float("inf"), float("nan")],
)
def test_resolve_duration_factor_rejects_invalid_explicit_value(duration_factor):
    with pytest.raises(ValueError, match="duration_factor must be between 0.5 and 2.0"):
        _resolve_duration_factor(1.0, duration_factor)


@pytest.mark.parametrize(
    ("speed", "duration_factor"),
    [
        (3.0, None),
        ("fast", None),
        pytest.param(10**400, None, id="huge-speed"),
        (1.0, 0.1),
        (1.0, "slow"),
        pytest.param(1.0, 10**400, id="huge-duration-factor"),
    ],
)
def test_resolve_duration_factor_raises_client_error(speed, duration_factor):
    # /v1/audio/speech returns 400 only for InvalidModelRequestError and
    # InvalidAudioInputError; a plain ValueError becomes a 500.
    with pytest.raises(InvalidModelRequestError):
        _resolve_duration_factor(speed, duration_factor)


def _model(is_v2_5: bool) -> Indextts2:
    model = Indextts2.__new__(Indextts2)
    model._is_v2_5 = is_v2_5
    model._model = SimpleNamespace()  # type: ignore[assignment]
    return model


@pytest.fixture
def stub_soundfile(monkeypatch):
    # speech() imports soundfile before validating the request; the checks
    # below must not need the audio runtime.
    monkeypatch.setitem(sys.modules, "soundfile", ModuleType("soundfile"))


@pytest.mark.usefixtures("stub_soundfile")
@pytest.mark.parametrize("is_v2_5", [False, True])
def test_speech_without_prompt_speech_is_invalid_audio_input(is_v2_5):
    with pytest.raises(InvalidAudioInputError, match="requires a reference audio"):
        _model(is_v2_5).speech("hello", voice="default")


@pytest.mark.usefixtures("stub_soundfile")
def test_speech_with_invalid_speed_is_invalid_request():
    with pytest.raises(InvalidModelRequestError, match="speed must be between"):
        _model(True).speech("hello", voice="default", speed=5.0, prompt_speech=b"x")


@pytest.mark.parametrize("stream", [False, True])
def test_indextts2_pcm_response_format_returns_raw_s16le(stream):
    import numpy as np

    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5], dtype=np.float32)
    model = _model(False)
    model._model = SimpleNamespace(infer=lambda **kwargs: (22050, samples))

    result = model.speech(
        "hello",
        voice="default",
        response_format="pcm",
        stream=stream,
        prompt_speech=b"RIFF",
    )
    output = b"".join(result) if stream else result

    assert np.frombuffer(output, dtype="<i2").tolist() == [
        0,
        16384,
        -16384,
        32767,
        -32768,
        32767,
        -32768,
    ]


@pytest.mark.parametrize("response_format", ["aac", "opus"])
def test_indextts2_stream_rejects_unsupported_output_before_streaming(
    response_format,
):
    import numpy as np

    model = _model(False)
    model._model = SimpleNamespace(
        infer=lambda **kwargs: (22050, np.zeros(2205, dtype=np.float32))
    )

    with pytest.raises(InvalidModelRequestError):
        model.speech(
            "hello",
            voice="default",
            response_format=response_format,
            stream=True,
            prompt_speech=b"RIFF",
        )


def test_indextts2_passes_generation_options(caplog):
    import numpy as np

    infer = Mock(return_value=(22050, np.zeros(10, dtype=np.int16)))
    model = _model(False)
    model._model = SimpleNamespace(infer=infer)  # type: ignore[assignment]
    options = {"temperature": 0.3, "num_beams": 1, "max_text_tokens_per_segment": 60}

    model.speech(
        "hello",
        voice="default",
        response_format="pcm",
        prompt_speech=b"RIFF",
        top_p=None,
        language="EN",
        **options,
    )

    passed = infer.call_args.kwargs
    assert {name: passed.get(name) for name in options} == options
    # Unset options keep their defaults, and unknown ones do not reach the model.
    assert not {"top_p", "language"} & passed.keys()
    assert "ignores these options: ['language']" in caplog.text
