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

import io
import os
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest


def _auxiliary_models(**models: str) -> dict:
    root = os.environ.get("XINFERENCE_TEST_AUDIO_ASSETS")
    if not root:
        return {}
    paths = {key: str(Path(root) / name) for key, name in models.items()}
    return {"disable_update": True, **paths}


def test_restful_api_for_funasr(setup):
    endpoint, _ = setup
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_uid="SenseVoiceSmall",
        model_name="SenseVoiceSmall",
        model_type="audio",
        **_auxiliary_models(vad_model="fsmn-vad"),
    )
    model = client.get_model(model_uid)
    audio = Path(__file__).with_name("jfk.flac").read_bytes()

    response = model.transcriptions(audio)
    transcription = response["text"].lower()
    assert "my fellow americans" in transcription
    assert "your country" in transcription
    assert "do for you" in transcription

    # Test openai API
    import openai

    zh_cn_audio_path = os.path.join(
        os.path.dirname(__file__), "common_voice_zh-CN_38026095.mp3"
    )
    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    with open(zh_cn_audio_path, "rb") as f:
        completion = client.audio.transcriptions.create(model=model_uid, file=f)
        assert "列表" in completion.text
        assert "香港" in completion.text
        assert "航空" in completion.text


def test_verbose_for_funasr(setup):
    endpoint, _ = setup
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_uid="paraformer-zh-spk",
        model_name="paraformer-zh-spk",
        model_type="audio",
        **_auxiliary_models(
            vad_model="fsmn-vad", punc_model="ct-punc", spk_model="campplus"
        ),
    )
    model = client.get_model(model_uid)
    audio = Path(__file__).with_name("jfk.flac").read_bytes()

    response = model.transcriptions(audio, response_format="verbose_json")
    assert response["text"]
    assert len(response["segments"]) == 1

    assert response["text"]
    assert len(response["words"]) == 22

    zh_cn_audio_path = os.path.join(
        os.path.dirname(__file__), "common_voice_zh-CN_38026095.mp3"
    )

    # Test openai API
    import openai

    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    with open(zh_cn_audio_path, "rb") as f:
        completion = client.audio.transcriptions.create(
            model=model_uid,
            file=f,
            response_format="verbose_json",
        )
        assert len(completion.segments) == 1
        assert len(completion.words) > 0


def _new_funasr_model(generate_result=None):
    from types import SimpleNamespace

    from ..funasr import FunASRModel

    model = FunASRModel(
        model_uid="funasr-test",
        model_path="unused",
        model_spec=SimpleNamespace(default_transcription_config={}),
    )
    model._model = SimpleNamespace(generate=lambda **_: generate_result)
    return model


def _install_fake_funasr(monkeypatch):
    import sys
    from types import ModuleType

    funasr = ModuleType("funasr")
    utils = ModuleType("funasr.utils")
    postprocess = ModuleType("funasr.utils.postprocess_utils")
    postprocess.rich_transcription_postprocess = lambda text: text
    funasr.utils = utils
    utils.postprocess_utils = postprocess
    monkeypatch.setitem(sys.modules, "funasr", funasr)
    monkeypatch.setitem(sys.modules, "funasr.utils", utils)
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils", postprocess)


def test_funasr_converts_empty_timestamps():
    model = _new_funasr_model()

    response = model.convert_to_openai_format({"text": "", "timestamp": []})

    assert response == {
        "task": "transcribe",
        "text": "",
        "duration": 0,
        "words": [],
        "segments": [],
    }


def test_funasr_converts_missing_or_invalid_timestamps():
    model = _new_funasr_model()

    missing = model.convert_to_openai_format({"text": ""})
    invalid = model.convert_to_openai_format(
        {"text": "", "timestamp": [None, [], ["invalid", 1]]}
    )

    assert missing["words"] == []
    assert missing["segments"] == []
    assert invalid["words"] == []
    assert invalid["segments"] == []


def test_funasr_converts_timestamps_without_sentence_info():
    model = _new_funasr_model()
    input_data = {
        "text": "hello world",
        "timestamp": [[1000, 1500], [1500, 2500]],
    }
    expected = {
        "task": "transcribe",
        "text": "hello world",
        "duration": 1.5,
        "words": [
            {"start": 1.0, "end": 1.5},
            {"start": 1.5, "end": 2.5},
        ],
        "segments": [],
    }

    assert model.convert_to_openai_format(input_data) == expected
    assert (
        model.convert_to_openai_format({**input_data, "sentence_info": None})
        == expected
    )


@pytest.mark.parametrize(
    "result, words",
    [
        # Paraformer: the punctuation model removes the spaces between the words.
        ({"text": "用 python。", "raw_text": "用 python"}, ["用", "python"]),
        # SenseVoice with ``output_timestamp=True``.
        ({"text": "Hello world.", "words": ["Hello", "world"]}, ["Hello", "world"]),
        # A word cannot be matched to a time.
        ({"text": "a b c", "raw_text": "a b c"}, [None, None]),
        ({"text": "a b"}, [None, None]),
    ],
)
def test_funasr_returns_the_words(monkeypatch, result, words):
    _install_fake_funasr(monkeypatch)
    times = [[1000, 1500], [1500, 2500]]
    model = _new_funasr_model()
    generate = Mock(return_value=[{**result, "timestamp": times}])
    model._model.generate = generate

    response = model.transcriptions(b"audio", response_format="verbose_json")

    assert generate.call_args.kwargs["return_raw_text"] is True
    assert response["text"] == result["text"]
    assert [word.get("word") for word in response["words"]] == words
    assert [(word["start"], word["end"]) for word in response["words"]] == [
        (1.0, 1.5),
        (1.5, 2.5),
    ]


def test_funasr_converts_sentences_of_speaker_model():
    model = _new_funasr_model()

    response = model.convert_to_openai_format(
        {
            "text": "hello. world.",
            "timestamp": [[1000, 1500], [1500, 2500]],
            "sentence_info": [
                {"text": "hello.", "start": 1000, "end": 1500, "spk": 0},
                {"text": "world.", "start": 1500, "end": 2500, "spk": 1},
            ],
        }
    )

    assert response["segments"] == [
        {"id": 0, "start": 1.0, "end": 1.5, "text": "hello.", "speaker": 0},
        {"id": 1, "start": 1.5, "end": 2.5, "text": "world.", "speaker": 1},
    ]


def test_funasr_converts_sentences_without_speaker(monkeypatch):
    """``sentence_timestamp=True`` on a model without a speaker model, such as
    paraformer-zh, returns sentences that have no ``spk``."""
    _install_fake_funasr(monkeypatch)
    result = {
        "key": "audio",
        "text": "hello. world.",
        "timestamp": [[1000, 1500], [1500, 2500]],
        "sentence_info": [
            {"text": "hello.", "start": 1000, "end": 1500, "timestamp": [[1000, 1500]]},
            {"text": "world.", "start": 1500, "end": 2500, "timestamp": [[1500, 2500]]},
        ],
    }

    response = _new_funasr_model([result]).transcriptions(
        b"audio", response_format="verbose_json", sentence_timestamp=True
    )

    assert response["segments"] == [
        {"id": 0, "start": 1.0, "end": 1.5, "text": "hello."},
        {"id": 1, "start": 1.5, "end": 2.5, "text": "world."},
    ]
    assert len(response["words"]) == 2


@pytest.mark.parametrize("timing", [{}, {"timestamp": []}, {"timestamp": [None]}])
def test_funasr_keeps_vad_sentences_without_word_times(monkeypatch, timing):
    """SenseVoiceSmall can return VAD boundaries without token timestamps."""
    _install_fake_funasr(monkeypatch)
    monkeypatch.setattr(
        "xinference.model.audio.funasr.decode_audio", lambda audio, sr: range(4 * sr)
    )
    result = {
        **timing,
        "text": "hello world",
        "sentence_info": [
            {"start": 420, "end": 1460, "text": "hello", "timestamp": []},
            {"start": 2900, "end": 3720, "text": "world", "timestamp": []},
        ],
    }

    response = _new_funasr_model([result]).transcriptions(
        b"audio", response_format="verbose_json", sentence_timestamp=True
    )

    assert response["text"] == "hello world"
    assert response["duration"] == 4
    assert response["words"] == []
    assert response["segments"] == [
        {"id": 0, "start": 0.42, "end": 1.46, "text": "hello"},
        {"id": 1, "start": 2.9, "end": 3.72, "text": "world"},
    ]


def test_funasr_converts_vad_segment_sentences():
    """With ``spk_mode="vad_segment"`` FunASR 1.2.7 puts the text of a
    sentence under ``sentence`` and sets no ``text``."""
    model = _new_funasr_model()

    response = model.convert_to_openai_format(
        {
            "text": "hello world",
            "timestamp": [[1000, 1500], [1500, 2500]],
            "sentence_info": [
                {
                    "sentence": "hello world",
                    "start": 900,
                    "end": 2600,
                    "timestamp": [[1000, 1500], [1500, 2500]],
                    "spk": 0,
                }
            ],
        }
    )

    assert response["segments"] == [
        {"id": 0, "start": 0.9, "end": 2.6, "text": "hello world", "speaker": 0}
    ]


def test_funasr_rejects_empty_audio():
    import pytest

    from ....core.exceptions import InvalidAudioInputError

    with pytest.raises(InvalidAudioInputError, match="audio is empty"):
        _new_funasr_model().transcriptions(b"")


def test_funasr_returns_empty_json_for_no_speech(monkeypatch):
    _install_fake_funasr(monkeypatch)

    response = _new_funasr_model([]).transcriptions(b"audio")

    assert response == {"text": ""}


def test_funasr_returns_empty_verbose_json_for_no_speech(monkeypatch):
    _install_fake_funasr(monkeypatch)

    response = _new_funasr_model([]).transcriptions(
        b"audio", response_format="verbose_json"
    )

    assert response == {
        "task": "transcribe",
        "text": "",
        "duration": 0,
        "words": [],
        "segments": [],
    }


@pytest.mark.parametrize(
    "result",
    [
        [{"text": "hello", "timestamp": [[1000, 2500]]}],
        # SenseVoiceSmall returns no timestamps.
        [{"text": "hello"}],
        # There is no speech.
        [],
    ],
    ids=["timestamps", "no-timestamps", "silence"],
)
def test_funasr_verbose_json_reports_audio_duration(monkeypatch, result):
    def decode_audio(audio, sample_rate):
        # The real one needs FFmpeg, which also resamples the audio.
        with wave.open(io.BytesIO(audio), "rb") as wav:
            return [0.0] * (wav.getnframes() * sample_rate // wav.getframerate())

    _install_fake_funasr(monkeypatch)
    monkeypatch.setattr("xinference.model.audio.funasr.decode_audio", decode_audio)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(2 * 8000 * 4))

    response = _new_funasr_model(result).transcriptions(
        buffer.getvalue(), response_format="verbose_json"
    )

    assert response["duration"] == 4


def test_funasr_rejects_invalid_result(monkeypatch):
    import pytest

    _install_fake_funasr(monkeypatch)

    with pytest.raises(RuntimeError, match="returned invalid result"):
        _new_funasr_model(None).transcriptions(b"audio")


def test_funasr_rejects_unsupported_request_options(monkeypatch):
    import pytest

    from ....core.exceptions import InvalidModelRequestError

    _install_fake_funasr(monkeypatch)
    model = _new_funasr_model([{"text": "hello"}])

    with pytest.raises(InvalidModelRequestError, match="Unsupported response format"):
        model.transcriptions(b"audio", response_format="srt")
    with pytest.raises(InvalidModelRequestError, match="temperature"):
        model.transcriptions(b"audio", temperature=0.5)
    with pytest.raises(InvalidModelRequestError, match="timestamp_granularities"):
        model.transcriptions(
            b"audio",
            response_format="verbose_json",
            timestamp_granularities=["word"],
        )


def test_funasr_rejects_unsupported_options_before_importing_funasr(monkeypatch):
    import sys

    import pytest

    from ....core.exceptions import InvalidModelRequestError

    # A bad request is rejected without needing FunASR's post-processing.
    monkeypatch.setitem(sys.modules, "funasr", None)
    model = _new_funasr_model([{"text": "hello"}])

    with pytest.raises(InvalidModelRequestError, match="temperature"):
        model.transcriptions(b"audio", temperature=0.5)
