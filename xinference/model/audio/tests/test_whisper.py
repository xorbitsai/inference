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

import asyncio
import io
import json
import os.path
import sys
import tempfile
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def _wav_upload(frame_count):
    # Use real PCM WAV data, including a nonzero sample pattern, so the
    # decoder can verify that the entire upload was written to disk.
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * frame_count)
    return buffer.getvalue()


@pytest.fixture(params=[False, True], ids=["mlx_whisper", "lightning"])
def mlx_whisper_decoder(monkeypatch, request):
    from ..whisper_mlx import WhisperMLXModel

    paths = []
    uploads = []

    def decode(filename, **kwargs):
        path = Path(filename)
        paths.append(path)
        data = path.read_bytes()
        uploads.append(data)
        with wave.open(io.BytesIO(data), "rb") as wav:
            assert wav.getframerate() == 16000
            assert wav.getsampwidth() == 2
            assert wav.readframes(wav.getnframes()) == b"\x01\x02" * wav.getnframes()
        return {
            "text": "hello",
            "language": "en",
            "segments": [{"start": 0.0, "end": 0.1, "text": "hello"}],
        }

    decoder = Mock(side_effect=decode)
    if request.param:
        lightning = SimpleNamespace(transcribe_audio=decoder)
        monkeypatch.setitem(sys.modules, "lightning_whisper_mlx.transcribe", lightning)
    else:
        monkeypatch.setitem(
            sys.modules, "mlx_whisper", SimpleNamespace(transcribe=decoder)
        )

    def decode_audio(audio, sample_rate):
        # The real one needs FFmpeg.
        with wave.open(io.BytesIO(audio), "rb") as wav:
            assert wav.getframerate() == sample_rate
            return np.zeros(wav.getnframes(), dtype=np.float32)

    monkeypatch.setattr("xinference.model.audio.whisper_mlx.decode_audio", decode_audio)

    model = WhisperMLXModel(
        "test", "/unused", SimpleNamespace(multilingual=True), batch_size=3
    )
    model._use_lighting = request.param
    # Exercise the normal entry point without creating a Metal stream.
    model._run_on_mlx_thread = lambda fn, *args, **kwargs: fn(*args, **kwargs)
    return SimpleNamespace(
        model=model,
        decoder=decoder,
        uploads=uploads,
        paths=paths,
        lightning=request.param,
    )


@pytest.mark.parametrize(
    "method,task",
    [
        ("transcriptions", "transcribe"),
        ("translations", "translate"),
    ],
)
@pytest.mark.parametrize("frame_count", [1600, 16000], ids=["short", "long"])
@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
def test_mlx_whisper_decodes_complete_upload(
    mlx_whisper_decoder, method, task, frame_count, response_format
):
    state = mlx_whisper_decoder
    audio = _wav_upload(frame_count)
    result = getattr(state.model, method)(
        audio,
        response_format=response_format,
        language="en",
        prompt="hello",
        temperature=0.2,
    )
    assert state.uploads == [audio]
    assert result["text"] == "hello"
    if response_format == "verbose_json":
        assert result["task"] == task
        assert result["language"] == "en"
        assert result["segments"][0]["end"] == 0.1
        assert result["duration"] == frame_count / 16000
    else:
        assert result == {"text": "hello"}
    expected = {
        "path_or_hf_repo": "/unused",
        "language": "en",
        "temperature": 0.2,
        "initial_prompt": "hello",
        "task": task,
    }
    if state.lightning:
        expected["batch_size"] = 3
    state.decoder.assert_called_once_with(str(state.paths[0]), **expected)
    assert not state.paths[0].exists()


def test_mlx_whisper_word_timestamps(mlx_whisper_decoder):
    state = mlx_whisper_decoder
    # Word times are NumPy floats, except where the decoder cuts a word that
    # runs into a pause back to its segment boundary, which is a plain float.
    words = [
        {"word": " hello", "start": np.float64(0.0), "end": np.float64(0.4)},
        {"word": " world", "start": np.float64(0.4), "end": 1.2},
        {"word": " again", "start": 2.0, "end": np.float64(2.5)},
    ]
    state.decoder.side_effect = None
    state.decoder.return_value = {
        "text": " hello world again",
        "language": "en",
        "segments": [{"words": words[:2]}, {"words": words[2:]}],
    }
    result = state.model.transcriptions(
        _wav_upload(48000),
        response_format="verbose_json",
        timestamp_granularities=["word"],
    )
    assert result["words"] == words
    # The audio goes on after the last word.
    assert result["duration"] == 3
    for word in result["words"]:
        assert type(word["start"]) is type(word["end"]) is float


def test_mlx_whisper_cleans_upload_on_decoder_failure(mlx_whisper_decoder):
    state = mlx_whisper_decoder
    audio = _wav_upload(1600)

    def fail(filename, **kwargs):
        path = Path(filename)
        state.paths.append(path)
        assert path.read_bytes() == audio
        raise RuntimeError("decoder failed")

    state.decoder.side_effect = fail
    with pytest.raises(RuntimeError, match="decoder failed"):
        state.model.transcriptions(audio)
    assert len(state.paths) == 1
    assert not state.paths[0].exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["transcriptions", "translations"])
async def test_mlx_whisper_short_upload_through_audio_api(
    mlx_whisper_decoder, monkeypatch, method
):
    from unittest.mock import AsyncMock

    import httpx
    from fastapi import FastAPI

    from ....api import restful_api

    state = mlx_whisper_decoder
    api = object.__new__(restful_api.RESTfulAPI)
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api._get_supervisor_ref = AsyncMock()
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, exc: exc)

    async def infer(**kwargs):
        return json.dumps(getattr(state.model, method)(**kwargs))

    actor = SimpleNamespace(uid="whisper", **{method: AsyncMock(side_effect=infer)})
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=actor))
    app = FastAPI()
    path = f"/v1/audio/{method}"
    app.add_api_route(path, getattr(api, f"create_{method}"), methods=["POST"])
    audio = _wav_upload(1600)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            path, data={"model": "whisper"}, files={"file": ("short.wav", audio)}
        )
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "hello"}
    assert state.uploads == [audio]
    api._report_error_event.assert_not_awaited()
    assert not state.paths[0].exists()


@pytest.mark.parametrize(
    "launch_kwargs", [{}, {"max_new_tokens": None}, {"max_new_tokens": 440}]
)
@pytest.mark.parametrize(
    "response_format, granularities, timestamps",
    [
        ("json", None, None),
        ("verbose_json", ["segment"], True),
        ("verbose_json", ["word"], "word"),
    ],
)
def test_whisper_generation_kwargs(
    launch_kwargs, response_format, granularities, timestamps
):
    from ..whisper import WhisperModel

    model = WhisperModel(
        "test", "/unused", SimpleNamespace(multilingual=True), **launch_kwargs
    )
    chunk = {"text": "hello", "timestamp": (0, 1)}
    model._model = Mock(
        return_value={"text": "hello", "chunks": [chunk]},
        feature_extractor=SimpleNamespace(sampling_rate=16000),
    )
    # The upload is decoded to report its duration.
    samples = [0.0] * 16000
    model._decode_audio = Mock(return_value=samples)
    for method, task in [
        (model.transcriptions, "transcribe"),
        (model.translations, "translate"),
    ]:
        result = method(
            b"audio",
            language="en",
            response_format=response_format,
            timestamp_granularities=granularities,
        )
        expected = {"task": task, "language": "en"}
        if task == "transcribe" and launch_kwargs.get("max_new_tokens") is not None:
            expected["max_new_tokens"] = launch_kwargs["max_new_tokens"]
        pipeline_kwargs = {"generate_kwargs": expected}
        if timestamps is not None:
            pipeline_kwargs["return_timestamps"] = timestamps
        audio = b"audio" if timestamps is None else samples
        model._model.assert_called_with(audio, **pipeline_kwargs)
        assert result["text"] == "hello"
        if timestamps is not None:
            assert result["words" if timestamps == "word" else "segments"]


@pytest.mark.parametrize("method", ["transcriptions", "translations"])
@pytest.mark.parametrize(
    "response_format, granularities",
    [("srt", None), ("verbose_json", ["word", "segment"])],
)
def test_invalid_whisper_options_do_not_reach_mlx(
    method, response_format, granularities
):
    from ....core.exceptions import InvalidModelRequestError
    from ..whisper_mlx import WhisperMLXModel

    model = WhisperMLXModel("whisper", "/unused", SimpleNamespace(multilingual=True))
    model._run_on_mlx_thread = Mock()
    with pytest.raises(InvalidModelRequestError, match="Unsupported"):
        getattr(model, method)(
            b"audio",
            response_format=response_format,
            timestamp_granularities=granularities,
        )
    model._run_on_mlx_thread.assert_not_called()


@pytest.mark.parametrize("batched", [False, True], ids=["sync", "batched"])
@pytest.mark.parametrize(
    "multilingual, language, expected",
    [
        (False, None, {}),
        (False, "", {}),
        (False, "en", {}),
        (False, "English", {}),
        (False, "<|EN|>", {}),
        (False, "zh", None),
        (True, "zh", {"task": "transcribe", "language": "zh"}),
    ],
)
def test_whisper_transcription_language(batched, multilingual, language, expected):
    from ....core.exceptions import InvalidModelRequestError
    from ..whisper import WhisperModel

    spec = SimpleNamespace(model_name="custom-whisper", multilingual=not multilingual)
    model = WhisperModel("test", "/unused", spec)
    generate = Mock(return_value={"text": "hello"})

    def pipeline(audio, generate_kwargs):
        return generate(audio, **generate_kwargs)

    # ASR task-specific params can override the underlying model's generation config.
    backend = SimpleNamespace(
        generation_config=SimpleNamespace(is_multilingual=not multilingual)
    )
    model._model = Mock(
        wraps=pipeline,
        model=backend,
        generation_config=SimpleNamespace(is_multilingual=multilingual),
    )

    def transcribe():
        if batched:
            return asyncio.run(model.async_transcriptions(b"audio", language=language))
        return model.transcriptions(b"audio", language=language)

    if expected is None:
        with pytest.raises(InvalidModelRequestError, match="only supports English"):
            transcribe()
        generate.assert_not_called()
    else:
        assert transcribe() == {"text": "hello"}
        generate.assert_called_once_with(b"audio", **expected)


def _multilingual_whisper(generate, lang_to_id=None):
    from ..whisper import WhisperModel

    model = WhisperModel("test", "/unused", SimpleNamespace(multilingual=True))
    generation_config = SimpleNamespace(is_multilingual=True)
    if lang_to_id is not None:
        generation_config.lang_to_id = lang_to_id

    def pipeline(audio, generate_kwargs):
        return generate(audio, **generate_kwargs)

    model._model = Mock(wraps=pipeline, generation_config=generation_config)
    return model


@pytest.mark.parametrize("batched", [False, True], ids=["sync", "batched"])
@pytest.mark.parametrize("task", ["transcriptions", "translations"])
@pytest.mark.parametrize(
    "language, expected",
    [
        ("", None),
        ("  ", None),
        ("Chinese", "Chinese"),
        ("zh", "zh"),
        ("<|zh|>", "<|zh|>"),
        ("<|ZH|>", "<|ZH|>"),
        ("xx", "error"),
        ("zh-CN", "error"),
        ("<|chinese|>", "error"),
        ("<|english|>", "error"),
    ],
)
def test_whisper_multilingual_language_checked(batched, task, language, expected):
    from ....core.exceptions import InvalidModelRequestError

    generate = Mock(return_value={"text": "hello"})
    model = _multilingual_whisper(generate)

    def call():
        if batched:
            method = getattr(model, f"async_{task}")
            return asyncio.run(method(b"audio", language=language))
        return getattr(model, task)(b"audio", language=language)

    if expected == "error":
        with pytest.raises(InvalidModelRequestError, match="Unsupported Whisper"):
            call()
        generate.assert_not_called()
        return
    assert call() == {"text": "hello"}
    generate_kwargs = generate.call_args.kwargs
    assert generate_kwargs.get("language") == expected


@pytest.mark.parametrize(
    "language, accepted",
    [
        ("Chinese", True),
        ("zh", True),
        ("<|zh|>", True),
        ("<|ZH|>", True),
        ("English", True),
        ("<|chinese|>", False),
        ("German", False),
        ("de", False),
        ("<|de|>", False),
    ],
)
def test_whisper_language_checked_against_checkpoint(language, accepted):
    from ....core.exceptions import InvalidModelRequestError

    generate = Mock(return_value={"text": "hello"})
    model = _multilingual_whisper(generate, lang_to_id={"<|en|>": 1, "<|zh|>": 2})

    if not accepted:
        with pytest.raises(InvalidModelRequestError, match="Unsupported Whisper"):
            model.transcriptions(b"audio", language=language)
        generate.assert_not_called()
        return
    assert model.transcriptions(b"audio", language=language) == {"text": "hello"}
    assert generate.call_args.kwargs["language"] == language


def _language_model(monkeypatch, detected):
    import numpy as np
    import torch

    from ..whisper import WhisperModel

    class Extractor:
        sampling_rate = 16000

        def __call__(self, audio, **kwargs):
            return SimpleNamespace(input_features=torch.tensor(audio))

    def pipeline(audio, **kwargs):
        result = {"text": "x", "chunks": [{"text": "x", "timestamp": (0, 1)}]}
        return [result] * len(audio) if isinstance(audio, list) else result

    backend = SimpleNamespace(
        generation_config=SimpleNamespace(
            is_multilingual=True,
            lang_to_id={"<|en|>": 3, "<|zh|>": 4, "<|de|>": 5},
        ),
        device="cpu",
        dtype=torch.float32,
        detect_language=Mock(side_effect=detected),
    )
    spec = SimpleNamespace(model_name="whisper", multilingual=True)
    model = WhisperModel("test", "/unused", spec)
    model._model = Mock(
        wraps=pipeline,
        model=backend,
        generation_config=backend.generation_config,
        feature_extractor=Extractor(),
    )
    decode = Mock(return_value=np.zeros(16, dtype="float32"))
    monkeypatch.setattr(model, "_decode_audio", decode)
    return model


@pytest.mark.parametrize("batched", [False, True], ids=["sync", "batched"])
@pytest.mark.parametrize("granularity", ["segment", "word"])
@pytest.mark.parametrize(
    "method, language, expected",
    [
        ("transcriptions", None, "chinese"),
        ("transcriptions", "de", "de"),
        ("translations", None, "english"),
    ],
)
def test_whisper_verbose_json_reports_detected_language(
    monkeypatch, batched, granularity, method, language, expected
):
    import torch

    model = _language_model(monkeypatch, [torch.tensor([4])])
    kwargs = dict(
        language=language,
        response_format="verbose_json",
        timestamp_granularities=[granularity],
    )
    if batched:
        result = asyncio.run(getattr(model, "async_" + method)(b"audio", **kwargs))
    else:
        result = getattr(model, method)(b"audio", **kwargs)
    assert result["language"] == expected
    # The upload is decoded once, and the language only detected when needed.
    assert model._decode_audio.call_count == 1
    assert model._model.model.detect_language.call_count == (expected == "chinese")
    assert not isinstance(model._model.call_args.args[0], bytes)


@pytest.mark.parametrize("batched", [False, True], ids=["sync", "batched"])
@pytest.mark.parametrize("granularity", ["segment", "word"])
@pytest.mark.parametrize(
    "timestamps, ends",
    [
        ([(0, 1), (1, 2)], [1, 2]),
        # The audio stops in mid-speech.
        ([(0, 1), (1, None)], [1, 2.5]),
        # There is no speech.
        ([], []),
    ],
    ids=["trailing-silence", "cut-off", "silence"],
)
def test_whisper_verbose_json_reports_audio_duration(
    monkeypatch, batched, granularity, timestamps, ends
):
    import numpy as np

    model = _language_model(monkeypatch, [])
    model._decode_audio.return_value = np.zeros(40000, dtype="float32")
    model._model.side_effect = lambda audio, **kwargs: {
        "text": "x" * len(timestamps),
        "chunks": [{"text": "x", "timestamp": t} for t in timestamps],
    }
    transcribe = model.async_transcriptions if batched else model.transcriptions
    result = transcribe(
        b"audio",
        language="en",
        response_format="verbose_json",
        timestamp_granularities=[granularity],
    )
    if batched:
        result = asyncio.run(result)
    assert result["duration"] == 2.5
    assert [item["end"] for item in result[granularity + "s"]] == ends


def test_whisper_verbose_json_reports_preset_language(monkeypatch):
    model = _language_model(monkeypatch, [])
    model._model.model.generation_config.language = "<|zh|>"
    result = model.transcriptions(b"audio", response_format="verbose_json")
    assert result["language"] == "chinese"
    model._model.model.detect_language.assert_not_called()


def test_whisper_language_detection_failure_keeps_batch_results(monkeypatch):
    import torch

    model = _language_model(
        monkeypatch, [torch.tensor([4]), RuntimeError("failed"), torch.tensor([4])]
    )

    async def transcribe():
        return await asyncio.gather(
            *[
                model.async_transcriptions(b"audio", response_format="verbose_json")
                for _ in range(3)
            ]
        )

    results = asyncio.run(transcribe())
    assert model._model.call_count == 1
    assert [result["text"] for result in results] == ["x"] * 3
    assert [r["language"] for r in results] == ["chinese", "english", "chinese"]


@pytest.mark.parametrize(
    "checkpoint_limit, eos_after, english_only",
    [
        (None, None, False),
        (24, None, False),
        (None, 0, False),
        (None, 5, False),
        pytest.param(24, None, True, id="english-only"),
    ],
)
def test_whisper_uses_checkpoint_generation_budget(
    checkpoint_limit, eos_after, english_only
):
    import torch
    import transformers

    from ..whisper import WhisperModel

    # Tiny local model: the configured maximum includes the decoder prefix.
    config = transformers.WhisperConfig(
        vocab_size=8,
        d_model=4,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=1,
        decoder_attention_heads=1,
        encoder_ffn_dim=8,
        decoder_ffn_dim=8,
        max_source_positions=2,
        max_target_positions=160,
        pad_token_id=0,
        bos_token_id=1,
        decoder_start_token_id=1,
        eos_token_id=3,
        begin_suppress_tokens=[],
    )
    backend = transformers.WhisperForConditionalGeneration(config).eval()
    backend.generation_config.task_to_id = {"transcribe": 2}
    backend.generation_config.max_new_tokens = checkpoint_limit
    backend.generation_config.max_length = config.max_target_positions
    if english_only:
        backend.generation_config.is_multilingual = False

    class Continuation(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores.fill_(-float("inf"))
            at_eos = eos_after is not None and input_ids.shape[-1] >= eos_after + 2
            scores[:, 3 if at_eos else 4] = 0
            return scores

    def pipeline(audio, generate_kwargs):
        tokens = backend.generate(
            torch.zeros(1, config.num_mel_bins, 4),
            logits_processor=[Continuation()],
            **generate_kwargs,
        )
        return {"text": "a" * (tokens == 4).sum().item()}

    model = WhisperModel("test", "/unused", SimpleNamespace())
    model._model = Mock(wraps=pipeline, model=backend)
    result = model.transcriptions(b"audio")
    assert len(result["text"]) == (
        eos_after if eos_after is not None else checkpoint_limit or 158
    )
    assert backend.generation_config.max_new_tokens == checkpoint_limit


def test_restful_api_for_whisper(setup):
    endpoint, _ = setup
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_uid="whisper-1",
        model_name="whisper-small",
        model_type="audio",
    )
    model = client.get_model(model_uid)
    audio_path = os.path.join(os.path.dirname(__file__), "jfk.flac")
    with open(audio_path, "rb") as f:
        audio = f.read()

    response = model.transcriptions(audio)
    transcription = response["text"].lower()
    assert "my fellow americans" in transcription
    assert "your country" in transcription
    assert "do for you" in transcription

    # Translation requires large-v3 model.
    zh_cn_audio_path = os.path.join(
        os.path.dirname(__file__), "common_voice_zh-CN_38026095.mp3"
    )
    with open(zh_cn_audio_path, "rb") as f:
        zh_cn_audio = f.read()
    response = model.translations(zh_cn_audio)
    translation = response["text"].lower()
    assert "airlines" in translation
    assert "hong kong" in translation

    # If model multilingual is False, it can't be used for translations.
    model_uid2 = client.launch_model(
        model_uid="whisper-2",
        model_name="whisper-tiny.en",
        model_type="audio",
        n_gpu=None,
    )
    model2 = client.get_model(model_uid2)
    with pytest.raises(RuntimeError, match="translations"):
        model2.translations(zh_cn_audio)
    assert model2.transcriptions(audio)["text"].strip()

    # Test openai API
    import openai

    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    with open(zh_cn_audio_path, "rb") as f:
        completion = client.audio.transcriptions.create(model=model_uid, file=f)
        assert "列表" in completion.text
        assert "香港" in completion.text
        assert "航空" in completion.text

        completion = client.audio.translations.create(model=model_uid, file=f)
        translation = completion.text.lower()
        assert "airlines" in translation
        assert "hong kong" in translation


def test_transcriptions_for_whisper(setup):
    endpoint, _ = setup
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_uid="whisper-1",
        model_name="whisper-small",
        model_type="audio",
    )
    model = client.get_model(model_uid)
    audio_path = os.path.join(os.path.dirname(__file__), "jfk.flac")
    with open(audio_path, "rb") as f:
        audio = f.read()

    response = model.transcriptions(audio, response_format="verbose_json")
    assert response["text"]
    assert len(response["segments"]) == 1

    seek_set = set()
    for s in response["segments"]:
        if s["seek"] in seek_set:
            assert False, "incorrect seek"
        seek_set.add(s["seek"])

    response = model.transcriptions(
        audio, response_format="verbose_json", timestamp_granularities=["word"]
    )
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
            timestamp_granularities=["segment"],
        )
        assert len(completion.segments) == 1

        completion = client.audio.transcriptions.create(
            model=model_uid,
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["word"],
        )
        # Sometimes it splits the whole sentence into one word.
        assert len(completion.words) > 0


def test_register_custom_audio():
    from ..custom import (
        CustomAudioModelFamilyV2,
        get_user_defined_audios,
        register_audio,
        unregister_audio,
    )

    # correct
    family_a = CustomAudioModelFamilyV2(
        model_family="my-whisper",
        model_name=f"custom_test_a-{uuid.uuid4().hex[:8]}",
        model_id="test/custom_test_a",
        multilingual=True,
        model_ability=["audio2text"],
    )

    register_audio(family_a, False)
    assert family_a in get_user_defined_audios()

    # name conflict
    family_b = CustomAudioModelFamilyV2(
        model_family="my-whisper",
        model_name=f"custom_test_b-{uuid.uuid4().hex[:8]}",
        model_id="test/custom_test_b",
        multilingual=True,
        model_ability=["audio2text"],
    )
    register_audio(family_b, False)
    assert family_b in get_user_defined_audios()
    with pytest.raises(ValueError):
        register_audio(family_b, False)

    # unregister
    unregister_audio(family_a.model_name)
    assert family_a not in get_user_defined_audios()
    unregister_audio(family_b.model_name)
    assert family_b not in get_user_defined_audios()


def test_persistent_custom_audio():
    from ....constants import XINFERENCE_MODEL_DIR
    from ..custom import (
        CustomAudioModelFamilyV2,
        get_user_defined_audios,
        register_audio,
        unregister_audio,
    )

    temp_dir = tempfile.mkdtemp()

    # correct
    family = CustomAudioModelFamilyV2(
        model_family="my-whisper",
        model_name=f"custom_test_a-{uuid.uuid4().hex[:8]}",
        model_id="test/custom_test_a",
        multilingual=True,
        model_uri=os.path.abspath(temp_dir),
        model_ability=["audio2text"],
    )

    register_audio(family, True)
    assert family in get_user_defined_audios()
    assert f"{family.model_name}.json" in os.listdir(
        os.path.join(XINFERENCE_MODEL_DIR, "v2", "audio")
    )

    unregister_audio(family.model_name)
    assert f"{family.model_name}.json" not in os.listdir(
        os.path.join(XINFERENCE_MODEL_DIR, "v2", "audio")
    )
