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

import asyncio
import inspect
import io
import json
import pickle
import sys
import threading
import wave
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from ....core.exceptions import InvalidModelRequestError
from ..groovamusic import GroovaMusicModel

_LYRICS = "[intro]\n[verse]\n月光绕着屋檐走\n[chorus]\nThe tide rolls home\n[outro]"
_STYLE = "Soft folk, acoustic guitar and clarinet"
_PCM = b"\x05\x00\xfc\xff" * 16000


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "model_type": "groovamusic",
        "sampling_rate": 48000,
        "audio_channels": 2,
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
    for section in ("groova", "msvae"):
        (tmp_path / section).mkdir()
        for path in config[section].values():
            (tmp_path / path).touch()
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


@pytest.fixture
def producer(monkeypatch):
    pipeline = Mock()
    pipeline.return_value.generate.return_value = _PCM
    core = pipeline.return_value.model
    core.text_tokenizer.encode.return_value.ids = [42]
    core.lyrics_start_token = 10
    core.lyrics_end_token = 11
    core.DEFAULT_MAX_LEN = 2500
    codec = Mock()
    codec.encode.side_effect = lambda audio, normalize: audio
    codec.return_value.to_wav_bytes.return_value = b"official WAV"
    shutdown = Mock()
    monkeypatch.setitem(
        sys.modules, "groova", SimpleNamespace(GroovaMusic=pipeline, Msvae=codec)
    )
    monkeypatch.setitem(
        sys.modules,
        "groova.runtime",
        SimpleNamespace(sglang=SimpleNamespace(shutdown=shutdown)),
    )
    monkeypatch.setitem(
        sys.modules,
        "xinference.model.audio.groovamusic_runtime",
        SimpleNamespace(ensure_groova_runtime=Mock(), bind_sglang_attention=Mock()),
    )
    return pipeline, codec, shutdown


@pytest.fixture
def model(checkpoint, producer):
    instance = GroovaMusicModel(
        "music",
        str(checkpoint),
        SimpleNamespace(model_ability=["text2music"]),
        device="cuda:0",
    )
    instance = pickle.loads(pickle.dumps(instance))
    instance.load()
    try:
        yield instance
    finally:
        instance.stop()


@pytest.mark.asyncio
async def test_generate_whole_song(model, checkpoint, producer):
    pipeline, codec, _ = producer
    pipeline.assert_called_once_with(checkpoint, device="cuda:0", backend="native")
    assert model.model_ability == ["text2music"]
    assert await model.speech(_LYRICS, instruct=_STYLE, cot=True) == b"official WAV"
    pipeline.return_value.generate.assert_called_once_with(
        lyrics=_LYRICS, style_prompt=_STYLE, cot=True
    )
    pipeline.return_value.generate_stream.assert_not_called()
    codec.encode.assert_called_once_with(_PCM, normalize=True)
    codec.assert_called_once_with(_PCM)


@pytest.mark.asyncio
@pytest.mark.parametrize("cot", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
async def test_prompt_limit_before_generation(model, producer, cot, stream, wrapped):
    pipeline = producer[0].return_value
    core = pipeline.model
    actor_thread = threading.get_ident()
    # Four style tokens, two lyrics markers and one audio marker.
    capacity = 8192 - 2500 - 4 - 3 - (3002 if cot else 0)

    def validate(length, style, audio_budget):
        assert threading.get_ident() != actor_thread
        assert style == _STYLE and audio_budget == 2500
        if length + 4 + audio_budget > 8192:
            raise ValueError(
                "Prompt + score + audio generation exceeds combined max_length"
            )

    core._validate_audio_budget.side_effect = validate
    ids = [42] * capacity
    if wrapped:
        ids = [core.lyrics_start_token, *ids, core.lyrics_end_token]
    core.text_tokenizer.encode.return_value.ids = ids
    result = await model.speech(_LYRICS, instruct=_STYLE, stream=stream, cot=cot)
    if stream:
        await result.aclose()
    else:
        assert result == b"official WAV"

    pipeline.reset_mock()
    ids.insert(1, 42)
    with pytest.raises(InvalidModelRequestError, match="max_length"):
        await model.speech(_LYRICS, instruct=_STYLE, stream=stream, cot=cot)
    core.text_tokenizer.encode.assert_called_once_with(_LYRICS)
    pipeline.generate.assert_not_called()
    pipeline.generate_stream.assert_not_called()


@pytest.mark.asyncio
async def test_budget_check_preserves_internal_errors(model, producer):
    error = ValueError("style tokenizer failure")
    producer[0].return_value.model._validate_audio_budget.side_effect = error
    with pytest.raises(ValueError) as exc:
        await model.speech(_LYRICS, instruct=_STYLE, stream=True)
    assert exc.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["wav", "pcm", "flac", "mp3"])
async def test_stream_delivers_stereo_before_last_chunk(model, producer, fmt):
    if fmt != "pcm":
        av = pytest.importorskip("av")
    pipeline, codec, _ = producer
    reads = []

    def chunks():
        reads.append(1)
        yield _PCM, False
        reads.append(2)
        yield _PCM, True

    pipeline.return_value.generate_stream.return_value = chunks()
    output = await model.speech(
        _LYRICS, instruct=_STYLE, response_format=fmt, stream=True
    )
    first = await anext(output)
    assert first and reads == [1]
    data = first + b"".join([chunk async for chunk in output])
    assert reads == [1, 2]
    pipeline.return_value.generate_stream.assert_called_once_with(
        lyrics=_LYRICS, style_prompt=_STYLE, cot=False
    )
    pipeline.return_value.generate.assert_not_called()
    assert codec.encode.call_args_list == [call(_PCM, normalize=False)] * 2
    if fmt == "pcm":
        assert data == _PCM * 2
    elif fmt == "wav":
        assert data.count(b"RIFF") == 1
        with wave.open(io.BytesIO(data)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
                48000,
                2,
                2,
            )
            assert wav.readframes(32001) == _PCM * 2
    else:
        with av.open(io.BytesIO(data)) as container:
            audio = container.streams.audio[0]
            assert (audio.sample_rate, audio.channels) == (48000, 2)
            samples = sum(frame.samples for frame in container.decode(audio))
            assert 32000 <= samples <= 32000 + (2304 if fmt == "mp3" else 0)


@pytest.mark.asyncio
async def test_cancel_pending_read_before_next_song(model, producer):
    pipeline, _, _ = producer
    entered = threading.Event()
    release = threading.Event()
    events = []

    def chunks():
        try:
            events.append(threading.get_ident())
            entered.set()
            assert release.wait(5)
            yield _PCM, False
        finally:
            events.append(threading.get_ident())

    pipeline.return_value.generate_stream.return_value = chunks()
    stream = await model.speech(
        _LYRICS, instruct=_STYLE, response_format="pcm", stream=True
    )
    pending = asyncio.create_task(anext(stream))
    assert await asyncio.to_thread(entered.wait, 5)
    pending.cancel()
    second = asyncio.create_task(
        model.speech(_LYRICS, instruct=_STYLE, response_format="pcm")
    )
    await asyncio.sleep(0)
    pipeline.return_value.generate.assert_not_called()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert await second == _PCM
    assert len(events) == 2 and events[0] == events[1]


@pytest.mark.asyncio
async def test_stop_releases_sglang_and_paused_stream(checkpoint, producer):
    from ....core.model import ModelActor
    from ..engine import SGLangGroovaMusicAudioModel

    pipeline, _, shutdown = producer
    closed = threading.Event()

    def chunks():
        try:
            yield _PCM, False
        finally:
            closed.set()

    pipeline.return_value.generate_stream.return_value = chunks()
    spec = SimpleNamespace(to_description=lambda: {"model_type": "audio"})
    model = SGLangGroovaMusicAudioModel("music", str(checkpoint), spec)
    model.load()
    pipeline.assert_called_once_with(checkpoint, device="cuda", backend="sglang")
    actor = ModelActor("127.0.0.1:1", "127.0.0.1:2", model, "music-rep0")
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    stream = await inspect.unwrap(ModelActor.speech)(
        actor, _LYRICS, "", "pcm", stream=True, instruct=_STYLE
    )
    try:
        assert await anext(stream) == _PCM
        await actor.stop()
        assert closed.is_set()
        with pytest.raises(RuntimeError, match="stopped"):
            await anext(stream)
    finally:
        await stream.aclose()
        await actor.__pre_destroy__()
    shutdown.assert_called_once_with()


def test_failed_sglang_load_shuts_down_backend(checkpoint, producer):
    from ..engine import SGLangGroovaMusicAudioModel

    pipeline, _, shutdown = producer
    pipeline.side_effect = RuntimeError("KV pool allocation failed")
    model = SGLangGroovaMusicAudioModel("music", str(checkpoint), None)
    with pytest.raises(RuntimeError, match="KV pool"):
        model.load()
    model.stop()
    shutdown.assert_called_once_with()


def test_sglang_attention_context_is_local_to_each_lm(monkeypatch):
    from ..groovamusic_runtime import bind_sglang_attention

    active = []

    @contextmanager
    def context(ctx):
        active.append(ctx.attn_backend)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.forward_context",
        SimpleNamespace(ForwardContext=SimpleNamespace, forward_context=context),
    )

    def forward(fail=False):
        if fail:
            raise RuntimeError("capture failed")
        return active[-1]

    runtimes = [
        SimpleNamespace(
            forward_batch=SimpleNamespace(attn_backend=backend), forward=forward
        )
        for backend in ("base", "residual")
    ]
    bind_sglang_attention(
        SimpleNamespace(model=SimpleNamespace(_sglang_runtimes=runtimes))
    )
    assert [runtime.forward() for runtime in runtimes] == ["base", "residual"]
    with pytest.raises(RuntimeError, match="capture failed"):
        runtimes[0].forward(fail=True)
    assert active == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, RuntimeError("decoder failure")])
async def test_stream_failure_releases_cache(model, producer, failure):
    def chunks():
        yield _PCM, False
        if failure:
            raise failure

    producer[0].return_value.generate_stream.return_value = chunks()
    stream = await model.speech(
        _LYRICS, instruct=_STYLE, response_format="pcm", stream=True
    )
    assert await anext(stream) == _PCM
    with pytest.raises(
        RuntimeError, match="decoder failure" if failure else "final audio"
    ):
        await anext(stream)
    assert await model.speech(_LYRICS, instruct=_STYLE, response_format="pcm") == _PCM


@pytest.mark.parametrize(
    "path",
    [
        "config.json",
        "groova/config.json",
        "groova/tokenizer.json",
        "groova/tokenizer_config.json",
        "groova/model.safetensors",
        "msvae/model.safetensors",
        "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
    ],
)
def test_incomplete_checkpoint(checkpoint, producer, path):
    (checkpoint / path).unlink()
    with pytest.raises(FileNotFoundError, match=path):
        GroovaMusicModel("music", str(checkpoint), None).load()
    producer[0].assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        {"input": " "},
        {"instruct": ""},
        {"instruct": None},
        {"cot": 1},
        {"cot": "false"},
        {"stream": "true"},
        {"voice": "alloy"},
        {"speed": 1.5},
        {"response_format": "webm"},
        {"response_format": 1},
        {"prompt_speech": b"audio"},
    ],
)
async def test_bad_options_fail_before_generation(model, producer, invalid):
    options = {"input": _LYRICS, "instruct": _STYLE, "stream": True, **invalid}
    with pytest.raises(InvalidModelRequestError):
        await model.speech(**options)
    producer[0].return_value.generate.assert_not_called()
    producer[0].return_value.generate_stream.assert_not_called()
