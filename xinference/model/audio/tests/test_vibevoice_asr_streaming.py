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

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ....core.exceptions import InvalidModelRequestError
from ....core.realtime.protocol import RealtimeError
from ....core.realtime.runtime import RealtimeRuntime
from ..realtime import PCM_FORMAT
from ..vibevoice_asr_streaming import VibeVoiceASRStreamingModel, _window_sizes

CONFIG = {
    "task": "audio.transcription",
    "input": {"audio": PCM_FORMAT},
    "parameters": {"hotwords": ["Microsoft", "小新"]},
}
PREPROCESSOR = {
    "target_sample_rate": 24000,
    "speech_tok_compress_ratio": 240,
    "chunk_frames": 3,
    "lookahead_frames": 1,
}


class FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.contexts = []
        self.windows = []

    def init_streaming_state(self, tokenizer, context_info):
        self.contexts.append(context_info)
        return {"index": 0}

    def encode_speech(self, samples):
        assert not torch.is_grad_enabled()
        assert samples.shape == (1, 960)
        self.windows.append(samples[0].numpy().copy())
        return samples

    def streaming_generate_step(self, *, audio_features, streaming_state, tokenizer):
        i = streaming_state["index"]
        return ["Speaker 0: Hi", " there", "\nSpeaker 1: 你好"][i], {"index": i + 1}


class FakeResampler:
    """Expand pairs of samples to triples, holding any odd sample until flush."""

    def __init__(self, source, target, channels, dtype):
        assert (source, target, channels, dtype) == (16000, 24000, 1, "float32")
        self.pending = np.empty(0, dtype=dtype)
        self.flushed = False

    def resample_chunk(self, samples, last):
        assert not self.flushed
        self.flushed = last
        x = np.concatenate((self.pending, samples))
        counts = np.resize([2, 1], len(x))
        n = len(x) if last else len(x) // 2 * 2
        self.pending = x[n:]
        return np.repeat(x[:n], counts[:n])


@pytest.fixture
async def runtime(tmp_path):
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    model = VibeVoiceASRStreamingModel("vv", str(tmp_path), SimpleNamespace())
    model.chunk_samples, model.window_samples = _window_sizes(str(tmp_path))
    model._model = FakeModel()
    model._tokenizer = object()
    model._resampler_factory = FakeResampler
    rt = RealtimeRuntime(model, "vv", "vv-0")
    try:
        yield rt
    finally:
        await rt.stop()


async def test_soxr_resampling_across_odd_byte_boundaries(runtime):
    soxr = pytest.importorskip("soxr")
    runtime.model._resampler_factory = soxr.ResampleStream
    session = runtime.model.create_realtime_session(CONFIG, runtime)
    data = np.random.default_rng(1).integers(-32768, 32768, size=1101, dtype="<i2")
    pcm = data.tobytes()
    for offset in range(0, len(pcm), 73):
        await session.receive_input(pcm[offset : offset + 73])
    await session.finish_input()
    expected = soxr.resample(data.astype(np.float32) / 32768.0, 16000, 24000)
    windows = runtime.model._model.windows
    assert len(windows) == 3
    actual = np.concatenate([w[:720] for w in windows])
    np.testing.assert_allclose(actual[: len(expected)], expected, atol=1e-6)
    assert not actual[len(expected) :].any()
    await session.close("completed")


async def test_incremental_windows_and_single_final(runtime):
    session = runtime.model.create_realtime_session(CONFIG, runtime)
    data = np.arange(1101, dtype="<i2")
    pcm = data.tobytes()
    await session.receive_input(pcm[:3])
    await session.receive_input(pcm[3:1300])
    outputs = session.iter_outputs()
    first = await anext(outputs)
    assert first["partial"] == "Speaker 0: Hi" and not first["is_final"]
    assert first["sentences"] == []
    await session.receive_input(pcm[1300:])
    await session.finish_input()
    final = await anext(outputs)
    assert final["is_final"] and final["partial"] == ""
    assert final["text"] == "Speaker 0: Hi there\nSpeaker 1: 你好"
    assert final["duration_ms"] == 68
    assert [(s["start"], s["end"]) for s in final["sentences"]] == [
        (0, 30),
        (30, 60),
        (60, 68),
    ]
    with pytest.raises(StopAsyncIteration):
        await anext(outputs)
    with pytest.raises(RealtimeError, match="ended"):
        await session.finish_input()
    model = runtime.model._model
    assert model.contexts == ["Microsoft,小新"]
    assert len(model.windows) == 3
    expected = np.repeat(data / 32768.0, np.resize([2, 1], len(data)))
    for i, window in enumerate(model.windows):
        np.testing.assert_array_equal(
            window, np.pad(expected, (0, 960))[i * 720 : i * 720 + 960]
        )
    assert session._resampler.flushed
    await session.close("completed")
    assert session._stream is None and not session._audio.size
    assert final["sentences"][0]["text"] == "Speaker 0: Hi"


async def test_cancel_and_reconnect(runtime):
    one = runtime.model.create_realtime_session(CONFIG, runtime)
    pcm = bytes(1280)
    await one.receive_input(pcm)
    assert one._stream is not None
    one.request_cancel()
    with pytest.raises(RealtimeError, match="ended"):
        await one.receive_input(pcm)
    with pytest.raises(RealtimeError, match="ended"):
        await one.finish_input()
    await one.close("cancelled")
    assert one._stream is None and one._resampler is None
    assert not one._audio.size
    two = runtime.model.create_realtime_session({**CONFIG, "parameters": {}}, runtime)
    await two.receive_input(pcm)
    await two.finish_input()
    assert runtime.model._model.contexts == ["Microsoft,小新", None]
    assert (await anext(two.iter_outputs()))["partial"] == "Speaker 0: Hi"
    await two.close("disconnected")


async def test_empty_and_invalid_pcm(runtime):
    with pytest.raises(RealtimeError, match="16 kHz"):
        runtime.model.create_realtime_session(
            {**CONFIG, "input": {"audio": {**PCM_FORMAT, "sample_rate": 24000}}},
            runtime,
        )
    with pytest.raises(RealtimeError, match="hotwords"):
        runtime.model.create_realtime_session(
            {**CONFIG, "parameters": {"hotwords": "invalid"}}, runtime
        )
    session = runtime.model.create_realtime_session(CONFIG, runtime)
    await session.finish_input()
    (result,) = [r async for r in session.iter_outputs()]
    assert result["is_final"] and result["text"] == ""
    other = runtime.model.create_realtime_session(CONFIG, runtime)
    await other.receive_input(b"\x12")
    with pytest.raises(RealtimeError, match="Incomplete"):
        await other.finish_input()
    assert not runtime.model._model.contexts


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_sample_rate", 16000),
        ("chunk_frames", 0),
        ("lookahead_frames", -1),
        ("speech_tok_compress_ratio", True),
        ("lookahead_frames", None),
    ],
)
def test_reject_invalid_checkpoint(tmp_path, field, value):
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps({**PREPROCESSOR, field: value})
    )
    with pytest.raises(ValueError):
        _window_sizes(str(tmp_path))


def test_load_requires_streaming_tokenizer_and_resampler(tmp_path, monkeypatch):
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    owner = VibeVoiceASRStreamingModel(
        "vv", str(tmp_path), SimpleNamespace(), device="cpu"
    )
    monkeypatch.setitem(sys.modules, "soxr", None)
    with pytest.raises(ImportError, match="soxr"):
        owner.load()
    monkeypatch.setitem(
        sys.modules, "soxr", SimpleNamespace(ResampleStream=FakeResampler)
    )
    tokenizer_cls, model = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "vibevoice", None)
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.vibevoice",
        SimpleNamespace(
            VibeVoiceASRTextTokenizerFast=tokenizer_cls,
            VibeVoiceASRForConditionalGeneration=model,
        ),
    )
    tokenizer = tokenizer_cls.from_pretrained.return_value
    tokenizer.text_chunk_end_id = None
    with pytest.raises(ValueError, match="text_chunk_end"):
        owner.load()
    model.from_pretrained.assert_not_called()
    assert not owner.get_realtime_capabilities()
    tokenizer.text_chunk_end_id = 42
    owner.load()
    tokenizer_cls.from_pretrained.assert_called_with(
        str(tmp_path), local_files_only=True
    )
    model.from_pretrained.assert_called_once_with(
        str(tmp_path),
        dtype=torch.float32,
        device_map=torch.device("cpu"),
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.from_pretrained.return_value.eval.assert_called_once_with()
    task = owner.get_realtime_capabilities()["tasks"]["audio.transcription"]
    assert task["partial_results"] and task["input_formats"] == [PCM_FORMAT]
    assert task["streaming_only"] is True


def test_streaming_only():
    model = VibeVoiceASRStreamingModel("vv", "/unused", SimpleNamespace())
    assert not model.get_realtime_capabilities()
    with pytest.raises(ValueError, match="not loaded"):
        model.create_realtime_session(CONFIG, None)
    with pytest.raises(InvalidModelRequestError, match="realtime"):
        model.transcriptions(b"")


def test_bundled_vibevoice_streaming_step(monkeypatch):
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "4.57.6":
        pytest.skip("Run with the VibeVoice model's pinned Transformers version")

    monkeypatch.setitem(sys.modules, "vibevoice", None)
    monkeypatch.setitem(sys.modules, "diffusers", None)
    from ....thirdparty.vibevoice import VibeVoiceASRForConditionalGeneration

    audio = dict(
        vae_dim=4, encoder_n_filters=4, encoder_ratios=[2], encoder_depths="1-1"
    )
    config = VibeVoiceASRForConditionalGeneration.config_class(
        acoustic_tokenizer_config=dict(audio, decoder_n_filters=4),
        semantic_tokenizer_config=audio,
        decoder_config=dict(
            model_type="qwen2",
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        ),
    )
    model = VibeVoiceASRForConditionalGeneration(config).eval()
    tokenizer = Mock(
        speech_start_id=1, speech_end_id=2, text_chunk_end_id=3, eos_token_id=4
    )
    tokenizer.encode.return_value = [5, 6]
    tokenizer.decode.return_value = "Speaker 0: Xinference"
    with torch.inference_mode():
        state = model.init_streaming_state(tokenizer, context_info="Xinference")
        assert "Xinference" in tokenizer.encode.call_args.args[0]
        length = state["past_key_values"].get_seq_length()
        features = model.encode_speech(torch.zeros(1, 32))
        text, state = model.streaming_generate_step(
            features, state, tokenizer, max_new_tokens=1
        )
        assert state["past_key_values"].get_seq_length() > length
        assert text == "Speaker 0: Xinference"
