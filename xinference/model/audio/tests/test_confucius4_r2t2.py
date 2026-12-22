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
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import pytest_asyncio

from ....core.realtime.protocol import RealtimeError
from ....core.realtime.runtime import RealtimeRuntime
from .. import confucius4_r2t2 as r2t2
from ..core import create_audio_model_instance, match_audio
from ..engine_family import AUDIO_ENGINES

STANDARD = "Confucius4-R2T2"
GGUF = f"{STANDARD}-GGUF"
CONFIG = {"input": {"audio": r2t2.PCM_FORMAT}, "task": "audio.transcription"}


def test_engines_and_download_sources(monkeypatch):
    assert list(AUDIO_ENGINES[STANDARD]) == ["vLLM"]
    assert list(AUDIO_ENGINES[GGUF]) == ["llama.cpp"]
    params = AUDIO_ENGINES[GGUF]["llama.cpp"][0]
    assert params["quantizations"] == ["f16", "Q8_0", "Q4_K_M"]
    assert params["multimodal_projectors"] == [
        f"mmproj-{STANDARD}-{precision}.gguf" for precision in ("f16", "Q8_0")
    ]
    for name, engine in [(STANDARD, "vLLM"), (GGUF, "llama.cpp")]:
        for hub, revision in [("huggingface", "main"), ("modelscope", "master")]:
            spec = match_audio(name, hub)
            assert spec.engine == engine
            assert spec.to_description()["model_ability"] == [
                "audio2text",
                "audio2text_streaming_only",
            ]
            assert spec.model_id == f"netease-youdao/{name}"
            assert spec.model_revision == revision
            packages = spec.virtualenv.packages
            assert f'qwen-asr==0.0.6 ; #engine# == "{engine}"' in packages
            assert not any(
                "confucius4-r2t2" in pkg.lower() or "://" in pkg for pkg in packages
            )
            assert any("vllm" in pkg.lower() for pkg in packages) == (engine == "vLLM")
        with pytest.raises(ValueError, match="requires"):
            create_audio_model_instance("uid", name, model_engine="transformers")
    assert match_audio(GGUF).quantization == "f16"
    with pytest.raises(ValueError, match="quantization"):
        match_audio(GGUF, quantization="Q5")
    monkeypatch.setattr(r2t2, "has_cuda_device", lambda: False)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        create_audio_model_instance("uid", STANDARD)
    model = create_audio_model_instance(
        "uid", STANDARD, model_path="/cache", _xinference_cache_only=True
    )
    assert isinstance(model, r2t2.VLLMR2T2AudioModel)


def test_load_vllm_and_stop(monkeypatch):
    factory = Mock()
    sdk = factory.LLM.return_value
    state = sdk.init_streaming_state.return_value
    state.chunk_size_samples = 5120
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.confucius4_r2t2.r2t2_asr",
        SimpleNamespace(R2T2ASRModel=factory),
    )
    model = r2t2.VLLMR2T2AudioModel(
        "uid",
        "/weights",
        match_audio(STANDARD),
        gpu_memory_utilization=0.2,
        chunk_size_ms=320,
    )
    assert not model.get_realtime_capabilities()
    model.load()
    factory.LLM.assert_called_once_with(
        model="/weights",
        max_new_tokens=4,
        gpu_memory_utilization=0.2,
        limit_mm_per_prompt={"audio": 1},
    )
    assert sdk.init_streaming_state.call_args.kwargs["chunk_size_sec"] == 0.32
    audio, warmup, budget = sdk.streaming_transcribe.call_args.args
    assert warmup is state and budget == 4
    assert audio.shape == (5120,) and not audio.any()
    sdk.finish_streaming_transcribe.assert_called_once_with(state, 4)
    assert model.get_realtime_capabilities()["tasks"]["audio.transcription"][
        "partial_results"
    ]
    model.stop()
    factory.LLM.return_value.model.llm_engine.shutdown.assert_called_once()
    assert not model.get_realtime_capabilities()


def test_llama_native_import_and_explicit_filenames(monkeypatch):
    factory = Mock()
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.confucius4_r2t2.llama",
        SimpleNamespace(R2T2LlamaASRModel=factory),
    )
    native = "qwen3asr_native"
    monkeypatch.setitem(sys.modules, native, None)
    kwargs = dict(
        model_gguf_name=f"{STANDARD}-Q4_K_M.gguf",
        mmproj_gguf_name=f"mmproj-{STANDARD}-f16.gguf",
        processor_path="/processor",
        use_gpu=False,
    )
    model = r2t2.LlamaR2T2AudioModel(
        "uid", "/gguf", match_audio(GGUF, quantization="Q4_K_M"), **kwargs
    )
    with pytest.raises(ImportError, match="Python ABI and CUDA"):
        model.load()
    monkeypatch.setitem(sys.modules, native, object())
    monkeypatch.setattr(r2t2, "_configure_mtmd_logging", Mock())
    model.load()
    factory.LlamaNative.assert_called_once_with(
        gguf_dir="/gguf", n_gpu_layers=0, **kwargs
    )


class Decoder:
    def __init__(self):
        self.states = []
        self.predictions = [
            ("hello wo|", "hello|"),
            ("hello wor", "hello"),
            ("hello wor", "hello"),
            ("hello world!", "hello world"),
        ]

    def init_streaming_state(self, **options):
        state = SimpleNamespace(
            options=options, chunks=[], budgets=[], finishes=0, sizes=[]
        )
        self.states.append(state)
        return state

    def streaming_transcribe(self, audio, state, max_tokens=None):
        assert audio.dtype == np.float32
        state.budgets.append(max_tokens)
        state.sizes.append(state.chunk_size_samples)
        state.chunks.append(audio)
        if len(audio) < state.chunk_size_samples:
            return ("", "")
        return self.predictions[len(state.chunks) - 1]

    def finish_streaming_transcribe(self, state, max_tokens=None):
        state.budgets.append(max_tokens)
        state.finishes += 1
        return "hello world!|"


@pytest_asyncio.fixture(params=[r2t2.VLLMR2T2AudioModel, r2t2.LlamaR2T2AudioModel])
async def adapter(request):
    native = request.param is r2t2.LlamaR2T2AudioModel
    model = request.param("uid", "/models", match_audio(GGUF if native else STANDARD))
    sdk = model._model = Decoder()
    runtime = RealtimeRuntime(model, "uid", "uid-rep0")
    sessions = []

    def create(**options):
        session = model.create_realtime_session(
            dict(CONFIG, parameters=options), runtime
        )
        sessions.append(session)
        return session

    try:
        yield create, sdk
    finally:
        for session in sessions:
            await session.close("test")
        await runtime.stop()


@pytest.mark.asyncio
async def test_stable_snapshots_and_unpadded_tail(adapter):
    create, sdk = adapter
    session = create(language="en", context="names", hotwords=["one", "two"])
    samples = np.arange(5120 + 3 * 2560 + 123, dtype="<i2") - 5000
    pcm = samples.tobytes()
    for start in range(0, len(pcm), 1777):
        await session.receive_input(pcm[start : start + 1777])
    await session.finish_input()
    outputs = [item async for item in session.iter_outputs()]
    (state,) = sdk.states
    assert state.sizes == [5120, 2560, 2560, 2560, 2560]
    assert state.budgets == [4, 2, 3, 4, 2, 4]
    assert state.finishes == 1
    assert state.options == dict(
        language="English",
        context="names\none, two",
        unfixed_chunk_num=0,
        unfixed_token_num=1,
        chunk_size_sec=0.16,
    )
    np.testing.assert_array_equal(
        np.concatenate(state.chunks), samples.astype(np.float32) / 32768
    )
    assert [o["partial"] for o in outputs] == [" wo", " wor", "!", ""]
    assert [o["is_final"] for o in outputs] == [False, False, False, True]
    assert [item["text"] for item in outputs[-1]["sentences"]] == [
        "hello",
        " world",
        "!",
    ]
    assert outputs[-1]["text"] == "hello world!"
    assert outputs[-1]["duration_ms"] == len(samples) // 16
    for prev, cur in zip(outputs, outputs[1:]):
        assert cur["sentences"][: len(prev["sentences"])] == prev["sentences"]
    with pytest.raises(RealtimeError, match="no longer"):
        await session.finish_input()


@pytest.mark.asyncio
async def test_isolated_streams_cancellation_and_exact_chunk(adapter):
    create, sdk = adapter
    first = create(language="zh", chunk_size_ms=80, unfixed_token_num=0)
    second = create(chunk_size_sec=2)
    await asyncio.gather(
        first.receive_input(b"\x01\x00" * 3840),
        second.receive_input(b"\x01\x00" * 34560),
    )
    first.request_cancel()
    await first.close("cancelled")
    assert first._state is None
    with pytest.raises(RealtimeError):
        await first.receive_input(b"x")
    await second.finish_input()
    states = {s.options["language"]: s for s in sdk.states}
    assert states["Chinese"].finishes == 0
    assert states["Chinese"].options["unfixed_token_num"] == 0
    assert states["Chinese"].budgets == [3]
    assert states[None].budgets == [27, 27]
    assert states[None].finishes == 1
    assert (await anext(second.iter_outputs()))["partial"] == " wo"


@pytest.mark.asyncio
async def test_no_retraction_and_window_reset(adapter, monkeypatch):
    monkeypatch.setattr(r2t2, "_WINDOW", 7680)
    create, sdk = adapter
    sdk.predictions[1] = ("oops", "oops")
    session = create()
    await session.receive_input(b"\x01\x00" * 15360)
    await session.finish_input()
    outputs = [item async for item in session.iter_outputs()]
    assert outputs[-1]["text"] == "hello world! hello world!"
    assert [s.finishes for s in sdk.states] == [1, 1]


@pytest.mark.asyncio
async def test_empty_silent_and_incomplete_audio(adapter):
    create, sdk = adapter
    for pcm in [b"", bytes(30000)]:
        stream = create()
        await stream.receive_input(pcm)
        await stream.finish_input()
        (result,) = [item async for item in stream.iter_outputs()]
        assert result["is_final"] and result["text"] == ""
        assert result["duration_ms"] == len(pcm) // 32
    assert not sdk.states
    stream = create()
    await stream.receive_input(b"x")
    with pytest.raises(RealtimeError, match="Incomplete PCM16"):
        await stream.finish_input()


@pytest.mark.parametrize(
    "params",
    [
        {"chunk_size_ms": 79},
        {"chunk_size_ms": 2001},
        {"chunk_size_ms": True},
        {"chunk_size_sec": float("nan")},
        {"chunk_size_sec": 0.4, "chunk_size_ms": 400},
        {"unfixed_token_num": True},
        {"unfixed_token_num": 2},
        {"hotwords": "name"},
        {"language": "bogus"},
        {"context": 1},
        {"temperature": 1},
    ],
)
def test_invalid_parameters(params):
    with pytest.raises(RealtimeError):
        r2t2._stream_options(params)


@pytest.mark.asyncio
async def test_committed_prefix_survives_conflicts_and_tail_normalization(adapter):
    create, sdk = adapter
    sdk.predictions = [
        ("Hi, Jo", "Hi,"),
        ("Hi", "Hi"),
        ("bad replacement", "bad replacement"),
        ("Hi. John", "Hi. Jo"),
    ]
    sdk.finish_streaming_transcribe = Mock(return_value="Hi. John!")
    session = create()
    await session.receive_input(b"\x01\x00" * 12801)
    await session.finish_input()
    results = [item async for item in session.iter_outputs()]
    assert all(o["sentences"][0]["text"] == "Hi," for o in results)
    assert all("replacement" not in o["partial"] for o in results)
    assert results[-1]["text"] == "Hi, John!"


@pytest.mark.asyncio
async def test_soft_window_waits_for_sentence_end_and_keeps_budget(
    adapter, monkeypatch
):
    monkeypatch.setattr(r2t2, "_SOFT_WINDOW", 5120)
    create, sdk = adapter
    sdk.predictions = [(t, t) for t in ("a", "ab", "abc", "abcd!")]
    sdk.finish_streaming_transcribe = Mock(return_value="abcd!")
    session = create()
    await session.receive_input(b"\x01\x00" * 25600)
    assert [state.budgets for state in sdk.states] == [[4, 2, 2, 2], [4, 2, 2, 2]]
    assert sdk.finish_streaming_transcribe.call_count == 2
    assert session.observations()["processed_samples"] == 25600


@pytest.mark.asyncio
async def test_cancelling_inflight_decode_fences_output(adapter):
    import threading

    entered, release = threading.Event(), threading.Event()
    create, sdk = adapter

    def block(audio, state, *args):
        entered.set()
        assert release.wait(5)
        return "cancelled", "cancelled"

    sdk.streaming_transcribe = block
    session = create()
    work = asyncio.create_task(session.receive_input(b"\x01\x00" * 5120))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        session.request_cancel()
    finally:
        release.set()
    await work
    assert session._outputs.empty()
    await session.close("cancelled")
    assert session._state is None and session._asr is None
