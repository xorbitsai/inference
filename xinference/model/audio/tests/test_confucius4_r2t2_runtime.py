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
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import AsyncIterator
from unittest.mock import Mock

import numpy as np
import pytest

from ....core.realtime.runtime import RealtimeRuntime
from ....thirdparty import confucius4_r2t2
from .. import confucius4_r2t2 as r2t2
from ..core import match_audio


class _QwenASR:
    def __init__(self, backend, model, processor, sampling_params=None, **kwargs):
        self.backend = backend
        self.model = model
        self.processor = processor
        self.sampling_params = sampling_params

    def _build_text_prompt(self, context, force_language):
        return context + (
            f"language {force_language}<asr_text>" if force_language else ""
        )


@pytest.fixture
def runtime(monkeypatch):
    # Restore both the import cache and the parent's module attributes so no
    # later test can reuse a decoder subclass built on the fake Qwen base.
    for name in ("r2t2_asr", "llama"):
        key = f"{confucius4_r2t2.__name__}.{name}"
        monkeypatch.setitem(sys.modules, key, None)
        del sys.modules[key]
        monkeypatch.setattr(confucius4_r2t2, name, None, raising=False)
    for name in ("vllm", "r2t2", "r2t2_llama", "qwen3asr_native"):
        monkeypatch.setitem(sys.modules, name, None)

    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=list, decode="".join))
    config = Mock()
    config.from_pretrained.return_value.thinker_config.audio_config.n_window = 50
    modules = {
        "qwen_asr.inference.qwen3_asr": SimpleNamespace(Qwen3ASRModel=_QwenASR),
        "qwen_asr.inference.utils": SimpleNamespace(
            SAMPLE_RATE=16000,
            _ASR_TEXT_TAG="<asr_text>",
            _LANG_PREFIX="language ",
            normalize_language_name=str.capitalize,
            validate_language=Mock(),
            parse_asr_output=lambda raw, user_language: (
                user_language or "Chinese",
                raw.split("<asr_text>")[-1],
            ),
        ),
        "qwen_asr.core.transformers_backend": SimpleNamespace(
            Qwen3ASRProcessor=SimpleNamespace(
                from_pretrained=Mock(return_value=processor)
            ),
            Qwen3ASRConfig=config,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    from ....thirdparty.confucius4_r2t2.llama import R2T2LlamaASRModel

    return R2T2LlamaASRModel


@pytest.mark.parametrize("unfixed", [0, 1])
def test_native_streaming_prefix_and_tail(
    runtime, unfixed, monkeypatch, tmp_path, capsys
):
    # Only make the extension available after importing the Python runtime.
    factory = Mock()
    monkeypatch.setitem(
        sys.modules, "qwen3asr_native", SimpleNamespace(Qwen3ASRNative=factory)
    )
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    for path in (model, projector):
        path.touch()
    asr = runtime.LlamaNative(
        processor_path=str(tmp_path),
        gguf_dir=str(tmp_path),
        model_gguf_name=model.name,
        mmproj_gguf_name=projector.name,
        use_gpu=False,
        n_gpu_layers=0,
        n_threads=3,
        n_ctx=512,
        n_batch=128,
    )
    factory.assert_called_once_with(str(model), str(projector), 512, 128, 3, False, 0)
    assert asr.processor.n_window == 50
    state = asr.init_streaming_state(
        context="private context",
        language="Chinese" if unfixed else None,
        unfixed_chunk_num=0,
        unfixed_token_num=unfixed,
        chunk_size_sec=0.08,
    )
    generate = factory.return_value.generate_once
    tag = "language Chinese<asr_text>"
    provisional = "错" if unfixed else ""
    generate.side_effect = [
        {"text": ("" if unfixed else tag) + "你" + provisional + "|"},
        {"text": "好" + provisional + "|"},
        {"text": "啊!|"},
    ]
    pcm = np.arange(2 * 1280 + 17, dtype=np.int16)
    assert asr.streaming_transcribe(pcm[:320], state, 1) == ("", "")
    generate.assert_not_called()
    assert asr.streaming_transcribe(pcm[320:1280], state, 4) == (
        "你" + provisional,
        "你",
    )
    assert asr.streaming_transcribe(pcm[1280:], state, 2) == (
        "你好" + provisional,
        "你好",
    )
    assert asr.finish_streaming_transcribe(state, 7) == "你好啊！"
    assert asr.finish_streaming_transcribe(state, 7) == "你好啊！"

    base = "private context" + tag
    assert generate.call_count == 3
    for call, samples, prefix, budget in zip(
        generate.call_args_list,
        [1280, 2560, len(pcm)],
        [state.prompt_raw, base + "你", base + "你好"],
        [4, 2, 7],
    ):
        audio, prompt, tokens = call.args
        assert (prompt, tokens) == (prefix, budget)
        np.testing.assert_array_equal(audio, pcm[:samples].astype(np.float32) / 32768)
    assert capsys.readouterr().out == ""


_ENGLISH_HEADER = ("language", " English", "<asr_text>")
_CANTONESE_HEADER = ("language", " Canton", "ese", "<asr_text>")


@pytest.fixture(
    params=[r2t2.VLLMR2T2AudioModel, r2t2.LlamaR2T2AudioModel],
    ids=["vLLM", "llama.cpp"],
)
def token_budget_adapter(request, runtime, monkeypatch, header: tuple[str, ...]):
    from ....thirdparty.confucius4_r2t2.llama import LlamaEngineAdapter
    from ....thirdparty.confucius4_r2t2.r2t2_asr import R2T2ASRModel

    calls: list[tuple[int, int]] = []

    def generate_once(
        audio: np.ndarray, prompt: str, max_tokens: int
    ) -> dict[str, str]:
        calls.append((len(audio), max_tokens))
        tokens = ("I",) if prompt.endswith("<asr_text>") else (*header, "I")
        return {"text": "".join(tokens[:max_tokens])}

    def generate(prompts, sampling_params, use_tqdm):
        (prompt,) = prompts
        audio = prompt["multi_modal_data"]["audio"][0]
        result = generate_once(audio, prompt["prompt"], sampling_params.max_tokens)
        return [SimpleNamespace(outputs=[SimpleNamespace(**result)])]

    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=list, decode="".join))
    model_class = request.param
    if model_class is r2t2.VLLMR2T2AudioModel:
        monkeypatch.setitem(
            sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace)
        )
        sdk = R2T2ASRModel("vllm", SimpleNamespace(generate=generate), processor)
        model_name = "Confucius4-R2T2"
    else:
        native = SimpleNamespace(generate_once=generate_once)
        sdk = runtime(LlamaEngineAdapter(native, 4), processor)
        model_name = "Confucius4-R2T2-GGUF"

    @asynccontextmanager
    async def create(parameters: dict) -> AsyncIterator[r2t2.R2T2Session]:
        model = model_class("uid", "/models", match_audio(model_name))
        model._model = sdk
        realtime = RealtimeRuntime(model, "uid", "uid-rep0")
        session = model.create_realtime_session(
            {
                "task": "audio.transcription",
                "input": {"audio": r2t2.PCM_FORMAT},
                "parameters": parameters,
            },
            realtime,
        )
        try:
            yield session
        finally:
            await session.close("test")
            await realtime.stop()

    return create, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_offset", [0, -1], ids=["exact", "tail"])
@pytest.mark.parametrize(
    "parameters, budget, header",
    [
        pytest.param(
            {"language": "auto", "chunk_size_ms": 80}, 7, _ENGLISH_HEADER, id="auto-80"
        ),
        pytest.param(
            {"language": "auto", "chunk_size_ms": 159},
            7,
            _ENGLISH_HEADER,
            id="auto-159",
        ),
        pytest.param(
            {"language": "en", "chunk_size_ms": 159},
            3,
            _ENGLISH_HEADER,
            id="english-159",
        ),
        pytest.param({}, 8, _CANTONESE_HEADER, id="default-auto"),
        pytest.param({"chunk_size_ms": 239}, 8, _CANTONESE_HEADER, id="auto-239"),
        pytest.param({"chunk_size_ms": 240}, 5, _CANTONESE_HEADER, id="auto-240"),
        pytest.param({"language": "en"}, 4, _ENGLISH_HEADER, id="default-english"),
    ],
)
async def test_first_chunk_transcript(
    token_budget_adapter, parameters, budget, sample_offset
):
    create, calls = token_budget_adapter
    chunk_ms = parameters.get("chunk_size_ms", 160)
    samples = 16 * (chunk_ms + 160) + sample_offset
    async with create(parameters) as session:
        await session.receive_input(b"\x01\x00" * samples)
        assert len(calls) == int(sample_offset == 0)
        await session.finish_input()
        outputs = [item async for item in session.iter_outputs()]

    assert outputs[-1]["is_final"]
    assert outputs[-1]["text"] == "I"
    assert calls == [(samples, budget)]


@pytest.mark.asyncio
@pytest.mark.parametrize("header", [_ENGLISH_HEADER])
async def test_short_auto_chunk_keeps_adaptive_budget(token_budget_adapter):
    create, calls = token_budget_adapter
    async with create({"chunk_size_ms": 80}) as session:
        await session.receive_input(b"\x01\x00" * (3840 + 1280))

    assert calls[1:] == [(5120, 4)]
