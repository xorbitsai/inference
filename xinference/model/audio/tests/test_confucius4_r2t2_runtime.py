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
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ....thirdparty import confucius4_r2t2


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
