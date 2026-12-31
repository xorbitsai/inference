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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from .... import utils as xinference_utils
from ...cache_manager import CacheManager
from .. import _install, cohere_transcribe, cohere_transcribe_vllm, core
from ..cohere_transcribe import TransformersCohereTranscribeModel
from ..core import (
    create_audio_model_instance,
    get_audio_model_descriptions,
    match_audio,
)
from ..engine import VLLMCohereTranscribeAudioModel
from ..engine_family import AUDIO_ENGINES, generate_engine_config_by_model_name

COHERE_MODELS = ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano")


@pytest.fixture(scope="module", autouse=True)
def install_audio_models():
    _install(restore_custom=False)


@pytest.mark.parametrize("model_name", COHERE_MODELS)
def test_registration_and_weight_variants(model_name):
    assert next(iter(AUDIO_ENGINES[model_name])) == "transformers"
    cache_paths = set()
    for engine, suffix in (("transformers", ""), ("vLLM", "-vllm")):
        cache_name = f"{model_name}{suffix}"
        for hub, revision in (("huggingface", "main"), ("modelscope", "master")):
            spec = match_audio(model_name, hub, model_engine=engine)
            assert spec.model_name == model_name
            assert spec.model_ability == ["audio2text"]
            assert spec.engine == engine
            assert spec.model_hub == hub
            assert spec.model_id == f"CohereLabs/{model_name}{suffix}"
            assert spec.model_revision == revision
            cache_path = CacheManager.get_cache_dir_for_family(spec)
            assert Path(cache_path).name == cache_name.replace(".", "_")
            assert spec.virtualenv is not None
            if engine == "transformers":
                assert spec.virtualenv.packages == [
                    'transformers>=5.27.0,<6 ; #engine# == "transformers"',
                    '#system_torch# ; #engine# == "transformers"',
                    '#system_torchaudio# ; #engine# == "transformers"',
                    '#system_numpy# ; #engine# == "transformers"',
                ]
            else:
                assert spec.virtualenv.packages == [
                    'vllm[audio]==0.36.0 ; #engine# == "vLLM"',
                    'transformers>=5.27.0,<5.28 ; #engine# == "vLLM"',
                ]
            cache_paths.add(cache_path)
    assert len(cache_paths) == 2
    versions = get_audio_model_descriptions()[model_name]
    assert {info["model_file_location"] for info in versions} == cache_paths
    assert len(versions) == 2


def test_default_launch_uses_transformers_weights(monkeypatch):
    monkeypatch.setattr(
        xinference_utils, "sys", SimpleNamespace(version_info=(3, 11, 0))
    )
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)
    model = create_audio_model_instance(
        "uid", "cohere-transcribe-2.0", download_hub="modelscope"
    )
    assert isinstance(model, TransformersCohereTranscribeModel)
    assert model.model_family.model_id == "CohereLabs/cohere-transcribe-2.0"
    cache.assert_called_once()


@pytest.mark.parametrize("model_name", COHERE_MODELS)
@pytest.mark.parametrize("engine", ["transformers", "vLLM"])
@pytest.mark.parametrize("python_executable", [None, "/model-env/bin/python"])
def test_requires_python_311_before_caching(
    monkeypatch, model_name, python_executable, engine
):
    worker_version = (3, 10, 20) if python_executable is None else (3, 12, 0)
    monkeypatch.setattr(
        xinference_utils, "sys", SimpleNamespace(version_info=worker_version)
    )
    probe = Mock(return_value=SimpleNamespace(stdout="3 10"))
    monkeypatch.setattr(xinference_utils.subprocess, "run", probe)
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)

    with pytest.raises(ValueError, match=r"Cohere Transcribe 2 requires Python 3\.11"):
        create_audio_model_instance(
            "uid",
            model_name,
            model_engine=engine,
            enable_virtual_env=python_executable is None,
            _xinference_model_python_executable=python_executable,
        )

    cache.assert_not_called()
    if python_executable is None:
        probe.assert_not_called()
    else:
        assert probe.call_args.args[0][0] == python_executable


@pytest.mark.parametrize("model_name", COHERE_MODELS)
def test_accepts_selected_python_311_on_older_worker(monkeypatch, model_name):
    target = "/model-env/bin/python"
    monkeypatch.setattr(
        xinference_utils, "sys", SimpleNamespace(version_info=(3, 10, 20))
    )
    probe = Mock(return_value=SimpleNamespace(stdout="3 11"))
    monkeypatch.setattr(xinference_utils.subprocess, "run", probe)
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance(
        "uid",
        model_name,
        enable_virtual_env=False,
        _xinference_model_python_executable=target,
    )

    assert isinstance(model, TransformersCohereTranscribeModel)
    assert probe.call_args.args[0][0] == target
    cache.assert_called_once()


@pytest.mark.parametrize("model_name", COHERE_MODELS)
def test_cache_only_skips_python_preflight(monkeypatch, model_name):
    probe = Mock(return_value=(3, 10))
    monkeypatch.setattr(core, "get_model_python_version", probe)
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance("uid", model_name, _xinference_cache_only=True)

    assert isinstance(model, TransformersCohereTranscribeModel)
    probe.assert_not_called()
    cache.assert_called_once()


@pytest.mark.parametrize("word_timestamps", [False, True])
def test_transformers_uses_chunk_index_and_optional_alignment(
    monkeypatch, word_timestamps
):
    model = TransformersCohereTranscribeModel("uid", "/weights", Mock())
    samples = [0.0] * 400
    monkeypatch.setattr(cohere_transcribe, "decode_audio", Mock(return_value=samples))

    chunks = [(0, 0), (0, 1)]
    inputs = MagicMock()
    inputs.__getitem__.side_effect = {
        "audio_chunk_index": chunks,
        "attention_mask": "mask",
    }.__getitem__
    inputs.to.return_value = inputs
    model._processor = Mock()
    model._processor.feature_extractor.sampling_rate = 10
    model._processor.apply_transcription_request.return_value = inputs
    model._processor.decode.side_effect = [["First second"]] + (
        [["First", "second"]] if word_timestamps else []
    )
    model._processor.align_word_timestamps.return_value = [
        {
            "chunks": [
                {"text": "First", "timestamp": (0.1, 0.6)},
                {"text": "second", "timestamp": (37.9, 40.02)},
            ]
        }
    ]
    model._model = Mock()
    sequences = object()
    model._model.generate.return_value = (
        SimpleNamespace(sequences=sequences, alignment_logits="logits")
        if word_timestamps
        else sequences
    )

    result = model.transcriptions(
        b"audio",
        response_format="verbose_json" if word_timestamps else "json",
        timestamp_granularities=["word"] if word_timestamps else None,
    )

    model._processor.apply_transcription_request.assert_called_once_with(
        samples, language=None
    )
    assert (
        model._model.generate.call_args.kwargs["return_alignment_logits"]
        is word_timestamps
    )
    model._processor.decode.assert_any_call(
        sequences, skip_special_tokens=True, audio_chunk_index=chunks
    )
    assert result["text"] == "First second"
    if word_timestamps:
        model._processor.align_word_timestamps.assert_called_once_with(
            ["First", "second"],
            "logits",
            "mask",
            language=None,
            audio_chunk_index=chunks,
        )
        assert result["duration"] == 40
        assert result["words"] == [
            {"word": "First", "start": 0.1, "end": 0.6},
            {"word": "second", "start": 37.9, "end": 40.0},
        ]
    else:
        assert result == {"text": "First second"}
        model._processor.align_word_timestamps.assert_not_called()


@pytest.mark.parametrize("model_name", COHERE_MODELS)
def test_vllm_launch_and_cache_only_choose_vllm_weights(monkeypatch, model_name):
    spec = match_audio(model_name, "modelscope", model_engine="vllm")
    monkeypatch.setitem(AUDIO_ENGINES, model_name, AUDIO_ENGINES[model_name].copy())
    monkeypatch.setattr(VLLMCohereTranscribeAudioModel, "check_host", lambda: True)
    monkeypatch.setattr(
        VLLMCohereTranscribeAudioModel, "_has_ffmpeg", lambda path: True
    )
    monkeypatch.setattr(
        core, "get_model_python_version", lambda *args, **kwargs: (3, 11)
    )
    generate_engine_config_by_model_name(spec)
    assert list(AUDIO_ENGINES[model_name]) == ["transformers", "vLLM"]
    launch = create_audio_model_instance(
        "uid",
        model_name,
        "modelscope",
        "/weights",
        model_engine="vllm",
        enable_virtual_env=True,
    )
    assert isinstance(launch, VLLMCohereTranscribeAudioModel)
    assert launch.model_family.model_id == f"CohereLabs/{model_name}-vllm"

    monkeypatch.delitem(AUDIO_ENGINES[model_name], "vLLM")
    cache = Mock(return_value="/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        create_audio_model_instance("uid", model_name, model_engine="vllm")
    cache.assert_not_called()
    probe = Mock(side_effect=AssertionError)
    monkeypatch.setattr(core, "get_model_python_version", probe)
    download = create_audio_model_instance(
        "uid",
        model_name,
        "modelscope",
        model_engine="vllm",
        _xinference_cache_only=True,
    )
    assert download.model_family.model_id == launch.model_family.model_id
    cache.assert_called_once()
    probe.assert_not_called()


def test_vllm_release_requirement():
    check = VLLMCohereTranscribeAudioModel.check_vllm_version
    assert check("0.36.0") is True
    assert check("0.36.0+cu130") is True
    assert check("0.35.0") == (False, "Cohere Transcribe 2 requires vllm>=0.36.0.")


@pytest.mark.parametrize(
    "hub,revision", [("huggingface", "main"), ("modelscope", "master")]
)
def test_vllm_alignment_metadata_uses_same_hub_and_local_cache(
    monkeypatch, tmp_path, hub, revision
):
    spec = match_audio(COHERE_MODELS[0], hub, model_engine="vLLM")
    monkeypatch.setattr(
        CacheManager, "get_cache_dir_for_family", lambda base: str(tmp_path)
    )
    monkeypatch.setattr(core, "match_audio", Mock(side_effect=AssertionError))
    source = Mock()
    monkeypatch.setattr(cohere_transcribe_vllm, "ModelArtifactSource", source)
    download = source.return_value.snapshot_download
    cohere_transcribe_vllm._alignment_metadata("/vllm", spec)
    source.assert_called_once_with(hub)
    assert download.call_args.args == ("CohereLabs/cohere-transcribe-2.0",)
    assert download.call_args.kwargs["revision"] == revision
    patterns = download.call_args.kwargs["allow_patterns"]
    assert "alignment_tokenizer/*.json" in patterns
    assert all(pattern.endswith(".json") for pattern in patterns)

    (tmp_path / "alignment_tokenizer").mkdir()
    (tmp_path / "alignment_tokenizer/tokenizer.json").touch()
    assert cohere_transcribe_vllm._alignment_metadata("/vllm", spec) == str(tmp_path)
    download.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("word_timestamps", [False, True])
async def test_vllm_chunk_alignment_and_plain_text(monkeypatch, word_timestamps):
    sampling_params = Mock(side_effect=SimpleNamespace)
    chunks = [[0.0] * 10, [1.0] * 10]
    for module, contents in {
        "vllm": {"SamplingParams": sampling_params},
        "vllm.sampling_params": {
            "RequestOutputKind": SimpleNamespace(FINAL_ONLY="final")
        },
        "vllm.config.speech_to_text": {"SpeechToTextParams": SimpleNamespace},
        "vllm.multimodal.audio": {"split_audio": Mock(return_value=chunks)},
    }.items():
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**contents))
    monkeypatch.setattr(
        cohere_transcribe_vllm, "decode_audio", Mock(return_value=[0.0] * 20)
    )

    model = VLLMCohereTranscribeAudioModel("uid", "/weights", Mock())
    model._engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=512))
    model._stt_config = SimpleNamespace(
        sample_rate=10,
        max_audio_clip_s=1,
        allow_audio_chunking=True,
        overlap_chunk_second=0,
        min_energy_split_window_size=1,
    )
    model._asr_class = SimpleNamespace(
        get_generation_prompt=Mock(return_value={"prompt_token_ids": [1, 2]}),
        validate_language=lambda lang: lang,
        post_process_output=lambda text, config: text.strip(),
        no_space_languages={"zh", "ja"},
    )
    texts = iter([" 你", "好"])

    async def generate(prompt, **kwargs):
        yield SimpleNamespace(
            outputs=[SimpleNamespace(text=next(texts), finish_reason="stop")]
        )

    model._generate = generate
    model._align_words = Mock(
        side_effect=[
            [{"text": "你", "timestamp": (0.2, 0.8)}],
            [{"text": "好", "timestamp": (0.1, 1.08)}],
        ]
    )
    result = await model.async_transcriptions(
        b"audio",
        language="zh",
        response_format="verbose_json" if word_timestamps else "json",
        timestamp_granularities=["word"] if word_timestamps else None,
    )
    assert sampling_params.call_args.kwargs["output_kind"] == "final"
    assert model._asr_class.get_generation_prompt.call_args.args[0].language == "zh"
    assert result["text"] == "你好"
    if word_timestamps:
        assert model._align_words.call_args.args == (chunks[1], "好", "zh")
        assert result["duration"] == 2
        assert result["words"] == [
            {"word": "你", "start": 0.2, "end": 0.8},
            {"word": "好", "start": 1.1, "end": 2.0},
        ]
    else:
        model._align_words.assert_not_called()
        assert result == {"text": "你好"}


def test_vllm_rejects_unsupported_python_before_download(monkeypatch):
    monkeypatch.setattr(
        core, "get_model_python_version", lambda *args, **kwargs: (3, 15)
    )
    cache = Mock()
    monkeypatch.setattr(CacheManager, "cache", cache)
    with pytest.raises(ValueError, match="3.11 through 3.14"):
        create_audio_model_instance("uid", COHERE_MODELS[0], model_engine="vLLM")
    cache.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("gb10", [False, True])
async def test_vllm_release_load_and_attention_defaults(monkeypatch, gb10):
    engine = Mock()
    engine.model_config = object()
    asr = Mock()
    args = Mock(side_effect=SimpleNamespace)
    platform = SimpleNamespace(is_device_capability=lambda cap: gb10 and cap == (12, 1))
    for module, contents in {
        "vllm": {"AsyncEngineArgs": args},
        "vllm.model_executor.models.cohere_asr": {
            "CohereAsrForConditionalGeneration": asr
        },
        "vllm.platforms": {"current_platform": platform},
        "vllm.v1.engine.async_llm": {
            "AsyncLLM": SimpleNamespace(from_engine_args=Mock(return_value=engine))
        },
    }.items():
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**contents))
    monkeypatch.setattr(cohere_transcribe_vllm, "version", lambda package: "0.36.0")
    monkeypatch.setattr(
        cohere_transcribe_vllm.shutil, "which", lambda name: "/usr/bin/ffmpeg"
    )
    spec = match_audio(COHERE_MODELS[0], "modelscope", model_engine="vLLM")
    model = VLLMCohereTranscribeAudioModel("uid", "/weights", spec)
    await model._load()
    asr.get_speech_to_text_config.assert_called_once_with(
        engine.model_config, "transcribe"
    )
    options = args.call_args.kwargs
    assert options["model"] == "/weights"
    assert model._aligner is None
    if gb10:
        assert options["mm_encoder_attn_backend"] == "TORCH_SDPA"
        assert options["attention_backend"] == "TRITON_ATTN"
    else:
        assert "mm_encoder_attn_backend" not in options
        assert "attention_backend" not in options
    await model._stop()
    engine.shutdown.assert_called_once()


def test_word_aligner_reuses_checkpoint_without_decoding(monkeypatch):
    processor = Mock()
    processor.feature_extractor.sampling_rate = 16000
    features, mask = Mock(), object()
    processor.return_value = {"input_features": features, "attention_mask": mask}
    chunks = [{"text": "Hello", "timestamp": (0.1, 0.7)}]
    processor.align_word_timestamps.return_value = [{"chunks": chunks}]
    model = Mock()
    head = model.alignment_head
    head.config = SimpleNamespace(word_timestamp_layer=8, word_boundary_layer=18)
    encoder = model.model.encoder
    loader = Mock()
    loader.from_pretrained.return_value.eval.return_value = model
    transformers = SimpleNamespace(
        CohereAsrV2Config=Mock(),
        CohereAsrV2ForConditionalGeneration=loader,
        CohereAsrV2Processor=SimpleNamespace(
            from_pretrained=Mock(return_value=processor)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        cohere_transcribe_vllm, "_alignment_metadata", Mock(return_value="/metadata")
    )
    aligner = cohere_transcribe_vllm._WordAligner("/weights-vllm", Mock())
    assert aligner([0.0], "Hello", "en") == chunks
    assert loader.from_pretrained.call_args.args == ("/weights-vllm",)
    transformers.CohereAsrV2Processor.from_pretrained.assert_called_once_with(
        "/metadata"
    )
    encoder.assert_called_once_with(
        features.to.return_value, attention_mask=mask, output_hidden_states=[9, 19]
    )
    head.assert_called_once_with(
        encoder.return_value.hidden_states, features.to.return_value, mask
    )
    processor.align_word_timestamps.assert_called_once_with(
        ["Hello"], head.return_value, mask, language="en"
    )
    model.generate.assert_not_called()
