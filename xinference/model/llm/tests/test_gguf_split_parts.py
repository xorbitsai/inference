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
from pathlib import Path

import pytest

# These quantizations are uploaded as two shards in a folder (same names on
# Hugging Face and ModelScope), not as one file.
CASES = [
    (
        "deepseek-r1-distill-qwen",
        "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        "F16",
        [
            "DeepSeek-R1-Distill-Qwen-32B-F16/DeepSeek-R1-Distill-Qwen-32B-F16-00001-of-00002.gguf",
            "DeepSeek-R1-Distill-Qwen-32B-F16/DeepSeek-R1-Distill-Qwen-32B-F16-00002-of-00002.gguf",
        ],
    ),
    (
        "gemma-3-it",
        "bartowski/google_gemma-3-27b-it-GGUF",
        "bf16",
        [
            "google_gemma-3-27b-it-bf16/google_gemma-3-27b-it-bf16-00001-of-00002.gguf",
            "google_gemma-3-27b-it-bf16/google_gemma-3-27b-it-bf16-00002-of-00002.gguf",
        ],
    ),
]


@pytest.mark.parametrize("model_name, model_id, quantization, files", CASES)
def test_split_gguf_quantization_resolves_to_its_shards(
    model_name, model_id, quantization, files
):
    from ...utils import generate_model_file_names_with_quantization_parts
    from ..llm_family import get_llm_family_by_name

    specs = [
        s
        for s in get_llm_family_by_name(model_name).model_specs
        if s.model_format == "ggufv2"
        and s.model_id == model_id
        and s.quantization == quantization
    ]
    assert len(specs) == 2  # Hugging Face and ModelScope
    for spec in specs:
        names, _, need_merge = generate_model_file_names_with_quantization_parts(spec)
        assert (names, need_merge) == (files, True)


SPLIT_LAUNCHES = [
    ("deepseek-r1-distill-qwen", 32, "F16"),
    ("gemma-3-it", 27, "bf16"),
]


def _launch(monkeypatch, engine_cls, engine, model_name, size, quantization, **kwargs):
    from .. import llm_family
    from ..core import create_llm_model_instance

    monkeypatch.setattr(
        llm_family, "check_engine_by_spec_parameters", lambda *args: engine_cls
    )
    return create_llm_model_instance(
        "test-0",
        model_name,
        engine,
        model_format="ggufv2",
        model_size_in_billions=size,
        quantization=quantization,
        enable_virtual_env=False,
        **kwargs,
    )


def _fail_on_download(monkeypatch):
    from ..cache_manager import LLMCacheManager

    def cache(self):
        pytest.fail("the shards must not be downloaded")

    monkeypatch.setattr(LLMCacheManager, "cache", cache)


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize("model_name, size, quantization", SPLIT_LAUNCHES)
def test_vllm_rejects_split_gguf_before_downloading(
    monkeypatch, model_name, size, quantization, hub
):
    from ..vllm.core import VLLMChatModel

    _fail_on_download(monkeypatch)
    with pytest.raises(ValueError, match="split GGUF.*`model_path`"):
        _launch(
            monkeypatch,
            VLLMChatModel,
            "vLLM",
            model_name,
            size,
            quantization,
            download_hub=hub,
        )


@pytest.mark.parametrize("model_name, size, quantization", SPLIT_LAUNCHES)
def test_vllm_still_accepts_an_explicit_merged_gguf(
    monkeypatch, model_name, size, quantization
):
    from ..vllm.core import VLLMChatModel

    class Engine(VLLMChatModel):
        def __init__(self, uid, family, path, config):
            self.path = path

    _fail_on_download(monkeypatch)
    model = _launch(
        monkeypatch,
        Engine,
        "vLLM",
        model_name,
        size,
        quantization,
        model_path="/merged.gguf",
    )
    assert model.path == "/merged.gguf"


@pytest.mark.parametrize("model_name, size, quantization", SPLIT_LAUNCHES)
def test_llama_cpp_still_downloads_split_gguf(
    monkeypatch, model_name, size, quantization
):
    from ..cache_manager import LLMCacheManager
    from ..llama_cpp.core import XllamaCppModel

    class Engine(XllamaCppModel):
        def __init__(self, uid, family, path, config):
            self.path = path

    monkeypatch.setattr(LLMCacheManager, "cache", lambda self: "/cached")
    model = _launch(monkeypatch, Engine, "llama.cpp", model_name, size, quantization)
    assert model.path == "/cached"


def _cached_projectors(family):
    from ..core import generate_llm_version_info

    return {
        row["multimodal_projector"]
        for row in generate_llm_version_info(family)[family.model_name]
        if row["cache_status"]
    }


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_interrupted_split_download_is_resumed(hub, tmp_path, monkeypatch):
    import huggingface_hub
    from modelscope.hub import file_download as modelscope_file_download

    from .... import constants
    from ... import utils
    from ..cache_manager import LLMCacheManager
    from ..llm_family import get_llm_family_by_name

    family = get_llm_family_by_name("gemma-3-it").copy()
    family.model_specs = [
        s
        for s in family.model_specs
        if s.model_format == "ggufv2"
        and s.model_id == "bartowski/google_gemma-3-27b-it-GGUF"
        and s.quantization == "bf16"
        and s.model_hub == hub
    ]
    assert len(family.model_specs) == 1
    shards, _, _ = utils.generate_model_file_names_with_quantization_parts(
        family.model_specs[0]
    )
    blob = tmp_path / "blob.gguf"
    blob.write_bytes(b"GGUF")
    fetched = []
    broken = [True]

    def download(model_id, filename, revision=None):
        if broken[0] and filename == shards[1]:
            raise OSError("connection lost")
        fetched.append(filename)
        return str(blob)

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(utils, "IS_NEW_HUGGINGFACE_HUB", True)
    monkeypatch.setattr(utils, "retry_download", lambda fn, *a, **kw: fn(*a[2:], **kw))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(modelscope_file_download, "model_file_download", download)

    with pytest.raises(OSError):
        LLMCacheManager(family).cache()
    assert not LLMCacheManager(family).get_cache_status()
    assert _cached_projectors(family) == set()

    broken[0] = False
    manager = LLMCacheManager(family)
    manager.cache()

    assert shards[1] in fetched
    assert manager.get_cache_status()
    assert _cached_projectors(family) == {None}


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_cached_gguf_downloads_requested_projector(hub, tmp_path, monkeypatch):
    import huggingface_hub
    from modelscope.hub import file_download as modelscope_file_download

    from .... import constants
    from ... import utils
    from ..cache_manager import LLMCacheManager
    from ..llm_family import get_llm_family_by_name

    family = get_llm_family_by_name("qwen3.5").copy()
    family.model_specs = [
        spec
        for spec in family.model_specs
        if spec.model_format == "ggufv2"
        and spec.model_id == "unsloth/Qwen3.5-0.8B-GGUF"
        and spec.quantization == "Q4_K_M"
        and spec.model_hub == hub
    ]
    assert len(family.model_specs) == 1
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(utils, "IS_NEW_HUGGINGFACE_HUB", True)
    monkeypatch.setattr(
        utils, "retry_download", lambda fn, *args, **kw: fn(*args[2:], **kw)
    )

    requests = []
    blobs = tmp_path / "hub"
    blobs.mkdir()

    def download(model_id, filename, revision=None):
        requests.append(filename)
        file = blobs / filename
        if not file.exists():
            file.write_bytes(b"GGUF")
        return str(file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(modelscope_file_download, "model_file_download", download)

    text_only = LLMCacheManager(family)
    cache = Path(text_only.cache())
    model = cache / "Qwen3.5-0.8B-Q4_K_M.gguf"
    projector_name = "mmproj-BF16.gguf"
    assert model.is_file() and text_only.get_cache_status()
    assert not (cache / projector_name).exists()
    assert _cached_projectors(family) == {None}

    vision = LLMCacheManager(family, multimodal_projector=projector_name)
    assert not vision.get_cache_status()
    assert Path(vision.cache()) == cache
    assert projector_name in requests
    assert (cache / projector_name).is_file()
    assert vision.get_cache_status()
    assert _cached_projectors(family) == {None, projector_name}

    requests.clear()
    assert Path(vision.cache()) == cache
    assert not requests
