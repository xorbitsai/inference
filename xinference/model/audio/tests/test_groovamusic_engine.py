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

import hashlib
import sys
from unittest.mock import MagicMock, Mock

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from ....core.utils import filter_virtualenv_packages_by_markers
from ...cache_manager import CacheManager
from ...utils import get_engine_params_by_name_with_virtual_env
from .. import BUILTIN_AUDIO_MODELS, engine, groovamusic_runtime
from ..core import (
    create_audio_model_instance,
    get_audio_model_descriptions,
    match_audio,
)
from ..engine_family import AUDIO_ENGINES


def test_groovamusic_sources_and_shared_cache():
    assert list(AUDIO_ENGINES["GroovaMusic"]) == ["PyTorch", "SGLang"]
    specs = BUILTIN_AUDIO_MODELS["GroovaMusic"]
    assert len(specs) == 2
    for spec in specs:
        assert spec.model_hub == "huggingface"
        assert spec.model_id == "inclusionAI/GroovaMusic"
        assert spec.model_revision == "main"
        assert spec.model_ability == ["text2music"]
        assert spec.multilingual
        assert "GroovaMusic Academic Research License" in spec.model_description
    assert len({CacheManager.get_cache_dir_for_family(spec) for spec in specs}) == 1
    assert len(get_audio_model_descriptions()["GroovaMusic"]) == 1
    with pytest.raises(ValueError, match="cannot be run on engine"):
        match_audio("GroovaMusic", model_engine="SGLang-Omni")
    with pytest.raises(ValueError, match="does not support quantization"):
        match_audio("GroovaMusic", quantization="int4")


@pytest.mark.parametrize(
    "selected,canonical,backend",
    [
        (None, "PyTorch", "native"),
        ("pytorch", "PyTorch", "native"),
        ("sglang", "SGLang", "sglang"),
    ],
)
def test_groovamusic_launch(monkeypatch, tmp_path, selected, canonical, backend):
    monkeypatch.setattr(engine, "has_cuda_device", lambda: True)
    monkeypatch.setattr(engine.platform, "system", lambda: "Linux")
    model = create_audio_model_instance(
        "music",
        "GroovaMusic",
        download_hub="modelscope",
        model_engine=selected,
        model_path=str(tmp_path),
        enable_virtual_env=True,
    )
    assert model.backend == backend
    assert model.model_family.model_engine == canonical
    assert model.model_family.engine == canonical
    assert model.model_family.model_hub == "huggingface"


@pytest.mark.parametrize("cuda_version", ["12.8", "13.0"])
@pytest.mark.parametrize("selected", ["PyTorch", "SGLang"])
def test_groovamusic_engine_dependencies(selected, cuda_version):
    spec = match_audio("GroovaMusic", model_engine=selected)
    packages = filter_virtualenv_packages_by_markers(
        spec.virtualenv.packages, model_engine=selected, cuda_version=cuda_version
    )
    versions = {req.name.lower(): req.specifier for req in map(Requirement, packages)}
    assert len(versions) == len(packages), "Multiple recipes selected for one package"
    assert {"safetensors", "av", "einops"} <= versions.keys()
    assert versions["torch"] == SpecifierSet("==2.11.0")
    assert versions["tokenizers"] == SpecifierSet("==0.22.2")
    if selected == "PyTorch":
        assert versions["transformers"] == SpecifierSet("==5.3.0")
        assert versions["numpy"] == SpecifierSet(">=1.26.4,<2.6")
        assert versions.keys().isdisjoint(
            {"sglang", "sglang-kernel", "flash-attn", "kernels", "pandas"}
        )
    else:
        assert versions["transformers"] == SpecifierSet("==5.8.1")
        assert versions["numpy"] == SpecifierSet(">=1.26.4,<2.3")
        assert versions["pandas"] == SpecifierSet("<3")
        assert versions["kernels"] == SpecifierSet("==0.14.1")
        assert versions["sglang"] == SpecifierSet("==0.5.13.post1")
        assert versions["sglang-kernel"] == SpecifierSet("==0.4.3")
        assert versions["flash-attn"] == SpecifierSet("==2.8.3.post1")


@pytest.mark.parametrize("selected", ["PyTorch", "SGLang"])
def test_groovamusic_host_guard_precedes_download(monkeypatch, selected):
    monkeypatch.setattr(engine, "has_cuda_device", lambda: False)
    cache = Mock(return_value="/checkpoint")
    monkeypatch.setattr(CacheManager, "cache", cache)
    params = get_engine_params_by_name_with_virtual_env(
        "audio", "GroovaMusic", enable_virtual_env=True
    )
    assert "NVIDIA CUDA" in params[selected]
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        create_audio_model_instance("music", "GroovaMusic", model_engine=selected)
    cache.assert_not_called()
    create_audio_model_instance(
        "music", "GroovaMusic", model_engine=selected, _xinference_cache_only=True
    )
    cache.assert_called_once()


def test_runtime_integrity_and_offline_reuse(tmp_path, monkeypatch):
    runtime = groovamusic_runtime
    payload = b"verified source archive"
    monkeypatch.setattr(runtime, "XINFERENCE_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(runtime, "_hf_offline_mode_enabled", lambda: False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    get = MagicMock()
    monkeypatch.setattr("requests.get", get)
    response = get.return_value.__enter__.return_value
    response.iter_content.return_value = [b"truncated"]
    with pytest.raises(RuntimeError, match="SHA-256"):
        runtime.ensure_groova_runtime()
    assert not list(tmp_path.rglob("*.zip"))

    response.iter_content.return_value = [payload]
    runtime.ensure_groova_runtime()
    archive = next(tmp_path.rglob("*.zip"))
    source = str(archive / f"GroovaMusic-{runtime._REVISION}")
    assert sys.path[0] == source
    monkeypatch.setattr(runtime, "_hf_offline_mode_enabled", lambda: True)
    runtime.ensure_groova_runtime()
    assert sys.path.count(source) == 1
    archive.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="verified archive"):
        runtime.ensure_groova_runtime()
    assert get.call_count == 2
