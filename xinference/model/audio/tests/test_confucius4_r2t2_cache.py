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
import importlib.util
import os
import sys
import venv
from importlib import metadata
from pathlib import Path
from unittest.mock import Mock

import pytest

from .... import constants
from ...._model_catalog import read_model_records
from ....core.worker import WorkerActor
from ...cache_manager import CacheManager
from ...utils import (
    ModelArtifactSource,
    get_engine_params_by_name,
    get_engine_params_by_name_with_virtual_env,
)
from .. import BUILTIN_AUDIO_MODELS, confucius4_r2t2, load_model_family_from_json
from ..confucius4_r2t2_cache import GGUF_MODEL, PROCESSOR_REPO, R2T2GGUFCacheManager
from ..core import create_audio_model_instance, get_audio_cache_manager, match_audio

_MODELS = [f"Confucius4-R2T2-{q}.gguf" for q in ("f16", "Q8_0", "Q4_K_M")]
_PROJECTORS = [f"mmproj-{model}" for model in _MODELS[:2]]


def test_gguf_discovery_distinguishes_manual_and_installable_dependencies(monkeypatch):
    missing = "qwen3asr_native"
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == missing else object()
    )
    for discover, managed in (
        (get_engine_params_by_name, False),
        (get_engine_params_by_name_with_virtual_env, True),
    ):
        reason = discover("audio", GGUF_MODEL, enable_virtual_env=managed)["llama.cpp"]
        assert isinstance(reason, str) and missing in reason

    missing = "qwen_asr"
    engines = get_engine_params_by_name_with_virtual_env(
        "audio", GGUF_MODEL, enable_virtual_env=True
    )
    assert engines["llama.cpp"][0]["virtualenv_required"]


@pytest.mark.parametrize(
    "package, installed, required",
    [
        ("transformers", "5.5.0", "transformers==4.57.6"),
        ("qwen-asr", "0.0.5", "qwen-asr==0.0.6"),
    ],
)
def test_gguf_discovery_checks_shared_versions(
    monkeypatch, package, installed, required
):
    versions = {"qwen-asr": "0.0.6", "transformers": "4.57.6"}
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(metadata, "version", versions.__getitem__)
    assert isinstance(get_engine_params_by_name("audio", GGUF_MODEL)["llama.cpp"], list)
    versions[package] = installed
    reason = get_engine_params_by_name("audio", GGUF_MODEL, enable_virtual_env=False)[
        "llama.cpp"
    ]
    assert required in reason and installed in reason
    managed = get_engine_params_by_name_with_virtual_env(
        "audio", GGUF_MODEL, enable_virtual_env=True
    )["llama.cpp"][0]
    assert managed["virtualenv_required"]
    assert required in managed["virtualenv_reason"]


@pytest.mark.parametrize("managed", [False, True])
def test_gguf_rejects_broken_extension_before_cache(tmp_path, monkeypatch, managed):
    cache = Mock()
    monkeypatch.setattr(R2T2GGUFCacheManager, "cache", cache)
    (tmp_path / "qwen3asr_native.py").write_text(
        "raise ImportError('broken CUDA runtime')"
    )
    options = {}
    if managed:
        options["_xinference_model_python_executable"] = sys.executable
        options["_xinference_model_env"] = {"PYTHONPATH": str(tmp_path)}
    else:
        monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with pytest.raises(ValueError, match="qwen3asr_native.*broken CUDA runtime"):
        create_audio_model_instance(
            "uid", GGUF_MODEL, enable_virtual_env=managed, **options
        )
    cache.assert_not_called()


@pytest.mark.parametrize(
    "model_name, cache_class",
    [(GGUF_MODEL, R2T2GGUFCacheManager), ("Confucius4-R2T2", CacheManager)],
)
@pytest.mark.parametrize(
    "managed, default", [(False, True), (True, False), (None, True), (None, False)]
)
def test_r2t2_checks_python_dependencies_in_selected_environment(
    tmp_path, monkeypatch, model_name, cache_class, managed, default
):
    target = tmp_path / "model"
    venv.EnvBuilder(with_pip=False).create(target)
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Only the selected interpreter sees a working native extension. Its
    # site-packages is isolated from any qwen_asr installed on the worker.
    (tmp_path / "qwen3asr_native.py").write_text(
        "import ctypes\n"
        "from types import SimpleNamespace\n"
        "Qwen3ASRNative = object\n"
        "ctypes.CDLL = lambda path: SimpleNamespace(mtmd_helper_log_set=None)\n"
    )
    for name in ("torch", "numpy", "vllm"):
        (tmp_path / f"{name}.py").touch()
    monkeypatch.setattr(confucius4_r2t2, "has_cuda_device", lambda: True)
    monkeypatch.setitem(sys.modules, "qwen3asr_native", None)
    monkeypatch.setattr(constants, "XINFERENCE_ENABLE_VIRTUAL_ENV", default)
    cache = Mock(return_value="/weights")
    monkeypatch.setattr(cache_class, "cache", cache)

    def launch():
        create_audio_model_instance(
            "uid",
            model_name,
            enable_virtual_env=managed,
            _xinference_model_python_executable=str(python),
            _xinference_model_env={"PYTHONPATH": str(tmp_path)},
        )

    def install(name, version):
        (tmp_path / f"{name}.py").touch()
        dist = tmp_path / f"{name}-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
        return dist

    incompatible = install("transformers", "5.5.0")
    if not (default if managed is None else managed):
        with pytest.raises(ValueError, match="qwen_asr") as exc:
            launch()
        assert str(python) in str(exc.value)
        assert "qwen3asr_native" not in str(exc.value)
        cache.assert_not_called()
        install("qwen_asr", "0.0.6")
        with pytest.raises(ValueError, match="transformers==4.57.6") as exc:
            launch()
        assert str(python) in str(exc.value)
        assert "5.5.0" in str(exc.value)
        assert "qwen3asr_native" not in str(exc.value)
        cache.assert_not_called()
        incompatible.rename(tmp_path / "old-transformers")
        install("transformers", "4.57.6")
    launch()
    cache.assert_called_once()


def test_gguf_catalog_expands_source_templates_without_changing_cache_names(
    monkeypatch,
):
    (record,) = read_model_records(f"../models/{GGUF_MODEL}.json", __file__)
    # Exercise different templates and quantization lists per hub.
    record["model_src"]["modelscope"].update(
        quantizations=["Q8_0"], model_file_name_template="asr-{quantization}.gguf"
    )
    families = {}
    load_model_family_from_json([record], families)
    assert len(families[GGUF_MODEL]) == 4
    assert {
        family.cache_name: get_audio_cache_manager(family).model_filename
        for family in families[GGUF_MODEL]
    } == {
        f"{GGUF_MODEL}-f16": _MODELS[0],
        f"{GGUF_MODEL}-Q8_0": _MODELS[1],
        f"{GGUF_MODEL}-Q4_K_M": _MODELS[2],
        f"{GGUF_MODEL}-Q8_0-modelscope": "asr-Q8_0.gguf",
    }
    monkeypatch.setitem(BUILTIN_AUDIO_MODELS, GGUF_MODEL, families[GGUF_MODEL])
    assert match_audio(GGUF_MODEL, "huggingface").quantization == "f16"
    assert match_audio(GGUF_MODEL, "modelscope").quantization == "Q8_0"


def test_legacy_gguf_catalog_keeps_scalar_quantization():
    (record,) = read_model_records(f"../models/{GGUF_MODEL}.json", __file__)
    record.update(
        quantization="Q8_0",
        cache_name=f"{GGUF_MODEL}-Q8_0",
        model_src={"huggingface": {"model_id": f"netease-youdao/{GGUF_MODEL}"}},
    )
    families = {}
    load_model_family_from_json([record], families)
    (family,) = families[GGUF_MODEL]
    assert family.cache_name == f"{GGUF_MODEL}-Q8_0"
    assert get_audio_cache_manager(family).model_filename == _MODELS[1]


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def snapshot(self, model_id, *, revision, allow_patterns):
        calls.append((self.hub, model_id, revision, allow_patterns))
        # Shared snapshots may include files from previous downloads.
        root = tmp_path / self.hub / model_id
        root.mkdir(exist_ok=True, parents=True)
        extras = (
            ["model.safetensors"]
            if model_id == PROCESSOR_REPO
            else _MODELS + _PROJECTORS
        )
        for filename in allow_patterns + extras:
            (root / filename).write_text(filename)
        return str(root)

    monkeypatch.setattr(ModelArtifactSource, "snapshot_download", snapshot)
    return calls


@pytest.mark.parametrize(
    "hub,revision", [("huggingface", "main"), ("modelscope", "master")]
)
def test_gguf_download_selects_only_requested_pair_and_processor(
    downloads, hub, revision
):
    roots = set()
    for i, quant in enumerate(("f16", "Q8_0", "Q4_K_M")):
        spec = match_audio(GGUF_MODEL, hub, quantization=quant.lower())
        suffix = "-modelscope" if hub == "modelscope" else ""
        assert spec.cache_name == f"{GGUF_MODEL}-{quant}{suffix}"
        assert spec.model_file_name == _MODELS[i]
        manager = get_audio_cache_manager(spec)
        assert not manager.get_cache_status()
        options = {"multimodal_projector": "Q8_0"} if i else {}
        root = Path(manager.cache(options=options))
        roots.add(root)
        projector = _PROJECTORS[1] if i else _PROJECTORS[0]
        assert options == {
            "processor_path": str(root),
            "model_gguf_name": _MODELS[i],
            "mmproj_gguf_name": projector,
        }
        assert {f.name for f in root.glob("*.gguf")} == {_MODELS[i], projector}
        assert not (root / "model.safetensors").exists()
        assert spec.to_version_info()["cache_status"]
        assert downloads.pop(0) == (
            hub,
            f"netease-youdao/{GGUF_MODEL}",
            revision,
            [_MODELS[i], projector],
        )
        files = downloads[0][-1]
        assert {
            "tokenizer.json",
            "config.json",
            "chat_template.json",
            "preprocessor_config.json",
        } <= set(files)
        assert all(name.endswith((".json", ".txt")) for name in files)
        assert downloads.pop(0) == (hub, PROCESSOR_REPO, revision, files)
        assert manager.cache(options=options) == str(root)
        assert not downloads
    assert len(roots) == 3


def test_projector_switch_and_incomplete_cache_repair(downloads):
    spec = match_audio(GGUF_MODEL, "modelscope", quantization="Q8_0")
    manager = get_audio_cache_manager(spec)
    root = Path(manager.cache())
    other_hub = match_audio(GGUF_MODEL, "huggingface", quantization="Q8_0")
    assert not other_hub.to_version_info()["cache_status"]
    downloads.clear()
    options = {"mmproj_gguf_name": _PROJECTORS[1]}
    assert manager.cache(options=options) == str(root)
    assert options["mmproj_gguf_name"] == _PROJECTORS[1]
    assert downloads.pop()[3] == [_PROJECTORS[1]]
    (root / "config.json").unlink()
    assert not spec.to_version_info()["cache_status"]
    options = {}
    manager.cache(options=options)
    assert options["mmproj_gguf_name"] == _PROJECTORS[0]
    assert downloads == [("modelscope", PROCESSOR_REPO, "master", ["config.json"])]
    assert spec.to_version_info()["cache_status"]


def test_local_pair_requires_only_companion_repo(tmp_path, downloads):
    spec = match_audio(GGUF_MODEL, "modelscope", quantization="Q4_K_M")
    manager = get_audio_cache_manager(spec)
    pair = tmp_path / "local"
    pair.mkdir()
    for filename in (_MODELS[2], _PROJECTORS[0]):
        (pair / filename).write_text(filename)
    options = {}
    assert manager.cache(str(pair / _MODELS[2]), options) == str(pair)
    assert [call[1] for call in downloads] == [PROCESSOR_REPO]
    assert not (pair / "config.json").exists()
    assert (Path(options["processor_path"]) / "config.json").is_file()

    payload = dict(
        model_type="audio",
        model_name=GGUF_MODEL,
        quantization="Q4_K_M",
        download_hub="modelscope",
        model_path=str(pair),
    )
    assert WorkerActor._resolve_model_download_repositories(payload) == [
        {"model_hub": "modelscope", "model_id": PROCESSOR_REPO}
    ]
    downloads.clear()
    assert manager.cache(str(pair), options) == str(pair)
    assert not WorkerActor._resolve_model_download_repositories({**payload, **options})
    assert not downloads


@pytest.mark.parametrize(
    "options",
    [
        {"multimodal_projector": "../wrong.gguf"},
        {"mmproj_gguf_name": "Q4_K_M"},
        {"multimodal_projector": "Q8_0", "mmproj_gguf_name": _PROJECTORS[0]},
        {"model_gguf_name": _MODELS[0]},
    ],
)
def test_gguf_rejects_invalid_pair_before_download(options, downloads):
    spec = match_audio(GGUF_MODEL, "modelscope", quantization="Q4_K_M")
    with pytest.raises(ValueError, match="projector|quantization"):
        get_audio_cache_manager(spec).cache(options=options)
    assert not downloads


@pytest.mark.asyncio
async def test_gguf_cache_only_and_worker_status(downloads):
    model = create_audio_model_instance(
        "cache-r2t2",
        GGUF_MODEL,
        "modelscope",
        model_engine="llama.cpp",
        quantization="Q4_K_M",
        multimodal_projector="Q8_0",
        _xinference_cache_only=True,
        _xinference_model_python_executable="/missing/python",
    )
    assert model._kwargs["model_gguf_name"] == _MODELS[2]
    assert model._kwargs["mmproj_gguf_name"] == _PROJECTORS[1]
    assert model._kwargs["processor_path"] == model._model_path
    worker = WorkerActor.__new__(WorkerActor)

    async def cached_variants():
        rows = await worker.list_model_registrations("audio", detailed=True)
        specs = next(r["model_specs"] for r in rows if r["model_name"] == GGUF_MODEL)
        return [(s["model_hub"], s["quantization"]) for s in specs if s["cache_status"]]

    assert await cached_variants() == [("modelscope", "Q4_K_M")]
    (Path(model._model_path) / _PROJECTORS[1]).unlink()
    assert not await cached_variants()
