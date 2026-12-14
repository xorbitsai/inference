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

import struct
from pathlib import Path
from unittest.mock import Mock

import pytest

from .... import constants
from ...._model_catalog import load_model_catalog
from ...utils import ModelArtifactSource, _collect_virtualenv_engine_markers
from .. import iter_audio_engine_specs, load_model_family_from_json
from ..ace_music_cache import AceMusicCacheManager, lm_directory
from ..core import create_audio_model_instance, get_audio_cache_manager, match_audio
from ..engine_family import AUDIO_ENGINES

NAME = "ACE-Music-V1-Flash"
PRECISIONS = ("bf16", "fp8", "int8", "int4", "mxfp8")


def _write_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".safetensors":
        header = b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}  '
        path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
    else:
        path.write_bytes(b"{}")


@pytest.fixture
def hub(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    snapshot = tmp_path / "snapshot"
    # Other model variants can already be present in a shared snapshot.
    _write_file(snapshot / "lm-mlx-4bit/model.safetensors")
    calls = []

    def download(self, model_id, *, revision, allow_patterns):
        calls.append((self.hub, model_id, revision, set(allow_patterns)))
        for name in allow_patterns:
            if not (snapshot / name).exists():
                _write_file(snapshot / name)
        return str(snapshot)

    monkeypatch.setattr(ModelArtifactSource, "snapshot_download", download)
    return calls


@pytest.mark.parametrize(
    "source,org,branch",
    [("huggingface", "ACE-Music", "main"), ("modelscope", "acemusic", "master")],
)
def test_precision_cache_and_hubs(hub, source, org, branch):
    assert match_audio(NAME, source).engine == "PyTorch"
    assert match_audio(NAME, source, "PyTorch", "none").quantization == "bf16"
    assert match_audio(NAME, source, "vllm").quantization == "bf16"
    for precision in PRECISIONS:
        spec = match_audio(NAME, source, "vLLM", precision.upper())
        assert spec.model_ability == ["text2music"]
        assert spec.quantization == precision
        assert spec.cache_name == f"{NAME}-{precision}"
        manager = get_audio_cache_manager(spec)
        assert isinstance(manager, AceMusicCacheManager)
        assert not manager.get_cache_status()
        root = Path(manager.cache())
        assert manager.get_cache_status()
        assert spec.to_version_info()["model_file_location"] == str(root)
        assert manager.cache() == str(root)
        assert len(hub) == 1
        hub_name, repo_id, revision, files = hub.pop()
        assert (hub_name, repo_id, revision) == (source, f"{org}/{NAME}", branch)
        lm = "lm" if precision == "bf16" else f"lm-{precision}"
        assert lm_directory(precision) == lm
        assert {name.split("/")[0] for name in files} == {lm, "dit", "decoder"}
        assert {p.name for p in root.iterdir() if p.is_dir()} == {lm, "dit", "decoder"}
        assert {
            f"{lm}/loop/weights.safetensors",
            f"{lm}/loop/config.json",
            f"{lm}/tokenizer.json",
            f"{lm}/tokenizer_config.json",
            "dit/tokenizer/tokenizer.json",
            "dit/tokenizer/vocab.json",
            "dit/config.json",
            "decoder/config.json",
        } <= files
        if precision == "bf16":
            base = root
            assert get_audio_cache_manager(
                match_audio(NAME, source, "PyTorch")
            ).cache() == str(root)
        else:
            for shared in ["dit/weights.safetensors", "decoder/weights.safetensors"]:
                assert (root / shared).samefile(base / shared)


def test_shared_engine_record():
    (record,) = load_model_catalog(
        Path(__file__).parents[1] / "models" / f"{NAME}.json"
    )
    families = {}
    load_model_family_from_json([record], families)
    variants = families[NAME]
    assert len(variants) == 12
    for source in ("huggingface", "modelscope"):
        assert [
            (v.engine, v.quantization) for v in variants if v.model_hub == source
        ] == [
            ("PyTorch", "bf16"),
            *(("vLLM", q) for q in PRECISIONS),
        ]
    for variant in variants:
        assert _collect_virtualenv_engine_markers(variant) == {"pytorch", "vllm"}
        assert ("use_drafter" in variant.default_model_config) == (
            variant.engine == "vLLM"
        )
    assert record["default_model_config"]["use_drafter"] is False
    assert record["model_src"]["modelscope"]["quantizations"] == list(PRECISIONS)


def test_legacy_separate_engine_records():
    # Previously downloaded catalogs already have a record per engine.
    records = [
        {
            "model_family": "ace_music_v1_flash",
            "engine": name,
            "virtualenv": {"packages": [f'torch ; #engine# == "{name}"']},
        }
        for name in ("PyTorch", "vLLM")
    ]
    assert list(iter_audio_engine_specs(records)) == records


def test_engine_precisions_and_host_guard(monkeypatch, hub):
    from .. import engine

    assert AUDIO_ENGINES[NAME]["PyTorch"][0]["quantizations"] == ["bf16"]
    assert set(AUDIO_ENGINES[NAME]["vLLM"][0]["quantizations"]) == set(PRECISIONS)
    monkeypatch.setattr(engine, "has_cuda_device", lambda: False)
    for model_engine in ("PyTorch", "vLLM"):
        with pytest.raises(ValueError, match="NVIDIA CUDA"):
            create_audio_model_instance("test", NAME, model_engine=model_engine)
    assert not hub


def test_drafter_and_cache_repair(hub):
    manager = AceMusicCacheManager(match_audio(NAME, "modelscope", "vLLM"))
    root = Path(manager.cache())
    assert not (root / "drafter").exists()
    manager.cache(use_drafter=True)
    assert hub[-1][-1] == {"drafter/config.json", "drafter/model.safetensors"}
    hub.clear()
    manager.cache(use_drafter=True)
    assert not hub
    for missing in ["lm/loop/config.json", "dit/tokenizer/tokenizer.json"]:
        (root / missing).unlink()
        assert not manager.get_cache_status()
        manager.cache()
        assert manager.get_cache_status()
        assert hub.pop()[-1] == {missing}
    tokenizer = root / "lm/tokenizer.json"
    tokenizer.unlink()
    tokenizer.symlink_to("missing")
    assert not manager.get_cache_status()
    manager.cache()
    assert manager.get_cache_status()
    assert hub.pop()[-1] == {"lm/tokenizer.json"}


@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
def test_hub_repairs_only_broken_snapshot_file(monkeypatch, hub, source):
    spec = match_audio(NAME, source, "PyTorch")
    manager = AceMusicCacheManager(spec)
    root = Path(manager.cache())
    name = "decoder/weights.safetensors"
    blob = (root / name).resolve()
    blob.write_bytes(blob.read_bytes()[:-1])
    assert not manager.get_cache_status()
    if source == "modelscope":
        download = Mock()
        monkeypatch.setattr(
            "modelscope_hub.HubApi", lambda: Mock(download_file=download)
        )
        args, force = (spec.model_id, "model", name), {"force": True}
    else:
        download = Mock()
        monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
        args, force = (spec.model_id, name), {"force_download": True}

    def repair(*args, **kwargs):
        _write_file(blob)
        return str(blob)

    download.side_effect = repair
    assert manager.cache() == str(root)
    assert manager.get_cache_status()
    assert hub.pop()[-1] == {name}
    download.assert_called_once_with(*args, revision=spec.model_revision, **force)

    blob.write_bytes(b"truncated")
    download.side_effect = None
    download.return_value = str(blob)
    with pytest.raises(FileNotFoundError, match="decoder/weights"):
        manager.cache()
    assert not manager.get_cache_status()


def test_local_path_never_downloads(hub, tmp_path):
    manager = AceMusicCacheManager(match_audio(NAME, "huggingface", "vLLM", "int4"))
    with pytest.raises(FileNotFoundError, match="lm-int4"):
        manager.cache(str(tmp_path))
    assert not hub
    path = manager.cache()
    hub.clear()
    assert manager.cache(path) == path
    with pytest.raises(FileNotFoundError, match="drafter"):
        manager.cache(path, use_drafter=True)
    assert not hub


def test_reject_unsupported_options_before_download(hub):
    with pytest.raises(ValueError, match="engine"):
        match_audio(NAME, model_engine="MLX")
    with pytest.raises(ValueError, match="quantization"):
        match_audio(NAME, model_engine="PyTorch", quantization="fp8")
    with pytest.raises(ValueError, match="quantization"):
        match_audio(NAME, model_engine="vLLM", quantization="fp4")
    with pytest.raises(ValueError, match="use_drafter"):
        create_audio_model_instance(
            "test",
            NAME,
            model_engine="PyTorch",
            use_drafter=True,
            _xinference_cache_only=True,
        )
    with pytest.raises(ValueError, match="use_drafter"):
        create_audio_model_instance(
            "test",
            NAME,
            model_engine="vLLM",
            use_drafter="invalid",
            _xinference_cache_only=True,
        )
    assert not hub


def test_python_version_checks_selected_runtime(monkeypatch, hub):
    from .. import core, engine

    monkeypatch.setattr(engine, "has_cuda_device", lambda: True)
    monkeypatch.setattr(engine.platform, "system", lambda: "Linux")
    version = Mock(return_value=(3, 11))
    monkeypatch.setattr(core, "get_model_python_version", version)
    with pytest.raises(ValueError, match="Python 3.12"):
        create_audio_model_instance(
            "test",
            NAME,
            model_engine="PyTorch",
            _xinference_model_python_executable="/venv/python",
        )
    version.assert_called_once_with("/venv/python", model_name=NAME)
    assert not hub


def test_cache_only_needs_no_gpu_or_runtime(monkeypatch, hub):
    from ..engine import VLLMAceMusicAudioModel

    monkeypatch.setattr(
        VLLMAceMusicAudioModel, "check_host", Mock(side_effect=AssertionError)
    )
    for value in ("false", "true"):
        model = create_audio_model_instance(
            "test",
            NAME,
            model_engine="vLLM",
            download_hub="modelscope",
            quantization="INT4",
            use_drafter=value,
            _xinference_cache_only=True,
        )
        assert isinstance(model, VLLMAceMusicAudioModel)
        assert ("drafter/config.json" in hub[-1][-1]) == (value == "true")
