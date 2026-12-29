# CI: linux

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

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle
import pytest

from ..... import constants
from .....core.utils import filter_virtualenv_packages_by_markers
from .... import utils
from ....cache_manager import CacheManager
from ...cache_manager import ImageCacheManager
from ...core import (
    BUILTIN_IMAGE_MODELS,
    create_image_model_instance,
    resolve_image_model_engine,
)
from ..dt_ocr import DTOCRModel, VLLMDTOCRModel
from ..dt_ocr_cache import LAYOUT_FILES, RECOGNITION_FILES, layout_path
from ..ocr_family import OCR_ENGINES

NAME = "DT-OCR-1.0"


def _snapshot(directory: Path, files: dict) -> str:
    # Sparse files exercise real stat and symlink checks without storing weights.
    directory.mkdir(parents=True, exist_ok=True)
    for name, size in files.items():
        with (directory / name).open("wb") as stream:
            if size is None:
                stream.write(b"{}" if name.endswith(".json") else b"{{ messages }}")
            else:
                stream.truncate(size)
    return str(directory)


@pytest.fixture
def download(monkeypatch, tmp_path):
    monkeypatch.delenv("DTOCR_LAYOUT_MODEL", raising=False)
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(CacheManager, "is_initialized", False)
    monkeypatch.setattr(utils, "IS_NEW_HUGGINGFACE_HUB", True)
    monkeypatch.setitem(
        sys.modules,
        "modelscope.hub.snapshot_download",
        SimpleNamespace(snapshot_download=Mock()),
    )
    fetch = Mock(side_effect=AssertionError("Unexpected download"))
    monkeypatch.setattr(utils, "retry_snapshot_download", fetch)
    return fetch


@pytest.mark.parametrize(
    "engine, model_class",
    [("transformers", DTOCRModel), ("vllm", VLLMDTOCRModel)],
)
def test_registration_and_actor_serialization(tmp_path, download, engine, model_class):
    assert set(OCR_ENGINES[NAME]) == {"transformers", "vllm"}
    assert resolve_image_model_engine(NAME) == "transformers"
    download.side_effect = [_snapshot(tmp_path / "main", RECOGNITION_FILES)]
    for virtualenv in (True, False):
        model = create_image_model_instance(
            "dt-test",
            NAME,
            model_engine=engine,
            model_format="pytorch",
            download_hub="modelscope",
            enable_virtual_env=virtualenv,
            _xinference_skip_runtime_preflight=True,
        )
        # Xoscar serializes the instance before load() initializes process-local locks.
        model = cloudpickle.loads(cloudpickle.dumps(model))
        assert type(model) is model_class
        assert model.model_ability == ["ocr"]
        family = model.model_family
        assert family.model_family == "ocr"
        assert family.model_format == "pytorch"
        assert family.model_engine == engine
        assert family.model_hub == "huggingface"
        assert family.model_revision == "main"
        assert family.model_id == "inclusionAI/DT-OCR-1.0"
        assert ImageCacheManager(family).get_cache_status()

    packages = filter_virtualenv_packages_by_markers(
        family.virtualenv.packages, engine, None
    )
    assert not any("dtocr" in p.lower() or "ant-research/DT-OCR" in p for p in packages)
    assert any(p.startswith("vllm==") for p in packages) == (engine == "vllm")
    assert ("#system_torch#" in packages) == (engine == "transformers")
    download.assert_called_once()
    assert download.call_args.args[3] == family.model_id
    assert download.call_args.kwargs["revision"] == "main"


@pytest.mark.parametrize(
    "options", [{"model_engine": "sglang"}, {"model_format": "ggufv2"}]
)
def test_unsupported_launch_does_not_download(options, download):
    with pytest.raises(ValueError, match="DT-OCR-1.0"):
        create_image_model_instance("dt-test", NAME, enable_virtual_env=True, **options)
    download.assert_not_called()


@pytest.mark.parametrize(
    "filename, content",
    [
        ("model.safetensors", b"truncated"),
        ("processor_config.json", None),
        ("config.json", b'{"model_type":'),
        ("tokenizer_config.json", b""),
    ],
)
def test_reject_incomplete_recognition_checkpoint(filename, content, download):
    manager = ImageCacheManager(BUILTIN_IMAGE_MODELS[NAME][0])
    directory = Path(manager.get_cache_dir())
    _snapshot(directory, RECOGNITION_FILES)
    assert manager.get_cache_status()
    file = directory / filename
    if content is None:
        file.unlink()
    else:
        file.write_bytes(content)
    assert not manager.get_cache_status()
    with pytest.raises(ValueError, match="Incomplete DT-OCR-1.0"):
        DTOCRModel("dt-test", str(directory)).load()
    download.assert_not_called()


@pytest.mark.parametrize("shared", [True, False])
def test_incomplete_recognition_download(tmp_path, download, monkeypatch, shared):
    monkeypatch.setattr(utils, "IS_NEW_HUGGINGFACE_HUB", shared)
    manager = ImageCacheManager(BUILTIN_IMAGE_MODELS[NAME][0])
    destination = Path(manager.get_cache_dir())
    source = tmp_path / "partial" if shared else destination
    download.side_effect = [_snapshot(source, RECOGNITION_FILES)]
    (source / "config.json").unlink()
    with pytest.raises(ValueError, match="Incomplete DT-OCR-1.0"):
        manager.cache()
    assert not manager.get_cache_status()
    if shared:
        assert not (destination / "model.safetensors").exists()


def test_local_layout_override_precedes_environment(tmp_path, monkeypatch, download):
    local = _snapshot(tmp_path / "local", LAYOUT_FILES)
    default = _snapshot(tmp_path / "default", LAYOUT_FILES)
    monkeypatch.setenv("DTOCR_LAYOUT_MODEL", default)
    assert layout_path(None) == default
    assert layout_path(local) == local
    Path(local, "inference.pdiparams").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Incomplete PP-DocLayoutV4"):
        layout_path(local)
    Path(default, "inference.yml").unlink()
    with pytest.raises(ValueError, match="Incomplete PP-DocLayoutV4"):
        layout_path(None)
    download.assert_not_called()


@pytest.mark.parametrize("source", ["available", "missing", "partial"])
def test_layout_download_priority_and_reuse(tmp_path, download, source):
    ms = _snapshot(tmp_path / "ms", LAYOUT_FILES)
    hf = _snapshot(tmp_path / "hf", LAYOUT_FILES)
    if source == "partial":
        Path(ms, "inference.json").unlink()

    def snapshot(*args, revision, **kwargs):
        if revision == "main":
            return hf
        if source == "missing":
            raise OSError("offline")
        return ms

    download.side_effect = snapshot
    # Two simultaneous document requests share the same cache and file lock.
    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(layout_path, [None, None])
    assert first == second == layout_path(None)
    expected = [("master", "allow_file_pattern")]
    if source != "available":
        expected.append(("main", "allow_patterns"))
    for call, (revision, key) in zip(download.call_args_list, expected, strict=True):
        assert call.args[3] == "PaddlePaddle/PP-DocLayoutV4"
        assert call.kwargs["revision"] == revision
        assert set(call.kwargs[key]) == set(LAYOUT_FILES)
    expected_dir = ms if source == "available" else hf
    for name in LAYOUT_FILES:
        assert Path(first, name).samefile(Path(expected_dir, name))


def test_incomplete_layout_snapshots_do_not_publish_a_cache(tmp_path, download):
    incomplete = _snapshot(tmp_path / "incomplete", LAYOUT_FILES)
    Path(incomplete, "inference.pdiparams").write_bytes(b"truncated")
    download.side_effect = [incomplete, incomplete]
    with pytest.raises(ValueError, match="Incomplete PP-DocLayoutV4"):
        layout_path(None)
    assert download.call_count == 2
    assert not list((tmp_path / "cache").rglob("inference.*"))
