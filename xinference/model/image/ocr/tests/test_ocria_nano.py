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

import io
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from .. import ocria_nano
from ..ocria_nano import OCRiaNanoModel


@pytest.fixture
def cached_model(tmp_path, monkeypatch):
    weights = tmp_path / "modelscope" / "snapshots" / "master"
    weights.mkdir(parents=True)
    for filename in ocria_nano._MODEL_FILES:
        (weights / filename).touch()
    runtime = tmp_path / "libonnxruntime.so"
    runtime.touch()
    monkeypatch.setenv("ORT_DYLIB_PATH", str(runtime))
    monkeypatch.setenv("LITEPARSE_MODEL_DIR", str(tmp_path / "old-models"))
    monkeypatch.setattr(ocria_nano, "_bound_model_path", None)
    monkeypatch.setattr(ocria_nano, "_bound_model_dir", None)
    return weights


def _install_fake_liteparse(
    monkeypatch, backend="ocria-nano", *, broken_config=False, fail_parse=False
):
    liteparse = ModuleType("liteparse")
    instances = []

    class FakeParser:
        def __init__(self, **kwargs):
            instances.append(self)
            self.kwargs = kwargs
            self.images = []
            self._native = SimpleNamespace(config=SimpleNamespace(ocr_backend=backend))

        def get_config(self):
            if broken_config:
                raise AttributeError(name="keep_clipped_text")
            return self._native.config

        def parse(self, data):
            if fail_parse:
                raise RuntimeError("failed to load ONNX weights")
            with Image.open(io.BytesIO(data)) as image:
                self.images.append((image.size, image.mode, image.getpixel((0, 0))))
            return SimpleNamespace(text="Text\n\n| Item | Total |\n| --- | --- |")

    liteparse.LiteParse = FakeParser
    monkeypatch.setitem(sys.modules, "liteparse", liteparse)
    return instances


@pytest.mark.parametrize("broken_config", [False, True])
def test_ocria_nano_uses_selected_local_weights(
    monkeypatch, cached_model, broken_config
):
    instances = _install_fake_liteparse(monkeypatch, broken_config=broken_config)
    model = OCRiaNanoModel(
        "nano",
        str(cached_model),
        device="cpu",
        model_spec=SimpleNamespace(model_ability=["ocr"]),
    )
    model.load()

    assert model.model_ability == ["ocr"]
    model_dir = Path(os.environ["LITEPARSE_MODEL_DIR"]) / "ocria-nano"
    assert model_dir.resolve() == cached_model
    assert instances[0].kwargs == {
        "ocr_enabled": True,
        "ocr_backend": "ocria-nano",
        "ocr_failure_fatal": True,
        "output_format": "markdown",
        "image_mode": "off",
        "keep_headers_footers": True,
        "quiet": True,
        "table_model": cached_model / "tablenet.onnx",
    }
    page = Image.new("L", (100, 200), 150)
    assert model.ocr(page) == "Text\n\n| Item | Total |\n| --- | --- |"
    assert instances[0].images == [
        ((64, 64), "RGB", (255, 255, 255)),
        ((100, 200), "RGB", (150, 150, 150)),
    ]
    model.load()
    assert len(instances) == 1


def test_ocria_nano_refuses_a_different_snapshot_in_the_same_process(
    monkeypatch, cached_model, tmp_path
):
    instances = _install_fake_liteparse(monkeypatch)
    OCRiaNanoModel("first", str(cached_model)).load()
    OCRiaNanoModel("replica", str(cached_model)).load()
    with pytest.raises(RuntimeError, match="separate model process"):
        OCRiaNanoModel("other", str(tmp_path / "huggingface")).load()
    assert len(instances) == 2


def test_ocria_nano_rejects_an_unexpected_backend(monkeypatch, cached_model):
    instances = _install_fake_liteparse(monkeypatch, backend="tesseract")
    with pytest.raises(RuntimeError, match="Expected LiteParse backend ocria-nano"):
        OCRiaNanoModel("nano", str(cached_model)).load()
    assert instances[0].images == []


def test_ocria_nano_fails_startup_when_runtime_inference_fails(
    monkeypatch, cached_model
):
    _install_fake_liteparse(monkeypatch, fail_parse=True)
    model = OCRiaNanoModel("nano", str(cached_model))
    with pytest.raises(RuntimeError, match="failed to load ONNX weights"):
        model.load()


def test_ocria_nano_rejects_missing_weights_and_non_cpu_device(cached_model):
    (cached_model / "router.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="router.onnx"):
        OCRiaNanoModel("nano", str(cached_model)).load()
    with pytest.raises(ValueError, match="requires device='cpu'"):
        OCRiaNanoModel("nano", str(cached_model), device="cuda")
