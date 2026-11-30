# CI: linux

from pathlib import Path

import pytest

from ..... import constants
from ...cache_manager import ImageCacheManager
from ...core import (
    BUILTIN_IMAGE_MODELS,
    create_image_model_instance,
    resolve_image_model_engine,
)
from ..ocr_family import OCR_ENGINES
from ..ocria import OCRiaModel
from ..ocria_nano import OCRiaNanoModel


@pytest.mark.parametrize(
    "hub, revision", [("huggingface", "main"), ("modelscope", "master")]
)
@pytest.mark.parametrize(
    "name, engine, model_format, model_class",
    [
        ("OCRia-1", "transformers", "pytorch", OCRiaModel),
        ("OCRia-nano-1", "onnxruntime", "onnx", OCRiaNanoModel),
    ],
)
def test_ocria_registration(
    monkeypatch, tmp_path, name, engine, model_format, model_class, hub, revision
):
    def cache(manager):
        assert manager._model_family.model_hub == hub
        assert manager._model_family.model_revision == revision
        return str(tmp_path)

    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    assert set(OCR_ENGINES[name]) == {engine}
    assert resolve_image_model_engine(name) == engine

    model = create_image_model_instance(
        "ocria-test",
        name,
        download_hub=hub,
        model_format=model_format,
        enable_virtual_env=False,
        _xinference_skip_runtime_preflight=True,
    )

    assert type(model) is model_class
    assert model.model_ability == ["ocr"]
    assert model.model_family.model_id == f"llamaindex/{name}"
    assert model.model_family.model_format == model_format
    assert model.model_family.model_engine == engine


@pytest.mark.parametrize("name", ["OCRia-1", "OCRia-nano-1"])
def test_ocria_caches_are_isolated_by_hub(monkeypatch, tmp_path, name):
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    caches = {
        spec.model_hub: ImageCacheManager(spec) for spec in BUILTIN_IMAGE_MODELS[name]
    }

    cache_path = caches["huggingface"].get_cache_dir()
    assert cache_path != caches["modelscope"].get_cache_dir()
    Path(cache_path).mkdir(parents=True)
    assert caches["huggingface"].get_cache_status()
    assert not caches["modelscope"].get_cache_status()
