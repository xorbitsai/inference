# CI: linux

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ..... import constants
from .....core.supervisor import SupervisorActor
from .... import utils
from ...cache_manager import ImageCacheManager
from ...core import (
    BUILTIN_IMAGE_MODELS,
    create_image_model_instance,
    resolve_image_model_engine,
)
from ..ocr_family import OCR_ENGINES
from ..ocria import LlamaCppOCRiaModel, OCRiaModel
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
    engines = {engine, "llama.cpp"} if name == "OCRia-1" else {engine}
    assert set(OCR_ENGINES[name]) == engines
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


@pytest.mark.parametrize(
    "name, model_format, quantization",
    [
        ("OCRia-1", "pytorch", None),
        ("OCRia-nano-1", "onnx", None),
        ("OCRia-1", "ggufv2", "Q8_0"),
    ],
)
def test_ocria_caches_are_isolated_by_hub(
    monkeypatch, tmp_path, name, model_format, quantization
):
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    caches = {
        spec.model_hub: ImageCacheManager(spec)
        for spec in BUILTIN_IMAGE_MODELS[name]
        if spec.model_format == model_format
        and getattr(spec, "quantization", None) == quantization
    }

    cache_path = caches["huggingface"].get_cache_dir()
    assert cache_path != caches["modelscope"].get_cache_dir()
    directory = Path(cache_path)
    directory.mkdir(parents=True)
    if model_format == "ggufv2":
        for name in ("OCRia-1-Q8_0.gguf", "mmproj-OCRia-1-f16.gguf", "prompt.txt"):
            (directory / name).touch()
    assert caches["huggingface"].get_cache_status()
    assert not caches["modelscope"].get_cache_status()


@pytest.mark.parametrize(
    "hub, revision", [("huggingface", "main"), ("modelscope", "master")]
)
@pytest.mark.parametrize("quantization", [None, "BF16"])
def test_ocria_gguf_registration(monkeypatch, tmp_path, hub, revision, quantization):
    expected_quantization = quantization or "Q8_0"
    model_path = tmp_path / f"OCRia-1-{expected_quantization}.gguf"
    monkeypatch.setattr(ImageCacheManager, "cache_ocr_gguf", lambda _: str(model_path))

    model = create_image_model_instance(
        "ocria-gguf-test",
        "OCRia-1",
        model_format="ggufv2",
        quantization=quantization,
        download_hub=hub,
        enable_virtual_env=True,
        _xinference_skip_runtime_preflight=True,
    )

    assert type(model) is LlamaCppOCRiaModel
    assert model.model_family.model_engine == "llama.cpp"
    assert model.model_family.model_id == "llamaindex/OCRia-1-GGUF"
    assert model.model_family.model_hub == hub
    assert model.model_family.model_revision == revision
    assert model.model_family.quantization == expected_quantization
    assert model.model_family.multimodal_projector == "mmproj-OCRia-1-f16.gguf"
    assert model.model_family.ocr_prompt_file == "prompt.txt"


def test_ocria_gguf_cache_fetches_missing_prompt(monkeypatch, tmp_path):
    family = next(
        spec
        for spec in BUILTIN_IMAGE_MODELS["OCRia-1"]
        if spec.model_hub == "huggingface"
        and getattr(spec, "quantization", None) == "Q8_0"
    )
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    manager = ImageCacheManager(family)
    cache_dir = Path(manager.get_cache_dir())
    cache_dir.mkdir(parents=True)
    model_path = cache_dir / "OCRia-1-Q8_0.gguf"
    model_path.touch()
    (cache_dir / "mmproj-OCRia-1-f16.gguf").touch()
    assert not manager.get_cache_status()

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Official prompt", encoding="utf-8")
    download = Mock(return_value=str(prompt))
    monkeypatch.setattr(utils, "IS_NEW_HUGGINGFACE_HUB", True)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)

    assert manager.cache_ocr_gguf() == str(model_path)
    assert (cache_dir / "prompt.txt").read_text(encoding="utf-8") == "Official prompt"
    assert manager.get_cache_status()
    manager.cache_ocr_gguf()
    download.assert_called_once_with(
        "llamaindex/OCRia-1-GGUF", filename="prompt.txt", revision="main"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version, engine, hub, model_format, quantization",
    [
        ("OCRia-1", None, None, None, None),
        ("OCRia-1--modelscope--pytorch", "transformers", "modelscope", "pytorch", None),
        (
            "OCRia-1--huggingface--ggufv2--BF16",
            "llama.cpp",
            "huggingface",
            "ggufv2",
            "BF16",
        ),
        ("OCRia-nano-1--modelscope--onnx", "onnxruntime", "modelscope", "onnx", None),
    ],
)
async def test_launch_ocria_by_cache_version(
    version, engine, hub, model_format, quantization
):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock(return_value="ocria"))
    assert (
        await SupervisorActor.launch_model_by_version(
            supervisor, "ocria", "image", None, version, n_gpu=None
        )
        == "ocria"
    )
    launch = supervisor.launch_builtin_model.call_args.kwargs
    assert launch["model_name"] == version.split("--", 1)[0]
    assert launch["model_version"] == version
    assert launch["model_engine"] == engine
    assert launch.get("download_hub") == hub
    assert launch["model_format"] == model_format
    assert launch["quantization"] == quantization
    assert "controlnet" not in launch


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version, engine, message",
    [
        ("OCRia-1--huggingface--ggufv2--Q4_K_M", None, "Invalid OCRia model version"),
        (
            "OCRia-1--huggingface--ggufv2--Q8_0",
            "transformers",
            "requires the llama.cpp engine",
        ),
    ],
)
async def test_launch_ocria_by_cache_version_rejects_mismatch(version, engine, message):
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock())
    with pytest.raises(ValueError, match=message):
        await SupervisorActor.launch_model_by_version(
            supervisor, "ocria", "image", engine, version
        )
    supervisor.launch_builtin_model.assert_not_awaited()
