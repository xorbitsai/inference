# Copyright 2022-2026 XProbe Inc.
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

import dataclasses
import sys
import types
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from .. import BUILTIN_IMAGE_MODELS, _install
from ..engine import SGLangImageModel
from ..engine import platform as engine_platform
from ..sglang.core import SGLANG_SUPPORTED_IMAGE_MODELS, SGLangDiffusionModel
from ..utils import MAX_IMAGE_SEED


@pytest.fixture(scope="module", autouse=True)
def setup_builtin_models():
    _install()


def _get_spec(model_name: str):
    return BUILTIN_IMAGE_MODELS[model_name][0]


def test_match_on_linux_with_cuda():
    with (
        patch.object(engine_platform, "system", return_value="Linux"),
        patch.object(
            sys.modules[SGLangImageModel.__module__],
            "has_cuda_device",
            return_value=True,
        ),
    ):
        for model_name in SGLANG_SUPPORTED_IMAGE_MODELS:
            assert SGLangImageModel.match(_get_spec(model_name)) is True
        assert SGLangImageModel.match(_get_spec("sd3-medium")) is False


def test_krea_2_models_are_registered():
    assert {"Krea-2-Raw", "Krea-2-Turbo"} <= set(SGLANG_SUPPORTED_IMAGE_MODELS)


def test_match_rejects_non_linux():
    with (
        patch.object(engine_platform, "system", return_value="Darwin"),
        patch.object(
            sys.modules[SGLangImageModel.__module__],
            "has_cuda_device",
            return_value=True,
        ),
    ):
        assert SGLangImageModel.match(_get_spec("Qwen-Image")) is False


def test_match_rejects_without_cuda():
    with (
        patch.object(engine_platform, "system", return_value="Linux"),
        patch.object(
            sys.modules[SGLangImageModel.__module__],
            "has_cuda_device",
            return_value=False,
        ),
    ):
        assert SGLangImageModel.match(_get_spec("Qwen-Image")) is False


def test_abilities_restricted_to_text2image():
    spec = _get_spec("Qwen-Image")
    original_abilities = list(spec.model_ability)
    assert "image2image" in original_abilities

    model = SGLangDiffusionModel("uid", "/path", model_spec=spec)
    assert model.model_ability == ["text2image"]
    assert model.model_family.model_ability == ["text2image"]
    # the shared builtin spec must stay untouched
    assert spec.model_ability == original_abilities


def test_constructor_rejects_unsupported_features():
    spec = _get_spec("Qwen-Image")
    with pytest.raises(ValueError, match="GGUF"):
        SGLangDiffusionModel(
            "uid", "/path", model_spec=spec, gguf_model_path="/gguf/path"
        )
    with pytest.raises(ValueError, match="Lightning"):
        SGLangDiffusionModel(
            "uid", "/path", model_spec=spec, lightning_model_path="/lightning/path"
        )
    with pytest.raises(ValueError, match="LoRA"):
        SGLangDiffusionModel("uid", "/path", model_spec=spec, lora_model=[object()])
    with pytest.raises(ValueError, match="Controlnet"):
        SGLangDiffusionModel("uid", "/path", model_spec=spec, controlnet=("canny",))


@pytest.fixture
def fake_sglang_sampling_params():
    @dataclasses.dataclass
    class FakeSamplingParams:
        prompt: Optional[str] = None
        negative_prompt: Optional[str] = None
        width: Optional[int] = None
        height: Optional[int] = None
        num_inference_steps: Optional[int] = None
        guidance_scale: float = 1.0
        seed: int = 42
        num_outputs_per_prompt: int = 1
        save_output: bool = True
        return_frames: bool = False
        request_id: Optional[str] = None
        image_path: Optional[list[str]] = None

    mod = types.ModuleType("sglang.multimodal_gen.configs.sample.sampling_params")
    mod.SamplingParams = FakeSamplingParams
    minimax_mod = types.ModuleType(
        "sglang.multimodal_gen.configs.sample.minimax_h3_image"
    )

    @dataclasses.dataclass
    class FakeMiniMaxSamplingParams(FakeSamplingParams):
        min_generation_area: Optional[int] = None
        true_cfg_scale: Optional[float] = None
        quality: Optional[str] = None
        generator_device: Optional[str] = None
        prompt_path: Optional[str] = None
        output_path: Optional[str] = None
        output_file_name: Optional[str] = None
        return_file_paths_only: bool = False

    minimax_mod.MiniMaxH3ImageSamplingParams = FakeMiniMaxSamplingParams
    fake_modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.multimodal_gen": types.ModuleType("sglang.multimodal_gen"),
        "sglang.multimodal_gen.configs": types.ModuleType(
            "sglang.multimodal_gen.configs"
        ),
        "sglang.multimodal_gen.configs.sample": types.ModuleType(
            "sglang.multimodal_gen.configs.sample"
        ),
        "sglang.multimodal_gen.configs.sample.sampling_params": mod,
        "sglang.multimodal_gen.configs.sample.minimax_h3_image": minimax_mod,
    }
    to_restore = {name: sys.modules.get(name) for name in fake_modules}
    sys.modules.update(fake_modules)
    try:
        yield FakeSamplingParams
    finally:
        for name, orig in to_restore.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def test_build_sampling_params(fake_sglang_sampling_params):
    spec = _get_spec("Qwen-Image")
    model = SGLangDiffusionModel("uid", "/path", model_spec=spec)

    params = model._build_sampling_params(
        "a cat",
        2,
        512,
        768,
        {
            "guidance_scale": 1,
            "true_cfg_scale": 1,  # diffusers-only, should be dropped
            "num_inference_steps": 20,
            "seed": 123,
            "use_lightning": False,
        },
    )
    assert params["prompt"] == "a cat"
    assert params["width"] == 512
    assert params["height"] == 768
    assert params["num_outputs_per_prompt"] == 2
    assert params["seed"] == 123
    assert params["num_inference_steps"] == 20
    assert params["save_output"] is False
    assert params["return_frames"] is True
    assert "true_cfg_scale" not in params
    assert "use_lightning" not in params
    with pytest.raises(InvalidModelRequestError, match="Launch the model"):
        model._build_sampling_params("a cat", 2, 512, 768, {"use_lightning": True})


@pytest.mark.parametrize(
    ("model_name", "xinference_scale", "sglang_scale"),
    [("Krea-2-Turbo", 0.0, 1.0), ("Krea-2-Raw", 3.5, 4.5)],
)
def test_krea_2_guidance_scale_translation(
    fake_sglang_sampling_params, model_name, xinference_scale, sglang_scale
):
    model = SGLangDiffusionModel("uid", "/path", model_spec=_get_spec(model_name))
    params = model._build_sampling_params(
        "a cat", 1, 1024, 1024, {"guidance_scale": xinference_scale}
    )
    assert params["guidance_scale"] == sglang_scale


def test_build_sampling_params_stringifies_uuid(fake_sglang_sampling_params):
    import uuid

    spec = _get_spec("Qwen-Image")
    model = SGLangDiffusionModel("uid", "/path", model_spec=spec)
    request_id = uuid.uuid4()
    params = model._build_sampling_params(
        "a cat", 1, 512, 512, {"request_id": request_id}
    )
    assert params["request_id"] == str(request_id)


@pytest.mark.parametrize("seed", [None, -1])
def test_build_sampling_params_random_seed(fake_sglang_sampling_params, seed):
    spec = _get_spec("Qwen-Image")
    model = SGLangDiffusionModel("uid", "/path", model_spec=spec)
    params = model._build_sampling_params("a cat", 1, 512, 512, {"seed": seed})
    assert isinstance(params["seed"], int)
    assert params["seed"] >= 0


def test_extract_images():
    @dataclasses.dataclass
    class FakeResult:
        frames: Any = None

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    images = SGLangDiffusionModel._extract_images(FakeResult(frames=[frame]))
    assert len(images) == 1
    assert images[0].size == (8, 8)

    images = SGLangDiffusionModel._extract_images(
        [FakeResult(frames=[frame]), FakeResult(frames=[frame])]
    )
    assert len(images) == 2

    with pytest.raises(RuntimeError, match="failed"):
        SGLangDiffusionModel._extract_images(None)

    with pytest.raises(RuntimeError, match="no images"):
        SGLangDiffusionModel._extract_images(FakeResult(frames=[]))


def test_builtin_specs_have_sglang_virtualenv_marker():
    for model_name in SGLANG_SUPPORTED_IMAGE_MODELS:
        for spec in BUILTIN_IMAGE_MODELS[model_name]:
            packages = spec.virtualenv.packages if spec.virtualenv else []
            assert any(
                "sglang" in pkg and '#engine# == "SGLang"' in pkg for pkg in packages
            ), f"{model_name} misses sglang virtualenv marker"


@pytest.mark.asyncio
async def test_concurrent_generations_keep_results_separate(
    fake_sglang_sampling_params, monkeypatch
):
    import asyncio
    import threading

    from ..sglang import core

    model = SGLangDiffusionModel("uid", "/path", model_spec=_get_spec("Qwen-Image"))
    barrier = threading.Barrier(2, timeout=5)

    def generate(sampling_params_kwargs):
        # Both independent requests must enter the native client before either
        # finishes. A serialized wrapper would break the barrier.
        barrier.wait()
        color = sampling_params_kwargs["seed"]
        return types.SimpleNamespace(frames=[Image.new("RGB", (2, 2), (color, 0, 0))])

    model._model = types.SimpleNamespace(generate=generate)
    monkeypatch.setattr(core, "handle_image_result", lambda fmt, images: images)
    assert model.allow_batch is True
    first, second = await asyncio.gather(
        model.text_to_image("first", seed=10),
        model.text_to_image("second", seed=20),
    )
    assert first[0].getpixel((0, 0)) == (10, 0, 0)
    assert second[0].getpixel((0, 0)) == (20, 0, 0)


def test_load_preserves_native_batching_settings(monkeypatch):
    @dataclasses.dataclass
    class ServerArgs:
        batching_max_size: int = 1
        batching_delay_ms: float = 0

    received = {}

    def from_pretrained(**kwargs):
        received.update(kwargs)
        return object()

    generator = types.SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen",
        types.SimpleNamespace(DiffGenerator=generator),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen.runtime.server_args",
        types.SimpleNamespace(ServerArgs=ServerArgs),
    )
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.5.20")
    model = SGLangDiffusionModel(
        "uid",
        "/path",
        model_spec=_get_spec("Qwen-Image"),
        batching_max_size=4,
        batching_delay_ms=5,
    )
    model.load()
    assert received == {
        "model_path": "/path",
        "batching_max_size": 4,
        "batching_delay_ms": 5,
    }
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.5.9")
    with pytest.raises(ImportError, match="0.5.20"):
        model.load()


@pytest.mark.parametrize(
    "hub,model_id,revision",
    [
        ("huggingface", "MiniMaxAI/MiniMax-H3-Image", "main"),
        ("modelscope", "MiniMax/MiniMax-H3-Image", "master"),
    ],
)
def test_minimax_factory_loads_native_checkpoint(
    monkeypatch, tmp_path, hub, model_id, revision
):
    from ..cache_manager import ImageCacheManager
    from ..core import create_image_model_instance
    from ..engine_family import IMAGE_ENGINES, generate_engine_config_by_model_name

    spec = next(
        item
        for item in BUILTIN_IMAGE_MODELS["MiniMax-H3-Image"]
        if item.model_hub == hub
    )
    original = spec.dict()
    monkeypatch.setattr(engine_platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine_platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(engine_platform, "libc_ver", lambda: ("glibc", "2.34"))
    monkeypatch.setattr(
        "xinference.utils.get_model_python_version", lambda *args, **kwargs: (3, 12)
    )
    monkeypatch.setattr(
        sys.modules[SGLangImageModel.__module__], "has_cuda_device", lambda: True
    )
    engines = {}
    generate_engine_config_by_model_name(spec, target_engines=engines)
    monkeypatch.setitem(IMAGE_ENGINES, spec.model_name, engines[spec.model_name])
    cached = []

    def cache(manager):
        cached.append(manager._model_family)
        return str(tmp_path)

    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.0.0")

    @dataclasses.dataclass
    class ServerArgs:
        dit_layerwise_offload: bool = False

    calls = []
    generator = types.SimpleNamespace(
        from_pretrained=lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen",
        types.SimpleNamespace(DiffGenerator=generator),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen.runtime.server_args",
        types.SimpleNamespace(ServerArgs=ServerArgs),
    )

    model = create_image_model_instance(
        "minimax-sglang",
        spec.model_name,
        model_engine="SGLang",
        download_hub=hub,
        enable_virtual_env=False,
        dit_layerwise_offload=True,
    )
    assert isinstance(model, SGLangImageModel)
    assert model.model_ability == ["text2image", "image2image"]
    assert model.model_family.model_engine == "SGLang"
    assert len(cached) == 1
    assert cached[0].cache_name == f"MiniMax-H3-Image-sglang--{hub}--{revision}"
    assert cached[0].model_hub == hub
    assert cached[0].model_id == model_id
    assert cached[0].model_revision == revision
    assert spec.dict() == original

    model.load()
    assert calls == [{"model_path": str(tmp_path), "dit_layerwise_offload": True}]


@pytest.mark.parametrize("version", ["0.5.23", "1.0.0rc1"])
def test_minimax_load_requires_stable_sglang(monkeypatch, version):
    monkeypatch.setattr("importlib.metadata.version", lambda name: version)
    model = SGLangDiffusionModel(
        "minimax-sglang", "/native", model_spec=_get_spec("MiniMax-H3-Image")
    )
    with pytest.raises(
        ImportError, match=r"MiniMax-H3-Image requires sglang\[diffusion\]>=1\.0\.0"
    ):
        model.load()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seed,expected",
    [(42, [42, 43]), ([7, 11], [7, 11]), (MAX_IMAGE_SEED, [MAX_IMAGE_SEED, 0])],
)
async def test_minimax_multiple_outputs_use_single_image_requests(
    fake_sglang_sampling_params, seed, expected
):
    model = SGLangDiffusionModel(
        "minimax-sglang", "/native", model_spec=_get_spec("MiniMax-H3-Image")
    )
    calls = []

    def generate(sampling_params_kwargs):
        params = sampling_params_kwargs
        assert params["num_outputs_per_prompt"] == 1
        assert params.get("num_inference_steps", 6) == 6
        assert params.get("guidance_scale", 1) == 1
        assert params["min_generation_area"] == 1024**2
        assert "image_path" not in params
        calls.append(params)
        return types.SimpleNamespace(frames=[Image.new("RGB", (8, 8))])

    model._model = types.SimpleNamespace(generate=generate)
    result = await model.text_to_image(
        "a teapot",
        n=2,
        seed=seed,
        size="512*768",
        response_format="b64_json",
        min_generation_area=1024**2,
    )
    assert len(result["data"]) == len(calls) == 2
    assert [call["seed"] for call in calls] == expected
    assert all((call["width"], call["height"]) == (512, 768) for call in calls)


@pytest.mark.asyncio
async def test_minimax_edits_ordered_references_and_cleans_up_files(
    fake_sglang_sampling_params,
):
    model = SGLangDiffusionModel(
        "minimax-sglang", "/native", model_spec=_get_spec("MiniMax-H3-Image")
    )
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    source_images = [Image.new("RGB", (192, 128), color) for color in colors]
    calls = []

    def generate(sampling_params_kwargs):
        params = sampling_params_kwargs
        assert params["prompt"] == "arrange these in order"
        assert (params["width"], params["height"]) == (192, 128)
        assert "negative_prompt" not in params
        paths = [Path(path) for path in params["image_path"]]
        received_colors = []
        for path in paths:
            with Image.open(path) as image:
                received_colors.append(image.getpixel((0, 0)))
        assert received_colors == colors
        calls.append(paths)
        return types.SimpleNamespace(frames=[Image.new("RGB", (8, 8))])

    model._model = types.SimpleNamespace(generate=generate)
    result = await model.image_to_image(
        source_images[:2],
        "arrange these in order",
        n=2,
        response_format="b64_json",
        reference_images=source_images[2:],
        negative_prompt=" ",
    )
    assert len(result["data"]) == len(calls) == 2
    assert all(not path.exists() for paths in calls for path in paths)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"num_inference_steps": 7},
        {"guidance_scale": 2},
        {"true_cfg_scale": 2},
        {"negative_prompt": ""},
    ],
)
async def test_minimax_rejects_unsupported_sampling_options(
    fake_sglang_sampling_params, options
):
    model = SGLangDiffusionModel(
        "minimax-sglang", "/native", model_spec=_get_spec("MiniMax-H3-Image")
    )
    model._model = object()
    with pytest.raises(InvalidModelRequestError, match=next(iter(options))):
        await model.text_to_image("a teapot", **options)


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [0, -1, None, True, 1.5, "2"])
async def test_invalid_n_is_rejected_before_generation(n):
    model = SGLangDiffusionModel("uid", "/path", model_spec=_get_spec("Qwen-Image"))

    def generate(sampling_params_kwargs):
        raise AssertionError("generation must not start")

    model._model = types.SimpleNamespace(generate=generate)
    with pytest.raises(InvalidModelRequestError, match="n must be a positive integer"):
        await model.text_to_image("a cat", n=n)
