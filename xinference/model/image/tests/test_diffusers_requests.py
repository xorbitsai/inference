# CI: linux

import asyncio
import contextlib
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ....types import LoRA
from ..core import match_diffusion
from ..stable_diffusion.core import DiffusionModel


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 2])
async def test_text_to_image_uses_pipeline(n):
    spec = SimpleNamespace(
        model_ability=["text2image"],
        default_generate_config={"num_inference_steps": 12},
    )
    model = DiffusionModel("test", model_spec=spec)
    model._get_latents = Mock(return_value=None)
    model._call_model = Mock(return_value={"data": ["image"] * n})

    result = await model.text_to_image(
        "a cat", n=n, size="512*768", response_format="b64_json", seed=42
    )

    assert result == {"data": ["image"] * n}
    model._call_model.assert_called_once_with(
        prompt="a cat",
        num_images_per_prompt=n,
        response_format="b64_json",
        num_inference_steps=12,
        width=512,
        height=768,
        seed=42,
        loras=None,
    )


class _StartsFromImage:
    # Like the image-to-image pipelines of SD 1.5 and SDXL.
    def __call__(self, prompt=None, image=None, strength=0.3, **kwargs):
        pass


class _ReadsImage:
    # Like Qwen-Image-Layered.
    def __call__(self, image=None, prompt=None, resolution=640):
        pass


@pytest.mark.parametrize(
    "pipeline, options, image_size, width_height",
    [
        (_StartsFromImage, {"size": "96*64"}, (96, 64), (96, 64)),
        (_StartsFromImage, {}, (50, 40), (50, 40)),
        # The result is cut back to the size of the image before the padding.
        (
            _StartsFromImage,
            {"size": "96*64", "padding_image_to_multiple": 16},
            (64, 48),
            (64, 48),
        ),
        (_ReadsImage, {"size": "96*64"}, (50, 40), (96, 64)),
    ],
)
def test_image_to_image_size(pipeline, options, image_size, width_height):
    spec = match_diffusion("stable-diffusion-xl-base-1.0")
    model = DiffusionModel("test", model_spec=spec)
    model._get_model = Mock(return_value=pipeline())
    model._call_model = Mock(return_value={"data": ["image"]})
    image = Image.new("RGB", (50, 40))

    for images in (image, [image, image]):
        model.image_to_image(images, "a cat", **options)

        kwargs = model._call_model.call_args.kwargs
        passed = kwargs["image"] if isinstance(images, list) else [kwargs["image"]]
        assert {img.size for img in passed} == {image_size}
        assert (kwargs["width"], kwargs["height"]) == width_height


def test_image_to_image_keeps_latents():
    spec = match_diffusion("stable-diffusion-xl-base-1.0")
    model = DiffusionModel("test", model_spec=spec)
    model._get_model = Mock(return_value=_StartsFromImage())
    model._call_model = Mock(return_value={"data": ["image"]})
    # The second pass of Hires Fix starts from latents.
    latents = torch.zeros(2, 4, 12, 8)

    model.image_to_image(latents, "a cat", size="64*96")

    assert model._call_model.call_args.kwargs["image"] is latents


@pytest.mark.asyncio
@pytest.mark.parametrize("ability", ["text_to_image", "image_to_image", "inpainting"])
@pytest.mark.parametrize("n", [0, -1, None, True, 1.5, "2"])
async def test_invalid_n_is_rejected_before_generation(ability, n):
    spec = SimpleNamespace(
        model_ability=["text2image", "image2image", "inpainting"],
        default_generate_config={},
    )
    model = DiffusionModel("test", model_spec=spec)
    model._model = Mock()
    model._get_model = Mock()
    model._call_model = Mock(return_value={"data": ["image"]})
    args = {
        "text_to_image": ("a cat",),
        "image_to_image": (Mock(),),
        "inpainting": (Mock(), Mock()),
    }[ability]

    with pytest.raises(InvalidModelRequestError, match="n must be a positive integer"):
        result = getattr(model, ability)(*args, n=n)
        if asyncio.iscoroutine(result):
            await result
    model._call_model.assert_not_called()
    model._get_model.assert_not_called()


def test_inpainting_applies_default_generate_config():
    spec = SimpleNamespace(
        model_ability=["inpainting"],
        default_generate_config={"num_inference_steps": 4, "guidance_scale": 1.0},
    )
    model = DiffusionModel("test", model_spec=spec)
    model._model = Mock()
    model._patch_prepare_latents = Mock(return_value=contextlib.nullcontext())
    model._call_model = Mock(return_value={"data": ["image"]})
    image, mask = Mock(), Mock()

    model.inpainting(
        image,
        mask,
        prompt="a cat",
        size="512*768",
        response_format="b64_json",
        guidance_scale=3.5,
        strength=None,
    )

    model._call_model.assert_called_once_with(
        image=image,
        mask_image=mask,
        prompt="a cat",
        num_images_per_prompt=1,
        response_format="b64_json",
        model=model._model,
        num_inference_steps=4,
        guidance_scale=3.5,
        width=512,
        height=768,
    )


@pytest.mark.parametrize(
    "name,gpus,option",
    [
        # its text encoder is quantized by default
        ("FLUX.1-dev", 1, None),
        ("FLUX.1-dev", 1, "cpu_offload"),
        ("FLUX.1-dev", 1, "sequential_cpu_offload"),
        # and so are the text encoder and transformer here
        ("sd3.5-large", 1, None),
        ("sd3.5-large", 1, "cpu_offload"),
        ("stable-diffusion-xl-base-1.0", 2, None),
        ("stable-diffusion-xl-base-1.0", 2, "cpu_offload"),
        ("stable-diffusion-xl-base-1.0", 2, "sequential_cpu_offload"),
    ],
)
def test_cpu_offloading_is_not_combined_with_a_device_map(
    monkeypatch, name, gpus, option
):
    from ..stable_diffusion import core

    class FakeComponent:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

    class FakePipeline:
        def __init__(self, device_map):
            self.hf_device_map = device_map
            self.offloaded = None

        @classmethod
        def from_pretrained(cls, path, device_map=None, **kwargs):
            return cls(device_map)

        def _offload(self, option):
            if self.hf_device_map is not None:
                raise ValueError("a device map is active")  # as Diffusers does
            self.offloaded = option

        def enable_model_cpu_offload(self):
            self._offload("cpu_offload")

        def enable_sequential_cpu_offload(self):
            self._offload("sequential_cpu_offload")

    def get_quantize_config(self, method, quantization, module):
        self._has_bnb_quantization = True

    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(AutoPipelineForText2Image=FakePipeline),
    )
    monkeypatch.setattr(core, "gpu_count", lambda: gpus)
    monkeypatch.setattr(DiffusionModel, "_get_layer_cls", lambda *_: FakeComponent)
    monkeypatch.setattr(DiffusionModel, "_get_quantize_config", get_quantize_config)
    spec = match_diffusion(name)
    kwargs = dict(spec.default_model_config or {})
    if option:
        kwargs[option] = True
    model = DiffusionModel("uid", "/models/image", model_spec=spec, **kwargs)
    model.load()

    assert model._model.offloaded == option
    assert model._model.hf_device_map == (None if option else "balanced")


@pytest.mark.parametrize("quantization", ["4-bit", "nf4"])
def test_sequential_cpu_offload_refuses_4bit_weights(quantization):
    spec = match_diffusion("sd3.5-large")
    model = DiffusionModel("uid", model_spec=spec, sequential_cpu_offload=True)
    with pytest.raises(ValueError, match="use cpu_offload"):
        model._get_quantize_config("bnb", quantization, "diffusers.models")


@pytest.mark.parametrize("mode", ["RGBA", "LA", "L", "P"])
def test_inpainting_converts_image_to_rgb(mode):
    spec = SimpleNamespace(model_ability=["inpainting"], default_generate_config={})
    model = DiffusionModel("test", model_spec=spec)
    model._model = SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(input_channels=3))
    )
    model._patch_prepare_latents = Mock(return_value=contextlib.nullcontext())
    model._call_model = Mock(return_value={"data": ["image"]})
    image = Image.new(mode, (64, 48))
    mask = Image.new("L", (64, 48))

    model.inpainting(image, mask, prompt="a cat", size="64*48")

    kwargs = model._call_model.call_args.kwargs
    assert kwargs["image"].mode == "RGB"
    assert kwargs["image"].size == (64, 48)
    assert kwargs["mask_image"] is mask


@pytest.mark.parametrize("size", ["100*75", ""])
@pytest.mark.parametrize("mask_size", [(100, 75), (50, 38)])
@pytest.mark.parametrize("unet, padded", [(Mock(), (104, 80)), (None, (112, 80))])
def test_inpainting_pads_an_image_of_any_size(size, mask_size, unet, padded):
    spec = SimpleNamespace(model_ability=["inpainting"], default_generate_config={})
    model = DiffusionModel("test", model_spec=spec)
    model._model = SimpleNamespace(unet=unet)
    model._patch_prepare_latents = Mock(return_value=contextlib.nullcontext())
    model._call_model = Mock(return_value={"data": ["image"]})
    mask = Image.new("L", mask_size, 255)

    model.inpainting(Image.new("RGB", (100, 75)), mask, prompt="a cat", size=size)

    kwargs = model._call_model.call_args.kwargs
    assert kwargs["image"].size == kwargs["mask_image"].size == padded
    assert (kwargs["width"], kwargs["height"]) == padded
    # The mask still covers the image, and the result is cropped back to it.
    assert kwargs["mask_image"].getbbox() == (0, 0, 100, 75)
    assert kwargs["is_padded"] and kwargs["origin_size"] == (100, 75)


def test_inpainting_does_not_pad_for_a_requested_size():
    spec = SimpleNamespace(model_ability=["inpainting"], default_generate_config={})
    model = DiffusionModel("test", model_spec=spec)
    model._model = SimpleNamespace(unet=Mock())
    model._patch_prepare_latents = Mock(return_value=contextlib.nullcontext())
    model._call_model = Mock(return_value={"data": ["image"]})
    image, mask = Image.new("RGB", (100, 75)), Image.new("L", (100, 75))

    model.inpainting(image, mask, prompt="a cat", size="64*48")

    kwargs = model._call_model.call_args.kwargs
    assert (kwargs["image"].size, kwargs["width"], kwargs["height"]) == (
        (100, 75),
        64,
        48,
    )
    assert "is_padded" not in kwargs


@pytest.mark.parametrize(
    "name",
    [
        "Qwen-Image",
        "Qwen-Image-2512",
        "Qwen-Image-Edit",
        "Qwen-Image-Edit-2509",
        "Qwen-Image-Edit-2511",
    ],
)
def test_qwen_image_versions_report_lightning_steps(name):
    spec = match_diffusion(name)
    base = DiffusionModel("base", model_spec=spec)
    assert "lightning_inference_steps" not in base.model_family.to_description()
    assert spec.lightning_versions
    for version in spec.lightning_versions:
        model = DiffusionModel(
            "lightning",
            model_spec=spec,
            lightning_model_path="/tmp/local.safetensors",
            lightning_version=version,
        )
        assert model.model_family.to_description()["lightning_inference_steps"] == int(
            version[0]
        )
    assert "lightning_inference_steps" not in spec.to_description()


@pytest.fixture
def qwen_lightning(monkeypatch, request):
    spec = match_diffusion("Qwen-Image")
    variant = getattr(request, "param", None)
    fused_style = variant == "fused"
    model = DiffusionModel(
        "test",
        model_spec=spec,
        lightning_model_path="/tmp/local.safetensors",
        lightning_version=None if variant == "unknown" else "4steps-V1.0-bf16",
        lora_model=(
            [LoRA("style", "/tmp/style.safetensors", 1.0)] if fused_style else None
        ),
    )
    name = model._LIGHTNING_ADAPTER_NAME

    class Layer:
        active_adapters = ["style"]
        lora_A = {"style": object()}
        merged_adapters = ["style"] if fused_style else []

        def set_adapter(self, names):
            self.active_adapters = names

    layer = Layer()
    base_scheduler, lightning_scheduler = object(), object()
    observations = []
    before_generate = Mock()

    class Pipeline:
        transformer = SimpleNamespace(modules=lambda: [layer])
        scheduler = base_scheduler

        def unload_lora_weights(self):
            assert layer.merged_adapters == ["style"]
            layer.lora_A.clear()
            layer.merged_adapters.clear()
            layer.set_adapter([])

        def load_lora_weights(self, path, adapter_name):
            assert adapter_name == name
            layer.lora_A[adapter_name] = object()
            layer.set_adapter([*layer.active_adapters, adapter_name])

        def __call__(self, prompt, image=None, mask_image=None, num_inference_steps=50):
            observations.append(
                (tuple(layer.active_adapters), self.scheduler, num_inference_steps)
            )
            before_generate(prompt)
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            FlowMatchEulerDiscreteScheduler=SimpleNamespace(
                from_config=lambda config: lightning_scheduler
            )
        ),
    )
    model._model = Pipeline()
    model._load_lightning()
    monkeypatch.setattr(model, "_get_model", lambda *args, **kwargs: model._model)
    monkeypatch.setattr(model, "_process_progressor", Mock())
    return model, observations, before_generate, base_scheduler, lightning_scheduler


@pytest.mark.parametrize(
    "names, selected, active",
    [
        (["style"], None, ["style"]),
        (["style", "detail"], None, ["style", "detail"]),
        # Adapters that the fuse options leave out must not stay active.
        (["style", "detail"], ["default_0"], ["style"]),
    ],
)
def test_every_launch_lora_is_fused(names, selected, active):
    class Pipeline:
        """Track adapters like diffusers with PEFT does."""

        def __init__(self):
            self.adapters, self.active, self.fused = {}, [], None

        def load_lora_weights(self, path, adapter_name=None, **kwargs):
            adapter_name = adapter_name or f"default_{len(self.adapters)}"
            assert adapter_name not in self.adapters
            self.adapters[adapter_name] = path
            self.active = [adapter_name]

        def get_list_adapters(self):
            return {"transformer": list(self.adapters)}

        def set_adapters(self, adapter_names):
            assert set(adapter_names) <= set(self.adapters)
            self.active = list(adapter_names)

        def fuse_lora(self, lora_scale=1.0, adapter_names=None):
            self.fused = [(self.adapters[name], lora_scale) for name in self.active]

    model = DiffusionModel(
        "test",
        model_spec=match_diffusion("Qwen-Image"),
        lora_model=[LoRA(name, f"/tmp/{name}.safetensors") for name in names],
        lora_fuse_kwargs={"lora_scale": 0.8, "adapter_names": selected},
    )
    model._model = Pipeline()
    model._apply_lora()
    assert model._model.fused == [(f"/tmp/{name}.safetensors", 0.8) for name in active]


@pytest.mark.asyncio
async def test_qwen_rejects_lightning_without_a_loaded_adapter():
    model = DiffusionModel("base", model_spec=match_diffusion("Qwen-Image"))
    model._model = Mock()
    with pytest.raises(InvalidModelRequestError, match="Launch the model"):
        await model.text_to_image("test", use_lightning=True)
    model._model.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("qwen_lightning", ["unknown"], indirect=True)
async def test_qwen_requires_steps_for_unrecognized_lightning_checkpoint(
    qwen_lightning,
):
    model, observed, _, base_scheduler, lightning_scheduler = qwen_lightning
    assert model.model_family.to_description()["lightning_inference_steps"] is None
    with pytest.raises(InvalidModelRequestError, match="Specify num_inference_steps"):
        await model.text_to_image("test")
    await model.text_to_image("test", use_lightning=False, _return_images=True)
    await model.text_to_image("test", num_inference_steps=8, _return_images=True)
    assert [(scheduler, steps) for _, scheduler, steps in observed] == [
        (base_scheduler, 50),
        (lightning_scheduler, 8),
    ]


@pytest.mark.parametrize("qwen_lightning", ["fused"], indirect=True)
def test_qwen_detaches_fused_launch_lora_before_loading_lightning(qwen_lightning):
    model, _, _, _, _ = qwen_lightning
    (layer,) = model._model.transformer.modules()
    assert list(layer.lora_A) == [model._LIGHTNING_ADAPTER_NAME]
    assert layer.merged_adapters == []


def test_qwen_launch_default_keeps_lightning_with_request_loras(qwen_lightning):
    model, _, _, _, _ = qwen_lightning
    loras = [LoRA("style", "/tmp/style.safetensors", 0.5)]
    model._request_loras = Mock(return_value=contextlib.nullcontext())
    model._call_model("url", prompt="test", loras=loras, _return_images=True)
    model._request_loras.assert_called_once_with(
        model._model, loras, model._LIGHTNING_ADAPTER_NAME
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ability", ["text_to_image", "image_to_image", "inpainting"])
async def test_qwen_lightning_restores_scheduler_and_only_disables_its_adapter(
    qwen_lightning, ability
):
    model, observed, before_generate, base_scheduler, lightning_scheduler = (
        qwen_lightning
    )
    assert model.model_family.to_description()["lightning_inference_steps"] == 4
    image = Image.new("RGB", (8, 8))
    options = {"_return_images": True, "size": "8*8"}
    if ability != "text_to_image":
        options["image"] = image
    if ability == "inpainting":
        options["mask_image"] = image.convert("L")
    generate = getattr(model, ability)

    async def request(**kwargs):
        if ability == "text_to_image":
            return await generate(**options, **kwargs)
        return await asyncio.to_thread(generate, **options, **kwargs)

    await request(prompt="default")
    before_generate.side_effect = RuntimeError("generation failed")
    with pytest.raises(RuntimeError, match="generation failed"):
        await request(prompt="base", use_lightning=False, num_inference_steps=32)
    before_generate.side_effect = None
    await request(prompt="on again", use_lightning=True)
    with pytest.raises(InvalidModelRequestError, match="must be a boolean"):
        await request(prompt="invalid", use_lightning="false")
    enabled = ("style", model._LIGHTNING_ADAPTER_NAME)
    assert observed == [
        (enabled, lightning_scheduler, 4),
        (("style",), base_scheduler, 32),
        (enabled, lightning_scheduler, 4),
    ]
    assert model._model.scheduler is base_scheduler


@pytest.mark.asyncio
async def test_cancelled_qwen_request_cannot_leak_adapter_state(qwen_lightning):
    model, observed, before_generate, base_scheduler, lightning_scheduler = (
        qwen_lightning
    )
    entered, finish, blocked = threading.Event(), threading.Event(), threading.Event()
    lock = threading.RLock()

    class TrackingLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                blocked.set()
                lock.acquire()

        def __exit__(self, *args):
            lock.release()

    model._lightning_lock = TrackingLock()

    def wait_for_cancel(prompt):
        if prompt == "base":
            entered.set()
            assert finish.wait(10)

    before_generate.side_effect = wait_for_cancel
    base = asyncio.create_task(
        model.text_to_image("base", use_lightning=False, _return_images=True)
    )
    lightning = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        base.cancel()
        with pytest.raises(asyncio.CancelledError):
            await base
        lightning = asyncio.create_task(
            model.text_to_image("next", use_lightning=True, _return_images=True)
        )
        assert await asyncio.to_thread(blocked.wait, 5)
        before_generate.assert_called_once_with("base")
    finally:
        finish.set()
        if lightning is not None:
            await asyncio.wait_for(lightning, 5)
    assert observed == [
        (("style",), base_scheduler, 50),
        (("style", model._LIGHTNING_ADAPTER_NAME), lightning_scheduler, 4),
    ]


def test_image_edits_with_mask_keeps_the_input_size(monkeypatch):
    # An OpenAI-style /v1/images/edits request with a mask and no size.
    import io
    import json

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from ....api.restful_api import RESTfulAPI

    spec = SimpleNamespace(model_ability=["inpainting"], default_generate_config={})
    model = DiffusionModel("test", model_spec=spec)
    model._model = Mock()
    model._patch_prepare_latents = Mock(return_value=contextlib.nullcontext())
    model._call_model = Mock(return_value={"created": 0, "data": []})

    async def inpainting(
        image, mask_image, prompt, negative_prompt, n, size, response_format, **kwargs
    ):
        # Same call as ModelActor.inpainting makes on the model.
        kwargs["negative_prompt"] = negative_prompt
        return json.dumps(
            model.inpainting(
                image, mask_image, prompt, n, size, response_format, **kwargs
            )
        )

    model_ref = SimpleNamespace(uid=b"sd-inpainting", inpainting=inpainting)
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_name": "sd-inpainting"})
    )
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    for name in (
        "_set_trace_model",
        "_set_trace_model_type",
        "_check_model_access",
        "_add_running_task",
    ):
        monkeypatch.setattr(api, name, Mock())
    monkeypatch.setattr(
        "xinference.api.restful_api.require_model", AsyncMock(return_value=model_ref)
    )
    app = FastAPI()
    app.post("/v1/images/edits")(api.create_image_edits)

    def png(mode, color):
        buffer = io.BytesIO()
        Image.new(mode, (64, 48), color).save(buffer, format="PNG")
        return buffer.getvalue()

    with TestClient(app) as client:
        response = client.post(
            "/v1/images/edits",
            data={
                "model": "sd-inpainting",
                "prompt": "a cat on the bench",
                "response_format": "b64_json",
            },
            files=[
                ("image", ("image.png", png("RGB", (0, 0, 0)), "image/png")),
                ("mask", ("mask.png", png("L", 255), "image/png")),
            ],
        )

    assert response.status_code == 200, response.text
    kwargs = model._call_model.call_args.kwargs
    assert (kwargs["width"], kwargs["height"]) == (64, 48)
    assert kwargs["prompt"] == "a cat on the bench"
    assert kwargs["mask_image"].size == (64, 48)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ["abc", "1024", "512x512x2", "-512x512"])
async def test_image_engines_reject_invalid_sizes(size):
    from .. import BUILTIN_IMAGE_MODELS, _install
    from ..fibo2 import Fibo2ImageModel
    from ..hidream_o1 import HiDreamO1Model
    from ..sglang.core import SGLangDiffusionModel
    from ..vllm.core import VLLMDiffusionModel

    _install()
    detail = f"Invalid image size: {size!r}"
    spec = BUILTIN_IMAGE_MODELS["Qwen-Image"][0]
    for engine in (VLLMDiffusionModel, SGLangDiffusionModel):
        model = engine("uid", "/path", model_spec=spec)
        model._model = Mock()
        with pytest.raises(InvalidModelRequestError, match=detail):
            await model.text_to_image("a fox", size=size)
        assert model._model.mock_calls == []

    hidream = HiDreamO1Model(
        "uid", model_spec=BUILTIN_IMAGE_MODELS["HiDream-O1-Image"][0]
    )
    hidream._generate = Mock()
    for call in (
        lambda: hidream.text_to_image("a fox", size=size),
        lambda: hidream.image_to_image(Image.new("RGB", (8, 8)), "a fox", size=size),
    ):
        with pytest.raises(InvalidModelRequestError, match=detail):
            call()
    hidream._generate.assert_not_called()

    fibo = Fibo2ImageModel(
        "uid", "/path", model_spec=BUILTIN_IMAGE_MODELS["Fibo-2.0-edit-turbo"][0]
    )
    fibo._call_model = Mock()
    with pytest.raises(InvalidModelRequestError, match=detail):
        fibo.image_to_image(Image.new("RGB", (8, 8)), "a fox", size=size)
    fibo._call_model.assert_not_called()


@pytest.mark.parametrize(
    "prompt,n,detail",
    [
        ("a fox", 0, "n must be a positive integer"),
        ("a fox", None, "n must be a positive integer"),
        (["a fox", "a cat"], 1, "one prompt per request"),
    ],
)
def test_hidream_rejects_invalid_requests_as_client_errors(
    monkeypatch, prompt, n, detail
):
    from .. import BUILTIN_IMAGE_MODELS, _install
    from ..hidream_o1 import HiDreamO1Model

    _install()
    pipeline = SimpleNamespace(generate_image=Mock())
    monkeypatch.setitem(
        sys.modules, "xinference.thirdparty.hidream_o1.pipeline", pipeline
    )
    hidream = HiDreamO1Model(
        "uid", model_spec=BUILTIN_IMAGE_MODELS["HiDream-O1-Image"][0]
    )
    hidream._model = object()
    hidream._processor = object()
    # The image routes answer 400 only for InvalidModelRequestError; a plain
    # ValueError becomes a 500.
    with pytest.raises(InvalidModelRequestError, match=detail):
        hidream.text_to_image(prompt, n=n, size="64x64")
    pipeline.generate_image.assert_not_called()
