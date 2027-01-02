# CI: linux

"""CPU-only regression coverage for SD WebUI orchestration and helpers."""

import asyncio
import io
import json
import socket
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from .. import rng, utils
from ..core import create_image_model_instance, match_diffusion
from ..lora import process_loras, process_prompt
from ..prompt_converter import parse_prompt_attention
from ..sdapi import SDAPIDiffusionModelMixin


def encoded(size=(16, 8), mode="RGB"):
    return utils.encode_pil_to_base64(Image.new(mode, size))


class FakeModel(SDAPIDiffusionModelMixin):
    _model_spec = SimpleNamespace(model_base="SD 1.5", default_generate_config={})

    def __init__(self):
        self.calls = []

    def generate(self, kind, **kwargs):
        self.calls.append((kind, kwargs))
        width, height = map(int, kwargs["size"].split("*"))
        return [Image.new("RGB", (width, height)) for _ in range(kwargs["n"])]

    async def text_to_image(self, **kwargs):
        return self.generate("txt2img", **kwargs)

    def image_to_image(self, **kwargs):
        return self.generate("img2img", **kwargs)

    def inpainting(self, **kwargs):
        return self.generate("inpaint", **kwargs)


@pytest.fixture(autouse=True)
def cpu_rng(monkeypatch):
    monkeypatch.setattr(rng, "get_available_device", lambda: "cpu")


BUILTIN_SD_MODELS = {
    "stable-diffusion-v1.5": "SD 1.5",
    "stable-diffusion-xl-base-1.0": "SDXL",
}


@pytest.fixture(params=BUILTIN_SD_MODELS)
def builtin_sd_name(request):
    return request.param


@pytest.fixture
def builtin_sd_model(builtin_sd_name, tmp_path):
    return create_image_model_instance(
        "sd",
        builtin_sd_name,
        download_hub="huggingface",
        model_path=str(tmp_path),
        device="cpu",
    )


@pytest.fixture
def builtin_sd_generation(builtin_sd_model, monkeypatch):
    calls = []

    def stub(kind):
        async def generate(n=1, _return_images=False, **kwargs):
            calls.append((kind, n, kwargs))
            size = tuple(map(int, kwargs["size"].split("*")))
            images = [Image.new("RGB", size) for _ in range(n)]
            if _return_images:
                return images
            return {
                "created": 0,
                "data": [{"b64_json": utils.encode_pil_to_base64(i)} for i in images],
            }

        return generate

    monkeypatch.setattr(builtin_sd_model, "text_to_image", stub("txt2img"))
    monkeypatch.setattr(builtin_sd_model, "image_to_image", stub("img2img"))
    return calls


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_builtin_sdapi_description(builtin_sd_name, hub, tmp_path):
    model = create_image_model_instance(
        "sd", builtin_sd_name, download_hub=hub, model_path=str(tmp_path)
    )
    spec = model.model_family
    assert spec.model_hub == hub
    assert spec.to_description()["model_base"] == BUILTIN_SD_MODELS[builtin_sd_name]


@pytest.mark.asyncio
async def test_builtin_sdapi_txt2img_batches(builtin_sd_model, builtin_sd_generation):
    result = await builtin_sd_model.txt2img(
        prompt="a (small cat:1.2)", width=64, height=64, seed=42, batch_size=2, n_iter=2
    )
    assert len(result["images"]) == 4
    assert result["info"]["all_seeds"] == [42, 43, 44, 45]
    assert result["parameters"]["batch_size"] == result["parameters"]["n_iter"] == 2
    assert [call[2]["seed"] for call in builtin_sd_generation] == [[42, 43], [44, 45]]
    assert builtin_sd_generation[0][2]["num_inference_steps"] == 20
    assert builtin_sd_generation[0][2]["guidance_scale"] == 7.0


@pytest.mark.asyncio
async def test_builtin_sdapi_img2img_batches(builtin_sd_model, builtin_sd_generation):
    result = await builtin_sd_model.img2img(
        init_images=[encoded()],
        width=32,
        height=24,
        seed=42,
        batch_size=2,
        steps=3,
        denoising_strength=0.5,
    )
    assert len(result["images"]) == 2
    assert result["info"]["all_seeds"] == [42, 43]
    [(kind, n, kwargs)] = builtin_sd_generation
    assert (kind, n) == ("img2img", 2)
    assert kwargs["image"].size == (32, 24)
    assert kwargs["num_inference_steps"] == 6

    with pytest.raises(ValueError, match="one image or batch_size images"):
        await builtin_sd_model.img2img(init_images=result["images"])


@pytest.mark.asyncio
async def test_builtin_sdapi_hires_dispatch(builtin_sd_model, builtin_sd_generation):
    result = await builtin_sd_model.txt2img(
        width=16,
        height=16,
        seed=42,
        steps=3,
        enable_hr=True,
        hr_upscaler="None",
        hr_scale=2,
        hr_second_pass_steps=4,
        denoising_strength=0.5,
    )
    assert [call[0] for call in builtin_sd_generation] == ["txt2img", "img2img"]
    second_pass = builtin_sd_generation[1][2]
    assert second_pass["image"][0].size == (32, 32)
    assert second_pass["num_inference_steps"] == 8
    assert utils.decode_base64_to_image(result["images"][0]).size == (32, 32)


@pytest.mark.asyncio
async def test_txt2img_defaults_and_batch_seeds():
    model = FakeModel()
    result = await model.txt2img(seed=10, subseed=30, batch_size=2, n_iter=2)
    assert len(result["images"]) == 4
    assert result["info"]["all_seeds"] == [10, 11, 12, 13]
    assert [call[1]["seed"] for call in model.calls] == [[10, 11], [12, 13]]
    assert model.calls[0][1]["num_inference_steps"] == 20
    assert model.calls[0][1]["loras"] == []


@pytest.mark.asyncio
async def test_subseed_preserves_primary_seed():
    result = await FakeModel().txt2img(
        seed=3, subseed=7, subseed_strength=0.5, batch_size=2
    )
    assert result["info"]["all_seeds"] == [3, 3]
    assert result["info"]["all_subseeds"] == [7, 8]


@pytest.mark.asyncio
@pytest.mark.parametrize("resize_mode", [0, 1, 2])
async def test_img2img_resize_mask_and_batch(resize_mode):
    model = FakeModel()
    result = await model.img2img(
        init_images=[encoded()],
        mask=encoded(mode="L"),
        width=32,
        height=24,
        resize_mode=resize_mode,
        inpainting_mask_invert=1,
        batch_size=2,
        n_iter=2,
        seed=7,
        denoising_strength=0.5,
    )
    assert len(result["images"]) == 4
    assert all(kind == "inpaint" for kind, _ in model.calls)
    kwargs = model.calls[0][1]
    assert kwargs["image"].size == (32, 24)
    assert kwargs["mask_image"].getpixel((0, 0)) == 255
    assert kwargs["num_inference_steps"] == 40
    assert model.calls[1][1]["seed"] == [9, 10]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_base", ["SD 1.5", "other"])
@pytest.mark.parametrize("image_count", [1, 2])
@pytest.mark.parametrize("crop", [None, False, True])
@pytest.mark.parametrize("padding", [0, 8])
async def test_schema_inpainting_crop(model_base, image_count, crop, padding):
    from ....api.schemas.requests import SDAPIImg2imgRequst

    model = FakeModel()
    model._model_spec = SimpleNamespace(
        model_base=model_base, default_generate_config={}
    )
    if model_base == "other":

        def inpainting(**kwargs):
            model.calls.append(("inpaint", kwargs))
            return {"created": 0, "data": [{"b64_json": encoded()}]}

        model.inpainting = inpainting
    params = dict(
        init_images=[encoded()] * image_count,
        mask=encoded(mode="L"),
        batch_size=image_count,
        width=16,
        height=8,
        inpaint_full_res_padding=padding,
    )
    if crop is not None:
        params["inpaint_full_res"] = crop
    request = SDAPIImg2imgRequst(**params)
    await model.img2img(**request.dict())
    kind, kwargs = model.calls[0]
    assert kind == "inpaint"
    assert isinstance(kwargs["mask_image"], Image.Image)
    if image_count == 2:
        assert len(kwargs["image"]) == 2
        assert all(isinstance(image, Image.Image) for image in kwargs["image"])
    else:
        assert isinstance(kwargs["image"], Image.Image)
    if crop:
        assert kwargs["padding_mask_crop"] == padding
    else:
        assert "padding_mask_crop" not in kwargs


@pytest.mark.asyncio
async def test_hires_fix_two_stages():
    model = FakeModel()
    result = await model.txt2img(
        width=16,
        height=16,
        enable_hr=True,
        hr_upscaler="None",
        hr_scale=2,
        hr_second_pass_steps=4,
        denoising_strength=0.5,
    )
    assert [kind for kind, _ in model.calls] == ["txt2img", "img2img"]
    assert model.calls[1][1]["size"] == "32*32"
    assert model.calls[1][1]["num_inference_steps"] == 8
    assert utils.decode_base64_to_image(result["images"][0]).size == (32, 32)


@pytest.mark.asyncio
async def test_adetailer_stage_for_img2img(monkeypatch):
    from .. import adetailer

    seen = []

    def detail(model, sd_type, image, kwargs, alwayson_scripts, **extra):
        seen.append((sd_type, kwargs["seed"]))
        return image

    monkeypatch.setattr(adetailer, "process_adetailer", detail)
    await FakeModel().img2img(
        init_images=[encoded()],
        batch_size=2,
        seed=8,
        alwayson_scripts={"ADetailer": {"args": [True, {}]}},
    )
    assert seen == [("img2img", [8]), ("img2img", [9])]
    assert adetailer.extract_adetailer_params({}) == []


@pytest.mark.asyncio
async def test_cancel_waits_for_pipeline_thread():
    import threading

    entered, stopped = threading.Event(), threading.Event()

    def pipeline(_cancel_event):
        entered.set()
        assert _cancel_event.wait(2)
        stopped.set()
        raise RuntimeError("cancelled")

    task = asyncio.create_task(FakeModel._sdapi_call(pipeline))
    await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set()


@pytest.mark.parametrize("value", [encoded(), "data:image/png;base64," + encoded()])
def test_image_decoding(value):
    assert utils.decode_base64_to_image(value).size == (16, 8)


def test_metadata_roundtrip():
    image = Image.new("RGB", (8, 8))
    image.info["parameters"] = "weighted prompt"
    assert (
        utils.decode_base64_to_image(utils.encode_pil_to_base64(image)).info[
            "parameters"
        ]
        == "weighted prompt"
    )


def test_jpeg_metadata_roundtrip():
    pytest.importorskip("piexif")
    image = Image.new("RGB", (8, 8))
    assert utils.decode_base64_to_image(
        utils.encode_pil_to_base64(image, "jpeg")
    ).size == (8, 8)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1/a",
        "http://[::1]/a",
        "http://user:pass@example.com/a",
    ],
)
def test_reject_private_urls(url):
    assert not utils.verify_url(url)
    with pytest.raises(ValueError):
        with utils._open_public_url(url):
            pass


def test_mixed_dns_is_rejected(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [(2, 1, 6, "", (ip, 80)) for ip in ("8.8.8.8", "10.0.0.1")],
    )
    assert not utils.verify_url("http://example.com/")


def test_redirect_to_private_host_is_rejected(monkeypatch):
    import urllib3

    class Pool:
        def __init__(self, **kwargs):
            assert kwargs["host"] == "8.8.8.8"

        def urlopen(self, *args, **kwargs):
            return SimpleNamespace(
                status=302,
                headers={"Location": "http://127.0.0.1/secret"},
                close=lambda: None,
            )

        def close(self):
            pass

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *a, **k: [
            (2, 1, 6, "", ("127.0.0.1" if host == "127.0.0.1" else "8.8.8.8", 80))
        ],
    )
    monkeypatch.setattr(urllib3, "HTTPConnectionPool", Pool)
    with pytest.raises(ValueError, match="public"):
        with utils._open_public_url("http://example.com/"):
            pass


def test_civitai_sanitizes_filename_and_cleans_partial(monkeypatch, tmp_path):
    @contextmanager
    def opened(*args):
        stream = io.BytesIO(b"weights")
        stream.headers = {
            "Content-Disposition": 'attachment; filename="../../lora.safetensors"'
        }
        yield stream, "https://cdn.example.com/file"

    monkeypatch.setattr(utils, "_open_public_url", opened)
    path = utils.download_civitai_model(
        "https://civitai.com/api/download/models/1", str(tmp_path), "token"
    )
    assert path == str(tmp_path / "lora.safetensors")
    assert (tmp_path / "lora.safetensors").read_bytes() == b"weights"


def test_lora_negative_weights_and_strict(monkeypatch):
    from .. import lora

    assert process_prompt("a <lora:style:-0.5> face")[0] == [("style", -0.5)]
    monkeypatch.setattr(lora, "available_loras", lambda: [])
    with pytest.raises(ValueError, match="LoRA not found"):
        process_loras({"prompt": "<lora:missing:1>"}, strict=True)


def test_rng_reproducibility_without_global_side_effects():
    before = torch.random.get_rng_state()
    first = rng.ImageRNG((4, 4, 4), [5, 6], [9, 10], 0.4).next()
    second = rng.ImageRNG((4, 4, 4), [5, 6], [9, 10], 0.4).next()
    assert torch.equal(first, second)
    assert not torch.equal(first[0], first[1])
    assert torch.equal(before, torch.random.get_rng_state())


def test_slerp_endpoints_and_prompt_weights():
    low, high = torch.ones(2, 3), torch.ones(2, 3) * 2
    assert torch.equal(rng.slerp(0, low, high), low)
    assert torch.equal(rng.slerp(1, low, high), high)
    parsed = parse_prompt_attention("(cat:1.5) [dog]")
    assert parsed[0] == ["cat", 1.5]
    assert parsed[-1][1] == pytest.approx(1 / 1.1)


@pytest.fixture
def controlnet_dependencies():
    for package in ("cv2", "skimage", "einops", "torchvision", "transformers"):
        pytest.importorskip(package)


def test_controlnet_detect_canny_and_registry(controlnet_dependencies):
    from ..controlnet import control_types, detect, list_modules

    modules = list_modules()["module_list"]
    assert "canny" in modules and "none" in modules
    result = detect("canny", [encoded((64, 64))], 64)
    assert len(result["images"]) == 1
    assert "All" in control_types(SimpleNamespace(controlnet=[]))["control_types"]


def test_lora_scale_roundtrip():
    from ....types import LoRA

    value = LoRA("style", "/tmp/style.safetensors", lora_scale=-0.5)
    assert LoRA.from_dict(value.to_dict()).lora_scale == -0.5
    assert "lora_scale" not in LoRA("default", "/tmp/default").to_dict()


def test_request_loras_cleaned_after_failure():
    from ....types import LoRA
    from ..stable_diffusion.core import DiffusionModel

    calls = []
    model = SimpleNamespace(
        get_active_adapters=lambda: ["original"],
        load_lora_weights=lambda *a, **k: calls.append(("load", k)),
        enable_lora=lambda: None,
        set_adapters=lambda *a: calls.append(("set", a)),
        delete_adapters=lambda names: calls.append(("delete", names)),
    )
    with pytest.raises(RuntimeError):
        with DiffusionModel._request_loras(model, [LoRA("style", "path", 0.5)]):
            raise RuntimeError("inference failed")
    assert calls[-2] == ("delete", ["xinference_sdapi_0"])
    assert calls[-1] == ("set", (["original"],))


@pytest.mark.asyncio
@pytest.mark.parametrize("model_base", ["SD 1.5", "FLUX.1"])
async def test_sdapi_rejects_lightning_for_an_instance_without_an_adapter(model_base):
    model = FakeModel()
    model._model_spec = SimpleNamespace(model_base=model_base)
    with pytest.raises(InvalidModelRequestError, match="Launch the model"):
        await model.txt2img(use_lightning=True)
    assert not model.calls


@pytest.mark.asyncio
async def test_basic_non_sd_engine_is_preserved():
    model = FakeModel()
    model._model_spec = match_diffusion("FLUX.1-schnell", "huggingface")

    async def basic(**kwargs):
        return {"data": [{"b64_json": "image"}], "created": 42}

    model.text_to_image = basic
    result = await model.txt2img(prompt="cat", use_lightning=False)
    assert result["images"] == ["image"]
    with pytest.raises(ValueError, match="Stable Diffusion"):
        await model.txt2img(enable_hr=True)


@pytest.mark.asyncio
async def test_basic_non_sd_txt2img_honors_batch_size_and_n_iter():
    from ....api.schemas.requests import SDAPITxt2imgRequst

    model = FakeModel()
    model._model_spec = match_diffusion("FLUX.1-schnell", "huggingface")
    calls = []

    async def basic(n=1, seed=None, **kwargs):
        calls.append((n, seed))
        start = len(calls) * 10
        return {
            "data": [{"b64_json": f"image{start + i}"} for i in range(n)],
            "created": 42,
        }

    model.text_to_image = basic
    request = SDAPITxt2imgRequst(prompt="cat", batch_size=2)
    result = await model.txt2img(**request.dict())
    assert calls == [(2, -1)]
    assert result["images"] == ["image10", "image11"]

    calls.clear()
    request = SDAPITxt2imgRequst(prompt="cat", batch_size=2, n_iter=3, seed=7)
    result = await model.txt2img(**request.dict())
    assert calls == [(2, 7), (2, 9), (2, 11)]
    assert result["images"] == [
        "image10",
        "image11",
        "image20",
        "image21",
        "image30",
        "image31",
    ]


@pytest.mark.asyncio
async def test_basic_non_sd_txt2img_reports_progress_per_iteration(monkeypatch):
    from ....api.schemas.requests import SDAPITxt2imgRequst
    from ....core import progress_tracker

    reported = []

    def fake_actor_call(ref, method, request_id, progress, *args, **kwargs):
        reported.append(progress)

        async def noop():
            pass

        return noop()

    monkeypatch.setattr(progress_tracker, "actor_call", fake_actor_call)
    progressor = progress_tracker.Progressor(
        "request", None, asyncio.get_running_loop()
    )

    model = FakeModel()
    model._model_spec = match_diffusion("FLUX.1-schnell", "huggingface")
    at_batch_end = []

    async def basic(n=1, progressor=None, **kwargs):
        progressor.set_progress(1.0)
        at_batch_end.append(reported[-1])
        return {"data": [{"b64_json": "image"}] * n, "created": 42}

    model.text_to_image = basic
    request = SDAPITxt2imgRequst(prompt="cat", batch_size=2, n_iter=3)
    result = await model.txt2img(**request.dict(), progressor=progressor)
    assert len(result["images"]) == 6
    assert at_batch_end == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert reported[-1] == pytest.approx(1.0)


def test_adetailer_installed_api_contract(monkeypatch):
    package = pytest.importorskip("adetailer")
    from .. import adetailer
    from ..sdapi import _NoProgress

    image = Image.new("RGB", (32, 32))
    mask = Image.new("L", (32, 32), 255)
    monkeypatch.setattr(adetailer, "_get_model", lambda _: "fake.pt")
    monkeypatch.setattr(
        package,
        "ultralytics_predict",
        lambda *a, **k: package.PredictOutput(
            bboxes=[[0, 0, 32, 32]], masks=[mask], confidences=[0.9], preview=image
        ),
    )
    calls = []

    def inpaint(**kwargs):
        calls.append(kwargs)
        return [image]

    result = adetailer.process_adetailer(
        SimpleNamespace(inpainting=inpaint),
        "txt2img",
        image,
        {
            "prompt": "cat",
            "negative_prompt": "",
            "size": "32*32",
            "progressor": _NoProgress(),
        },
        {
            "ADetailer": {
                "args": [
                    True,
                    False,
                    {"ad_model": "face_yolov8n.pt", "ad_prompt": "[PROMPT] face"},
                ]
            }
        },
    )
    assert result is image
    assert calls[0]["prompt"] == "cat face"


@pytest.mark.parametrize("module", ["shuffle", "inpaint", "inpaint_only"])
def test_model_free_preprocessors(module, controlnet_dependencies):
    from ..controlnet import detect
    from ..utils import encode_pil_to_base64

    encoded = encode_pil_to_base64(Image.new("RGB", (64, 64), "white"))
    result = detect(
        controlnet_module=module,
        controlnet_input_images=[encoded],
        controlnet_masks=[encoded],
        controlnet_processor_res=64,
    )
    assert len(result["images"]) == 1


def test_prompt_weights_do_not_rescale_the_negative_prompt():
    from ..prompt_converter import TextConditionalModel

    class StubEncoder(TextConditionalModel):
        def encode_with_transformers(self, tokens):
            # Rows differ, so a batch-wide mean would differ from each row's own.
            base = torch.arange(1, 1 + tokens.shape[1] * 4, dtype=torch.float32)
            z = base.reshape(1, tokens.shape[1], 4).repeat(tokens.shape[0], 1, 1)
            return z * torch.arange(1, tokens.shape[0] + 1).reshape(-1, 1, 1)

    pipeline = SimpleNamespace(
        tokenizer=SimpleNamespace(model_max_length=6),
        text_encoder=SimpleNamespace(device="cpu"),
    )
    encoder = StubEncoder(pipeline)
    encoder.id_end = encoder.id_pad = 2
    tokens = [[0, 5, 6, 2, 2, 2], [0, 7, 2, 2, 2, 2]]
    raw = encoder.encode_with_transformers(torch.asarray(tokens))

    # "(cat:2.0)" as the prompt, an unweighted negative prompt.
    z = encoder.process_tokens(tokens, [[1.0, 2.0, 2.0, 1.0, 1.0, 1.0], [1.0] * 6])

    assert torch.allclose(z[1], raw[1])
    assert torch.allclose(z[0].mean(), raw[0].mean())
    assert not torch.allclose(z[0], raw[0])


def test_prompt_weight_mean_falls_back_when_fp16_scale_overflows():
    from ..prompt_converter import TextConditionalModel

    raw = torch.tensor(
        [[[1.0], [-0.5], [6e-6], [0.0]], [[1.0], [1.0], [1.0], [1.0]]],
        dtype=torch.float16,
    )

    class StubEncoder(TextConditionalModel):
        def encode_with_transformers(self, tokens):
            return raw.clone()

    pipeline = SimpleNamespace(
        tokenizer=SimpleNamespace(model_max_length=6),
        text_encoder=SimpleNamespace(device="cpu"),
    )
    encoder = StubEncoder(pipeline)
    encoder.id_end = encoder.id_pad = 2
    tokens = [[0, 5, 6, 2], [0, 7, 2, 2]]

    # The weighted positive row's mean is about 1.5e-6, so restoring the original
    # mean (about 0.125) would need a scale above the FP16 maximum.
    z = encoder.process_tokens(tokens, [[1.0, 2.0, 1.0, 1.0], [1.0] * 4])

    assert torch.isfinite(z).all()
    assert torch.equal(
        z[0], raw[0] * torch.tensor([[1.0], [2.0], [1.0], [1.0]], dtype=torch.float16)
    )
    assert torch.equal(z[1], raw[1])


@pytest.mark.parametrize(
    "model_base, pad_tokens",
    [
        ("SD 1.5", ["<|endoftext|>"]),
        ("SD 2.1", ["!"]),
        ("SDXL", ["<|endoftext|>", "!"]),
    ],
)
def test_prompt_embeddings_use_the_pad_token_of_each_text_encoder(
    model_base, pad_tokens, tmp_path
):
    from transformers import (
        CLIPTextConfig,
        CLIPTextModel,
        CLIPTextModelWithProjection,
        CLIPTokenizer,
    )

    from ..prompt_converter import prompt_to_prompt_embeds

    vocab = ["!", "a", "c", "t", "!</w>", "a</w>", "c</w>", "t</w>"]
    vocab += ["<|startoftext|>", "<|endoftext|>"]
    (tmp_path / "vocab.json").write_text(
        json.dumps({token: index for index, token in enumerate(vocab)})
    )
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    torch.manual_seed(0)
    parts, expected = {}, []
    for index, pad_token in enumerate(pad_tokens):
        tokenizer = CLIPTokenizer.from_pretrained(
            tmp_path, model_max_length=8, pad_token=pad_token
        )
        config = CLIPTextConfig(
            vocab_size=len(vocab),
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=8,
            projection_dim=8,
            bos_token_id=8,
            eos_token_id=9,
        )
        encoder = CLIPTextModelWithProjection if index == 1 else CLIPTextModel
        encoder = encoder(config).eval()
        suffix = "_2" if index else ""
        parts.update(
            {f"tokenizer{suffix}": tokenizer, f"text_encoder{suffix}": encoder}
        )
        # What the Diffusers pipeline computes for the same prompt.
        inputs = tokenizer("cat", padding="max_length", return_tensors="pt")
        with torch.no_grad():
            output = encoder(inputs.input_ids, output_hidden_states=True)
        expected.append(
            output.hidden_states[-2]
            if model_base == "SDXL"
            else output.last_hidden_state
        )

    with torch.no_grad():
        embeds = prompt_to_prompt_embeds(["cat"], model_base, SimpleNamespace(**parts))

    if model_base == "SDXL":
        embeds = embeds[0]
    torch.testing.assert_close(embeds, torch.cat(expected, dim=-1))
