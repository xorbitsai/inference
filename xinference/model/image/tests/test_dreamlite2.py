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

import base64
import json
import sys
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from .. import load_model_family_from_json
from ..cache_manager import ImageCacheManager
from ..core import create_image_model_instance
from ..dreamlite2 import DreamLite2Model
from ..engine import DiffusersImageModel, DreamLite2DiffusersImageModel


@pytest.fixture(autouse=True)
def no_external_dreamlite2_package(monkeypatch):
    # All adapter and real pipeline tests must use the bundled implementation.
    monkeypatch.setitem(sys.modules, "dreamlite2", None)


def _spec(mobile: bool = False, hub: str = "huggingface"):
    name = "DreamLite2-mobile" if mobile else "DreamLite2-base"
    families: dict = {}
    path = Path(__file__).parents[1] / "models" / f"{name}.json"
    load_model_family_from_json(str(path), families)
    return next(spec for spec in families[name] if spec.model_hub == hub)


@pytest.mark.parametrize("mobile", [False, True])
def test_dreamlite2_catalog_and_default_engine(monkeypatch, tmp_path, mobile):
    from ..core import BUILTIN_IMAGE_MODELS
    from ..engine_family import IMAGE_ENGINES, generate_engine_config_by_model_name

    specs = [_spec(mobile, hub) for hub in ("huggingface", "modelscope")]
    subfolder = "DreamLite2-mobile" if mobile else "DreamLite2-base"
    for spec in specs:
        assert spec.model_family == "dreamlite2"
        assert spec.model_id == (
            "ByteDance/DreamLite2"
            if spec.model_hub == "huggingface"
            else "bytedance-community/DreamLite2"
        )
        assert spec.model_revision == (
            "main" if spec.model_hub == "huggingface" else "master"
        )
        assert spec.model_ability == ["text2image", "image2image"]
        assert spec.default_model_config["checkpoint_subfolder"] == subfolder
        assert spec.default_model_config["pipeline_variant"] == (
            "mobile" if mobile else "base"
        )
        assert spec.cache_config == {"allow_patterns": [f"{subfolder}/*"]}
        if mobile:
            assert spec.default_generate_config == {
                "num_inference_steps": 4,
                "guidance_scale": 1.0,
            }
        else:
            assert spec.default_generate_config == {
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
                "text_guidance_scale": 4.0,
                "image_guidance_scale": 1.5,
            }
        assert any(
            "transformers>=5.16.1,<6" in package for package in spec.virtualenv.packages
        )
        assert any(
            "diffusers>=0.36.0" in package for package in spec.virtualenv.packages
        )
        assert DreamLite2DiffusersImageModel.match(spec)
        assert not DiffusersImageModel.match(spec)

    name = specs[0].model_name
    monkeypatch.setitem(BUILTIN_IMAGE_MODELS, name, specs)
    engines = {}
    generate_engine_config_by_model_name(specs[0], engines)
    monkeypatch.setitem(IMAGE_ENGINES, name, engines[name])
    assert set(engines[name]) == {"diffusers"}
    model = create_image_model_instance(
        "dreamlite2-uid",
        name,
        model_path=str(tmp_path),
        download_hub="modelscope",
        enable_virtual_env=False,
    )
    assert isinstance(model, DreamLite2DiffusersImageModel)
    assert model.model_spec.model_hub == "modelscope"
    assert model.model_spec.model_engine == "diffusers"


def test_dreamlite2_cache_links_only_selected_variant(tmp_path):
    snapshot = tmp_path / "snapshot"
    for variant in ("DreamLite2-base", "DreamLite2-mobile"):
        target = snapshot / variant / "transformer" / "config.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}", encoding="utf-8")

    for mobile, expected, excluded in (
        (False, "DreamLite2-base", "DreamLite2-mobile"),
        (True, "DreamLite2-mobile", "DreamLite2-base"),
    ):
        cache_dir = tmp_path / f"cache-{expected}"
        manager = ImageCacheManager(_spec(mobile, "modelscope"))
        manager._link_snapshot(str(snapshot), str(cache_dir))
        assert (cache_dir / expected / "transformer" / "config.json").is_file()
        assert not (cache_dir / excluded).exists()


@pytest.mark.parametrize(
    "option", ["lora_model", "gguf_model_path", "lightning_model_path"]
)
def test_dreamlite2_rejects_unsupported_load_options(option):
    with pytest.raises(ValueError, match="does not support LoRA, GGUF or Lightning"):
        DreamLite2Model("dl2", "/unused", _spec(), **{option: "unsupported"})


@pytest.mark.parametrize("mobile", [False, True])
@pytest.mark.parametrize("direct_subfolder", [False, True])
def test_dreamlite2_load_resolves_subfolder_and_pipeline(
    monkeypatch, tmp_path, mobile, direct_subfolder
):
    subfolder = "DreamLite2-mobile" if mobile else "DreamLite2-base"
    checkpoint = tmp_path if direct_subfolder else tmp_path / subfolder
    (checkpoint / "transformer").mkdir(parents=True)

    calls = []

    class FakePipeline:
        cfg_free = False

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((cls.__name__, Path(path), kwargs))
            return cls()

        def to(self, device):
            self.device = device
            return self

    class FakeMobilePipeline(FakePipeline):
        cfg_free = True

    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.dreamlite2",
        SimpleNamespace(
            DreamLite2Pipeline=FakePipeline,
            DreamLite2MobilePipeline=FakeMobilePipeline,
        ),
    )

    model = DreamLite2Model("dl2", str(tmp_path), _spec(mobile), device="cpu")
    model.load()
    assert len(calls) == 1
    cls_name, loaded_path, load_kwargs = calls[0]
    assert cls_name == ("FakeMobilePipeline" if mobile else "FakePipeline")
    assert loaded_path == checkpoint
    assert load_kwargs == {
        "dtype": torch.bfloat16,
        "device_backend": "cpu",
        "local_files_only": True,
    }
    assert model._pipeline.device == "cpu"


def test_dreamlite2_base_t2i_parameters_seeds_and_progress():
    model = DreamLite2Model("dl2-base", "/unused", _spec(False), device="cpu")
    calls = []

    def fake_pipe(**kwargs):
        calls.append(kwargs)
        cb = kwargs.get("step_callback")
        if cb is not None:
            cb(1, 2)
            cb(2, 2)
        return [Image.new("RGB", (kwargs["width"], kwargs["height"]), "blue")]

    fake_pipe.cfg_free = False
    model._pipeline = fake_pipe
    progress = []
    progressor = SimpleNamespace(set_progress=progress.append)

    result = model.text_to_image(
        "a corgi astronaut",
        n=2,
        size="512x256",
        seed=[11, 29],
        negative_prompt="blurry",
        num_inference_steps=12,
        guidance_scale=6.0,
        progressor=progressor,
        response_format="b64_json",
    )

    assert len(result["data"]) == 2
    assert [call["generator"].initial_seed() for call in calls] == [11, 29]
    for call in calls:
        assert (call["width"], call["height"]) == (512, 256)
        assert call["num_inference_steps"] == 12
        assert call["guidance_scale"] == 6.0
        assert call["negative_prompt"] == "blurry"
    assert progress == [0.25, 0.5, 0.75, 1.0]
    decoded = Image.open(BytesIO(base64.b64decode(result["data"][0]["b64_json"])))
    assert decoded.size == (512, 256)


def test_dreamlite2_base_edit_dual_cfg_references_and_resize():
    model = DreamLite2Model("dl2-base", "/unused", _spec(False), device="cpu")
    calls = []

    def fake_pipe(**kwargs):
        calls.append(kwargs)
        # Simulate bucketed output larger than source image.
        return [Image.new("RGB", (1024, 1024), "green")]

    fake_pipe.cfg_free = False
    model._pipeline = fake_pipe

    source = Image.new("RGBA", (300, 200), (255, 0, 0, 128))
    ref = Image.new("L", (160, 160), 120)

    # Default /v1/images/edits payload sends size="", negative_prompt=" ",
    # denoising_strength=0.75.
    result = model.image_to_image(
        source,
        "Make the jacket blue",
        size="",
        seed=7,
        negative_prompt=" ",
        denoising_strength=0.75,
        reference_images=[ref],
        response_format="b64_json",
    )

    assert len(calls) == 1
    call = calls[0]
    assert call["image"].mode == "RGB"
    assert call["image"].size == (300, 200)
    assert len(call["reference_images"]) == 1
    assert call["reference_images"][0].mode == "RGB"
    assert call["width"] is None and call["height"] is None
    assert call["num_inference_steps"] == 20
    assert call["text_guidance_scale"] == 4.0
    assert call["image_guidance_scale"] == 1.5
    assert call["negative_prompt"] == ""
    decoded = Image.open(BytesIO(base64.b64decode(result["data"][0]["b64_json"])))
    assert decoded.size == (300, 200)

    # Explicit guidance_scale falls back to text_guidance_scale in edit mode;
    # explicit size resizes output to requested dimensions.
    calls.clear()
    resized = model.image_to_image(
        [source, ref],
        "Combine both",
        size="640*480",
        guidance_scale=5.5,
        image_guidance_scale=2.0,
        response_format="b64_json",
    )
    assert calls[0]["text_guidance_scale"] == 5.5
    assert calls[0]["image_guidance_scale"] == 2.0
    assert (calls[0]["width"], calls[0]["height"]) == (640, 480)
    decoded_resized = Image.open(
        BytesIO(base64.b64decode(resized["data"][0]["b64_json"]))
    )
    assert decoded_resized.size == (640, 480)


def test_dreamlite2_mobile_cfg_free_and_validation():
    model = DreamLite2Model("dl2-mobile", "/unused", _spec(True), device="cpu")
    calls = []

    def fake_pipe(**kwargs):
        calls.append(kwargs)
        return [Image.new("RGB", (64, 64), "red")]

    fake_pipe.cfg_free = True
    model._pipeline = fake_pipe

    # Default T2I uses 4 steps and guidance_scale 1.0.
    model.text_to_image("a cat", size="64*64", seed=3, response_format="b64_json")
    assert calls[-1]["num_inference_steps"] == 4
    assert calls[-1]["guidance_scale"] == 1.0
    assert calls[-1]["negative_prompt"] == ""

    # Default /v1/images/edits payload with whitespace negative_prompt succeeds.
    model.image_to_image(
        Image.new("RGB", (64, 64)),
        "Change background",
        size="original",
        negative_prompt=" ",
        denoising_strength=0.75,
        response_format="b64_json",
    )
    assert calls[-1]["num_inference_steps"] == 4
    assert calls[-1]["negative_prompt"] == ""

    # Explicit CFG / negative_prompt overrides are rejected as 400 client errors.
    for bad_kwargs in (
        {"guidance_scale": 7.5},
        {"negative_prompt": "blurry"},
        {"text_guidance_scale": 4.0},
        {"image_guidance_scale": 1.5},
    ):
        with pytest.raises(InvalidModelRequestError, match="DreamLite2-mobile"):
            model.text_to_image("a cat", size="64*64", **bad_kwargs)


def test_dreamlite2_cancellation_and_invalid_requests():
    model = DreamLite2Model("dl2-base", "/unused", _spec(False), device="cpu")
    model._pipeline = Mock(return_value=[Image.new("RGB", (64, 64))])
    model._pipeline.cfg_free = False

    cancel_event = threading.Event()
    cancel_event.set()
    with pytest.raises(RuntimeError, match="Image generation cancelled"):
        model.text_to_image("a cat", size="64*64", _cancel_event=cancel_event)

    for bad_kwargs in (
        {"n": 0},
        {"n": True},
        {"size": "100x100"},
        {"size": "0x64"},
        {"size": "64x-64"},
        {"size": "garbage"},
        {"width": 50},
        {"height": -32},
        {"num_inference_steps": 0},
        {"guidance_scale": -1.0},
        {"seed": -2},
        {"seed": True},
    ):
        with pytest.raises(InvalidModelRequestError):
            model.text_to_image("a cat", **bad_kwargs)

    with pytest.raises(InvalidModelRequestError):
        model.text_to_image("   ", size="64*64")
    with pytest.raises(InvalidModelRequestError):
        model.image_to_image("not-an-image", "edit")


@pytest.mark.parametrize("mobile", [False, True])
def test_dreamlite2_real_tiny_pipeline_t2i_and_edit_on_cpu(
    monkeypatch, tmp_path, mobile
):
    """Exercise bundled DreamLite2Transformer2DModel, TAEF2Wrapper, and both pipelines on CPU."""
    pytest.importorskip("diffusers")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from ....thirdparty.dreamlite2.models import DreamLite2Transformer2DModel
    from ....thirdparty.dreamlite2.models.taesd import TAESD
    from ....thirdparty.dreamlite2.pipelines.dreamlite2 import (
        pipeline_common,
        pipeline_dreamlite2,
    )

    subfolder = "DreamLite2-mobile" if mobile else "DreamLite2-base"
    bundle = tmp_path / subfolder
    for sub in ("transformer", "vae", "text_encoder", "tokenizer", "scheduler"):
        (bundle / sub).mkdir(parents=True)

    # Tiny DreamLite2Transformer2DModel with caption_channels=16 and latent_channels=32.
    transformer_cfg = {
        "in_channels": 32,
        "out_channels": 32,
        "patch_size": 1,
        "num_attention_heads": 2,
        "attention_head_dim": 16,
        "num_cross_attention_heads": 2,
        "cross_attention_head_dim": 16,
        "cross_attention_dim": 32,
        "caption_channels": 16,
        "num_layers": 1,
        "full_attention_layers_before": 1,
        "full_attention_layers_after": 0,
        "down_blocks": 1,
        "up_blocks": 1,
        "down_width": 32,
        "down_ffn_ratio": 2,
        "down_kernel_size": 3,
        "mlp_ratio": 2.0,
        "qk_norm": "rms_norm",
        "rope_axes_dim": [2, 3, 3],
        "rope_theta": 10000.0,
        "sample_size": 8,
        "timestep_scale": 1.0,
        "use_rope": True,
        "ref_t_scale": 10,
    }
    (bundle / "transformer" / "config.json").write_text(
        json.dumps(transformer_cfg), encoding="utf-8"
    )
    transformer = DreamLite2Transformer2DModel(**transformer_cfg)
    save_file(
        transformer.state_dict(),
        str(bundle / "transformer" / "diffusion_pytorch_model.safetensors"),
    )

    # Tiny TAEF2 weights exported in diffusers AutoencoderTiny state_dict key layout.
    taesd = TAESD(
        encoder_path=None,
        decoder_path=None,
        latent_channels=32,
        arch_variant="flux_2",
    )
    diffusers_vae_sd = {}
    for key, value in taesd.state_dict().items():
        encdec, idx_str, *rest = key.split(".")
        idx = int(idx_str) - (1 if encdec == "decoder" else 0)
        diffusers_vae_sd[".".join([encdec, "layers", str(idx), *rest])] = value
    save_file(
        diffusers_vae_sd, str(bundle / "vae" / "diffusion_pytorch_model.safetensors")
    )
    (bundle / "vae" / "config.json").write_text(
        json.dumps(
            {"latent_channels": 32, "scaling_factor": 1.137, "shift_factor": 0.0}
        ),
        encoding="utf-8",
    )
    (bundle / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": (
                    "DreamLite2MobilePipeline" if mobile else "DreamLite2Pipeline"
                )
            }
        ),
        encoding="utf-8",
    )

    class TinyTokenizer:
        padding_side = "right"

        def __call__(self, *, text, padding, max_length, truncation, return_tensors):
            batch = len(text)
            # Keep tokens > drop_index (64) so both T2I and Edit templates keep non-empty suffix.
            seq = 70
            return {
                "input_ids": torch.ones((batch, seq), dtype=torch.long),
                "attention_mask": torch.ones((batch, seq), dtype=torch.long),
            }

    class TinyBackbone(torch.nn.Module):
        def forward(self, input_ids, attention_mask, **kwargs):
            b, seq = input_ids.shape
            hidden = torch.zeros((b, seq, 16), dtype=torch.float32)
            return (hidden,)

    class TinyQwen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyBackbone()
            self.config = SimpleNamespace(
                get_text_config=lambda: SimpleNamespace(hidden_size=16)
            )

    monkeypatch.setattr(
        pipeline_dreamlite2,
        "load_qwen",
        lambda *args, **kwargs: (TinyTokenizer(), TinyQwen().eval()),
    )
    # Keep bucket sizes small so CPU execution finishes in under a second.
    monkeypatch.setattr(
        pipeline_common,
        "DEFAULT_IMAGE_BUCKETS",
        ((64, 64), (32, 64), (64, 32)),
    )

    model = DreamLite2Model(
        "dl2-tiny",
        str(tmp_path),
        _spec(mobile),
        device="cpu",
        torch_dtype="float32",
    )
    model.load()

    # Text-to-image determinism and output dimensions.
    t2i_1 = model.text_to_image(
        "a corgi",
        size="64*64",
        seed=42,
        num_inference_steps=2,
        response_format="b64_json",
    )
    t2i_2 = model.text_to_image(
        "a corgi",
        size="64*64",
        seed=42,
        num_inference_steps=2,
        response_format="b64_json",
    )
    assert t2i_1["data"] == t2i_2["data"]
    out_img = Image.open(BytesIO(base64.b64decode(t2i_1["data"][0]["b64_json"])))
    assert out_img.size == (64, 64)

    # Single-image edit and 2-image composition.
    src = Image.new("RGB", (64, 64), "red")
    ref = Image.new("RGB", (64, 64), "blue")
    edit_res = model.image_to_image(
        src,
        "make it green",
        seed=99,
        num_inference_steps=2,
        response_format="b64_json",
    )
    assert Image.open(
        BytesIO(base64.b64decode(edit_res["data"][0]["b64_json"]))
    ).size == (64, 64)
    compose_res = model.image_to_image(
        [src, ref],
        "combine them",
        seed=99,
        num_inference_steps=2,
        response_format="b64_json",
    )
    assert Image.open(
        BytesIO(base64.b64decode(compose_res["data"][0]["b64_json"]))
    ).size == (64, 64)


def _sdapi_api_for_model(model):
    from unittest.mock import AsyncMock

    from ....api.restful_api import RESTfulAPI

    class _ActorProxy:
        uid = "dl2-actor"

        async def txt2img(self, **kwargs):
            return json.dumps(await model.txt2img(**kwargs))

        async def img2img(self, **kwargs):
            return json.dumps(await model.img2img(**kwargs))

    api = object.__new__(RESTfulAPI)
    api._get_supervisor_ref = AsyncMock()
    api._get_supervisor_ref.return_value.get_model = AsyncMock(
        return_value=_ActorProxy()
    )
    api._check_model_access = lambda *a: None
    api._set_trace_model = lambda *a: None
    api._set_trace_model_type = lambda *a: None
    api._report_error_event = AsyncMock()
    return api


def _sdapi_http_request(payload: dict):
    from starlette.requests import Request

    async def receive():
        return {
            "type": "http.request",
            "body": json.dumps(payload).encode(),
            "more_body": False,
        }

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [],
            "query_string": b"",
        },
        receive,
    )


def _b64_png(size=(64, 64), color="red") -> str:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize("mobile", [False, True])
@pytest.mark.parametrize("route", ["txt2img", "img2img"])
async def test_dreamlite2_sdapi_preserves_default_and_explicit_cfg_scale(mobile, route):
    from fastapi import HTTPException

    from ....api.schemas import SDAPIImg2imgRequst, SDAPITxt2imgRequst

    model = DreamLite2Model("dl2-sdapi", "/unused", _spec(mobile), device="cpu")
    calls = []

    def fake_pipe(**kwargs):
        calls.append(kwargs)
        width = kwargs.get("width") or 512
        height = kwargs.get("height") or 512
        return [Image.new("RGB", (width, height), "blue")]

    fake_pipe.cfg_free = mobile
    model._pipeline = fake_pipe
    api = _sdapi_api_for_model(model)
    handler = api.sdapi_txt2img if route == "txt2img" else api.sdapi_img2img

    base_payload = {"model": "dl2-sdapi", "prompt": "a corgi"}
    if route == "img2img":
        base_payload["init_images"] = [_b64_png()]

    # 1. Default SDAPI request omitting cfg_scale uses each variant's own defaults.
    schema = SDAPITxt2imgRequst if route == "txt2img" else SDAPIImg2imgRequst
    assert schema.parse_obj(base_payload).cfg_scale is None
    resp = await handler(_sdapi_http_request(base_payload))
    assert resp.status_code == 200
    assert len(json.loads(resp.body)["images"]) == 1
    assert len(calls) == 1
    if mobile:
        assert calls[-1]["num_inference_steps"] == 4
        if route == "txt2img":
            assert calls[-1]["guidance_scale"] == 1.0
    else:
        assert calls[-1]["num_inference_steps"] == 20
        if route == "txt2img":
            assert calls[-1]["guidance_scale"] == 7.5
        else:
            assert calls[-1]["text_guidance_scale"] == 4.0
            assert calls[-1]["image_guidance_scale"] == 1.5

    # 2. Explicit cfg_scale=1.0 succeeds on both Base and Mobile.
    calls.clear()
    resp_one = await handler(_sdapi_http_request({**base_payload, "cfg_scale": 1.0}))
    assert resp_one.status_code == 200
    assert len(calls) == 1
    if not mobile:
        if route == "txt2img":
            assert calls[-1]["guidance_scale"] == 1.0
        else:
            assert calls[-1]["text_guidance_scale"] == 1.0

    # 3. Explicit cfg_scale=7.0 is rejected with HTTP 400 on Mobile and applied on Base.
    calls.clear()
    explicit_payload = {**base_payload, "cfg_scale": 7.0}
    if mobile:
        with pytest.raises(HTTPException) as exc_info:
            await handler(_sdapi_http_request(explicit_payload))
        assert exc_info.value.status_code == 400
        assert "DreamLite2-mobile" in exc_info.value.detail
        assert calls == []
    else:
        resp_seven = await handler(_sdapi_http_request(explicit_payload))
        assert resp_seven.status_code == 200
        assert len(calls) == 1
        if route == "txt2img":
            assert calls[-1]["guidance_scale"] == 7.0
        else:
            assert calls[-1]["text_guidance_scale"] == 7.0


@pytest.mark.asyncio
@pytest.mark.parametrize("mobile", [False, True])
async def test_dreamlite2_sdapi_img2img_rejects_mask_with_400(monkeypatch, mobile):
    from fastapi import HTTPException

    model = DreamLite2Model("dl2-sdapi", "/unused", _spec(mobile), device="cpu")
    model._pipeline = Mock()
    model._pipeline.cfg_free = mobile
    inpainting_spy = Mock(side_effect=AssertionError("inpainting must not be called"))
    image_to_image_spy = Mock(
        side_effect=AssertionError("image_to_image must not be called")
    )
    monkeypatch.setattr(model, "inpainting", inpainting_spy)
    monkeypatch.setattr(model, "image_to_image", image_to_image_spy)
    api = _sdapi_api_for_model(model)

    payload = {
        "model": "dl2-sdapi",
        "prompt": "edit subject",
        "init_images": [_b64_png()],
        "mask": _b64_png(color="white"),
    }
    with pytest.raises(HTTPException) as exc_info:
        await api.sdapi_img2img(_sdapi_http_request(payload))
    assert exc_info.value.status_code == 400
    assert "DreamLite2 does not support masked editing" in exc_info.value.detail
    inpainting_spy.assert_not_called()
    image_to_image_spy.assert_not_called()
    model._pipeline.assert_not_called()

    # Direct inpainting call also fails with InvalidModelRequestError.
    plain_model = DreamLite2Model("dl2-sdapi", "/unused", _spec(mobile), device="cpu")
    with pytest.raises(InvalidModelRequestError, match="masked editing"):
        plain_model.inpainting(Image.new("RGB", (64, 64)), Image.new("L", (64, 64)))
