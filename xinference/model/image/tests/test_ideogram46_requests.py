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
import io
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ..ideogram46 import Ideogram46ImageModel


@pytest.fixture(params=["BF16", "FP8", "NF4"])
def model(request):
    precision = request.param
    return Ideogram46ImageModel(
        f"ideogram-{precision.lower()}",
        f"/cached/ideogram-{precision.lower()}",
        SimpleNamespace(quantization=precision, default_generate_config=None),
        device="cpu",
    )


def test_bf16_load_assembles_local_pipeline(monkeypatch, tmp_path):
    model = Ideogram46ImageModel(
        "ideogram-bf16",
        str(tmp_path),
        SimpleNamespace(quantization="BF16"),
        device="cpu",
    )
    components = {
        name: SimpleNamespace(from_pretrained=Mock(return_value=Mock()))
        for name in ("transformer", "vae", "text_encoder", "tokenizer", "scheduler")
    }
    transformer = components["transformer"].from_pretrained.return_value
    text_encoder = components["text_encoder"].from_pretrained.return_value
    transformer.dtype = text_encoder.dtype = torch.bfloat16
    pipe = Mock(transformer=transformer, text_encoder=text_encoder)
    build = Mock(return_value=pipe)
    build.load_config.return_value = {
        "transformer": ["diffusers", "Ideogram46Transformer2DModel"],
        "_diffusers_version": "0.40.0.dev0",
        "mu": 1.5,
    }
    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            AutoencoderKLFlux2=components["vae"],
            FlowMatchEulerDiscreteScheduler=components["scheduler"],
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            Qwen3VLModel=components["text_encoder"],
            Qwen2Tokenizer=components["tokenizer"],
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.ideogram46_diffusers",
        SimpleNamespace(
            Ideogram46Pipeline=build,
            Ideogram46Transformer2DModel=components["transformer"],
        ),
    )

    model.load()
    build.load_config.assert_called_once_with(tmp_path, local_files_only=True)
    for name, module in components.items():
        expected_kwargs: dict[str, object] = {"local_files_only": True}
        if name in ("transformer", "vae"):
            expected_kwargs["torch_dtype"] = torch.bfloat16
        elif name == "text_encoder":
            expected_kwargs["dtype"] = torch.bfloat16
        module.from_pretrained.assert_called_once_with(
            tmp_path / name, **expected_kwargs
        )
    build.assert_called_once_with(
        mu=1.5,
        **{
            name: module.from_pretrained.return_value
            for name, module in components.items()
        },
    )
    pipe.to.assert_called_once_with("cpu")

    model._cpu_offload = True
    model._device = "cuda:0"
    model.load()
    pipe.enable_model_cpu_offload.assert_called_once_with(device="cuda:0")
    text_encoder.dtype = torch.float32
    with pytest.raises(RuntimeError, match="did not load BF16 weights"):
        model.load()


@pytest.mark.parametrize("precision", ["FP8", "NF4"])
def test_load_uses_quantized_checkpoint(precision, monkeypatch):
    model = Ideogram46ImageModel(
        f"ideogram-{precision.lower()}",
        f"/cached/ideogram-{precision.lower()}",
        SimpleNamespace(quantization=precision),
        device="cpu",
    )

    class Fp8Linear:
        weight = SimpleNamespace(dtype=torch.float8_e4m3fn)

    class Linear4bit:
        weight = SimpleNamespace(quant_state=SimpleNamespace(quant_type="nf4"))

    module = Fp8Linear() if precision == "FP8" else Linear4bit()
    pipe = SimpleNamespace(
        conditional_transformer=SimpleNamespace(modules=lambda: [module]),
        text_encoder=SimpleNamespace(modules=lambda: [module]),
    )
    load = Mock(return_value=pipe)
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.ideogram46",
        SimpleNamespace(
            Ideogram4_6Pipeline=SimpleNamespace(from_pretrained=load),
            Ideogram4_6PipelineConfig=SimpleNamespace,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.ideogram46.quantized_loading",
        SimpleNamespace(Fp8Linear=Fp8Linear),
    )
    monkeypatch.setitem(
        sys.modules, "bitsandbytes.nn", SimpleNamespace(Linear4bit=Linear4bit)
    )
    if precision == "NF4":
        with pytest.raises(ValueError, match="CUDA or ROCm"):
            model.load()
        load.assert_not_called()
        model._device = "cuda"
    model.load()
    load.assert_called_once_with(
        config=SimpleNamespace(weights_repo=model._model_path),
        device=model._device,
        dtype=torch.bfloat16,
    )
    pipe.conditional_transformer.modules = lambda: []
    with pytest.raises(RuntimeError, match=f"did not load {precision} weights"):
        model.load()


def test_generation_uses_backend_sampler_and_seed(model):
    output = Image.new("RGB", (256, 272))
    bf16 = model.model_spec.quantization == "BF16"
    pipeline = model._pipeline = Mock(
        return_value=SimpleNamespace(images=[output]) if bf16 else [output]
    )

    result = model.text_to_image(
        "A blue vase", n=2, size="256x272", seed=[12, 34], response_format="b64_json"
    )

    assert len(result["data"]) == 2
    for call, image_seed, image in zip(
        pipeline.call_args_list, [12, 34], result["data"]
    ):
        assert call.args == ("A blue vase",)
        assert call.kwargs["reference_images"] is None
        assert (call.kwargs["width"], call.kwargs["height"]) == (256, 272)
        assert call.kwargs["snapback"] is True
        if bf16:
            assert call.kwargs["num_inference_steps"] == 12
            assert call.kwargs["generator"].initial_seed() == image_seed
        else:
            assert call.kwargs["num_steps"] == 12
            assert call.kwargs["seed"] == image_seed
        assert "guidance_scale" not in call.kwargs
        with Image.open(io.BytesIO(base64.b64decode(image["b64_json"]))) as decoded:
            assert decoded.size == output.size


@pytest.mark.parametrize("multi_reference", [False, True])
def test_edit_preserves_reference_order_and_defers_original_size(
    model, multi_reference
):
    first = Image.new("RGB", (271, 283), "red")
    other_references = (
        [Image.new("RGB", (320, 320), color) for color in ("green", "blue")]
        if multi_reference
        else []
    )
    result = [first]
    pipeline = model._pipeline = Mock(
        return_value=(
            SimpleNamespace(images=result)
            if model.model_spec.quantization == "BF16"
            else result
        )
    )
    model.image_to_image(
        first,
        "Recolor the subject",
        size="",
        seed=5,
        negative_prompt=" ",
        denoising_strength=0.75,
        reference_images=other_references,
        response_format="b64_json",
    )
    assert pipeline.call_args.kwargs["reference_images"] == [[first, *other_references]]
    assert not {"width", "height", "image", "denoising_strength"} & (
        pipeline.call_args.kwargs.keys()
    )


def test_upstream_size_validation_is_a_client_error(model):
    model._pipeline = Mock(side_effect=ValueError("width must be divisible by 16"))
    with pytest.raises(InvalidModelRequestError, match="width must be divisible by 16"):
        model.text_to_image("A blue vase", size="257x256")


def test_signed_dimensions_are_not_accepted(model):
    model._pipeline = Mock()
    with pytest.raises(InvalidModelRequestError, match="Invalid image size"):
        model.text_to_image("A blue vase", size="256x-256")
    model._pipeline.assert_not_called()
