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

import asyncio
import base64
import io
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from PIL import Image

from ....core.model import ModelActor
from ....core.progress_tracker import Progressor
from .. import load_model_family_from_json
from ..engine import DiffusersImageModel


@pytest.fixture(params=["Qwen-Image-2.1", "Qwen-Image-2.1-Turbo"])
def families(request):
    result = {}
    load_model_family_from_json(
        str(Path(__file__).parents[1] / "models" / f"{request.param}.json"), result
    )
    return result[request.param]


def test_metadata(families):
    specs = {spec.model_hub: spec for spec in families}
    assert set(specs) == {"huggingface", "modelscope"}
    for hub, revision in (("huggingface", "main"), ("modelscope", "master")):
        spec = specs[hub]
        assert spec.model_id == f"Qwen/{spec.model_name}"
        assert spec.model_revision == revision
        assert spec.model_ability == ["text2image", "image2image"]
        assert spec.default_model_config == {"torch_dtype": "bfloat16"}
        steps = 8 if spec.model_name.endswith("-Turbo") else 40
        assert spec.default_generate_config == {"num_inference_steps": steps}
        assert "transformers>=5.17.0,<6" in spec.virtualenv.packages
        assert (
            'git+https://github.com/huggingface/diffusers ; #engine# == "diffusers"'
            in spec.virtualenv.packages
        )


@pytest.fixture
def loaded_model(monkeypatch, families):
    calls = []
    model_path = f"/models/{families[0].model_name.lower()}"

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == model_path
            assert kwargs == {
                "torch_dtype": torch.bfloat16,
                "device_map": "balanced",
            }
            return cls()

        def __call__(
            self,
            prompt=None,
            image=None,
            width=None,
            height=None,
            num_inference_steps=40,
            num_images_per_prompt=1,
            generator=None,
            sigmas=None,
        ):
            calls.append(
                dict(
                    prompt=prompt,
                    image=image,
                    width=width,
                    height=height,
                    steps=num_inference_steps,
                    n=num_images_per_prompt,
                    seed=generator.initial_seed() if generator is not None else None,
                    sigmas=sigmas,
                )
            )
            return SimpleNamespace(
                images=[Image.new("RGBA", (32, 32), (1, 2, 3, 42))]
                * num_images_per_prompt
            )

    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            QwenImage21Pipeline=FakePipeline,
            DiffusionPipeline=FakePipeline,
            AutoPipelineForImage2Image=SimpleNamespace(
                from_pipe=lambda *args, **kwargs: pytest.fail("must reuse pipeline")
            ),
        ),
    )
    model = DiffusersImageModel(
        "qwen21",
        model_path,
        model_spec=families[0],
        torch_dtype="bfloat16",
        device_map="balanced",
    )
    model.load()
    return model, calls


@pytest.mark.asyncio
async def test_qwen_image21_runs_generation_and_edit_on_autoscaled_replica(
    loaded_model, monkeypatch
):
    model, calls = loaded_model
    # Keep process-wide GC and device cleanup out of the fake pipeline's queue deadline.
    monkeypatch.setattr(model, "_release_after", nullcontext)
    actor = ModelActor(
        "supervisor",
        "worker",
        model,
        "qwen21-0",
        model_engine="diffusers",
        replica_admission={
            "concurrency_per_replica": 8,
            "queue_capacity": 4,
            "queue_timeout_ms": 1000,
        },
    )
    actor.record_metrics = AsyncMock()
    actor._get_progressor = AsyncMock(
        side_effect=lambda _: Progressor(None, AsyncMock(), asyncio.get_running_loop())
    )
    await actor.wait_for_load()

    reference = Image.new("RGBA", (64, 48), (1, 2, 3, 42))
    for result in await asyncio.gather(
        actor.text_to_image(
            "A transparent sticker", size="64*64", response_format="b64_json"
        ),
        actor.image_to_image(reference, "Make it blue", response_format="b64_json"),
    ):
        image = Image.open(
            io.BytesIO(base64.b64decode(json.loads(result)["data"][0]["b64_json"]))
        )
        assert image.mode == "RGBA"
    assert calls[0]["image"] is None
    assert calls[1]["image"] is reference


def test_text_to_image(loaded_model):
    model, calls = loaded_model
    images = asyncio.run(
        model.text_to_image(
            "A transparent sticker",
            n=2,
            size="2048*2048",
            seed=42,
            _return_images=True,
        )
    )
    assert len(images) == 2
    assert images[0].mode == "RGBA"
    assert calls == [
        dict(
            prompt="A transparent sticker",
            image=None,
            width=2048,
            height=2048,
            steps=model._model_spec.default_generate_config["num_inference_steps"],
            n=2,
            seed=42,
            sigmas=None,
        )
    ]


def test_sampling_sigmas_override_reaches_pipeline(loaded_model):
    model, calls = loaded_model
    sigmas = [1.0, 0.75, 0.5, 0.25]
    asyncio.run(model.text_to_image("A sticker", sigmas=sigmas, _return_images=True))
    assert calls[0]["sigmas"] == sigmas


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("size", [None, "2400*1792"])
def test_edit_preserves_references_and_alpha(loaded_model, multiple, size):
    model, calls = loaded_model
    primary = Image.new("RGBA", (64, 48), (1, 2, 3, 42))
    reference = Image.new("RGB", (32, 48))
    kwargs = {"reference_images": [reference]} if multiple else {}
    result = model.image_to_image(
        primary,
        prompt="Edit",
        size=size,
        num_inference_steps=12,
        response_format="b64_json",
        **kwargs,
    )
    assert model._ability_to_models["image2image", None] is model._model
    assert calls == [
        dict(
            prompt="Edit",
            image=[primary, reference] if multiple else primary,
            width=2400 if size else None,
            height=1792 if size else None,
            steps=12,
            n=1,
            seed=None,
            sigmas=None,
        )
    ]
    output = Image.open(io.BytesIO(base64.b64decode(result["data"][0]["b64_json"])))
    assert output.mode == "RGBA"
    assert output.getpixel((0, 0)) == (1, 2, 3, 42)


def test_edit_pads_every_reference_image(loaded_model):
    model, calls = loaded_model
    primary = Image.new("RGBA", (60, 44), (1, 2, 3, 42))
    reference = Image.new("RGB", (30, 50))
    model.image_to_image(
        primary,
        prompt="Edit",
        reference_images=[reference],
        padding_image_to_multiple=16,
        response_format="b64_json",
    )
    assert [image.size for image in calls[0]["image"]] == [(64, 48), (32, 64)]
