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

from unittest.mock import Mock

import pytest
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ..core import ImageModelFamilyV2
from ..modular import ModularDiffusionModel


def _model(max_reference_images: int = 2) -> ModularDiffusionModel:
    spec = ImageModelFamilyV2(
        model_family="modular",
        model_name="test-modular",
        model_id="test/modular",
        model_revision="main",
        model_ability=["text2image", "image2image"],
    )
    model = ModularDiffusionModel("test", "/unused", spec)
    model._display_name = "Test Modular Image"
    model._component_label = "Test Modular Image"
    model._max_reference_images = max_reference_images
    pipeline = Mock()
    pipeline.blocks.input_names = ["prompt"]
    pipeline.return_value = ["image"]
    model._model = pipeline
    return model


def test_generate_rejects_non_string_prompt_as_client_error():
    model = _model()

    with pytest.raises(InvalidModelRequestError, match="string prompt"):
        model._generate(["first", "second"], 1, None, "url")


def test_image_to_image_rejects_multiple_prompts_as_client_error():
    model = _model()
    image = Image.new("RGB", (1, 1))

    with pytest.raises(InvalidModelRequestError, match="string prompt"):
        model.image_to_image(image, prompt=["first", "second"])


def test_image_to_image_rejects_too_many_reference_images_as_client_error():
    model = _model(max_reference_images=1)
    images = [Image.new("RGB", (1, 1)) for _ in range(2)]

    with pytest.raises(InvalidModelRequestError, match="reference images"):
        model.image_to_image(images[0], reference_images=images)


def test_image_to_image_rejects_non_pil_reference_as_client_error():
    model = _model()

    with pytest.raises(InvalidModelRequestError, match="must be PIL images"):
        model.image_to_image("not-an-image", prompt="edit")
