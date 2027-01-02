# CI: linux

import os
from types import SimpleNamespace

import pytest
from PIL import Image

from ..deepseek_ocr import DeepSeekOCRModel
from ..got_ocr2 import GotOCR2Model
from ..unlimited_ocr import UnlimitedOCRModel


class _Model:
    def chat(self, tokenizer, image, **kwargs):
        # The image processor of GOT-OCR2 needs three channels.
        assert image.mode == "RGB"
        return "text"

    def infer(self, *args, output_path, **kwargs):
        with open(os.path.join(output_path, "result.md"), "w") as f:
            f.write("text")
        return "text"

    infer_multi = infer


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGBA"])
@pytest.mark.parametrize(
    "model_cls, options, pages",
    [
        (GotOCR2Model, {}, 1),
        (DeepSeekOCRModel, {}, 1),
        (DeepSeekOCRModel, {"prompt": "<image>\n<|grounding|>OCR this image."}, 1),
        (UnlimitedOCRModel, {}, 1),
        (UnlimitedOCRModel, {}, 2),
    ],
)
def test_ocr_converts_images_to_rgb(model_cls, options, pages, mode):
    spec = SimpleNamespace(model_ability=["ocr"])
    model = model_cls("test", "/unused", model_spec=spec)
    model._model, model._tokenizer = _Model(), object()
    image = Image.new(mode, (16, 16))

    result = model.ocr(image if pages == 1 else [image] * pages, **options)

    if isinstance(result, list):
        (result,) = result
    assert (result if isinstance(result, str) else result["text"]) == "text"
