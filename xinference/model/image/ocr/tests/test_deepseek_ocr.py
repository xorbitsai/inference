# CI: linux

from types import SimpleNamespace

import pytest
from PIL import Image

from ..deepseek_ocr import DeepSeekOCRModel


@pytest.mark.parametrize(
    "prompt", [None, "<image>\n<|grounding|>Convert the document to markdown."]
)
@pytest.mark.parametrize("batch", [False, True])
def test_ocr_returns_the_text_of_a_single_run(prompt, batch):
    eval_modes = []

    def infer(eval_mode=False, **kwargs):
        # Like upstream, which only prints the text without eval_mode.
        eval_modes.append(eval_mode)
        return "text" if eval_mode else None

    spec = SimpleNamespace(model_ability=["ocr"])
    model = DeepSeekOCRModel("test", "/unused", model_spec=spec)
    model._model, model._tokenizer = SimpleNamespace(infer=infer), object()
    image = Image.new("RGB", (16, 16))

    result = model.ocr(
        [image] if batch else image, **({"prompt": prompt} if prompt else {})
    )

    assert (result[0] if batch else result)["text"] == "text"
    assert eval_modes == [True]


def test_ocr_lets_the_model_save_its_results(tmp_path):
    calls = []
    spec = SimpleNamespace(model_ability=["ocr"])
    model = DeepSeekOCRModel("test", "/unused", model_spec=spec)
    model._model = SimpleNamespace(infer=lambda **kwargs: calls.append(kwargs))
    model._tokenizer = object()

    model.ocr(Image.new("RGB", (16, 16)), save_results=True, save_dir=str(tmp_path))

    (call,) = calls
    assert call["save_results"] is True
    assert call["eval_mode"] is False
