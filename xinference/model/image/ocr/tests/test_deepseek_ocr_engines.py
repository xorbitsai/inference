# CI: linux

import sys
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from ..mlx import MLXDeepSeekOCRModel
from ..vllm import VLLMDeepSeekOCRModel

SPEC = SimpleNamespace(model_ability=["ocr"])


@pytest.mark.parametrize("options, max_tokens", [({}, 8192), ({"max_tokens": 32}, 32)])
def test_vllm_returns_special_tokens_of_long_pages(monkeypatch, options, max_tokens):
    module = ModuleType("vllm")
    module.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "vllm", module)
    calls = []

    def generate(inputs, sampling_params):
        calls.append(sampling_params)
        return [SimpleNamespace(outputs=[SimpleNamespace(text="text")])]

    model = VLLMDeepSeekOCRModel("test", "/unused", model_spec=SPEC)
    model._model = SimpleNamespace(generate=generate)

    assert model.ocr(Image.new("RGB", (16, 16)), **options)["text"] == "text"

    (sampling_params,) = calls
    # <table>, <td>, <|ref|> and <|det|> are special tokens.
    assert sampling_params.skip_special_tokens is False
    assert sampling_params.max_tokens == max_tokens


@pytest.mark.parametrize("options, max_tokens", [({}, 8192), ({"max_tokens": 32}, 32)])
def test_mlx_reads_long_pages(monkeypatch, options, max_tokens):
    calls = []

    def generate_step(*args, **kwargs):
        calls.append(kwargs)
        return iter(())

    module, generate = ModuleType("mlx_vlm"), ModuleType("mlx_vlm.generate")
    generate.generate_step = generate_step
    monkeypatch.setitem(sys.modules, "mlx_vlm", module)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", generate)
    detokenizer = SimpleNamespace(
        reset=lambda: None, finalize=lambda: None, last_segment="text"
    )
    model = MLXDeepSeekOCRModel("test", "/unused", model_spec=SPEC)
    model._processor = SimpleNamespace(detokenizer=detokenizer, tokenizer=None)
    monkeypatch.setattr(model, "_prepare_inputs", lambda *args: (None, None, None, {}))

    assert model.ocr(Image.new("RGB", (16, 16)), **options)["text"] == "text"

    (call,) = calls
    assert call["max_tokens"] == max_tokens
