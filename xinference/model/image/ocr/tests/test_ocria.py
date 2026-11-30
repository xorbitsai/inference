# CI: linux

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from ..ocria import OCRiaModel


@pytest.fixture
def transformers_runtime(monkeypatch):
    runtime = ModuleType("transformers")
    runtime.__version__ = "5.3.0"
    runtime.AutoProcessor = Mock()
    runtime.AutoModelForImageTextToText = Mock()
    monkeypatch.setitem(sys.modules, "transformers", runtime)
    return runtime


@pytest.mark.parametrize(
    "generation_args, max_new_tokens",
    [
        ({}, 24576),
        ({"max_tokens": 32}, 32),
        ({"max_tokens": 32, "max_new_tokens": 64}, 64),
    ],
)
def test_ocria_uses_local_prompt_and_preserves_markdown(
    transformers_runtime, tmp_path, generation_args, max_new_tokens
):
    system_prompt = "Transcribe this page exactly.\n"
    (tmp_path / "prompt.txt").write_text(system_prompt, encoding="utf-8")
    processor = transformers_runtime.AutoProcessor.from_pretrained.return_value
    model = (
        transformers_runtime.AutoModelForImageTextToText.from_pretrained.return_value
    )
    model.to.return_value = model.eval.return_value = model
    model.device = torch.device("cpu")
    model.dtype = torch.float32

    # Include nested code fences to distinguish them from the model's wrapper.
    markdown = (
        "# Heading\n\n"
        '<table><tr><td colspan="2">Header</td></tr></table>\n\n'
        "$x^2$\n\n```mermaid\ngraph TD\n```\n\n    indented text"
    )
    processor.decode.return_value = f"```markdown\n{markdown}\n```\n"
    encoded = processor.apply_chat_template.return_value
    input_ids = torch.tensor([[1, 2]])
    encoded.to.return_value = {"input_ids": input_ids}

    def generate(**kwargs):
        assert torch.is_inference_mode_enabled()
        return torch.tensor([[1, 2, 3, 4]])

    model.generate.side_effect = generate
    adapter = OCRiaModel("ocria-test", str(tmp_path), device="cpu", cpu_offload=True)
    with Image.new("RGBA", (10, 20)) as page:
        assert (
            adapter.ocr(
                page,
                prompt="Generic UI prompt",
                request_id="request",
                model_size="gundam",
                test_compress=False,
                save_results=False,
                eval_mode=True,
                enable_thinking=True,
                **generation_args,
            )
            == markdown
        )

    transformers_runtime.AutoProcessor.from_pretrained.assert_called_once_with(
        str(tmp_path), local_files_only=True
    )
    transformers_runtime.AutoModelForImageTextToText.from_pretrained.assert_called_once_with(
        str(tmp_path), local_files_only=True, dtype=torch.float32
    )
    model.to.assert_called_once_with(torch.device("cpu"))
    model.eval.assert_called_once_with()
    template_call = processor.apply_chat_template.call_args
    system, user = template_call.args[0]
    assert system == {
        "role": "system",
        "content": [{"type": "text", "text": system_prompt}],
    }
    assert user["role"] == "user"
    (page_content,) = user["content"]
    assert page_content["type"] == "image"
    assert page_content["image"].mode == "RGB"
    assert page_content["image"].size == (10, 20)
    assert template_call.kwargs == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "return_tensors": "pt",
        "enable_thinking": False,
    }
    encoded.to.assert_called_once_with(device=model.device, dtype=model.dtype)
    model.generate.assert_called_once_with(
        input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False
    )
    assert processor.decode.call_args.args[0].tolist() == [3, 4]
    assert processor.decode.call_args.kwargs == {
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }


def test_ocria_load_requires_cached_prompt(transformers_runtime, tmp_path):
    adapter = OCRiaModel("ocria-test", str(tmp_path), device="cpu")
    with pytest.raises(FileNotFoundError, match="prompt.txt"):
        adapter.load()
    transformers_runtime.AutoProcessor.from_pretrained.assert_not_called()
    transformers_runtime.AutoModelForImageTextToText.from_pretrained.assert_not_called()


def test_ocria_load_rejects_incompatible_transformers(transformers_runtime):
    transformers_runtime.__version__ = "5.2.0"
    with pytest.raises(ImportError, match=r"transformers>=5\.3\.0"):
        OCRiaModel("ocria-test").load()
