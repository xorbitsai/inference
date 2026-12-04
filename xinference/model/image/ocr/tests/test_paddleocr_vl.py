# CI: linux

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

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from ...cache_manager import ImageCacheManager
from ...core import create_image_model_instance, resolve_image_model_engine
from ..ocr_family import OCR_ENGINES
from ..paddleocr_vl import PaddleOCRVLModel


@pytest.mark.parametrize(
    "hub, revision", [("huggingface", "main"), ("modelscope", "master")]
)
@pytest.mark.parametrize("version, dependency", [("1.8", "5.25.0"), ("1.6", "4.55.0")])
def test_paddleocr_vl_registration(
    monkeypatch, tmp_path, hub, revision, version, dependency
):
    name = f"PaddleOCR-VL-{version}"

    def cache(manager):
        assert manager._model_family.model_id == f"PaddlePaddle/{name}"
        assert manager._model_family.model_hub == hub
        assert manager._model_family.model_revision == revision
        return str(tmp_path)

    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    assert set(OCR_ENGINES[name]) == {"transformers"}
    assert resolve_image_model_engine(name) == "transformers"

    model = create_image_model_instance(
        "paddleocr-vl-test",
        name,
        download_hub=hub,
        enable_virtual_env=False,
        _xinference_skip_runtime_preflight=True,
    )

    assert type(model) is PaddleOCRVLModel
    assert model.model_ability == ["ocr"]
    family = model.model_family
    assert family.model_id == f"PaddlePaddle/{name}"
    assert family.model_hub == hub
    assert family.model_revision == revision
    assert f"transformers=={dependency}" in family.virtualenv.packages
    assert model._model_path == str(tmp_path)


@pytest.fixture
def runtime(monkeypatch):
    runtime = ModuleType("transformers")
    runtime.__version__ = "5.25.0"
    runtime.AutoProcessor = Mock()
    runtime.AutoModelForImageTextToText = Mock()
    runtime.AutoModelForCausalLM = Mock()
    monkeypatch.setitem(sys.modules, "transformers", runtime)

    processor = runtime.AutoProcessor.from_pretrained.return_value
    processor.image_processor.size = {"shortest_edge": 112896}
    processor.tokenizer.eos_token_id = 2
    processor.decode.return_value = "result"
    processor.batch_decode.return_value = ["legacy result"]

    class Batch(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

    processor.apply_chat_template.return_value.to.return_value = Batch(
        input_ids=torch.tensor([[5, 6]])
    )

    model = Mock(device=torch.device("cpu"))
    model.to.return_value = model.eval.return_value = model
    model.parameters.return_value = iter([torch.empty(0)])
    runtime.AutoModelForImageTextToText.from_pretrained.return_value = model
    runtime.AutoModelForCausalLM.from_pretrained.return_value = model
    return runtime, model, processor


@pytest.mark.parametrize(
    "request_kwargs, prompt, has_eos",
    [
        ({}, "OCR:", True),
        ({"task": "table"}, "Table Recognition:", True),
        ({"task": "formula", "max_new_tokens": 17}, "Formula Recognition:", False),
        ({"task": "chart"}, "Chart Recognition:", True),
        ({"task": "spotting"}, "Spotting:", True),
        ({"task": "seal"}, "Seal Recognition:", True),
        ({"task": "table", "prompt": "Custom prompt"}, "Custom prompt", True),
    ],
)
def test_paddleocr_vl_18_task_processing(
    tmp_path, runtime, request_kwargs, prompt, has_eos
):
    transformers, model, processor = runtime
    model_spec = SimpleNamespace(
        model_name="PaddleOCR-VL-1.8", model_ability=["ocr"], is_builtin=True
    )
    adapter = PaddleOCRVLModel(
        "test", str(tmp_path), device="cpu", model_spec=model_spec
    )
    adapter.load()
    transformers.AutoProcessor.from_pretrained.assert_called_once_with(
        str(tmp_path), trust_remote_code=False
    )
    transformers.AutoModelForImageTextToText.from_pretrained.assert_called_once_with(
        str(tmp_path), trust_remote_code=False, dtype=torch.float32
    )
    transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()

    generated = [8, 2, 9]
    model.generate.return_value = torch.tensor(
        [[5, 6, *generated, *([2] if has_eos else [])]]
    )
    image = Image.new("L", (28, 56))
    result = adapter.ocr(image, return_dict=True, **request_kwargs)

    task = request_kwargs.get("task", "ocr")
    assert result["text"] == "result"
    assert result["task"] == task
    assert result["success"] is True
    template = processor.apply_chat_template.call_args
    (message,) = template.args[0]
    assert message["role"] == "user"
    image_content, text_content = message["content"]
    assert image_content["type"] == "image"
    assert image_content["image"].mode == "RGB"
    assert image_content["image"].size == (
        (56, 112) if task == "spotting" else (28, 56)
    )
    assert text_content == {"type": "text", "text": prompt}
    assert template.kwargs == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "return_tensors": "pt",
        "processor_kwargs": {
            "images_kwargs": {
                "size": {
                    "shortest_edge": 112896,
                    "longest_edge": (2048 if task == "spotting" else 1280) * 28 * 28,
                }
            }
        },
    }
    assert model.generate.call_args.kwargs["max_new_tokens"] == request_kwargs.get(
        "max_new_tokens", 512
    )
    assert list(processor.decode.call_args.args[0]) == generated
    assert not processor.decode.call_args.kwargs.get("skip_special_tokens", False)


def test_paddleocr_vl_16_keeps_legacy_processing(tmp_path, runtime):
    transformers, model, processor = runtime
    transformers.__version__ = "4.55.0"
    model_spec = SimpleNamespace(
        model_name="PaddleOCR-VL-1.6", model_ability=["ocr"], is_builtin=True
    )
    adapter = PaddleOCRVLModel(
        "test", str(tmp_path), device="cpu", model_spec=model_spec
    )
    adapter.load()
    transformers.AutoProcessor.from_pretrained.assert_called_once_with(
        str(tmp_path), trust_remote_code=True
    )
    transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
        str(tmp_path), trust_remote_code=True, torch_dtype=torch.float32
    )
    transformers.AutoModelForImageTextToText.from_pretrained.assert_not_called()

    model.generate.return_value = torch.tensor([[5, 6, 8, 2]])
    image = Image.new("RGB", (28, 56))
    assert adapter.ocr(image, task="table") == "legacy result"
    (message,) = processor.apply_chat_template.call_args.args[0]
    assert message["content"][-1] == {"type": "text", "text": "Table Recognition:"}
    assert "processor_kwargs" not in processor.apply_chat_template.call_args.kwargs
    assert model.generate.call_args.kwargs["max_new_tokens"] == 1024
    assert processor.batch_decode.call_args.args[0].tolist() == [[8, 2]]
    assert processor.batch_decode.call_args.kwargs == {"skip_special_tokens": True}
