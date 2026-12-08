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
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from .....core.utils import filter_virtualenv_packages_by_markers
from ...cache_manager import ImageCacheManager
from ...core import create_image_model_instance, resolve_image_model_engine
from .. import vllm as vllm_ocr
from ..ocr_family import OCR_ENGINES
from ..paddleocr_vl import PaddleOCRVLModel
from ..vllm import VLLMPaddleOCRVLModel


@pytest.mark.parametrize(
    "hub, revision", [("huggingface", "main"), ("modelscope", "master")]
)
@pytest.mark.parametrize(
    "name, dependency, engines",
    [
        ("PaddleOCR-VL-1.8", "5.25.0", {"transformers", "vllm"}),
        ("PaddleOCR-VL-1.6", "4.55.0", {"transformers"}),
        ("PaddleOCR-VL", "4.55.0", {"transformers"}),
    ],
)
def test_paddleocr_vl_registration(
    monkeypatch, tmp_path, hub, revision, name, dependency, engines
):
    def cache(manager):
        assert manager._model_family.model_id == f"PaddlePaddle/{name}"
        assert manager._model_family.model_hub == hub
        assert manager._model_family.model_revision == revision
        return str(tmp_path)

    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    assert set(OCR_ENGINES[name]) == engines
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
    packages = filter_virtualenv_packages_by_markers(
        family.virtualenv.packages, "transformers", None
    )
    assert f"transformers=={dependency}" in packages
    assert not any(package.startswith("vllm") for package in packages)
    assert model._model_path == str(tmp_path)


@pytest.mark.parametrize(
    "hub, revision", [("huggingface", "main"), ("modelscope", "master")]
)
def test_paddleocr_vl_18_vllm_registration(monkeypatch, tmp_path, hub, revision):
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(ImageCacheManager, "cache", cache)

    model = create_image_model_instance(
        "paddleocr-vl-vllm-test",
        "PaddleOCR-VL-1.8",
        download_hub=hub,
        model_engine="vllm",
        enable_virtual_env=True,
        _xinference_skip_runtime_preflight=True,
    )

    assert type(model) is VLLMPaddleOCRVLModel
    assert model.model_ability == ["ocr"]
    assert model._model_path == str(tmp_path)
    family = model.model_family
    assert family.model_id == "PaddlePaddle/PaddleOCR-VL-1.8"
    assert family.model_hub == hub
    assert family.model_revision == revision
    assert family.model_engine == "vllm"
    packages = filter_virtualenv_packages_by_markers(
        family.virtualenv.packages, "vllm", None
    )
    assert {"vllm==0.34.0", "transformers==5.22.2"} <= set(packages)
    assert {
        "pillow==11.3.0",
        "transformers==5.25.0",
        "#system_torch#",
        "#system_torchvision#",
    }.isdisjoint(packages)
    cache.assert_called_once_with()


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


@pytest.fixture
def vllm_runtime(monkeypatch, tmp_path):
    threads = {}
    tokenizer = Mock(eos_token_id=2)
    tokenizer.apply_chat_template.return_value = "rendered prompt"
    engine = Mock()
    engine.get_tokenizer.return_value = tokenizer

    def load(*args):
        threads["load"] = threading.get_ident()
        return engine

    def shutdown():
        threads["stop"] = threading.get_ident()

    loader = Mock(side_effect=load)
    monkeypatch.setattr(vllm_ocr, "_load_vllm_model", loader)
    engine.shutdown.side_effect = shutdown

    vllm = ModuleType("vllm")
    vllm.SamplingParams = Mock(side_effect=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    spec = SimpleNamespace(
        model_name="PaddleOCR-VL-1.8", model_ability=["ocr"], is_builtin=True
    )
    adapter = VLLMPaddleOCRVLModel(
        "paddleocr-vl-vllm-test", str(tmp_path), model_spec=spec
    )
    try:
        yield adapter, loader, engine, tokenizer, threads
    finally:
        adapter.stop()


@pytest.mark.parametrize(
    "request_kwargs, task_prompt, decoded, has_eos",
    [
        ({}, "OCR:", "正文内容", True),
        ({"task": "table"}, "Table Recognition:", "<fcel>A<nl>", True),
        (
            {"task": "formula", "max_new_tokens": 17},
            "Formula Recognition:",
            "x^2 + y^2 = z^2",
            False,
        ),
        ({"task": "spotting"}, "Spotting:", "text at coordinates", True),
    ],
)
def test_paddleocr_vl_18_vllm_task_processing(
    vllm_runtime, tmp_path, request_kwargs, task_prompt, decoded, has_eos
):
    adapter, loader, engine, tokenizer, threads = vllm_runtime
    token_ids = [8, 2, 9]
    completion = SimpleNamespace(token_ids=token_ids + ([2] if has_eos else []))
    tokenizer.decode.return_value = decoded

    def generate(*args, **kwargs):
        threads["generate"] = threading.get_ident()
        return [SimpleNamespace(outputs=[completion])]

    engine.generate.side_effect = generate
    adapter.load()
    loader.assert_called_once()
    path, engine_config = loader.call_args.args
    assert path == str(tmp_path)
    assert engine_config["trust_remote_code"] is False

    result = adapter.ocr(Image.new("L", (28, 56)), return_dict=True, **request_kwargs)

    task = request_kwargs.get("task", "ocr")
    assert result == {
        "text": decoded,
        "model": "paddleocr-vl",
        "success": True,
        "task": task,
    }
    tokenizer.apply_chat_template.assert_called_once_with(
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": task_prompt}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    (request,) = engine.generate.call_args.args[0]
    assert request["prompt"] == "rendered prompt"
    image = request["multi_modal_data"]["image"]
    assert image.mode == "RGB"
    assert image.size == ((56, 112) if task == "spotting" else (28, 56))
    assert request["mm_processor_kwargs"] == {
        "size": {
            "shortest_edge": 112896,
            "longest_edge": (2048 if task == "spotting" else 1280) * 28 * 28,
        }
    }
    assert engine.generate.call_args.args[1] == {
        "max_tokens": request_kwargs.get("max_new_tokens", 512),
        "temperature": 0,
        "detokenize": False,
    }
    assert list(tokenizer.decode.call_args.args[0]) == token_ids
    assert not tokenizer.decode.call_args.kwargs.get("skip_special_tokens", False)

    adapter.stop()
    assert threads["load"] == threads["generate"] == threads["stop"]
    assert threads["load"] != threading.get_ident()
    adapter.stop()
    engine.shutdown.assert_called_once_with()


def test_paddleocr_vl_18_vllm_stops_engine_if_loading_tokenizer_fails(vllm_runtime):
    adapter, _, engine, _, threads = vllm_runtime
    engine.get_tokenizer.side_effect = RuntimeError("tokenizer unavailable")
    core = SimpleNamespace(shutdown=engine.shutdown)
    engine.llm_engine = SimpleNamespace(engine_core=core)
    engine.shutdown = None

    with pytest.raises(RuntimeError, match="tokenizer unavailable"):
        adapter.load()

    core.shutdown.assert_called_once_with()
    assert threads["load"] == threads["stop"]
