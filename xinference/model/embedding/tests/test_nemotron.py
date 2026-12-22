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
import copy
import json
import os
import sys
from base64 import b64encode
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from math import isfinite
from threading import Thread
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import torch
from fastapi import FastAPI
from PIL import Image

from xinference.core.exceptions import InvalidModelRequestError
from xinference.core.utils import filter_virtualenv_packages_by_markers
from xinference.model.utils import virtualenv_discovery_var

from .. import _install, generate_engine_config_by_model_name, nemotron
from ..embed_family import SENTENCE_TRANSFORMER_CLASSES, VLLM_CLASSES, match_embedding
from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
from ..vllm.adapters.nemotron import VLLMNemotronEmbeddingModel
from ..vllm.core import VLLMEmbeddingModel

CLASSES = (
    nemotron.TransformersNemotronEmbeddingModel,
    SentenceTransformerEmbeddingModel,
    VLLMNemotronEmbeddingModel,
)


def make_model(
    cls=nemotron.TransformersNemotronEmbeddingModel,
    name="Nemotron-3.5-Embed-1B-BF16",
    model_path="/unused",
    **kwargs,
):
    model = cls(
        "replica", model_path, match_embedding(name, "pytorch", "none"), **kwargs
    )
    model._clean_cache_if_needed = MagicMock()
    return model


@pytest.mark.parametrize("name", sorted(nemotron.MODEL_NAMES))
def test_catalog_and_engine_discovery(name):
    for hub, org, revision in (
        ("huggingface", "nvidia", "main"),
        ("modelscope", "nv-community", "master"),
    ):
        family = match_embedding(name, "pytorch", "none", hub)
        assert family.model_specs[0].model_id == f"{org}/{name}"
        assert family.model_specs[0].model_revision == revision
        assert family.model_ability == ["embed_vision"]
        assert family.dimensions == (4096 if "8B" in name else 2048)
        assert family.max_tokens == 32768
    token = virtualenv_discovery_var.set(True)
    try:
        engines = {}
        generate_engine_config_by_model_name(family, engines)
        expected = (
            {"vllm"}
            if name.endswith("NVFP4")
            else {"vllm", "transformers", "sentence_transformers"}
        )
        if name.endswith("NVFP4"):
            packages = filter_virtualenv_packages_by_markers(
                family.virtualenv.packages, "vllm", "13.0"
            )
            min_vllm = "0.34.0" if "8B" in name else "0.32.0"
            assert f"vllm>={min_vllm}" in packages
            assert "transformers>=5.17.0,<5.20.0" in packages
        # Discovery uses the Hugging Face spec, as does the registry refresh.
        family = match_embedding(name, "pytorch", "none")
        generate_engine_config_by_model_name(family, engines)
        assert set(engines[name]) == expected
        assert engines[name]["vllm"][0]["embedding_class"] is VLLMNemotronEmbeddingModel
        if "sentence_transformers" in expected:
            assert (
                engines[name]["sentence_transformers"][0]["embedding_class"]
                is SentenceTransformerEmbeddingModel
            )
        for cls in CLASSES:
            assert (
                cls.match_json(family, SimpleNamespace(model_format="ggufv2"), "none")
                is False
            )
        st_match = SentenceTransformerEmbeddingModel.match_json(
            family, family.model_specs[0], "none"
        )
        if name.endswith("NVFP4"):
            assert st_match[0] is False
            assert "requires vLLM" in st_match[1]
        else:
            assert st_match is True
        assert (
            VLLMEmbeddingModel.match_json(family, family.model_specs[0], "none")
            is not True
        )
    finally:
        virtualenv_discovery_var.reset(token)


def test_registration_is_idempotent():
    _install()
    _install()
    assert SENTENCE_TRANSFORMER_CLASSES.count(CLASSES[1]) == 1
    assert VLLM_CLASSES.count(CLASSES[2]) == 1
    assert vars(CLASSES[2])["replica_autoscaling"] == "batch"


@pytest.mark.parametrize("engine", ["transformers", "sentence_transformers", "vllm"])
@pytest.mark.parametrize("size", ["1B", "8B"])
def test_virtualenv_dependencies(engine, size):
    family = match_embedding(f"Nemotron-3.5-Embed-{size}-BF16", "pytorch", "none")
    packages = filter_virtualenv_packages_by_markers(
        family.virtualenv.packages, engine, "13.0"
    )
    assert "pillow" in packages
    assert "#system_torch#" not in packages
    assert "#system_torchvision#" not in packages
    assert ("torch>=2.8.0" in packages) == (engine != "vllm")
    assert ("torchvision>=0.23.0" in packages) == (engine != "vllm")
    # Transformers imports installed torchaudio even when processing images.
    assert ("torchaudio>=2.8.0" in packages) == (engine != "vllm")
    assert ("sentence-transformers[image]>5.4" in packages) == (
        engine == "sentence_transformers"
    )
    assert ("vllm>=0.32.0" in packages) == (engine == "vllm")
    assert ("transformers>=5.17.0,<5.20.0" in packages) == (engine == "vllm")


@pytest.mark.parametrize(
    "engine,package,installed",
    [
        ("transformers", "transformers", "5.19.0"),
        ("sentence_transformers", "sentence-transformers", "5.4"),
        ("vllm", "vllm", "0.31.0"),
        ("vllm", "transformers", "5.16.1"),
        ("vllm", "transformers", "5.20.0"),
    ],
)
def test_old_dependencies_are_rejected(monkeypatch, engine, package, installed):
    monkeypatch.setattr(nemotron, "check_dependency_available", lambda *_: True)
    monkeypatch.setattr(nemotron, "requires", lambda _: ["torch==99.0"])
    monkeypatch.setattr(
        nemotron, "version", lambda name: installed if name == package else "99.0"
    )
    result = nemotron.check_dependencies(engine)
    assert result[0] is False
    assert package in result[1]


@pytest.mark.parametrize(
    "name,vllm_version,supported",
    [
        ("Nemotron-3.5-Embed-1B-NVFP4", "0.32.0", True),
        ("Nemotron-3.5-Embed-8B-NVFP4", "0.33.0", False),
        ("Nemotron-3.5-Embed-8B-NVFP4", "0.34.0", True),
    ],
)
def test_nvfp4_vllm_version(monkeypatch, name, vllm_version, supported):
    versions = {"vllm": vllm_version, "transformers": "5.19.0"}
    monkeypatch.setattr(nemotron, "version", versions.__getitem__)
    monkeypatch.setattr(nemotron, "check_dependency_available", lambda *_: True)
    monkeypatch.setattr(
        "xinference.model.embedding.vllm.adapters.nemotron.virtual_env_allows_missing_engine",
        lambda: False,
    )
    family = match_embedding(name, "pytorch", "none")
    result = CLASSES[2].match_json(family, family.model_specs[0], "none")
    if supported:
        assert result is True
    else:
        assert result[0] is False
        assert "requires vllm>=0.34.0" in result[1]
        with pytest.raises(ImportError, match="requires vllm>=0.34.0"):
            make_model(CLASSES[2], name=name).load()


@pytest.mark.parametrize("cls", CLASSES[:2])
@pytest.mark.parametrize(
    "torch_version,vision_version,torch_requirement,expected",
    [
        ("2.7.1", "0.22.1", "2.7.1", "requires torch>=2.8.0"),
        ("2.8.0", "0.22.1", "2.7.1", "requires torchvision>=0.23.0"),
        ("2.8.0", "0.24.0", "2.9.0", "requires matching Torch and torchvision"),
    ],
)
def test_native_load_rejects_incompatible_torch(
    monkeypatch, cls, torch_version, vision_version, torch_requirement, expected
):
    versions = {"torch": torch_version, "torchvision": vision_version}
    check_import = MagicMock(return_value=True)
    monkeypatch.setattr(nemotron, "check_dependency_available", check_import)
    monkeypatch.setattr(nemotron, "version", versions.__getitem__)
    monkeypatch.setattr(nemotron, "requires", lambda _: [f"torch=={torch_requirement}"])
    with pytest.raises(ImportError, match=expected):
        make_model(cls, device="cpu").load()
    assert all(call.args[0] == "torch" for call in check_import.call_args_list)


def test_input_roles_and_image_text_order():
    sample = {"text": "caption", "image_url": {"url": "data:image/png;base64,abc"}}
    original = copy.deepcopy(sample)
    samples, prefix = nemotron.normalize_inputs(["text", sample])
    assert prefix == "passage:"
    assert sample == original
    messages = nemotron.make_messages(samples[1], prefix)
    assert messages[0] == {"role": "system", "content": "passage:"}
    assert [part["type"] for part in messages[1]["content"]] == ["image", "text"]
    assert nemotron.normalize_inputs("question", input_type="query")[1] == "query:"
    assert nemotron.normalize_inputs("question", prompt_name="query")[1] == "query:"
    assert (
        nemotron.normalize_inputs("document", prompt_name="document")[1] == "passage:"
    )


@pytest.mark.parametrize(
    "value,kwargs",
    [
        ({}, {}),
        ({"text": 1}, {}),
        ({"image": []}, {}),
        ({"image": ""}, {}),
        ({"audio": "a.wav"}, {}),
        ([1], {}),
        (None, {}),
        ({"image_url": {}}, {}),
        ({"image": "a.png", "image_url": "b.png"}, {}),
        ({"image": "a.png"}, {"input_type": "query"}),
        ("text", {"input_type": "bad"}),
        ("text", {"prompt_name": "bad"}),
        ("text", {"input_type": "query", "prompt_name": "document"}),
    ],
)
def test_invalid_inputs(value, kwargs):
    with pytest.raises(InvalidModelRequestError):
        nemotron.normalize_inputs(value, **kwargs)


@pytest.mark.parametrize("dimensions", [0, -1, 2049, True, 1.5])
def test_invalid_dimensions(dimensions):
    with pytest.raises(InvalidModelRequestError, match="dimensions must"):
        make_model()._create_embedding("text", dimensions=dimensions)


def test_transformers_pooling_ignores_padding_and_renormalizes_after_truncation():
    model = make_model()
    model._processor = MagicMock()

    class Features(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    features = Features(
        input_ids=torch.tensor([[1, 2, 0]]),
        attention_mask=torch.tensor([[1, 1, 0]]),
        pixel_values=torch.ones(1, 3, 2, 2),
    )
    model._processor.apply_chat_template.return_value = features
    model._model = MagicMock(device="cpu", dtype=torch.bfloat16)
    model._model.return_value.last_hidden_state = torch.tensor(
        [[[1.0, 2.0, 4.0], [3.0, 2.0, 2.0], [100.0, 100.0, 100.0]]]
    )
    image = Image.new("RGB", (2, 2))
    result = model._create_embedding(
        {"image": image, "text": "caption"}, dimensions=2, model_uid="public"
    )
    torch.testing.assert_close(
        torch.tensor(result["data"][0]["embedding"]), torch.tensor([2.0, 2.0]) / 8**0.5
    )
    assert result["usage"] == {"prompt_tokens": 2, "total_tokens": 2}
    assert result.token_counts == [2]
    assert result["model"] == "public"
    assert result["model_replica"] == "replica"
    assert features["pixel_values"].dtype == torch.bfloat16
    assert features["input_ids"].dtype == torch.long


def test_transformers_rejects_expanded_input_over_context_limit():
    model = make_model()
    model._processor = MagicMock()
    model._processor.apply_chat_template.return_value = {
        "input_ids": torch.zeros(1, 32769, dtype=torch.long)
    }
    model._model = MagicMock()
    with pytest.raises(InvalidModelRequestError, match="exceeds 32768"):
        model._create_embedding("long")
    model._model.assert_not_called()


@pytest.mark.parametrize(
    "model_cls,processing_kwargs",
    [
        (CLASSES[0], {"text_kwargs": {"padding": True}}),
        (CLASSES[1], {"chat_template": {"add_generation_prompt": False}}),
    ],
)
@pytest.mark.parametrize(
    "template,message",
    [("{{", "unexpected"), ("{{ 1 / 0 }}", "division by zero")],
)
def test_checkpoint_chat_template_errors_remain_server_errors(
    model_cls, processing_kwargs, template, message
):
    from jinja2 import Environment, TemplateSyntaxError

    def render_checkpoint_template(*args, **kwargs):
        return Environment().from_string(template).render()

    model = make_model(model_cls)
    model._processor = MagicMock()
    model._processor.apply_chat_template.side_effect = render_checkpoint_template
    model._model = MagicMock()
    model._model.encode.side_effect = render_checkpoint_template
    with pytest.raises((TemplateSyntaxError, ZeroDivisionError), match=message):
        model._create_embedding("document", processing_kwargs=processing_kwargs)


@pytest.mark.parametrize(
    "model_cls,processing_kwargs",
    [
        (CLASSES[0], {"chat_template": "{{ messages }}"}),
        (CLASSES[1], {"chat_template": {"chat_template": "{{ messages }}"}}),
    ],
)
def test_custom_chat_templates_preserve_unrelated_processor_errors(
    model_cls, processing_kwargs
):
    model = make_model(model_cls)
    error = ZeroDivisionError("Processor failed outside Jinja")
    model._processor = MagicMock()
    model._processor.apply_chat_template.side_effect = error
    model._model = MagicMock()
    model._model.encode.side_effect = error
    with pytest.raises(ZeroDivisionError) as exc:
        model._create_embedding("document", processing_kwargs=processing_kwargs)
    assert exc.value is error


def make_embedding_app(model, monkeypatch):
    from xinference.api.restful_api import RESTfulAPI

    async def create_embedding(*args, **kwargs):
        return json.dumps(await model.create_embedding(*args, **kwargs))

    monkeypatch.setattr(
        "xinference.api.restful_api.require_model",
        AsyncMock(
            return_value=SimpleNamespace(
                uid=b"replica", create_embedding=create_embedding
            )
        ),
    )
    api = object.__new__(RESTfulAPI)
    api._set_trace_model = MagicMock()
    api._set_trace_model_type = MagicMock()
    api._check_model_access = MagicMock()
    api._get_supervisor_ref = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda _, error: error)
    api._report_error_event = AsyncMock()
    app = FastAPI()
    app.add_api_route("/v1/embeddings", api.create_embedding, methods=["POST"])
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["special-first", "valid-first"])
@pytest.mark.parametrize(
    "special_input,options,valid_options,error",
    [
        (["valid document", "overlong"], {}, {}, "exceeds 32768"),
        ("short", {"dimensions": 0}, {}, "dimensions must"),
        ("short", {"dimensions": True}, {"dimensions": 1}, "dimensions must"),
        ("short", {"processing_kwargs": None}, {}, None),
        ("short", {"processing_kwargs": []}, {}, "processing_kwargs must be an object"),
        (
            "short",
            {"processing_kwargs": False},
            {},
            "processing_kwargs must be an object",
        ),
        (
            "short",
            {"processing_kwargs": "padding"},
            {},
            "processing_kwargs must be an object",
        ),
        *[
            (
                "short",
                {"processing_kwargs": {key: value}},
                {},
                f"reserved processing_kwargs: {key}",
            )
            for key, value in [
                ("return_tensors", "pt"),
                ("return_dict", True),
                ("tokenize", True),
                ("conversation", []),
                ("self", None),
            ]
        ],
    ],
    ids=[
        "context",
        "zero-dimensions",
        "boolean-dimensions",
        "null-options",
        "list-options",
        "boolean-options",
        "string-options",
        "reserved-return-tensors",
        "reserved-return-dict",
        "reserved-tokenize",
        "reserved-conversation",
        "reserved-self",
    ],
)
async def test_rest_embedding_validation_is_request_local(
    monkeypatch, special_input, options, valid_options, error, reverse
):
    model = make_model(batch_size=3, batch_interval=0.05)
    model._processor = MagicMock()
    model._model = MagicMock(device="cpu", dtype=torch.float32)
    model._model.return_value.last_hidden_state = torch.tensor([[[3.0, 4.0]]])

    class Features(dict):
        def to(self, device):
            return self

    def preprocess(conversation, **kwargs):
        text = conversation[-1]["content"][-1]["text"]
        length = 32769 if text == "overlong" else 1
        return Features(
            input_ids=torch.zeros(1, length, dtype=torch.long),
            attention_mask=torch.ones(1, length),
        )

    model._processor.apply_chat_template.side_effect = preprocess
    app = make_embedding_app(model, monkeypatch)

    payloads = [
        {"model": "nemotron", "input": special_input, **options},
        {"model": "nemotron", "input": "short", **valid_options},
    ]
    if reverse:
        payloads.reverse()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        responses = await asyncio.gather(
            *(client.post("/v1/embeddings", json=payload) for payload in payloads)
        )

    special, valid = reversed(responses) if reverse else responses
    if error is None:
        assert special.status_code == 200, special.text
        assert special.json() == valid.json()
    else:
        assert special.status_code == 400, special.text
        assert error in special.json()["detail"]
    assert valid.status_code == 200, valid.text
    result = valid.json()
    assert result["model"] == "nemotron"
    assert result["data"][0]["embedding"] == pytest.approx(
        [1.0] if valid_options else [0.6, 0.8]
    )
    assert result["data"][0]["index"] == 0
    assert result["usage"]["total_tokens"] == 1


def test_empty_input_and_sparse_rejection():
    model = make_model()
    model._encode_samples = MagicMock()
    assert model._create_embedding([])["data"] == []
    model._encode_samples.assert_not_called()
    with pytest.raises(InvalidModelRequestError, match="sparse"):
        model._create_embedding("text", return_sparse=True)


@pytest.mark.parametrize("cls", CLASSES)
def test_image_loading_obeys_local_file_policy(tmp_path, monkeypatch, cls):
    image_path = tmp_path / "image with spaces.png"
    Image.new("RGBA", (2, 3)).save(image_path)
    model = make_model(cls)
    encoder = model if cls is CLASSES[0] else model._adapter
    encoder._encode_samples = MagicMock(return_value=([torch.ones(3)], [1]))
    monkeypatch.delenv("XINFERENCE_MEDIA_ALLOW_LOCAL_PATH", raising=False)
    for source in (str(image_path), image_path.as_uri()):
        with pytest.raises(InvalidModelRequestError, match="Local file media"):
            model._create_embedding({"image": source})
    encoder._encode_samples.assert_not_called()

    monkeypatch.setenv("XINFERENCE_MEDIA_ALLOW_LOCAL_PATH", "true")
    for source in (str(image_path), image_path.as_uri()):
        model._create_embedding({"image": source})
        image = encoder._encode_samples.call_args.args[0][0]["image"]
        assert image.mode == "RGB"
        assert image.size == (2, 3)


def test_image_loading_obeys_remote_media_policy(monkeypatch):
    png = BytesIO()
    Image.new("RGB", (2, 3)).save(png, format="PNG")
    body = png.getvalue()
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        source = f"http://127.0.0.1:{server.server_port}/image.png"
        model = make_model()
        model._encode_samples = MagicMock(return_value=([torch.ones(3)], [1]))
        monkeypatch.delenv("XINFERENCE_MEDIA_BLOCK_PRIVATE_ADDRESS", raising=False)
        with pytest.raises(InvalidModelRequestError, match="public|private"):
            model._create_embedding({"image": source})
        assert received == []

        monkeypatch.setenv("XINFERENCE_MEDIA_BLOCK_PRIVATE_ADDRESS", "false")
        monkeypatch.setenv("XINFERENCE_MEDIA_MAX_BYTES", "16")
        with pytest.raises(InvalidModelRequestError, match="Media exceeds 16 bytes"):
            model._create_embedding({"image": source})
        model._encode_samples.assert_not_called()

        monkeypatch.setenv("XINFERENCE_MEDIA_MAX_BYTES", str(len(body)))
        model._create_embedding({"image": source})
        image = model._encode_samples.call_args.args[0][0]["image"]
        assert image.size == (2, 3)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", CLASSES)
async def test_batch_image_failure_is_request_local(monkeypatch, cls):
    png = BytesIO()
    Image.new("RGB", (2, 3)).save(png, format="PNG")
    load = MagicMock(side_effect=[png.getvalue(), OSError("download failed")])
    monkeypatch.setattr(nemotron, "load_media_bytes", load)
    model = make_model(cls, batch_size=4, batch_interval=0.05)
    encoder = model if cls is CLASSES[0] else model._adapter
    encoder._encode_samples = MagicMock(
        return_value=([torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])], [2, 3])
    )
    failed, first, second = await asyncio.gather(
        model.create_embedding(
            [
                {"image": "https://example.com/good.png"},
                {"image": "https://example.com/bad.png"},
            ]
        ),
        model.create_embedding("first text"),
        model.create_embedding("second text"),
        return_exceptions=True,
    )
    assert isinstance(failed, InvalidModelRequestError)
    assert "download failed" in failed.client_message
    assert load.call_count == 2
    encoder._encode_samples.assert_called_once_with(
        [{"text": "first text"}, {"text": "second text"}], "passage:"
    )
    assert first["data"][0]["embedding"] == [1.0, 0.0]
    assert second["data"][0]["embedding"] == [0.0, 1.0]
    assert first["data"][0]["index"] == second["data"][0]["index"] == 0
    assert first["usage"]["total_tokens"] == 2
    assert second["usage"]["total_tokens"] == 3


def test_sentence_transformers_preserves_input_order_and_counts_and_removes_hook():
    model = make_model(CLASSES[1])
    encoder = MagicMock()

    def encode(samples, **kwargs):
        assert kwargs["prompt_name"] == "document"
        assert kwargs["batch_size"] == 1
        text = samples[0].get("text", "")
        length = 32769 if text == "overlong" else len(text) + 1
        encoder.register_forward_pre_hook.call_args.args[0](
            None, ({"attention_mask": torch.ones(1, length)},)
        )
        return torch.tensor([[float(len(text)), 2.0, 9.0]])

    encoder.encode.side_effect = encode
    model._model = encoder
    result = model._create_embedding(
        ["longer", {"image": Image.new("RGB", (2, 2))}, "x"], dimensions=2
    )
    assert result.token_counts == [7, 1, 2]
    assert result["usage"]["total_tokens"] == 10
    assert result["data"][1]["embedding"] == [0.0, 1.0]
    encoder.register_forward_pre_hook.return_value.remove.assert_called_once()
    with pytest.raises(InvalidModelRequestError, match="exceeds 32768"):
        model._create_embedding("overlong")
    assert encoder.register_forward_pre_hook.return_value.remove.call_count == 2
    encoder.encode.side_effect = RuntimeError("encode failure")
    with pytest.raises(RuntimeError, match="encode failure"):
        model._create_embedding("x")
    assert encoder.register_forward_pre_hook.return_value.remove.call_count == 3

    forward_error = ValueError("forward failure")

    def fail_forward(samples, **kwargs):
        encode(samples, **kwargs)
        raise forward_error

    encoder.encode.side_effect = fail_forward
    with pytest.raises(ValueError) as exc:
        model._create_embedding("x", processing_kwargs={"text": {"padding": True}})
    assert exc.value is forward_error
    assert encoder.register_forward_pre_hook.return_value.remove.call_count == 4


def mock_vllm_pooling(monkeypatch):
    class VLLMValidationError(Exception):
        pass

    vllm = ModuleType("vllm")
    vllm.PoolingParams = lambda **kwargs: kwargs
    exceptions = ModuleType("vllm.exceptions")
    exceptions.VLLMValidationError = VLLMValidationError
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.exceptions", exceptions)
    return VLLMValidationError


def mock_vllm_pooling_with_pixtral(monkeypatch):
    from transformers import AutoProcessor

    mock_vllm_pooling(monkeypatch)

    class InputProcessingContext:
        def __init__(self, model_config, tokenizer):
            self.launch_options = model_config.mm_processor_kwargs

        def get_merged_mm_kwargs(self, kwargs, *, supported_mm_processor_kwargs=None):
            configured_image = self.launch_options.get("images_kwargs", {})
            requested_image = kwargs.get("images_kwargs", {})
            image_keys = configured_image.keys() | requested_image.keys()
            image_keys.update(
                (supported_mm_processor_kwargs or {}).get("images_kwargs", ())
            )
            merged = {**self.launch_options, **kwargs}
            image_options = {}
            for source in (
                self.launch_options,
                configured_image,
                kwargs,
                requested_image,
            ):
                image_options.update(
                    {key: source[key] for key in image_keys if key in source}
                )
            for key in image_options:
                merged.pop(key, None)
            if image_options:
                merged["images_kwargs"] = image_options
            return merged

        def call_hf_processor(self, hf_processor, data, kwargs):
            options = {"return_tensors": "pt", **self.get_merged_mm_kwargs(kwargs)}
            try:
                return hf_processor(**data, **options)
            except Exception as exc:
                # vLLM's call_hf_processor wraps failures in a plain ValueError.
                raise ValueError("Failed to apply the Pixtral processor") from exc

    context = ModuleType("vllm.multimodal.processing.context")
    context.InputProcessingContext = InputProcessingContext
    monkeypatch.setitem(sys.modules, context.__name__, context)

    def load(model):
        model._adapter._processor = AutoProcessor.from_pretrained(model._model_path)
        model_config = SimpleNamespace(
            mm_processor_kwargs=model._kwargs.get("mm_processor_kwargs", {})
        )
        processing_context = InputProcessingContext(
            model_config, model._adapter._processor.tokenizer
        )

        def embed(prompts, **kwargs):
            outputs = []
            for prompt in prompts:
                features = processing_context.call_hf_processor(
                    model._adapter._processor,
                    {
                        "text": prompt["prompt"],
                        "images": prompt.get("multi_modal_data", {}).get("image"),
                    },
                    prompt.get("mm_processor_kwargs", {}),
                )
                outputs.append(
                    SimpleNamespace(
                        outputs=SimpleNamespace(embedding=[1.0] * 32),
                        prompt_token_ids=features["input_ids"][0].tolist(),
                    )
                )
            return outputs

        model._model = SimpleNamespace(
            embed=embed,
            model_config=model_config,
            llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False),
        )

    monkeypatch.setattr(CLASSES[2], "load", load)


def test_vllm_prompts_preserve_template_tokens_and_multimodal_data(monkeypatch):
    model = make_model(CLASSES[2])
    mock_vllm_pooling(monkeypatch)
    model._adapter._processor = MagicMock()
    model._adapter._processor.apply_chat_template.side_effect = [
        "<bos>text",
        "<bos>[IMG]caption",
    ]
    model._model = MagicMock()
    model._model.embed.return_value = [
        SimpleNamespace(
            outputs=SimpleNamespace(embedding=[3.0, 4.0, 9.0]), prompt_token_ids=[1, 2]
        ),
        SimpleNamespace(
            outputs=SimpleNamespace(embedding=[0.0, 2.0, 9.0]),
            prompt_token_ids=[1, 2, 3],
        ),
    ]
    image = Image.new("RGB", (2, 2))
    result = model._create_embedding(
        ["text", {"image": image, "text": "caption"}], dimensions=2
    )
    args, kwargs = model._model.embed.call_args
    assert args[0][0] == {"prompt": "<bos>text"}
    assert args[0][1]["multi_modal_data"]["image"].size == (2, 2)
    assert kwargs["tokenization_kwargs"] == {"add_special_tokens": False}
    assert kwargs["pooling_params"] == {"use_activation": False}
    assert result.token_counts == [2, 3]
    assert result["data"][0]["embedding"] == pytest.approx([0.6, 0.8])


@pytest.mark.asyncio
async def test_vllm_context_error_is_request_local(monkeypatch):
    error_class = mock_vllm_pooling(monkeypatch)
    model = make_model(CLASSES[2], batch_size=2, batch_interval=0.05)
    model._adapter._processor = MagicMock()
    model._adapter._processor.apply_chat_template.side_effect = (
        lambda messages, **kwargs: messages[-1]["content"][-1]["text"]
    )
    model._model = MagicMock()

    def embed(prompts, **kwargs):
        if any(item["prompt"] == "overlong" for item in prompts):
            raise error_class("Prompt exceeds engine context")
        return [
            SimpleNamespace(
                outputs=SimpleNamespace(embedding=[3.0, 4.0]), prompt_token_ids=[1, 2]
            )
        ]

    model._model.embed.side_effect = embed
    valid, invalid = await asyncio.gather(
        model.create_embedding("valid"),
        model.create_embedding("overlong"),
        return_exceptions=True,
    )
    first_prompts = model._model.embed.call_args_list[0].args[0]
    assert first_prompts == [{"prompt": "valid"}, {"prompt": "overlong"}]
    assert valid["data"][0]["embedding"] == pytest.approx([0.6, 0.8])
    assert valid["usage"]["total_tokens"] == 2
    assert isinstance(invalid, InvalidModelRequestError)
    assert invalid.client_message == "Prompt exceeds engine context"


@pytest.mark.parametrize(
    "cls,start_method,name",
    [
        (CLASSES[0], None, "Nemotron-3.5-Embed-1B-BF16"),
        (CLASSES[1], None, "Nemotron-3.5-Embed-1B-BF16"),
        (CLASSES[2], None, "Nemotron-3.5-Embed-1B-BF16"),
        (CLASSES[2], "forkserver", "Nemotron-3.5-Embed-1B-BF16"),
        (CLASSES[2], None, "Nemotron-3.5-Embed-8B-NVFP4"),
    ],
)
def test_load_uses_official_entry_points(monkeypatch, cls, start_method, name):
    monkeypatch.setattr(nemotron, "check_dependencies", lambda *_: True)
    transformers = ModuleType("transformers")
    transformers.AutoModel = MagicMock()
    transformers.AutoProcessor = MagicMock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    model = make_model(cls, name=name, device="cpu")
    if cls is CLASSES[1]:
        st = ModuleType("sentence_transformers")
        st.__version__ = "6.3.0"
        st.SentenceTransformer = MagicMock()
        modules = ModuleType("sentence_transformers.models")
        modules.Normalize = torch.nn.Identity
        monkeypatch.setitem(sys.modules, "sentence_transformers", st)
        monkeypatch.setitem(sys.modules, "sentence_transformers.models", modules)
    elif cls is CLASSES[2]:
        if start_method is None:
            monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
        else:
            monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", start_method)
        vllm = ModuleType("vllm")
        vllm.LLM = MagicMock()
        config = ModuleType("vllm.config")
        config.PoolerConfig = lambda **kwargs: kwargs
        monkeypatch.setitem(sys.modules, "vllm", vllm)
        monkeypatch.setitem(sys.modules, "vllm.config", config)
    model.load()
    if cls is CLASSES[0]:
        assert (
            transformers.AutoModel.from_pretrained.call_args.kwargs["device_map"]
            == "cpu"
        )
    elif cls is CLASSES[1]:
        assert st.SentenceTransformer.call_args.kwargs["device"] == "cpu"
    else:
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == (start_method or "spawn")
        assert vllm.LLM.call_args.kwargs["max_model_len"] == 32768
        assert vllm.LLM.call_args.kwargs["pooler_config"]["pooling_type"] == "MEAN"
        if name.endswith("NVFP4"):
            assert vllm.LLM.call_args.kwargs["compilation_config"] == {
                "compile_mm_encoder": True
            }


@pytest.fixture(scope="module")
def tiny_nemotron_checkpoint(tmp_path_factory):
    transformers = pytest.importorskip("transformers", minversion="5.20.0")
    from tokenizers import Tokenizer, models, pre_tokenizers

    tmp_path = tmp_path_factory.mktemp("tiny-nemotron")
    vocab = {
        token: index
        for index, token in enumerate(
            [
                "<unk>",
                "<s>",
                "</s>",
                "query",
                ":",
                "passage",
                "caption",
                "document",
                "[IMG_BREAK]",
                "[IMG_END]",
                "[IMG]",
                "<pad>",
            ]
        )
    }
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        additional_special_tokens=["[IMG]", "[IMG_BREAK]", "[IMG_END]"],
    )
    template = (
        "{% for message in messages %}"
        "{% if message['role'] == 'system' %}"
        "{% if message['content'] is string %}{{ message['content'].rstrip(' ') }} "
        "{% else %}{{ message['content'][0]['text'].rstrip(' ') }} {% endif %}"
        "{% else %}{% for part in message['content'] %}"
        "{% if part['type'] == 'image' %}[IMG] "
        "{% else %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}"
    )
    processor = transformers.PixtralProcessor(
        image_processor=transformers.PixtralImageProcessor(size={"longest_edge": 56}),
        tokenizer=tokenizer,
        spatial_merge_size=2,
        chat_template=template,
    )
    processor.save_pretrained(tmp_path)
    config = transformers.Mistral3Config(
        text_config={
            "model_type": "ministral3",
            "vocab_size": len(vocab),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "is_causal": False,
            "pad_token_id": 11,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "head_dim": 8,
            "image_size": 56,
        },
        image_token_index=10,
        spatial_merge_size=2,
    )
    transformers.Mistral3Model(config).save_pretrained(tmp_path)
    records = {
        "modules.json": [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "sentence_transformers.models.Transformer",
            },
            {
                "idx": 1,
                "name": "1",
                "path": "1_Pooling",
                "type": "sentence_transformers.models.Pooling",
            },
            {
                "idx": 2,
                "name": "2",
                "path": "2_Normalize",
                "type": "sentence_transformers.models.Normalize",
            },
        ],
        "config_sentence_transformers.json": {
            "prompts": {"query": "query: ", "document": "passage: "}
        },
        "sentence_bert_config.json": {
            "max_seq_length": 32768,
            "module_output_name": "token_embeddings",
            "modality_config": {
                modality: {
                    "method": "forward",
                    "method_output_name": "last_hidden_state",
                    **({"format": "structured"} if modality == "message" else {}),
                }
                for modality in ["text", "image", "message"]
            },
        },
        "1_Pooling/config.json": {
            "word_embedding_dimension": 32,
            "pooling_mode_mean_tokens": True,
        },
    }
    for name, value in records.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(value))
    return tmp_path


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["invalid-first", "valid-first"])
@pytest.mark.parametrize(
    "processing_kwargs,error",
    [
        ({"return_attention_mask": False}, "return_attention_mask"),
        ({"text_kwargs": {"return_attention_mask": False}}, "return_attention_mask"),
        ({"text_kwargs": {"padding": "invalid"}}, "PaddingStrategy"),
        ({"text_kwargs": None}, "processing_kwargs.text_kwargs must be an object"),
        ({"images_kwargs": []}, "processing_kwargs.images_kwargs must be an object"),
        (
            {"audio_kwargs": "invalid"},
            "processing_kwargs.audio_kwargs must be an object",
        ),
        ({"videos_kwargs": False}, "processing_kwargs.videos_kwargs must be an object"),
        ({"common_kwargs": None}, "processing_kwargs.common_kwargs must be an object"),
        (
            {"processor_kwargs": True},
            "processing_kwargs.processor_kwargs must be an object",
        ),
        (
            {"processor_kwargs": {"text_kwargs": None}},
            "processing_kwargs.processor_kwargs.text_kwargs must be an object",
        ),
    ],
    ids=[
        "flat-mask",
        "nested-mask",
        "invalid-padding",
        "null-text-options",
        "list-image-options",
        "string-audio-options",
        "boolean-video-options",
        "null-common-options",
        "boolean-processor-options",
        "wrapped-null-text-options",
    ],
)
async def test_rest_transformers_processor_options_are_request_local(
    tiny_nemotron_checkpoint, monkeypatch, processing_kwargs, error, reverse
):
    await check_rest_processor_options(
        tiny_nemotron_checkpoint,
        monkeypatch,
        CLASSES[0],
        processing_kwargs,
        error,
        reverse,
    )


async def check_rest_processor_options(
    tiny_nemotron_checkpoint,
    monkeypatch,
    model_cls,
    processing_kwargs,
    error,
    reverse,
    special_input="caption",
    **model_kwargs,
):
    model = make_model(
        model_cls,
        model_path=str(tiny_nemotron_checkpoint),
        device="cpu",
        torch_dtype="float32",
        batch_size=3,
        batch_interval=0.05,
        **model_kwargs,
    )
    model.load()
    app = make_embedding_app(model, monkeypatch)
    payloads = [
        {
            "model": "nemotron",
            "input": special_input,
            "processing_kwargs": processing_kwargs,
        },
        {"model": "nemotron", "input": "document"},
    ]
    if reverse:
        payloads.reverse()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            responses = await asyncio.gather(
                *(client.post("/v1/embeddings", json=payload) for payload in payloads)
            )
    finally:
        task = model._process_batch_task
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    special, plain = reversed(responses) if reverse else responses
    assert (special.status_code, plain.status_code) == (400 if error else 200, 200), (
        special.text,
        plain.text,
    )
    if error:
        assert error in special.json()["detail"]
    successful = [plain] if error else [special, plain]
    for response in successful:
        result = response.json()
        embedding = result["data"][0]["embedding"]
        assert len(embedding) == 32
        assert all(isfinite(value) for value in embedding)
        assert result["usage"]["total_tokens"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["special-first", "plain-first"])
@pytest.mark.parametrize(
    "processing_kwargs,error",
    [
        ({"text": True}, "processing_kwargs.text must be an object"),
        ({"text": {"padding": "invalid"}}, "PaddingStrategy"),
        ({"text": {"return_attention_mask": False}}, "return_attention_mask"),
        ({"text": {"padding": "longest"}}, None),
        (
            {"chat_template": {"text_kwargs": None}},
            "processing_kwargs.chat_template.text_kwargs must be an object",
        ),
        ({"common": {"return_tensors": "np"}}, "return_tensors"),
    ],
    ids=[
        "boolean-text",
        "invalid-padding",
        "no-mask",
        "valid-padding",
        "null-template-text",
        "numpy-mask",
    ],
)
async def test_rest_sentence_transformers_processor_options_are_request_local(
    tiny_nemotron_checkpoint, monkeypatch, processing_kwargs, error, reverse
):
    pytest.importorskip("sentence_transformers", minversion="6.1.0")
    await check_rest_processor_options(
        tiny_nemotron_checkpoint,
        monkeypatch,
        CLASSES[1],
        processing_kwargs,
        error,
        reverse,
    )


@pytest.fixture(scope="module")
def tiny_image_text_input():
    png = BytesIO()
    Image.new("RGB", (56, 56)).save(png, format="PNG")
    return {
        "text": "caption",
        "image": "data:image/png;base64," + b64encode(png.getvalue()).decode("ascii"),
    }


@pytest.mark.parametrize(
    "model_cls,options,error",
    [
        (CLASSES[0], {"image_mean": [0.5, 0.5]}, "image_mean"),
        (
            CLASSES[0],
            {"processor_kwargs": {"images_kwargs": {"image_std": 0}}},
            "image_std",
        ),
        (
            CLASSES[0],
            {"processor_kwargs": {"images_kwargs": {"image_std": 0}}, "padding": True},
            None,
        ),
        (
            CLASSES[0],
            {
                "common_kwargs": {"do_normalize": False},
                "images_kwargs": {"image_std": 0},
            },
            None,
        ),
        (
            CLASSES[0],
            {
                "common_kwargs": {"do_normalize": False, "image_mean": [0.5, 0.5]},
                "images_kwargs": {"do_normalize": True},
            },
            "image_mean",
        ),
        (CLASSES[0], {"image_mean": float("nan")}, "image_mean"),
        (CLASSES[1], {"common": {"image_std": float("inf")}}, "image_std"),
        (
            CLASSES[1],
            {"chat_template": {"images_kwargs": {"image_std": 0}}},
            "image_std",
        ),
        (
            CLASSES[1],
            {"chat_template": {"restore_suffix": False}, "image": {"image_std": 0}},
            "image_std",
        ),
        (CLASSES[2], {"image_std": 0}, "image_std"),
        (CLASSES[2], {"common_kwargs": {"image_std": -1}}, "image_std"),
    ],
)
def test_image_normalization_routing_before_batching(
    tiny_nemotron_checkpoint, monkeypatch, model_cls, options, error
):
    from transformers import AutoProcessor

    model = make_model(model_cls, model_path=str(tiny_nemotron_checkpoint))
    processor = AutoProcessor.from_pretrained(tiny_nemotron_checkpoint)
    if model_cls is CLASSES[0]:
        model._processor = processor
    elif model_cls is CLASSES[1]:
        model._model = [SimpleNamespace(processor=processor, processing_kwargs={})]
    elif model_cls is CLASSES[2]:
        mock_vllm_pooling_with_pixtral(monkeypatch)
        model.load()
    inputs = [{"image": Image.new("RGB", (56, 56)), "text": "caption"}]
    if error:
        with pytest.raises(InvalidModelRequestError, match=error):
            model._prepare_batch_inputs(inputs, processing_kwargs=options)
    else:
        assert model._prepare_batch_inputs(inputs, processing_kwargs=options) == inputs


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["image-first", "text-first"])
@pytest.mark.parametrize(
    "model_cls", CLASSES, ids=["transformers", "sentence-transformers", "vllm"]
)
@pytest.mark.parametrize(
    "options,error",
    [
        ({"image_mean": [0.5, 0.5]}, "image_mean"),
        ({"image_std": [0.5, 0.5]}, "image_std"),
        ({"image_std": [0.5, 0.0, 0.5]}, "image_std"),
        ({"image_mean": [0.5, 0.5, 0.5]}, None),
        ({"image_mean": 0.5, "image_std": 0.5}, None),
        ({"image_mean": [0.5], "image_std": [0.5]}, None),
        ({"do_normalize": False, "image_std": [0.5, 0.0]}, None),
    ],
    ids=[
        "mean-length",
        "std-length",
        "zero-std",
        "rgb",
        "scalar",
        "singleton",
        "disabled",
    ],
)
async def test_rest_image_normalization_is_request_local(
    tiny_nemotron_checkpoint,
    tiny_image_text_input,
    monkeypatch,
    model_cls,
    options,
    error,
    reverse,
):
    if model_cls is CLASSES[1]:
        pytest.importorskip("sentence_transformers", minversion="6.1.0")
    elif model_cls is CLASSES[2]:
        mock_vllm_pooling_with_pixtral(monkeypatch)
    group = "image" if model_cls is CLASSES[1] else "images_kwargs"
    await check_rest_processor_options(
        tiny_nemotron_checkpoint,
        monkeypatch,
        model_cls,
        {group: options},
        error,
        reverse,
        special_input=tiny_image_text_input,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["image-first", "text-first"])
@pytest.mark.parametrize(
    "options,error",
    [
        ({"image_mean": [0.5, 0.5]}, "image_mean"),
        ({"image_mean": [0.5]}, None),
        ({"do_normalize": False, "images_kwargs": {"image_mean": [0.5, 0.5]}}, None),
        (
            {"image_mean": [0.5], "images_kwargs": {"image_mean": [0.5, 0.5]}},
            "image_mean",
        ),
    ],
    ids=["invalid-flat", "valid-flat", "disabled-flat", "invalid-scoped"],
)
async def test_rest_vllm_normalization_with_launch_overrides(
    tiny_nemotron_checkpoint,
    tiny_image_text_input,
    monkeypatch,
    options,
    error,
    reverse,
):
    mock_vllm_pooling_with_pixtral(monkeypatch)
    await check_rest_processor_options(
        tiny_nemotron_checkpoint,
        monkeypatch,
        CLASSES[2],
        options,
        error,
        reverse,
        special_input=tiny_image_text_input,
        mm_processor_kwargs={
            "images_kwargs": {"image_mean": [0.5, 0.5, 0.5], "do_normalize": True}
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["image-first", "text-first"])
@pytest.mark.parametrize(
    "model_cls,groups",
    [
        (CLASSES[0], ("images_kwargs",)),
        (CLASSES[0], ("processor_kwargs", "images_kwargs")),
        (CLASSES[1], ("image",)),
        (CLASSES[2], ("images_kwargs",)),
        (CLASSES[2], ()),
    ],
    ids=[
        "transformers",
        "wrapped-transformers",
        "sentence-transformers",
        "vllm",
        "flat-vllm",
    ],
)
@pytest.mark.parametrize(
    "resample,error",
    [(99, "resample"), (4, "resample"), (5, "resample"), (True, "resample"), (2, None)],
    ids=["unknown", "box", "hamming", "boolean", "bilinear"],
)
async def test_rest_image_resample_is_request_local(
    tiny_nemotron_checkpoint,
    tiny_image_text_input,
    monkeypatch,
    model_cls,
    groups,
    resample,
    error,
    reverse,
):
    if model_cls is CLASSES[1]:
        pytest.importorskip("sentence_transformers", minversion="6.1.0")
    elif model_cls is CLASSES[2]:
        mock_vllm_pooling_with_pixtral(monkeypatch)
    processing_kwargs = {"resample": resample}
    for group in reversed(groups):
        processing_kwargs = {group: processing_kwargs}
    await check_rest_processor_options(
        tiny_nemotron_checkpoint,
        monkeypatch,
        model_cls,
        processing_kwargs,
        error,
        reverse,
        special_input=tiny_image_text_input,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["image-first", "text-first"])
@pytest.mark.parametrize(
    "model_cls", CLASSES, ids=["transformers", "sentence-transformers", "vllm"]
)
@pytest.mark.parametrize(
    "size,error",
    [
        ({"longest_edge": "invalid"}, "processing_kwargs"),
        ({"width": 56}, "processing_kwargs"),
        ({"longest_edge": 56}, None),
    ],
    ids=["invalid-type", "missing-height", "valid-size"],
)
async def test_rest_image_size_is_request_local(
    tiny_nemotron_checkpoint,
    tiny_image_text_input,
    monkeypatch,
    model_cls,
    size,
    error,
    reverse,
):
    if model_cls is CLASSES[1]:
        pytest.importorskip("sentence_transformers", minversion="6.1.0")
    elif model_cls is CLASSES[2]:
        mock_vllm_pooling_with_pixtral(monkeypatch)
    group = "image" if model_cls is CLASSES[1] else "images_kwargs"
    await check_rest_processor_options(
        tiny_nemotron_checkpoint,
        monkeypatch,
        model_cls,
        {group: {"size": size}},
        error,
        reverse,
        special_input=tiny_image_text_input,
    )


@pytest.mark.parametrize(
    "failure", ["engine", "processor-runtime", "unfinished-requests"]
)
def test_vllm_processor_errors_preserve_server_failures(
    tiny_nemotron_checkpoint, monkeypatch, failure
):
    mock_vllm_pooling_with_pixtral(monkeypatch)
    model = make_model(CLASSES[2], model_path=str(tiny_nemotron_checkpoint))
    model.load()

    if failure == "engine":

        def fail_engine(*args, **kwargs):
            raise ValueError("Engine failed") from TypeError("Backend error")

        model._model.embed = fail_engine
        message = "Engine failed"
    else:
        message = "Failed to apply the Pixtral processor"
        if failure == "processor-runtime":
            model._adapter._processor = MagicMock(
                side_effect=RuntimeError("Processor failed")
            )
        else:
            model._model.llm_engine.has_unfinished_requests = lambda: True

    with pytest.raises(ValueError, match=message) as exc:
        model._create_embedding(
            {"image": Image.new("RGB", (56, 56)), "text": "caption"},
            processing_kwargs={"images_kwargs": {"size": {"width": 56}}},
        )
    assert type(exc.value) is ValueError


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True], ids=["special-first", "plain-first"])
@pytest.mark.parametrize(
    "model_cls", CLASSES[:2], ids=["transformers", "sentence-transformers"]
)
@pytest.mark.parametrize(
    "template,error,image_input",
    [
        ("{{", "chat_template", False),
        (
            "{{ raise_exception('template render failed') }}",
            "template render failed",
            False,
        ),
        ("{{ 1 / 0 }}", "division by zero", False),
        ("plain text", "image tokens", True),
        (None, None, True),
    ],
    ids=[
        "syntax-error",
        "render-error",
        "python-error",
        "missing-image-tokens",
        "valid-template",
    ],
)
async def test_rest_custom_chat_template_errors_are_request_local(
    tiny_nemotron_checkpoint,
    tiny_image_text_input,
    monkeypatch,
    model_cls,
    template,
    error,
    image_input,
    reverse,
):
    if template is None:
        template = (tiny_nemotron_checkpoint / "chat_template.jinja").read_text()
    processing_kwargs = {"chat_template": template}
    special_input = "caption"
    if model_cls is CLASSES[1]:
        pytest.importorskip("sentence_transformers", minversion="6.1.0")
        processing_kwargs = {"chat_template": processing_kwargs}
    if image_input or model_cls is CLASSES[1]:
        special_input = tiny_image_text_input
    await check_rest_processor_options(
        tiny_nemotron_checkpoint,
        monkeypatch,
        model_cls,
        processing_kwargs,
        error,
        reverse,
        special_input=special_input,
    )


def test_native_transformers_and_sentence_transformers_agree(tiny_nemotron_checkpoint):
    pytest.importorskip("sentence_transformers", minversion="6.1.0")
    inputs = [
        "document",
        {"image": Image.new("RGB", (56, 56))},
        {"image": Image.new("RGB", (56, 56)), "text": "caption"},
    ]
    results = []
    raw_results = []
    for cls in CLASSES[:2]:
        family = match_embedding("Nemotron-3.5-Embed-1B-BF16", "pytorch", "none")
        family.dimensions = 32
        model = cls(
            "tiny",
            str(tiny_nemotron_checkpoint),
            family,
            device="cpu",
            torch_dtype="float32",
        )
        model.load()
        result = model._create_embedding(inputs, dimensions=16)
        assert len(result["data"]) == 3
        assert (
            len(
                model._create_embedding("query", input_type="query")["data"][0][
                    "embedding"
                ]
            )
            == 32
        )
        results.append(result)
        raw = model._create_embedding(inputs, dimensions=16, normalize_embeddings=False)
        assert raw.token_counts == result.token_counts
        for normalized, unnormalized in zip(result["data"], raw["data"]):
            vector = torch.tensor(unnormalized["embedding"])
            assert not torch.isclose(vector.norm(), torch.tensor(1.0))
            torch.testing.assert_close(
                torch.nn.functional.normalize(vector, dim=0),
                torch.tensor(normalized["embedding"]),
            )
        raw_results.append(raw)
    assert results[0].token_counts == results[1].token_counts
    for left, right in zip(results[0]["data"], results[1]["data"]):
        vector = torch.tensor(left["embedding"])
        torch.testing.assert_close(
            vector, torch.tensor(right["embedding"]), atol=1e-5, rtol=1e-4
        )
        torch.testing.assert_close(vector.norm(), torch.tensor(1.0))
    for left, right in zip(raw_results[0]["data"], raw_results[1]["data"]):
        torch.testing.assert_close(
            torch.tensor(left["embedding"]),
            torch.tensor(right["embedding"]),
            atol=1e-5,
            rtol=1e-4,
        )
