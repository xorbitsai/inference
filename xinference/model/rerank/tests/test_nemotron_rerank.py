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
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from urllib3.exceptions import ProtocolError

from xinference.core.exceptions import InvalidModelRequestError
from xinference.core.utils import filter_virtualenv_packages_by_markers
from xinference.core.virtual_env_manager import expand_engine_dependency_placeholders
from xinference.model.llm import media
from xinference.model.rerank import _install, nemotron
from xinference.model.rerank.core import create_rerank_model_instance
from xinference.model.rerank.nemotron import nemotron_messages
from xinference.model.rerank.rerank_family import BUILTIN_RERANK_MODELS, match_rerank
from xinference.model.rerank.sentence_transformers.core import (
    SentenceTransformerRerankModel,
)
from xinference.model.rerank.transformers.core import NemotronTransformersRerankModel
from xinference.model.rerank.vllm.core import VLLMRerankModel
from xinference.model.utils import get_engine_params_by_name_with_virtual_env

IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAAAAABX3VL4"
    "AAAADklEQVR4nGNsYGBiYAAAApIAhPd8o1gAAAAASUVORK5CYII="
)
MODEL = "Nemotron-3.5-Rerank-8B"
BF16_MODELS = [MODEL, "Nemotron-3.5-Rerank-1B-BF16"]
NVFP4_MODELS = ["Nemotron-3.5-Rerank-1B-NVFP4", "Nemotron-3.5-Rerank-8B-NVFP4"]


def family(model_name=MODEL):
    return BUILTIN_RERANK_MODELS[model_name][0]


def make_model(cls, model_name=MODEL):
    return cls("test", "/unused", family(model_name), "none", device="cpu")


@pytest.mark.parametrize("model_name", BF16_MODELS + NVFP4_MODELS)
def test_catalog_and_virtualenv_engines(model_name):
    _install()
    spec = family(model_name)
    assert spec.model_ability == ["rerank_vision"]
    assert spec.max_tokens == 32768
    checkpoint = f"{model_name}-BF16" if model_name == MODEL else model_name
    for hub, org, revision in (
        ("huggingface", "nvidia", "main"),
        ("modelscope", "nv-community", "master"),
    ):
        selected = match_rerank(model_name, download_hub=hub).model_specs[0]
        assert selected.model_hub == hub
        assert selected.model_id == f"{org}/{checkpoint}"
        assert selected.model_revision == revision
    engines = get_engine_params_by_name_with_virtual_env(
        "rerank", model_name, enable_virtual_env=True
    )
    expected = {"vllm": VLLMRerankModel}
    if model_name in BF16_MODELS:
        expected.update(
            sentence_transformers=SentenceTransformerRerankModel,
            transformers=NemotronTransformersRerankModel,
        )
    assert {
        name for name, params in engines.items() if isinstance(params, list)
    } == set(expected)
    for engine, cls in expected.items():
        assert isinstance(engines[engine], list)
        model = create_rerank_model_instance(
            "test",
            model_name,
            engine,
            model_path="/unused",
            enable_virtual_env=True,
        )
        assert type(model) is cls
        packages = filter_virtualenv_packages_by_markers(
            expand_engine_dependency_placeholders(spec.virtualenv.packages, engine),
            engine,
            None,
        )
        assert not any("#engine#" in package for package in packages)
        if engine == "vllm":
            version = "0.34.0" if model_name in NVFP4_MODELS else "0.32.0"
            assert f"vllm=={version}" in packages
            assert "transformers==5.19.0" in packages
            assert not any(p.startswith("sentence-transformers") for p in packages)
        else:
            assert "transformers==5.20.0" in packages
            assert not any(p.startswith("vllm") for p in packages)
            if engine == "sentence_transformers":
                assert "sentence-transformers[image]==6.1.0" in packages
            else:
                assert not any(p.startswith("sentence-transformers") for p in packages)


@pytest.mark.parametrize("model_name", NVFP4_MODELS)
@pytest.mark.parametrize("engine", ["sentence_transformers", "transformers"])
def test_nvfp4_rejects_non_vllm_launch(model_name, engine):
    with pytest.raises(ValueError, match="cannot be run on engine"):
        create_rerank_model_instance(
            "test", model_name, engine, enable_virtual_env=True
        )


@pytest.mark.parametrize(
    "document",
    [
        "text",
        {"text": "text"},
        {"image": IMAGE},
        {"text": "text", "image_url": {"url": IMAGE}},
        {
            "content": [
                {"type": "text", "text": "text"},
                {"type": "image_url", "image_url": {"url": IMAGE}},
            ]
        },
    ],
)
def test_input_normalization_preserves_original(document):
    original = copy.deepcopy(document)
    messages = nemotron_messages("query", document)
    assert [m["role"] for m in messages] == ["query", "document"]
    assert document == original
    assert all(b["type"] in ("text", "image") for b in messages[1]["content"])


@pytest.mark.parametrize(
    "query,document",
    [
        (0, "text"),
        ({"image": IMAGE}, "text"),
        ("q", {}),
        ("q", {"content": "text"}),
        ("q", {"video": "video.mp4"}),
        ("q", {"content": [{"type": "audio", "audio": "audio.wav"}]}),
        ("q", {"text": 1}),
        ("q", {"image": IMAGE, "image_url": IMAGE}),
        ("q", {"image_url": {}}),
        ("q", {"image": "/tmp/local.png"}),
        ("q", {"content": [1]}),
    ],
)
def test_unsupported_inputs_rejected(query, document):
    with pytest.raises(InvalidModelRequestError, match="Nemotron"):
        nemotron_messages(query, document)


class Inputs(dict):
    def to(self, device):
        return self


def processor_inputs(length=4):
    return Inputs(
        input_ids=torch.ones((1, length), dtype=torch.int64),
        attention_mask=torch.ones((1, length), dtype=torch.int64),
        pixel_values=torch.ones((1, 3), dtype=torch.float32),
    )


@pytest.mark.parametrize("model_name", BF16_MODELS)
async def test_native_transformers_raw_logits_and_multimodal_tokens(model_name):
    model = make_model(NemotronTransformersRerankModel, model_name)
    model._processor = SimpleNamespace(
        apply_chat_template=Mock(side_effect=[processor_inputs(4), processor_inputs(6)])
    )
    model._model = Mock(device="cpu", dtype=torch.bfloat16)
    model._model.side_effect = [
        SimpleNamespace(logits=torch.tensor([[-2.0]])),
        SimpleNamespace(logits=torch.tensor([[-1.0]])),
    ]
    documents = ["text", {"text": "page", "image": IMAGE}]
    result = await model.rerank(
        documents,
        "query",
        max_chunks_per_doc=None,
        return_documents=True,
        return_len=True,
        top_n=1,
    )
    assert result["results"] == [
        {"index": 1, "relevance_score": -1.0, "document": {"text": documents[1]}}
    ]
    assert result["meta"]["tokens"]["input_tokens"] == 10
    assert model._get_input_tokens_slice(1, 2) == [6]
    assert model._model.call_args.kwargs["pixel_values"].dtype == torch.bfloat16
    call = model._processor.apply_chat_template.call_args
    block = call.args[0][1]["content"][1]
    assert block["type"] == "image"
    assert isinstance(block["image"], Image.Image)
    assert block["image"].mode == "RGB"
    assert call.kwargs["add_generation_prompt"] is False


def test_native_context_limit_and_empty_input():
    model = make_model(NemotronTransformersRerankModel)
    model._processor = SimpleNamespace(
        apply_chat_template=Mock(return_value=processor_inputs(32769))
    )
    model._model = Mock()
    with pytest.raises(InvalidModelRequestError, match="exceeds 32768"):
        model._rerank_nemotron(["doc"], ["q"], True)
    model._model.assert_not_called()
    assert model._rerank_nemotron([], [], False) == []


async def test_native_context_limit_failure_isolated_in_shared_batch():
    model = make_model(NemotronTransformersRerankModel)
    model.batch_size = 4
    model.batch_interval = 0

    def tokenize(messages, **kwargs):
        text = messages[1]["content"][0]["text"]
        lengths = {"first document": 3, "over limit": 32769, "short document": 4}
        return processor_inputs(lengths[text])

    processor = Mock(side_effect=tokenize)
    model._processor = SimpleNamespace(apply_chat_template=processor)
    model._model = Mock(
        device="cpu",
        dtype=torch.bfloat16,
        return_value=SimpleNamespace(logits=torch.tensor([[-1.0]])),
    )
    failed, valid = await asyncio.gather(
        model.rerank(["first document", "over limit"], "q1", None, None, True, True),
        model.rerank(["short document"], "q2", None, None, True, True),
        return_exceptions=True,
    )

    assert isinstance(failed, InvalidModelRequestError)
    assert "exceeds 32768" in str(failed)
    assert valid["results"] == [
        {"index": 0, "relevance_score": -1.0, "document": {"text": "short document"}}
    ]
    assert valid["meta"]["tokens"]["input_tokens"] == 4
    assert processor.call_count == 3
    model._model.assert_called_once()
    assert model._model.call_args.kwargs["input_ids"].shape[-1] == 4


@pytest.mark.parametrize("model_name", BF16_MODELS)
def test_sentence_transformers_predict_and_tokens(monkeypatch, model_name):
    image_url = "https://1.1.1.1/image.png"
    fetch = Mock(return_value=media.decode_data_uri(IMAGE))
    monkeypatch.setattr(media, "fetch_media", fetch)
    model = make_model(SentenceTransformerRerankModel, model_name)
    model._model = SimpleNamespace(
        predict=Mock(return_value=torch.tensor([-2.0, -1.0], dtype=torch.bfloat16))
    )
    model._nemotron_processor = SimpleNamespace(
        apply_chat_template=Mock(side_effect=[processor_inputs(3), processor_inputs(5)])
    )
    documents = ["text", {"text": "page", "image_url": {"url": image_url}}]
    scores = model._rerank(documents, ["q", "q"], None, None, True, True)
    fetch.assert_called_once_with(image_url, None)
    assert scores == [-2.0, -1.0]
    assert model._get_n_tokens() == 8
    call = model._model.predict.call_args
    assert call.args[0][0] == ["q", {"text": "text"}]
    query, document = call.args[0][1]
    assert query == "q"
    assert document["text"] == "page"
    assert isinstance(document["image"], Image.Image)
    assert (
        model._nemotron_processor.apply_chat_template.call_args.args[0][1]["content"][
            1
        ]["image"]
        is document["image"]
    )
    assert call.kwargs["batch_size"] == 1
    assert call.kwargs["convert_to_tensor"] is True


@pytest.mark.parametrize(
    "cls",
    [SentenceTransformerRerankModel, NemotronTransformersRerankModel, VLLMRerankModel],
)
def test_pair_count_validation(cls, monkeypatch):
    if cls is VLLMRerankModel:
        install_fake_vllm(monkeypatch)
    model = make_model(cls)
    with pytest.raises(ValueError, match="equal length"):
        (
            model._rerank_nemotron(["doc"], [], False)
            if cls is not VLLMRerankModel
            else model._rerank_nemotron(["doc"], [])
        )


def install_fake_vllm(
    monkeypatch, version="0.32.0", *, transformers_version="5.19.0", **attributes
):
    installed = {"vllm": version, "transformers": transformers_version}
    actual_version = nemotron.version
    monkeypatch.setattr(
        nemotron,
        "version",
        lambda name: installed[name] if name in installed else actual_version(name),
    )
    module = ModuleType("vllm")
    module.__dict__.update(__version__=version, **attributes)
    monkeypatch.setitem(sys.modules, "vllm", module)
    output_module = ModuleType("vllm.outputs")
    output_module.ScoringRequestOutput = SimpleNamespace(
        from_base=lambda output: output
    )
    monkeypatch.setitem(sys.modules, "vllm.outputs", output_module)
    exceptions_module = ModuleType("vllm.exceptions")
    exceptions_module.VLLMValidationError = FakeVLLMValidationError
    monkeypatch.setitem(sys.modules, "vllm.exceptions", exceptions_module)


class FakeVLLMValidationError(Exception):
    def __init__(self, message, *, parameter=None, value=None):
        super().__init__(message)
        self.parameter = parameter
        self.value = value


@pytest.mark.parametrize("load_reporting", [False, True])
@pytest.mark.parametrize("model_name", BF16_MODELS + NVFP4_MODELS)
async def test_vllm_classification_template_and_images(
    monkeypatch, load_reporting, model_name
):
    install_fake_vllm(monkeypatch)

    model = make_model(VLLMRerankModel, model_name)
    outputs = [
        SimpleNamespace(outputs=SimpleNamespace(score=-2.0), prompt_token_ids=[1, 2]),
        SimpleNamespace(
            outputs=SimpleNamespace(score=-1.0), prompt_token_ids=[1, 2, 3]
        ),
    ]
    progress_callbacks = []

    def encode(inputs, *, pooling_task, use_tqdm):
        if load_reporting:
            assert use_tqdm is model._pooling_load._sync_progress
            assert use_tqdm.count == len(inputs)
            progress_callbacks.append(use_tqdm)
            use_tqdm.update(len(inputs))
        return outputs

    model._model = SimpleNamespace(
        encode=Mock(side_effect=encode),
        model_config=SimpleNamespace(max_model_len=32768),
        renderer=SimpleNamespace(
            render_cmpl=Mock(return_value=[{"prompt_token_ids": [1, 2, 3]}])
        ),
        llm_engine=SimpleNamespace(
            vllm_config=SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=1)
            )
        ),
    )
    if load_reporting:
        model.enable_engine_load_reporting()
        model._pooling_load.configure_sync(model._model)
    model._tokenizer = SimpleNamespace(
        apply_chat_template=Mock(return_value="checkpoint prompt")
    )
    documents = ["text", {"text": "page", "image": IMAGE}]
    result = await model.rerank(
        documents, "q", return_documents=True, return_len=True, top_n=1
    )
    assert result["results"][0]["index"] == 1
    assert result["results"][0]["relevance_score"] == -1.0
    assert result["results"][0]["document"]["text"] == documents[1]
    assert result["meta"]["tokens"]["input_tokens"] == 5
    call = model._model.encode.call_args
    assert call.kwargs == {
        "pooling_task": "classify",
        "use_tqdm": progress_callbacks[0] if load_reporting else False,
    }
    if load_reporting:
        assert model._pooling_load._sync_progress is None
    assert "multi_modal_data" not in call.args[0][0]
    image = call.args[0][1]["multi_modal_data"]["image"]
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert model._tokenizer.apply_chat_template.call_args.args[0][1]["content"][1] == {
        "type": "image"
    }


@pytest.mark.parametrize("with_image", [False, True])
async def test_vllm_context_limit_failure_isolated_in_shared_batch(
    monkeypatch, with_image
):
    install_fake_vllm(monkeypatch)
    model = make_model(VLLMRerankModel)
    model.batch_size = 4
    model.batch_interval = 0
    max_model_len = 8

    def token_ids(prompt):
        text_tokens = len(prompt["prompt"].split())
        image_tokens = 5 if "multi_modal_data" in prompt else 0
        return [1] * (text_tokens + image_tokens)

    def render_cmpl(prompts, *, skip_mm_cache):
        assert skip_mm_cache is True
        return [{"prompt_token_ids": token_ids(p)} for p in prompts]

    def encode(prompts, **kwargs):
        outputs = []
        for prompt in prompts:
            ids = token_ids(prompt)
            if len(ids) > max_model_len:
                raise ValueError("prompt exceeds engine context")
            outputs.append(
                SimpleNamespace(
                    outputs=SimpleNamespace(score=-1.0), prompt_token_ids=ids
                )
            )
        return outputs

    model._model = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        renderer=SimpleNamespace(render_cmpl=Mock(side_effect=render_cmpl)),
        encode=Mock(side_effect=encode),
    )
    model._tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: messages[1]["content"][0]["text"]
    )
    oversized = (
        {"text": "four text tokens here", "image": IMAGE}
        if with_image
        else "one two three four five six seven eight nine"
    )
    boundary = {"text": "three tokens here", "image": IMAGE}

    rejected, short, at_limit = await asyncio.gather(
        model.rerank(["discard this", oversized], "bad", None, None, True, True),
        model.rerank(["short"], "good", None, None, True, True),
        model.rerank([boundary], "boundary", None, None, True, True),
        return_exceptions=True,
    )

    assert isinstance(rejected, InvalidModelRequestError)
    assert short["results"][0]["relevance_score"] == -1.0
    assert short["meta"]["tokens"]["input_tokens"] == 1
    assert at_limit["results"][0]["document"]["text"] == boundary
    assert at_limit["meta"]["tokens"]["input_tokens"] == max_model_len
    assert str(max_model_len) in str(rejected)
    model._model.encode.assert_called_once()
    assert [p["prompt"] for p in model._model.encode.call_args.args[0]] == [
        "short",
        "three tokens here",
    ]


def renderer_rejecting_long_text(max_model_len, parameter):
    # vLLM's renderer raises its own length error during tokenization.
    def render_cmpl(prompts, *, skip_mm_cache):
        rendered = []
        for prompt in prompts:
            count = len(prompt["prompt"].split())
            if count > max_model_len:
                raise FakeVLLMValidationError(
                    f"This model's maximum context length is {max_model_len} "
                    f"tokens. However, your prompt contains {count} input tokens",
                    parameter=parameter,
                    value=count,
                )
            rendered.append({"prompt_token_ids": [1] * count})
        return rendered

    return render_cmpl


@pytest.mark.parametrize("parameter", ["input_text", "input_tokens"])
async def test_vllm_renderer_length_error_isolated_in_shared_batch(
    monkeypatch, parameter
):
    install_fake_vllm(monkeypatch)
    model = make_model(VLLMRerankModel)
    model.batch_size = 4
    model.batch_interval = 0
    max_model_len = 3

    def encode(prompts, **kwargs):
        return [
            SimpleNamespace(
                outputs=SimpleNamespace(score=-1.0),
                prompt_token_ids=[1] * len(prompt["prompt"].split()),
            )
            for prompt in prompts
        ]

    model._model = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        renderer=SimpleNamespace(
            render_cmpl=Mock(
                side_effect=renderer_rejecting_long_text(max_model_len, parameter)
            )
        ),
        encode=Mock(side_effect=encode),
    )
    model._tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: messages[1]["content"][0]["text"]
    )

    rejected, short, at_limit = await asyncio.gather(
        model.rerank(
            ["discard this", "one two three four"], "bad", None, None, True, True
        ),
        model.rerank(["short"], "good", None, None, True, True),
        model.rerank(["three tokens here"], "boundary", None, None, True, True),
        return_exceptions=True,
    )

    assert isinstance(rejected, InvalidModelRequestError)
    assert isinstance(rejected.__cause__, FakeVLLMValidationError)
    assert "maximum context length is 3" in str(rejected)
    assert short["meta"]["tokens"]["input_tokens"] == 1
    assert at_limit["meta"]["tokens"]["input_tokens"] == max_model_len
    model._model.encode.assert_called_once()
    assert [p["prompt"] for p in model._model.encode.call_args.args[0]] == [
        "short",
        "three tokens here",
    ]


async def test_vllm_renderer_other_validation_error_is_not_a_length_error(
    monkeypatch,
):
    install_fake_vllm(monkeypatch)
    model = make_model(VLLMRerankModel)
    error = FakeVLLMValidationError(
        "Cannot pad tokens for embedding inputs", parameter="pad_prompt_tokens"
    )
    model._model = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=8),
        renderer=SimpleNamespace(render_cmpl=Mock(side_effect=error)),
        encode=Mock(),
    )
    model._tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: messages[1]["content"][0]["text"]
    )

    with pytest.raises(FakeVLLMValidationError) as exc:
        await model.rerank(["doc"], "q", None, None, True, True)

    assert exc.value is error
    model._model.encode.assert_not_called()


@pytest.mark.parametrize(
    "cls",
    [SentenceTransformerRerankModel, NemotronTransformersRerankModel, VLLMRerankModel],
)
@pytest.mark.parametrize(
    "fetch_error",
    [
        pytest.param(OSError("image download failed"), id="os-error"),
        pytest.param(ProtocolError("bad HTTP response"), id="http-error"),
        pytest.param(None, id="blocked-address"),
    ],
)
async def test_media_failure_isolated_in_shared_rerank_batch(
    cls, fetch_error, monkeypatch
):
    from transformers import image_utils

    monkeypatch.setattr(
        image_utils,
        "load_image",
        Mock(side_effect=AssertionError("Backend must not fetch image URLs")),
    )
    if cls is VLLMRerankModel:
        install_fake_vllm(monkeypatch)
    model = cls("test", "/unused", family(), "none", device="cpu", batch_size=4)
    model.batch_interval = 0
    model._model = Mock()
    if cls is VLLMRerankModel:
        model._model.model_config.max_model_len = 32768
        model._model.renderer.render_cmpl.return_value = [{"prompt_token_ids": [1, 2]}]
        model._model.encode.return_value = [
            SimpleNamespace(
                outputs=SimpleNamespace(score=-1.0), prompt_token_ids=[1, 2]
            )
        ]
        model._tokenizer = SimpleNamespace(
            apply_chat_template=Mock(return_value="prompt")
        )
    elif cls is NemotronTransformersRerankModel:
        model._processor = SimpleNamespace(
            apply_chat_template=Mock(return_value=processor_inputs())
        )
        model._model.device = "cpu"
        model._model.dtype = torch.float32
        model._model.return_value = SimpleNamespace(logits=torch.tensor([[-1.0]]))
    else:
        model._model.predict.return_value = torch.tensor([-1.0])

    fetch = Mock(side_effect=fetch_error)
    monkeypatch.setattr(media, "fetch_media", fetch)
    monkeypatch.setenv("XINFERENCE_MEDIA_BLOCK_PRIVATE_ADDRESS", "true")
    url = (
        "http://127.0.0.1/image.png"
        if fetch_error is None
        else "https://1.1.1.1/image.png"
    )
    score = Mock(wraps=model._rerank_nemotron)
    monkeypatch.setattr(model, "_rerank_nemotron", score)
    failed, valid = await asyncio.gather(
        model.rerank(
            ["discard this too", {"image": url}], "bad", None, None, True, False
        ),
        model.rerank(["keep this"], "good", None, None, True, False),
        return_exceptions=True,
    )
    assert valid["results"] == [
        {"index": 0, "relevance_score": -1.0, "document": {"text": "keep this"}}
    ]
    score.assert_called_once()
    assert score.call_args.args[1] == ["good"]
    assert isinstance(failed, InvalidModelRequestError)
    if fetch_error is None:
        assert isinstance(failed.__cause__, ValueError)
        assert "public addresses" in str(failed)
        fetch.assert_not_called()
    else:
        assert failed.__cause__ is fetch_error
        assert str(failed) == f"Cannot load Nemotron reranker image: {fetch_error}"
        fetch.assert_called_once_with(url, None)


@pytest.mark.parametrize(
    "cls",
    [SentenceTransformerRerankModel, NemotronTransformersRerankModel, VLLMRerankModel],
)
async def test_max_chunks_per_doc_failure_isolated_in_shared_rerank_batch(
    cls, monkeypatch
):
    model = make_model(cls)
    model.batch_size = 4
    model.batch_interval = 0
    model._model = Mock()
    prepare = Mock(
        side_effect=lambda documents, *_: [
            SimpleNamespace(original=document) for document in documents
        ]
    )
    monkeypatch.setattr(model, "_prepare_nemotron_batch_documents", prepare)
    scores = (
        [SimpleNamespace(outputs=SimpleNamespace(score=-1.0), prompt_token_ids=[1])]
        if cls is VLLMRerankModel
        else [-1.0]
    )
    score = Mock(return_value=scores)
    monkeypatch.setattr(model, "_rerank_nemotron", score)

    failed, valid = await asyncio.gather(
        model.rerank(["discard this"], "bad", None, 1, True, False),
        model.rerank(["keep this"], "good", None, None, True, False),
        return_exceptions=True,
    )

    assert isinstance(failed, ValueError)
    assert "max_chunks_per_doc" in str(failed)
    assert isinstance(valid, dict), valid
    assert valid["results"] == [
        {"index": 0, "relevance_score": -1.0, "document": {"text": "keep this"}}
    ]
    prepare.assert_called_once()
    assert prepare.call_args.args[:2] == (["keep this"], "good")
    score.assert_called_once()


@pytest.mark.parametrize("model_name", BF16_MODELS + NVFP4_MODELS)
def test_vllm_load_uses_mean_pooling_without_activation(monkeypatch, model_name):
    llm = Mock()
    version = "0.34.0" if model_name in NVFP4_MODELS else "0.32.0"
    install_fake_vllm(monkeypatch, version=version, LLM=llm)
    model = make_model(VLLMRerankModel, model_name)
    model._kwargs = {"pooler_config": {"use_activation": True}}
    model.load()
    call = llm.call_args
    assert call.kwargs["runner"] == "pooling"
    assert call.kwargs["max_model_len"] == 32768
    assert "quantization" not in call.kwargs
    assert call.kwargs["pooler_config"] == {
        "seq_pooling_type": "MEAN",
        "use_activation": False,
    }
    assert model._native_pooling is False


@pytest.mark.parametrize(
    "engine,package,installed_version",
    [
        ("vllm", "vllm", "0.31.0"),
        ("transformers", "transformers", "5.19.0"),
        ("sentence_transformers", "sentence-transformers", "6.0.0"),
    ],
)
def test_discovery_rejects_old_versions_without_virtualenv(
    monkeypatch, engine, package, installed_version
):
    monkeypatch.setattr(nemotron, "virtual_env_allows_missing_engine", lambda: False)
    monkeypatch.setattr(nemotron, "check_dependency_available", lambda *args: True)
    monkeypatch.setattr(nemotron, "requires", lambda _: [])
    monkeypatch.setattr(
        nemotron,
        "version",
        lambda name: installed_version if name == package else "99.0.0",
    )
    assert nemotron.check_nemotron_dependencies(engine, MODEL)[0] is False


@pytest.mark.parametrize("model_name", NVFP4_MODELS)
def test_nvfp4_requires_newer_vllm(monkeypatch, model_name):
    llm = Mock()
    install_fake_vllm(monkeypatch, version="0.33.0", LLM=llm)
    with pytest.raises(ValueError, match="vllm>=0.34.0"):
        make_model(VLLMRerankModel, model_name).load()
    llm.assert_not_called()


@pytest.mark.parametrize("model_name", NVFP4_MODELS)
@pytest.mark.parametrize("transformers_version", ["5.16.1", "5.17.0"])
def test_nvfp4_transformers_minimum_in_discovery_and_load(
    monkeypatch, model_name, transformers_version
):
    llm = Mock()
    install_fake_vllm(
        monkeypatch, "0.34.0", transformers_version=transformers_version, LLM=llm
    )
    monkeypatch.setattr(nemotron, "virtual_env_allows_missing_engine", lambda: False)
    model = make_model(VLLMRerankModel, model_name)
    result = model.match_json(model.model_family, model._model_spec, "none")
    monkeypatch.setattr(nemotron, "virtual_env_allows_missing_engine", lambda: True)
    if transformers_version == "5.16.1":
        assert result[0] is False
        assert "transformers>=5.17.0" in result[1]
        with pytest.raises(ValueError, match="transformers>=5.17.0"):
            model.load()
        llm.assert_not_called()
    else:
        assert result is True
        model.load()
        llm.assert_called_once()


@pytest.mark.parametrize(
    "engine,cls",
    [
        ("transformers", NemotronTransformersRerankModel),
        ("sentence_transformers", SentenceTransformerRerankModel),
    ],
)
@pytest.mark.parametrize(
    "overrides,companion_requirements,message",
    [
        ({"torch": "2.7.1"}, {}, "requires torch>=2.8.0"),
        ({"torchvision": "0.22.1"}, {}, "requires torchvision>=0.23.0"),
        ({"torchaudio": "2.7.1"}, {}, "requires torchaudio>=2.8.0"),
        (
            {"torchvision": "0.24.0"},
            {"torchvision": ["torch==2.9.0"]},
            "requires matching Torch and torchvision",
        ),
        (
            {"torchaudio": "2.9.0"},
            {"torchaudio": ["torch==2.9.0"]},
            "requires matching Torch and torchaudio",
        ),
    ],
)
def test_bf16_rejects_an_incompatible_torch_stack(
    monkeypatch, engine, cls, overrides, companion_requirements, message
):
    model = make_model(cls, "Nemotron-3.5-Rerank-1B-BF16")
    installed = {"torch": "2.8.0", "torchvision": "0.23.0", "torchaudio": "2.8.0"}
    installed.update(overrides)
    monkeypatch.setattr(nemotron, "version", lambda name: installed.get(name, "99.0.0"))
    monkeypatch.setattr(nemotron, "requires", companion_requirements.get)
    monkeypatch.setattr(nemotron, "virtual_env_allows_missing_engine", lambda: False)
    result = nemotron.check_nemotron_dependencies(engine, model.model_family.model_name)
    assert result[0] is False
    assert message in result[1]
    monkeypatch.setattr(nemotron, "virtual_env_allows_missing_engine", lambda: True)
    with pytest.raises(ValueError, match=message):
        model.load()


def test_sentence_transformers_load_keeps_raw_scores(monkeypatch):
    from xinference.model import utils

    monkeypatch.setattr(utils, "neutralize_broken_torchcodec", lambda: None)
    validate = Mock()
    monkeypatch.setattr(
        "xinference.model.rerank.sentence_transformers.core.validate_nemotron_dependencies",
        validate,
    )
    constructor = Mock()
    module = ModuleType("sentence_transformers")
    module.__version__ = "6.1.0"
    module.CrossEncoder = constructor
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    model = make_model(SentenceTransformerRerankModel)
    model._kwargs = {"enable_flash_attn": True}
    model.load()
    validate.assert_called_once_with("sentence_transformers", MODEL)
    arguments = constructor.call_args.kwargs
    assert arguments["trust_remote_code"] is True
    assert isinstance(arguments["activation_fn"], torch.nn.Identity)
    assert arguments["model_kwargs"] == {
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
    }
    assert arguments["max_length"] == 32768


async def test_native_requests_keep_queries_scores_and_token_counts_separate():
    model = make_model(NemotronTransformersRerankModel)
    model._processor = SimpleNamespace(
        apply_chat_template=Mock(
            side_effect=[processor_inputs(3), processor_inputs(4), processor_inputs(5)]
        )
    )
    model._model = Mock(device="cpu", dtype=torch.bfloat16)
    model._model.side_effect = [
        SimpleNamespace(logits=torch.tensor([[score]])) for score in [-3.0, -1.0, -2.0]
    ]
    first, second = await asyncio.gather(
        model.rerank(["a", {"image": IMAGE}], "q1", None, None, True, True),
        model.rerank(["b"], "q2", None, None, True, True),
    )
    assert [r["index"] for r in first["results"]] == [1, 0]
    assert [r["relevance_score"] for r in second["results"]] == [-2.0]
    assert first["meta"]["tokens"]["input_tokens"] == 7
    assert second["meta"]["tokens"]["input_tokens"] == 5
    assert [
        call.args[0][0]["content"][0]["text"]
        for call in model._processor.apply_chat_template.call_args_list
    ] == ["q1", "q1", "q2"]


@pytest.mark.parametrize(
    "cls",
    [SentenceTransformerRerankModel, NemotronTransformersRerankModel, VLLMRerankModel],
)
def test_incompatible_format_rejected_even_with_virtualenv(cls, monkeypatch):
    from xinference.model.rerank import nemotron

    monkeypatch.setattr(nemotron, "virtual_env_allows_missing_engine", lambda: True)
    result = cls.match_json(family(), SimpleNamespace(model_format="ggufv2"), "none")
    assert result[0] is False


def test_native_transformers_does_not_claim_unrelated_models():
    other = family().copy(update={"model_name": "bge-reranker-base"})
    assert (
        NemotronTransformersRerankModel.match_json(other, other.model_specs[0], "none")[
            0
        ]
        is False
    )


def test_native_load_uses_sequence_classification_and_trust_policy(monkeypatch):
    validate = Mock()
    monkeypatch.setattr(
        "xinference.model.rerank.transformers.core.validate_nemotron_dependencies",
        validate,
    )
    model = make_model(NemotronTransformersRerankModel)
    processor = Mock()
    loader = Mock()
    module = ModuleType("transformers")
    module.AutoProcessor = SimpleNamespace(from_pretrained=processor)
    module.AutoModelForSequenceClassification = SimpleNamespace(from_pretrained=loader)
    monkeypatch.setitem(sys.modules, "transformers", module)
    model.load()
    validate.assert_called_once_with("transformers", MODEL)
    processor.assert_called_once_with("/unused")
    assert loader.call_args.kwargs["trust_remote_code"] is True
    assert loader.call_args.kwargs["device_map"] == "cpu"
    assert model._model is loader.return_value.eval.return_value
