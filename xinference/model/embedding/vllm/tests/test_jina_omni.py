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

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from .....core.exceptions import InvalidModelRequestError
from ..adapters import get_adapter_class, jina
from ..core import VLLMEmbeddingModel


@pytest.fixture
def engine(monkeypatch):
    model = VLLMEmbeddingModel.__new__(VLLMEmbeddingModel)
    model.model_family = SimpleNamespace(
        model_name="jina-embeddings-v5.1-omni-nano", dimensions=768, is_builtin=True
    )
    model._model_path = "/local/snapshot"
    model._kwargs = {}
    model._model = Mock()
    model._tokenizer = Mock()

    vllm = ModuleType("vllm")
    vllm.__version__ = "0.20.1"
    vllm.LLM = Mock(return_value=model._model)
    vllm.PoolingParams = SimpleNamespace
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(
        sys.modules, "vllm.config", SimpleNamespace(PoolerConfig=SimpleNamespace)
    )
    return model


@pytest.mark.parametrize("size", ["nano", "small"])
def test_jina_omni_vllm_registration(engine, size):
    name = f"jina-embeddings-v5.1-omni-{size}"
    assert get_adapter_class(name) is jina.JinaOmniAdapter
    assert (
        get_adapter_class(f"jina-embeddings-v5-omni-{size}") is not jina.JinaOmniAdapter
    )
    assert (
        get_adapter_class(name).match_spec(
            name, SimpleNamespace(model_format="pytorch")
        )
        is True
    )


@pytest.mark.parametrize(
    "task", [None, "text-matching", "classification", "clustering"]
)
def test_jina_omni_vllm_local_task_load(engine, monkeypatch, task):
    cache = Mock()
    monkeypatch.setitem(
        sys.modules,
        "transformers.dynamic_module_utils",
        SimpleNamespace(get_cached_module_file=cache),
    )
    if task:
        engine._kwargs["hf_overrides"] = '{"task":"' + task + '","other":1}'
    engine.load()
    cache.assert_called_once_with(
        "/local/snapshot", "vllm_jina_v5_omni.py", local_files_only=True
    )
    options = sys.modules["vllm"].LLM.call_args.kwargs
    assert options["runner"] == "pooling"
    assert options["trust_remote_code"] is True
    assert options["model_impl"] == "vllm"
    assert options["pooler_config"].seq_pooling_type == "LAST"
    assert options["hf_overrides"] == (
        {"task": task, "other": 1} if task else {"task": "retrieval"}
    )

    engine._model.embed.return_value = [_output(1)]
    engine._adapter.embed("test")
    assert engine._model.embed.call_args.args[0] == [{"prompt": "Document: test"}]
    with pytest.raises(InvalidModelRequestError, match="hf_overrides.task"):
        engine._adapter.embed("test", task="query" if task else "classification")


def test_jina_omni_vllm_invalid_load(engine, monkeypatch):
    engine._kwargs = {"hf_overrides": {"task": "query"}}
    with pytest.raises(ValueError, match="hf_overrides.task"):
        engine.load()
    engine._kwargs = {"trust_remote_code": True}
    monkeypatch.setattr(jina, "allow_trust_remote_code", lambda family: False)
    with pytest.raises(ValueError, match="trusted"):
        engine.load()


def _output(n):
    return SimpleNamespace(
        outputs=SimpleNamespace(embedding=[3, 4, n]), prompt_token_ids=list(range(n))
    )


@pytest.mark.parametrize("nano", [True, False])
def test_jina_omni_vllm_fusion_and_order(engine, monkeypatch, nano):
    monkeypatch.setattr(jina, "_load_media", lambda kind, src: src)
    config = SimpleNamespace(
        audio_start_token_id=3,
        audio_token_id=4,
        audio_end_token_id=5,
        image_token_id=1,
        video_token_id=2,
        image_token_index=0 if nano else None,
    )
    engine._model.model_config.hf_config = config
    tokenizer = engine._tokenizer
    tokenizer.convert_ids_to_tokens.side_effect = lambda ids: (
        list(map(str, ids)) if isinstance(ids, list) else str(ids)
    )
    tokenizer.apply_chat_template.side_effect = lambda messages, **kw: messages[0][
        "content"
    ]

    def encode(prompt, *, truncation):
        assert truncation is False
        return prompt

    tokenizer.encode.side_effect = encode
    engine._model.embed.return_value = [_output(1), _output(2), _output(3)]
    samples = [
        "plain",
        {"text": "cat", "image": "i"},
        {
            "content": [
                {"type": "audio_url", "audio_url": {"url": "a"}},
                {"type": "video", "video": "v"},
            ]
        },
    ]
    vectors, counts = engine._adapter.embed(
        samples, task="query", normalize_embeddings=False
    )
    assert vectors == [[3, 4, 1], [3, 4, 2], [3, 4, 3]]
    assert counts == [1, 2, 3]
    assert engine._model.embed.call_args.args[0] == [
        {"prompt": "Query: plain"},
        {
            "prompt_token_ids": (
                "Query: cat0" if nano else "Query: cat<|vision_start|>1<|vision_end|>"
            ),
            "multi_modal_data": {"image": ["i"]},
            "mm_processor_kwargs": {"truncation": False},
        },
        {
            "prompt_token_ids": (
                "Query: 3450" if nano else "Query: 345<|vision_start|>2<|vision_end|>"
            ),
            "multi_modal_data": {"audio": ["a"], "video": ["v"]},
            "mm_processor_kwargs": {"do_sample_frames": False, "truncation": False},
        },
    ]


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, [0.6, 0.8]),
        ({"normalize_embeddings": True}, [0.6, 0.8]),
        ({"normalize_embeddings": False}, [3, 4]),
    ],
)
def test_jina_omni_vllm_single_matryoshka(engine, options, expected):
    engine._model.embed.return_value = [_output(9)]
    vectors, counts = engine._adapter.embed(
        {"text": "test"}, task="retrieval.passage", dimensions=2, **options
    )
    assert len(vectors) == 1
    assert vectors[0] == pytest.approx(expected)
    assert counts == [9]
    call = engine._model.embed.call_args
    assert call.args[0] == [{"prompt": "Document: test"}]
    assert call.kwargs["pooling_params"].use_activation is False


@pytest.mark.parametrize("dimensions", [0, -1, 769, True, 1.5])
def test_jina_omni_vllm_invalid_dimensions(engine, dimensions):
    with pytest.raises(InvalidModelRequestError, match="dimensions"):
        engine._adapter.embed("test", dimensions=dimensions)
