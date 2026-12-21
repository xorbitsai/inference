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
import contextlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ...batch import BatchMixin
from ..llama_cpp.core import XllamaCppRerankModel
from ..rerank_family import BUILTIN_RERANK_MODELS
from ..sentence_transformers.core import SentenceTransformerRerankModel
from ..vllm.core import VLLMRerankModel

TEXTS = ["short", "a longer document"]


def make_model(engine, model_name="bge-reranker-v2-m3"):
    """Build an engine that scores each document by its length."""
    cls = {
        "sentence_transformers": SentenceTransformerRerankModel,
        "vllm": VLLMRerankModel,
        "llama.cpp": XllamaCppRerankModel,
    }[engine]
    model = cls.__new__(cls)
    model.model_family = BUILTIN_RERANK_MODELS[model_name][0]
    model._counter = 0
    seen = []

    if engine == "llama.cpp":

        def handle_rerank(data):
            seen.extend((data["query"], doc) for doc in data["documents"])
            scores = [
                {"index": i, "relevance_score": float(len(doc))}
                for i, doc in enumerate(data["documents"])
            ]
            scores.sort(key=lambda r: r["relevance_score"], reverse=True)
            return {"results": scores, "usage": {"total_tokens": 1}}

        model._llm = SimpleNamespace(handle_rerank=handle_rerank)
        return model, seen

    def score(pairs):
        seen.extend(tuple(pair) for pair in pairs)
        return [float(len(doc)) for _, doc in pairs]

    if engine == "vllm":
        model._model = Mock()
        model._model.score = lambda queries, docs, **kwargs: [
            SimpleNamespace(outputs=SimpleNamespace(score=s), prompt_token_ids=[0])
            for s in score(list(zip(queries, docs)))
        ]
    else:
        model._vl_reranker = None
        model._model = Mock()
        model._model.predict = lambda pairs, **kwargs: torch.tensor(score(pairs))
    model.batch_interval = 0.01
    BatchMixin.__init__(model, model.rerank)
    return model, seen


async def rerank(model, documents, query):
    result = model.rerank(documents, query, None, None, True, False)
    if not asyncio.iscoroutine(result):
        return result
    try:
        return await result
    finally:
        model._process_batch_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await model._process_batch_task


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sentence_transformers", "vllm", "llama.cpp"])
@pytest.mark.parametrize(
    "documents, query",
    [
        ([{"text": text} for text in TEXTS], "q"),
        ([TEXTS[0], {"text": TEXTS[1]}], "q"),
        (TEXTS, {"text": "q"}),
    ],
    ids=["documents", "mixed", "query"],
)
async def test_text_objects_rerank_like_strings(engine, documents, query):
    model, seen = make_model(engine)

    result = await rerank(model, documents, query)

    assert seen == [("q", text) for text in TEXTS]
    assert [(r["index"], r["document"]) for r in result["results"]] == [
        (1, {"text": TEXTS[1]}),
        (0, {"text": TEXTS[0]}),
    ]


@pytest.mark.asyncio
async def test_native_vllm_rerank_unwraps_text_objects(monkeypatch):
    # The native path replaces ``rerank`` and formats its own result.
    outputs = ModuleType("vllm.outputs")
    outputs.ScoringRequestOutput = SimpleNamespace(from_base=lambda output: output)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.outputs", outputs)
    model, _ = make_model("vllm")
    model._prepare_native_inputs = lambda documents, query: [
        ((query, document), None) for document in documents
    ]

    async def encode(prompt, params, request_id):
        score = float(len(prompt[1]))
        yield SimpleNamespace(
            outputs=SimpleNamespace(score=score), prompt_token_ids=[0]
        )

    model._model.encode = Mock(side_effect=encode)

    result = await model._async_rerank(
        [{"text": text} for text in TEXTS], {"text": "q"}, return_documents=True
    )

    assert [call.args[0] for call in model._model.encode.call_args_list] == [
        ("q", text) for text in TEXTS
    ]
    assert [r["document"] for r in result["results"]] == [
        {"text": TEXTS[1]},
        {"text": TEXTS[0]},
    ]


@pytest.mark.parametrize(
    "model_name, documents",
    [
        # Multimodal models have their own input handling.
        ("Qwen3-VL-Reranker-2B", [{"text": "page"}]),
        ("Nemotron-3.5-Rerank-8B", [{"text": "page"}]),
        # Nothing may be dropped from an object that holds more than text.
        ("bge-reranker-v2-m3", [{"text": "page", "image": "page.png"}]),
        ("bge-reranker-v2-m3", [{"text": None}]),
    ],
)
def test_other_objects_are_unchanged(model_name, documents):
    model = SentenceTransformerRerankModel.__new__(SentenceTransformerRerankModel)
    model.model_family = BUILTIN_RERANK_MODELS[model_name][0]

    assert model._unwrap_text_inputs(documents, "q") == (documents, "q")
