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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from xinference.model.rerank import _install
from xinference.model.rerank.rerank_family import BUILTIN_RERANK_MODELS
from xinference.model.rerank.sentence_transformers.core import (
    SentenceTransformerRerankModel,
)
from xinference.model.rerank.vllm.core import VLLMRerankModel


def _make_model(cls):
    _install()
    family = BUILTIN_RERANK_MODELS["bge-reranker-base"][0]
    model = cls("test", "/unused", family, "none", device="cpu")
    model.batch_size = 8
    model.batch_interval = 0.05
    return model


def _vllm_score(queries, documents, **kwargs):
    return [
        SimpleNamespace(
            outputs=SimpleNamespace(score=float(len(document))),
            prompt_token_ids=[1, 2],
        )
        for document in documents
    ]


def _cross_encoder_predict(pairs, convert_to_numpy=True, convert_to_tensor=False):
    return torch.tensor([float(len(pair[1])) for pair in pairs])


@pytest.mark.parametrize(
    "cls, engine, bad_kwargs, error",
    [
        (
            VLLMRerankModel,
            SimpleNamespace(score=Mock(side_effect=_vllm_score)),
            {"instruction": "x"},
            RuntimeError,
        ),
        (
            SentenceTransformerRerankModel,
            SimpleNamespace(predict=Mock(side_effect=_cross_encoder_predict)),
            {"foo": 1},
            TypeError,
        ),
    ],
)
async def test_failed_option_group_does_not_fail_other_requests(
    cls, engine, bad_kwargs, error
):
    model = _make_model(cls)
    model._model = engine

    failed, valid = await asyncio.gather(
        model.rerank(["a"], "q1", None, None, True, False, **bad_kwargs),
        model.rerank(["bb", "c"], "q2", None, None, True, False),
        return_exceptions=True,
    )

    assert isinstance(failed, error)
    assert not isinstance(valid, BaseException), valid
    assert valid["results"] == [
        {"index": 0, "relevance_score": 2.0, "document": {"text": "bb"}},
        {"index": 1, "relevance_score": 1.0, "document": {"text": "c"}},
    ]
