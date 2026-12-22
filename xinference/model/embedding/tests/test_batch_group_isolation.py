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

from xoscar.batch import _ExtensibleWrapper

from ....types import Embedding, EmbeddingData, EmbeddingUsage
from .test_embedding_batch import _STUB_SPEC, _StubEmbeddingModel


class _OptionCheckingModel(_StubEmbeddingModel):
    """Stands in for an engine that rejects an option it does not know."""

    def _create_embedding(self, sentences, **kwargs):
        kwargs.pop("model_uid", None)
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        return Embedding(
            object="list",
            model=self._model_uid,
            model_replica=self._model_uid,
            data=[
                EmbeddingData(index=i, object="embedding", embedding=[float(len(s))])
                for i, s in enumerate(sentences)
            ],
            usage=EmbeddingUsage(prompt_tokens=0, total_tokens=0),
        )


def test_failed_option_group_does_not_fail_other_requests():
    model = _OptionCheckingModel("stub-uid", "/tmp/stub-embedding", _STUB_SPEC)

    failed, valid = model.create_embedding.batch(
        _ExtensibleWrapper.delay(["a"], foo=1),
        _ExtensibleWrapper.delay(["bb", "c"]),
    )

    assert isinstance(failed.error, TypeError)
    assert not hasattr(valid, "error"), valid
    assert [d["embedding"] for d in valid["data"]] == [[2.0], [1.0]]
    assert [d["index"] for d in valid["data"]] == [0, 1]


async def test_jina_v3_unknown_task_does_not_fail_other_requests():
    # jina-embeddings-v3 on sentence_transformers rejects an unknown ``task``
    # with ValueError when the group is encoded; a concurrent request with a
    # valid task lands in another group of the same batch round.
    import torch

    from ...embedding.embed_family import BUILTIN_EMBEDDING_MODELS
    from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
    from ..sentence_transformers.tests.test_jina_task_mapping import _V3Encoder

    family = BUILTIN_EMBEDDING_MODELS["jina-embeddings-v3"][0]
    model = SentenceTransformerEmbeddingModel("test", "/unused", family)
    model._model = _V3Encoder()
    model.batch_interval = 0.05
    try:
        failed, valid = await asyncio.gather(
            model.create_embedding(["a"], model_uid="jina", task="code"),
            model.create_embedding(["b"], model_uid="jina", task="retrieval.query"),
            return_exceptions=True,
        )
    finally:
        model._process_batch_task.cancel()
        await asyncio.gather(model._process_batch_task, return_exceptions=True)

    assert isinstance(failed, ValueError)
    assert not isinstance(valid, BaseException), valid
    assert len(valid["data"]) == 1
    assert torch.tensor(valid["data"][0]["embedding"]).shape == (3,)
