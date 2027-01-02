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

import pytest
import torch

from ...core import create_embedding_model_instance
from ..core import _normalize_transformers_dtype_kwargs, _transformers_dtype_compat


@pytest.mark.parametrize(
    ("version", "kwargs", "expected"),
    [
        (
            "4.57.6",
            {"dtype": torch.float16},
            {"torch_dtype": torch.float16},
        ),
        (
            "5.0.0",
            {"torch_dtype": torch.bfloat16},
            {"dtype": torch.bfloat16},
        ),
        (
            "5.0.0",
            {"dtype": torch.float32},
            {"dtype": torch.float32},
        ),
        (
            "5.0.0",
            {"dtype": torch.float32, "torch_dtype": torch.float16},
            {"dtype": torch.float32},
        ),
    ],
)
def test_normalize_transformers_dtype_kwargs(version, kwargs, expected):
    original = dict(kwargs)
    assert _normalize_transformers_dtype_kwargs(kwargs, version) == expected
    assert kwargs == original


def test_transformers_dtype_compat_restores_automodel(monkeypatch):
    import transformers

    calls = []

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            calls.append((args, kwargs))
            return "model"

    original_descriptor = FakeAutoModel.__dict__["from_pretrained"]
    monkeypatch.setattr(transformers, "AutoModel", FakeAutoModel)
    monkeypatch.setattr(transformers, "__version__", "4.57.6")

    with _transformers_dtype_compat():
        assert FakeAutoModel.from_pretrained("model", dtype=torch.float16) == "model"

    assert calls == [(("model",), {"torch_dtype": torch.float16})]
    assert FakeAutoModel.__dict__["from_pretrained"] is original_descriptor


async def test_embedding_model_with_flag(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    # Exercise real CPU inference with a local BERT checkpoint.
    tokens = ["[PAD]", "[UNK]", "what", "is", "the", "capital", "of", "China"]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(tmp_path)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=384,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
    )
    BertModel(config).save_pretrained(tmp_path)

    model = create_embedding_model_instance(
        "mock", "bge-small-en-v1.5", "flag", model_path=str(tmp_path), device="cpu"
    )
    model.load()

    question = "what is the capital of China?"
    for inputs, count in [
        (question, 1),
        ([question, "Beijing", "sorting", "Python"], 4),
    ]:
        sparse = await model.create_embedding(inputs, return_sparse=True)
        assert len(sparse["data"]) == count

        dense = await model.create_embedding(inputs)
        assert [len(row["embedding"]) for row in dense["data"]] == [384] * count

        raw = await model.create_embedding(inputs, normalize_embeddings=False)
        for row, raw_row in zip(dense["data"], raw["data"]):
            vector = torch.tensor(raw_row["embedding"])
            assert vector.norm() > 2
            torch.testing.assert_close(
                torch.tensor(row["embedding"]), vector / vector.norm()
            )


def test_flag_encodes_up_to_model_max_tokens(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(tmp_path)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=8,
        max_position_embeddings=1024,
    )
    BertModel(config).save_pretrained(tmp_path)

    model = create_embedding_model_instance(
        "mock", "bge-m3", "flag", model_path=str(tmp_path), device="cpu"
    )
    model.load()

    seen = []
    hook = model._model.model.register_forward_pre_hook(
        lambda _module, args: seen.append(args[0]["input_ids"].shape[-1])
    )
    try:
        # Longer than FlagEmbedding's 512-token default, within bge-m3's 8192.
        text = " ".join(["alpha"] * 600 + ["beta"] * 200)
        result = model._create_embedding([text])
    finally:
        hook.remove()

    assert len(result["data"]) == 1
    assert model._model.passage_max_length == model.model_family.max_tokens
    assert seen and set(seen) == {800}


class _FakeBGEM3:
    def __init__(self):
        self.batches = []

    def encode(self, sentences, **kwargs):
        self.batches.append(list(sentences))
        return {
            "dense_vecs": torch.tensor([[float(len(s)), 1.0] for s in sentences]),
        }


def _flag_model_with_fake_encoder(monkeypatch, tmp_path):
    import sys
    import types

    from ...embed_family import match_embedding
    from ..core import FlagEmbeddingModel

    flag_module = types.ModuleType("FlagEmbedding")
    flag_module.BGEM3FlagModel = _FakeBGEM3
    monkeypatch.setitem(sys.modules, "FlagEmbedding", flag_module)

    family = match_embedding("bge-small-en-v1.5", "pytorch", "none")
    model = FlagEmbeddingModel("mock", str(tmp_path), family, device="cpu")
    model._model = _FakeBGEM3()
    return model


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, "2", None, True])
def test_flag_rejects_invalid_batch_size(monkeypatch, tmp_path, batch_size):
    from .....core.exceptions import InvalidModelRequestError

    model = _flag_model_with_fake_encoder(monkeypatch, tmp_path)

    # A request error lets the batcher fail only this caller; a plain error
    # (or an empty result) would fail every request sharing the batch round.
    with pytest.raises(InvalidModelRequestError, match="batch_size must be"):
        model._create_embedding(["hello", "hi"], batch_size=batch_size)
    assert model._model.batches == []


def test_flag_splits_requests_by_batch_size(monkeypatch, tmp_path):
    model = _flag_model_with_fake_encoder(monkeypatch, tmp_path)

    result = model._create_embedding(
        ["hi", "hello", "hey"], batch_size=2, normalize_embeddings=False
    )

    assert model._model.batches == [["hello", "hey"], ["hi"]]
    assert [row["embedding"] for row in result["data"]] == [
        [2.0, 1.0],
        [5.0, 1.0],
        [3.0, 1.0],
    ]


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, "2", None, True])
def test_flag_invalid_batch_size_fails_only_its_caller(
    monkeypatch, tmp_path, batch_size
):
    from xoscar.batch import _ExtensibleWrapper

    from .....core.exceptions import InvalidModelRequestError
    from ....batch import BatchRequestError

    model = _flag_model_with_fake_encoder(monkeypatch, tmp_path)

    # BatchMixin replaces create_embedding on the instance; _func is the
    # batched method that the batch processor calls for one round.
    bad, good = model._func.batch(
        _ExtensibleWrapper.delay(["hello"], batch_size=batch_size),
        _ExtensibleWrapper.delay(["hi", "hey"], normalize_embeddings=False),
    )

    assert isinstance(bad, BatchRequestError)
    assert isinstance(bad.error, InvalidModelRequestError)
    assert [row["embedding"] for row in good["data"]] == [[2.0, 1.0], [3.0, 1.0]]
    assert model._model.batches == [["hey", "hi"]]


@pytest.mark.parametrize("option", ["normalize_embeddings", "normalize_embedding"])
def test_flag_normalizes_each_request_as_requested(monkeypatch, tmp_path, option):
    from xoscar.batch import _ExtensibleWrapper

    model = _flag_model_with_fake_encoder(monkeypatch, tmp_path)

    results = model._func.batch(
        _ExtensibleWrapper.delay(["hey"]),
        _ExtensibleWrapper.delay(["hey"], **{option: True}),
        _ExtensibleWrapper.delay(["hey"], **{option: False}),
    )

    unit = pytest.approx([3 / 10**0.5, 1 / 10**0.5])
    vectors = [result["data"][0]["embedding"] for result in results]
    assert vectors == [unit, unit, [3.0, 1.0]]


@pytest.mark.parametrize("dimensions", [64, 4096, 0, "384", 384.0, True])
def test_flag_rejects_unsupported_request_dimensions(monkeypatch, tmp_path, dimensions):
    from xoscar.batch import _ExtensibleWrapper

    from .....core.exceptions import InvalidModelRequestError
    from ....batch import BatchRequestError

    model = _flag_model_with_fake_encoder(monkeypatch, tmp_path)
    native = model.model_family.dimensions

    # FlagEmbedding cannot truncate, so a dimensions value it cannot honor
    # must fail that caller instead of returning full-size vectors.
    bad, same, plain = model._func.batch(
        _ExtensibleWrapper.delay(["hello"], dimensions=dimensions),
        _ExtensibleWrapper.delay(["hi"], dimensions=native, normalize_embeddings=False),
        _ExtensibleWrapper.delay(["hey"], normalize_embeddings=False),
    )

    assert isinstance(bad, BatchRequestError)
    assert isinstance(bad.error, InvalidModelRequestError)
    assert "dimensions" in str(bad.error)
    assert [row["embedding"] for row in same["data"]] == [[2.0, 1.0]]
    assert [row["embedding"] for row in plain["data"]] == [[3.0, 1.0]]
    assert sorted(model._model.batches) == [["hey"], ["hi"]]


@pytest.mark.parametrize(
    "torch_dtype,expected",
    [(None, {}), ("float16", {"use_fp16": True}), ("float32", {"use_fp16": False})],
)
def test_flag_load_passes_requested_precision(
    monkeypatch, tmp_path, torch_dtype, expected
):
    import sys
    import types

    from ...embed_family import match_embedding
    from ..core import FlagEmbeddingModel

    calls = []

    class _RecordingBGEM3:
        def __init__(self, model_path, **kwargs):
            calls.append(kwargs)
            self.tokenizer = None

    flag_module = types.ModuleType("FlagEmbedding")
    flag_module.BGEM3FlagModel = _RecordingBGEM3
    monkeypatch.setitem(sys.modules, "FlagEmbedding", flag_module)

    family = match_embedding("bge-small-en-v1.5", "pytorch", "none")
    kwargs = {} if torch_dtype is None else {"torch_dtype": torch_dtype}
    model = FlagEmbeddingModel("mock", str(tmp_path), family, device="cpu", **kwargs)
    model.load()

    assert len(calls) == 1
    precision = {k: v for k, v in calls[0].items() if k == "use_fp16"}
    assert precision == expected
