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
import base64
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ...utils import (
    get_engine_params_by_name,
    get_engine_params_by_name_with_virtual_env,
    virtualenv_discovery_var,
)
from .. import mistral
from ..embed_family import (
    EMBEDDING_ENGINES,
    check_engine_by_model_name_and_engine_with_virtual_env,
    match_embedding,
)
from ..sentence_transformers.adapters import mistral as st
from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
from ..transformers.mistral import MistralEmbeddingModel

NAME = mistral.MODEL_NAME
ENGINES = {
    "sentence_transformers": SentenceTransformerEmbeddingModel,
    "transformers": MistralEmbeddingModel,
}


def test_sources_and_engine_discovery(monkeypatch):
    for hub, revision in (("huggingface", "main"), ("modelscope", "master")):
        family = match_embedding(NAME, "pytorch", "none", download_hub=hub)
        assert family.dimensions == 1024
        assert family.language == ["multilingual"]
        assert family.to_description()["model_ability"] == [
            "embed",
            "embed_vision",
            "embed_video",
        ]
        assert family.is_builtin
        spec = family.model_specs[0]
        assert (spec.model_hub, spec.model_revision, spec.model_id) == (
            hub,
            revision,
            f"mistralai/{NAME}",
        )
    monkeypatch.setattr(mistral, "runtime_error", lambda: "missing OpenCV")
    available = get_engine_params_by_name_with_virtual_env("embedding", NAME, True)
    assert {k for k, v in available.items() if isinstance(v, list)} == set(ENGINES)
    strict = get_engine_params_by_name("embedding", NAME, False)
    assert all(not isinstance(strict[engine], list) for engine in ENGINES)
    # The supervisor can have a registry created with virtualenv disabled.
    monkeypatch.setitem(EMBEDDING_ENGINES, NAME, {})
    for engine, cls in ENGINES.items():
        previous = virtualenv_discovery_var.get()
        assert (
            check_engine_by_model_name_and_engine_with_virtual_env(
                engine, NAME, "pytorch", "none"
            )
            is cls
        )
        assert virtualenv_discovery_var.get() == previous


class Tokenizer:
    eos_token_id = 2

    def __call__(
        self, texts, *, padding, return_tensors, truncation=False, max_length=None
    ):
        assert padding and return_tensors == "pt"
        assert truncation == (max_length is not None)
        rows = []
        for text in texts:
            payload = [ord(c) for c in text]
            if truncation:
                payload = payload[: max_length - 2]
            rows.append(torch.tensor([1, *payload, 2]))
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        return SimpleNamespace(input_ids=ids, attention_mask=(ids != 0).long())


def _vectors(indices):
    return torch.nn.functional.one_hot(torch.tensor(indices), 1024).bfloat16() * 3


@pytest.fixture(params=list(ENGINES))
def model(request, monkeypatch, tmp_path):
    engine = request.param
    model = ENGINES[engine](
        "uid", str(tmp_path), match_embedding(NAME), device="cpu", batch_size=2
    )
    tokenizer = Tokenizer()
    monkeypatch.setattr(mistral, "runtime_error", lambda: None)
    if engine == "sentence_transformers":
        constructor = MagicMock()
        encoder = constructor.return_value
        encoder[0].processor.tokenizer = tokenizer
        encoder.tokenizer = tokenizer
        (tmp_path / "modules.json").touch()
        monkeypatch.setattr(st, "_runtime_error", lambda: None)
        monkeypatch.setitem(
            sys.modules,
            "sentence_transformers",
            SimpleNamespace(SentenceTransformer=constructor, __version__="6.3.0"),
        )
        model.load()
        constructor.assert_called_once_with(
            str(tmp_path),
            device="cpu",
            trust_remote_code=True,
            model_kwargs={"dtype": torch.float32},
        )

        def encode(items, batch_size, processing_kwargs, **kwargs):
            assert batch_size == len(items)
            kind = next(iter(items[0]))
            values = [item[kind] for item in items]
            if kind == "video":
                assert processing_kwargs == {"video": {"do_sample_frames": False}}
                return _vectors([int(v[0, 0, 0, 0]) for v in values])
            if kind == "image":
                return _vectors([v.getpixel((0, 0))[0] for v in values])
            options = (processing_kwargs or {}).get("text", {})
            tokens = tokenizer(values, padding=True, return_tensors="pt", **options)
            return _vectors(tokens.attention_mask.sum(1).tolist())

        encoder.encode.side_effect = encode
    else:
        encoder = Mock()
        encoder.eval.return_value.to.return_value = encoder
        encoder.get_text_features.side_effect = lambda ids, mask: _vectors(
            mask.sum(1).tolist()
        )
        encoder.get_image_features.side_effect = lambda pixels: _vectors(
            [int(p.item()) for p in pixels]
        )
        encoder.get_video_features.side_effect = lambda clips: _vectors(
            [int(c[0, 0, 0, 0]) for c in clips]
        )
        processor = Mock()
        processor.from_pretrained.side_effect = [
            lambda images: {
                "pixel_values": [torch.tensor(i.getpixel((0, 0))[0]) for i in images]
            },
            lambda clip: {"pixel_values": list(clip)},
        ]
        module = SimpleNamespace(
            AutoModel=Mock(), AutoTokenizer=Mock(), AutoImageProcessor=processor
        )
        module.AutoModel.from_pretrained.return_value = encoder
        module.AutoTokenizer.from_pretrained.return_value = tokenizer
        monkeypatch.setitem(sys.modules, "transformers", module)
        model.load()
        module.AutoModel.from_pretrained.assert_called_once_with(
            str(tmp_path), trust_remote_code=True, dtype=torch.float32
        )
        module.AutoTokenizer.from_pretrained.assert_called_once_with(
            str(tmp_path), trust_remote_code=True
        )
        processor.from_pretrained.assert_any_call(str(tmp_path), trust_remote_code=True)
        processor.from_pretrained.assert_any_call(
            str(tmp_path), trust_remote_code=True, size=224
        )
    assert model._tokenizer.padding_side == "right"
    return model


def _image(red):
    data = BytesIO()
    Image.new("RGB", (4, 6), (red, 0, 0)).save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def _indices(result):
    rows = result["data"]
    assert [row["index"] for row in rows] == list(range(len(rows)))
    vectors = torch.tensor([row["embedding"] for row in rows])
    assert vectors.shape == (len(rows), 1024)
    assert torch.equal(vectors.norm(dim=1), torch.ones(len(rows)))
    return vectors.argmax(dim=1).tolist()


def test_native_modalities_and_restored_order(model, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(error=RuntimeError))
    samples = [
        {"video": [_image(61), _image(62)]},
        "短文",
        {"image_url": {"url": _image(55)}},
        {"messages": [{"role": "user", "content": "longer"}]},
        {"content": [{"type": "image", "image": _image(44)}]},
        {"video_url": {"url": [_image(51)]}},
        "https://example.com/text.jpg",
    ]
    result = model._create_embedding(samples)
    assert _indices(result) == [61, 4, 55, 8, 44, 51, len(samples[-1]) + 2]
    assert result.token_counts == [-1, 4, -1, 8, -1, -1, len(samples[-1]) + 2]
    assert result["usage"]["total_tokens"] == -1


@pytest.mark.parametrize(
    "limit,expected", [(None, 302), (-1, 302), (0, 2), (2, 2), (6, 6)]
)
def test_truncation_preserves_eos_and_padding(model, limit, expected):
    result = model._create_embedding_with_truncation(
        ["a", {"content": [{"type": "text", "text": "文" * 300}]}],
        truncate_prompt_tokens=limit,
    )
    assert _indices(result) == [min(expected, 3), expected]
    assert result["usage"]["total_tokens"] == expected + min(expected, 3)


@pytest.fixture
def openai_tokens(monkeypatch):
    # cl100k_base encodes "Hello world" as two IDs, unlike the model tokenizer.
    decoder = Mock()
    decoder.decode_single_token_bytes.side_effect = {
        9906: b"Hello",
        1917: b" world",
    }.__getitem__
    monkeypatch.setitem(
        sys.modules, "tiktoken", SimpleNamespace(get_encoding=lambda name: decoder)
    )
    return [9906, 1917]


@pytest.mark.parametrize("limit,expected", [(0, 2), (2, 2), (3, 3), (6, 6)])
def test_token_arrays_keep_native_truncation_budget(
    model, openai_tokens, limit, expected
):
    # An invalid ID outside the selected prefix must never reach the decoder.
    ids = openai_tokens + [151000] if limit == 2 else openai_tokens
    result = model._create_embedding_with_truncation(
        [ids, "Hello world", []], truncate_prompt_tokens=limit
    )
    assert _indices(result) == [expected, expected, 2]
    assert result.token_counts == [expected, expected, 2]
    assert result["usage"]["total_tokens"] == expected * 2 + 2


def test_budget_must_fit_bos_and_eos(model, openai_tokens):
    for text in ("Hello world", {"text": "Hello world"}, [openai_tokens], [[]]):
        with pytest.raises(InvalidModelRequestError, match="truncate_prompt_tokens"):
            model._create_embedding_with_truncation(text, truncate_prompt_tokens=1)


def test_st_requires_processor_tokenizer(tmp_path):
    engine = SentenceTransformerEmbeddingModel(
        "uid", str(tmp_path), match_embedding(NAME), device="cpu"
    )
    constructor = MagicMock()
    constructor.return_value[0].processor.tokenizer = None
    with pytest.raises(ValueError, match="tokenizer"):
        engine._adapter.load(constructor)


@pytest.mark.parametrize(
    "bad",
    [
        {"text": "x", "image": "x"},
        {"messages": [{"content": "x", "image": "x"}]},
        {"role": "user", "video": "x"},
        {"image": ["x", "y"]},
        {"content": [{"type": "image", "text": "x", "image": "x"}]},
        {"content": [{"type": "text", "image": "x"}]},
        {"content": [{"type": "text"}]},
        {"content": [{"text": "x"}, {"image": "x"}]},
        {"audio": "x"},
        {"video": []},
        {"video": ""},
        {},
        [],
    ],
)
def test_rejects_joint_or_invalid_input(bad):
    with pytest.raises(InvalidModelRequestError):
        mistral.parse_sample(bad)


def test_video_frame_sampling_and_release(monkeypatch):
    import numpy as np

    capture = Mock()
    capture.get.return_value = 3
    frame = np.zeros((4, 5, 3), dtype=np.uint8)
    capture.read.return_value = (True, frame)
    cv2 = Mock()
    cv2.VideoCapture.return_value = capture
    cv2.cvtColor.return_value = frame
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    source = "data:video/mp4;base64,eA=="
    assert mistral._load_video(source).shape == (16, 3, 4, 5)
    assert [call.args[1] for call in capture.set.call_args_list] == [0] * 4 + [
        1
    ] * 8 + [2] * 4
    capture.release.assert_called_once()
    capture.read.return_value = (False, None)
    with pytest.raises(ValueError, match="Cannot decode"):
        mistral._load_video(source)
    assert capture.release.call_count == 2


async def test_invalid_request_does_not_break_shared_batch(model):
    try:
        bad, valid, empty, invalid_dim = await asyncio.gather(
            model.create_embedding({"text": "x", "image": "x"}),
            model.create_embedding(["hello", "hi"]),
            model.create_embedding([]),
            model.create_embedding("x", dimensions=768),
            return_exceptions=True,
        )
        assert all(
            isinstance(e, InvalidModelRequestError) for e in [bad, empty, invalid_dim]
        )
        assert _indices(valid) == [7, 4]
        assert valid["usage"]["total_tokens"] == 11
    finally:
        if model._process_batch_task is not None:
            model._process_batch_task.cancel()
            await asyncio.gather(model._process_batch_task, return_exceptions=True)


@pytest.mark.parametrize(
    "invalid_first", [False, True], ids=["valid-first", "invalid-first"]
)
@pytest.mark.parametrize("bad", [True, 1.0], ids=["bool", "float"])
async def test_batch_size_type_is_not_shared_by_concurrent_requests(
    model, bad, invalid_first
):
    calls = [("alpha", 1), ("beta", bad)]
    if invalid_first:
        calls.reverse()
    try:
        with patch.object(model._func, "batch", wraps=model._func.batch) as batch:
            results = await asyncio.gather(
                *(model.create_embedding(text, batch_size=n) for text, n in calls),
                return_exceptions=True,
            )
        batch.assert_called_once()
        valid, invalid = results[::-1] if invalid_first else results
        assert isinstance(valid, dict)
        assert _indices(valid) == [len("alpha") + 2]
        assert type(invalid) is InvalidModelRequestError
        assert str(invalid) == "batch_size must be a positive integer."
    finally:
        task = model._process_batch_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    "options",
    [
        {"dimensions": 128},
        {"return_sparse": True},
        {"batch_size": 0},
        {"batch_size": True},
        {"prompt": "describe"},
    ],
)
def test_unsupported_options_are_request_errors(model, options):
    with pytest.raises(InvalidModelRequestError):
        model._create_embedding("text", **options)


def test_bad_media_is_a_request_error(model, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(error=RuntimeError))
    with pytest.raises(InvalidModelRequestError, match="Cannot load"):
        model._create_embedding({"image": "data:image/jpeg;base64,invalid!"})


def test_missing_eos_prevents_inference(model):
    model._tokenizer.eos_token_id = 99
    with pytest.raises(InvalidModelRequestError, match="EOS"):
        model._create_embedding("text")


@pytest.mark.parametrize(
    "bad",
    [torch.zeros(1, 1024), torch.ones(1, 1024) * float("inf"), torch.ones(2, 1024)],
)
def test_invalid_output_is_not_returned(bad):
    with pytest.raises(RuntimeError):
        mistral.encode_batches(
            "text", {"batch_size": 1}, Tokenizer(), Mock(return_value=bad)
        )
