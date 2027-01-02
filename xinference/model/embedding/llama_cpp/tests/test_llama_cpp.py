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
import shutil
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from .... import llama_cpp_load
from ...cache_manager import EmbeddingCacheManager as CacheManager
from ...core import (
    EmbeddingModelFamilyV2,
    LlamaCppEmbeddingSpecV1,
    create_embedding_model_instance,
)
from ..core import XllamaCppEmbeddingModel

TEST_MODEL_SPEC = EmbeddingModelFamilyV2(
    version=2,
    model_name="Qwen3-Embedding-0.6B",
    dimensions=1024,
    max_tokens=32768,
    language=["en"],
    model_specs=[
        LlamaCppEmbeddingSpecV1(
            model_format="ggufv2",
            model_id="Qwen/Qwen3-Embedding-0.6B-GGUF",
            model_file_name_template="Qwen3-Embedding-0.6B-{quantization}.gguf",
            quantization="Q8_0",
            model_hub="huggingface",
        )
    ],
)


class _InlineExecutor:
    def submit(self, fn):
        fn()


class _FakeLlamaCppServer:
    def __init__(self, response):
        self.response = response

    def handle_embeddings(self, data):
        return self.response


@pytest.mark.parametrize("nested", [False, True])
def test_embedding_model_honors_launch_config(nested):
    config = {"n_ctx": 4096, "n_batch": 2048, "n_ubatch": 2048, "n_gpu_layers": 0}
    launch_kwargs = {"llamacpp_model_config": config} if nested else config
    model = XllamaCppEmbeddingModel(
        "mock",
        "/unused",
        TEST_MODEL_SPEC,
        quantization="Q8_0",
        batch_size=16,
        batch_interval=0.1,
        **launch_kwargs,
    )

    for key, value in config.items():
        assert model._llamacpp_model_config.get(key) == value
    assert model._llamacpp_model_config["embedding"] is True
    assert "embedding" not in config
    assert "batch_size" not in model._llamacpp_model_config
    assert "batch_interval" not in model._llamacpp_model_config
    assert model.batch_size == 16
    assert model.batch_interval == 0.1


def test_embedding_model_nested_config_takes_precedence():
    config = {"n_ctx": 2048, "n_gpu_layers": 0}
    model = XllamaCppEmbeddingModel(
        "mock",
        "/unused",
        TEST_MODEL_SPEC,
        quantization="Q8_0",
        n_ctx=4096,
        llamacpp_model_config=config,
    )

    assert model._llamacpp_model_config["n_ctx"] == 2048
    assert config == {"n_ctx": 2048, "n_gpu_layers": 0}


@pytest.mark.parametrize("nested", [False, True])
def test_embedding_model_raises_xllamacpp_error(nested):
    message = "Field 'input': input must not be empty"
    error = {
        "code": 400,
        "message": message,
        "type": "invalid_request_error",
    }
    model = XllamaCppEmbeddingModel.__new__(XllamaCppEmbeddingModel)
    model._llm = _FakeLlamaCppServer({"error": error} if nested else error)
    model._executor = _InlineExecutor()
    model._model_uid = "test-model"

    with pytest.raises(Exception, match="input must not be empty") as exc_info:
        model._create_embedding("")

    assert str(exc_info.value) == message


def _write_gguf(path, pooling_type=None):
    """Write a GGUF header with only key/value metadata and no tensors."""

    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    fields = [string("general.architecture") + struct.pack("<I", 8) + string("qwen3")]
    if pooling_type is not None:
        fields.append(
            string("qwen3.pooling_type") + struct.pack("<II", 4, pooling_type)
        )
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields)
    )


@pytest.mark.parametrize(
    "gguf_pooling,config,expected",
    [
        # No pooling in the GGUF (the pinned Qwen3-Embedding files): keep LAST.
        (None, {}, "LAST"),
        # A declared pooling (e.g. bge-m3 CLS) is left for llama.cpp to apply.
        (2, {}, "UNSPECIFIED"),
        # Launch options win over both.
        (None, {"pooling_type": 2}, "CLS"),
        (3, {"pooling_type": 1}, "MEAN"),
    ],
)
def test_load_uses_gguf_pooling_with_last_fallback(
    tmp_path, monkeypatch, gguf_pooling, config, expected
):
    xllamacpp = pytest.importorskip("xllamacpp")
    _write_gguf(tmp_path / "Qwen3-Embedding-0.6B-Q8_0.gguf", gguf_pooling)
    server = MagicMock()
    monkeypatch.setattr(xllamacpp, "Server", server)
    model = XllamaCppEmbeddingModel(
        "mock",
        str(tmp_path),
        TEST_MODEL_SPEC,
        quantization="Q8_0",
        n_gpu_layers=0,
        **config,
    )
    model.load()
    model._executor.shutdown()

    params = server.call_args.args[0]
    assert int(params.pooling_type) == int(
        getattr(xllamacpp.llama_pooling_type, f"LLAMA_POOLING_TYPE_{expected}")
    )


async def test_embedding_model_with_xllamacpp():
    model_path = None
    try:
        model_path = CacheManager(TEST_MODEL_SPEC).cache()

        model = create_embedding_model_instance(
            "mock",
            "Qwen3-Embedding-0.6B",
            "llama.cpp",
            model_format="ggufv2",
            quantization="Q8_0",
            model_path=model_path,
        )
        model.load()

        # input is a lit
        input_texts = [
            "what is the capital of China?",
            "how to implement quick sort in python?",
            "Beijing",
            "sorting algorithms",
        ]
        # test sparse and dense
        r = await model.create_embedding(input_texts)
        assert len(r["data"]) == 4

        r = await model.create_embedding(input_texts)
        for d in r["data"]:
            assert len(d["embedding"]) == 1024
    finally:
        if model_path is not None:
            shutil.rmtree(model_path, ignore_errors=True)


@pytest.mark.asyncio
async def test_reports_native_deferred_work_with_single_embedding_call(monkeypatch):
    # Run the fake metrics read inline so thread scheduling cannot time it out.
    monkeypatch.setattr(
        asyncio, "to_thread", AsyncMock(side_effect=lambda fn, *a: fn(*a))
    )
    model = XllamaCppEmbeddingModel("mock", "/unused", TEST_MODEL_SPEC)
    model.enable_engine_load_reporting()
    model._llm = MagicMock()
    model._llm.handle_metrics.return_value = b"# no scheduler metrics"
    assert await model.get_engine_load() is None
    model._llm.handle_metrics.return_value = (
        b"llamacpp:requests_processing 0\nllamacpp:requests_deferred 0\n"
    )
    assert await model.get_engine_load() == (0, 0.0, 0)
    model._llm.handle_metrics.return_value = (
        b"# TYPE llamacpp:requests_processing gauge\n"
        b"llamacpp:requests_processing 1\n"
        b"llamacpp:requests_deferred 7\n"
    )
    monotonic = 200.0
    monkeypatch.setattr(
        llama_cpp_load, "time", SimpleNamespace(monotonic=lambda: monotonic)
    )
    with model._scheduler_load.request():
        assert await model.get_engine_load() == (7, 0.0, 1)
        monotonic += 0.5
        assert await model.get_engine_load() == (7, 0.5, 1)
    assert await model.get_engine_load() == (0, 0.0, 0)


class _RecordingLlamaCppServer:
    def __init__(self):
        self.requests = []

    def handle_embeddings(self, data):
        self.requests.append(data)
        return {
            "object": "list",
            "model": data.get("model", "mock"),
            "data": [
                {"object": "embedding", "index": i, "embedding": [0.0] * 1024}
                for i, _ in enumerate(data["input"])
            ],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }


@pytest.mark.parametrize("report_load", [False, True])
def test_rejected_input_fails_only_its_own_request(report_load):
    from xoscar.batch import _ExtensibleWrapper

    from .....core.exceptions import InvalidModelRequestError
    from ....batch import BatchRequestError

    message = (
        "input (602 tokens) is too large to process. increase the physical batch "
        "size (current batch size: 512)"
    )

    class Server(_RecordingLlamaCppServer):
        def handle_embeddings(self, data):
            if "long" in data["input"]:
                return {
                    "error": {
                        "code": 400,
                        "message": message,
                        "type": "invalid_request_error",
                    }
                }
            return super().handle_embeddings(data)

    model = XllamaCppEmbeddingModel("mock", "/unused", TEST_MODEL_SPEC)
    if report_load:
        model.enable_engine_load_reporting()
    model._llm = Server()
    model._executor = _InlineExecutor()

    short, long = model._func.batch(
        _ExtensibleWrapper.delay("short"), _ExtensibleWrapper.delay("long")
    )

    assert len(short["data"]) == 1
    assert isinstance(long, BatchRequestError)
    assert isinstance(long.error, InvalidModelRequestError)
    assert long.error.client_message == message


@pytest.mark.parametrize("dimensions", [256, 2048, 0, "1024", 1024.0, True])
def test_embedding_model_rejects_unsupported_request_dimensions(dimensions):
    from xoscar.batch import _ExtensibleWrapper

    from .....core.exceptions import InvalidModelRequestError
    from ....batch import BatchRequestError

    model = XllamaCppEmbeddingModel("mock", "/unused", TEST_MODEL_SPEC)
    model._llm = _RecordingLlamaCppServer()
    model._executor = _InlineExecutor()

    # llama.cpp has no dimensions option, so the request would silently get
    # full-size vectors. Reject it for this caller only.
    bad, same, plain = model._func.batch(
        _ExtensibleWrapper.delay("hello", dimensions=dimensions),
        _ExtensibleWrapper.delay("hi", dimensions=1024),
        _ExtensibleWrapper.delay("hey"),
    )

    assert isinstance(bad, BatchRequestError)
    assert isinstance(bad.error, InvalidModelRequestError)
    assert "dimensions" in str(bad.error)
    for result in (same, plain):
        assert [len(row["embedding"]) for row in result["data"]] == [1024]
    assert sorted(r["input"] for r in model._llm.requests) == [["hey"], ["hi"]]
