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

import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from packaging.version import Version

from xinference._model_catalog import load_model_catalog

from ....client import Client
from ..sentence_transformers.core import _get_causal_lm_rerank_forward_kwargs


def test_causal_lm_rerank_forward_kwargs_use_supported_memory_optimizations():
    class QwenLikeModel:
        def forward(self, input_ids, logits_to_keep=0, use_cache=True):
            pass

    assert _get_causal_lm_rerank_forward_kwargs(QwenLikeModel()) == {
        "logits_to_keep": 1,
        "use_cache": False,
    }


def test_causal_lm_rerank_forward_kwargs_preserve_legacy_models():
    class LegacyModel:
        def forward(self, input_ids):
            pass

    assert _get_causal_lm_rerank_forward_kwargs(LegacyModel()) == {}


def test_causal_lm_rerank_forward_kwargs_handles_missing_forward():
    class ModelWithoutForward:
        pass

    assert _get_causal_lm_rerank_forward_kwargs(ModelWithoutForward()) == {}


def test_causal_lm_rerank_forward_kwargs_handles_uninspectable_forward():
    class UninspectableForward:
        @property
        def __signature__(self):
            raise ValueError("signature unavailable")

        def __call__(self, input_ids):
            pass

    class WrappedModel:
        forward = UninspectableForward()

    assert _get_causal_lm_rerank_forward_kwargs(WrappedModel()) == {}


async def test_qwen3_reranker_return_len_counts_input_tokens():
    import torch

    from ..sentence_transformers.core import SentenceTransformerRerankModel

    family = SimpleNamespace(
        model_name="Qwen3-Reranker-0.6B",
        type="normal",
        model_ability=[],
        model_specs=[SimpleNamespace(quantization="none")],
    )
    model = SentenceTransformerRerankModel("uid", "/model", family, "none")
    model._model = object()
    # Left-padded batch as returned by tokenizer.pad(): 3 and 5 real tokens.
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    model.process_inputs = lambda pairs: {"attention_mask": mask[: len(pairs)]}
    model.compute_logits = lambda inputs: [0.2, 0.9]

    result = await model.rerank(["doc a", "doc b"], "query", None, None, True, True)

    assert result["meta"]["tokens"] == {"input_tokens": 8, "output_tokens": 8}


@pytest.mark.parametrize(
    "kwargs, expected_query",
    [
        ({}, "Query: what is panda?"),
        (
            {"instruction": "Instruction: Find the answer. Query: "},
            "Instruction: Find the answer. Query: what is panda?",
        ),
    ],
)
async def test_minicpm_reranker_instruction_is_not_passed_to_predict(
    kwargs, expected_query
):
    import asyncio

    import torch

    from ..rerank_family import BUILTIN_RERANK_MODELS
    from ..sentence_transformers.core import SentenceTransformerRerankModel

    class CrossEncoderStub:
        """Has the keyword arguments of sentence-transformers' CrossEncoder.predict()."""

        def __init__(self):
            self.calls = []

        def predict(
            self,
            sentences,
            batch_size=32,
            show_progress_bar=None,
            activation_fn=None,
            apply_softmax=False,
            convert_to_numpy=True,
            convert_to_tensor=False,
        ):
            self.calls.append(sentences)
            return torch.tensor([0.1, 0.9][: len(sentences)])

    family = BUILTIN_RERANK_MODELS["minicpm-reranker"][0]
    model = SentenceTransformerRerankModel("uid", "/model", family, "none")
    model._model = CrossEncoderStub()
    documents = ["hi", "The giant panda is a bear species endemic to China."]
    try:
        result = await model.rerank(
            documents, "what is panda?", None, None, True, False, **kwargs
        )
    finally:
        if model._process_batch_task is not None:
            model._process_batch_task.cancel()
            await asyncio.gather(model._process_batch_task, return_exceptions=True)

    assert model._model.calls == [[[expected_query, doc] for doc in documents]]
    assert [r["index"] for r in result["results"]] == [1, 0]


@pytest.mark.parametrize(
    "model_name, options, expected",
    [
        ("bge-reranker-v2-gemma", {}, 8192),
        ("bge-reranker-v2-gemma", {"max_length": 1024}, 1024),
        ("bge-reranker-v2-minicpm-layerwise", {}, 2048),
    ],
)
async def test_flag_reranker_reads_up_to_model_max_tokens(
    model_name, options, expected
):
    from ..rerank_family import match_rerank
    from ..sentence_transformers.core import SentenceTransformerRerankModel

    model = SentenceTransformerRerankModel(
        "mock", "/unused", match_rerank(model_name), "none"
    )
    model._model = Mock()
    model._model.compute_score.return_value = [0.5]
    await model.rerank(["document"], "query", **options)

    assert model._model.compute_score.call_args.kwargs["max_length"] == expected


async def test_jina_reranker_v3_scores_with_its_native_rerank(monkeypatch):
    # jina-reranker-v3's model card loads JinaForRanking through AutoModel
    # with trust_remote_code and scores with its listwise ``rerank()``; it
    # has no yes/no head for Qwen3-Reranker-style scoring.
    import asyncio

    import transformers

    from ..rerank_family import BUILTIN_RERANK_MODELS
    from ..sentence_transformers.core import SentenceTransformerRerankModel

    scores = {"coffee prices": 0.05, "green tea catechins": 0.30, "tea and brain": 0.19}

    class NativeJinaRanking:
        def __init__(self):
            self.calls = []

        def eval(self):
            return self

        def rerank(self, query, documents):
            self.calls.append((query, list(documents)))
            ranked = sorted(range(len(documents)), key=lambda i: -scores[documents[i]])
            return [
                {"index": i, "relevance_score": scores[documents[i]]} for i in ranked
            ]

    native = NativeJinaRanking()
    auto_model_calls = []

    def auto_model(path, **kwargs):
        auto_model_calls.append(kwargs)
        return native

    def causal_lm(*args, **kwargs):
        raise AssertionError("jina-reranker-v3 must not load as a causal LM")

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", auto_model)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", causal_lm)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: object()
    )

    family = BUILTIN_RERANK_MODELS["jina-reranker-v3"][0].copy(deep=True)
    model = SentenceTransformerRerankModel("uid", "/model", family, "none")
    model.load()
    documents = list(scores)
    try:
        result = await model.rerank(documents, "green tea", 2, None, True, False)
    finally:
        model._process_batch_task.cancel()
        await asyncio.gather(model._process_batch_task, return_exceptions=True)

    assert auto_model_calls[0]["trust_remote_code"] is True
    assert native.calls == [("green tea", documents)]
    assert [r["index"] for r in result["results"]] == [1, 2]
    assert [r["relevance_score"] for r in result["results"]] == [0.30, 0.19]
    assert result["results"][0]["document"] == {"text": "green tea catechins"}


async def test_jina_reranker_v3_return_len_counts_each_request(monkeypatch):
    # rerank() runs one forward per block of documents; each batched request
    # must report the non-padding tokens of its own forwards (#5821).
    import asyncio

    import torch
    import transformers

    from ..rerank_family import BUILTIN_RERANK_MODELS
    from ..sentence_transformers.core import SentenceTransformerRerankModel

    class NativeJinaRanking:
        def __init__(self):
            self.queries = []

        def eval(self):
            return self

        def forward(self, input_ids=None, attention_mask=None):
            return None

        def rerank(self, query, documents):
            self.queries.append(query)
            # Two blocks per request, each left-padded by two tokens.
            for block in (documents[:1], documents[1:]):
                length = len(query) + sum(len(d) for d in block)
                mask = torch.ones((1, length + 2), dtype=torch.long)
                mask[0, :2] = 0
                self.forward(input_ids=mask, attention_mask=mask)
            return [{"index": i, "relevance_score": 0.5} for i in range(len(documents))]

    native = NativeJinaRanking()
    monkeypatch.setattr(
        transformers.AutoModel, "from_pretrained", lambda *a, **kw: native
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: object()
    )

    family = BUILTIN_RERANK_MODELS["jina-reranker-v3"][0].copy(deep=True)
    model = SentenceTransformerRerankModel("uid", "/model", family, "none")
    model.load()
    try:
        short, long = await asyncio.gather(
            model.rerank(["ab", "cde"], "q", None, None, False, True),
            model.rerank(
                ["abcdefgh", "ijklmnopq", "r"], "query", None, None, False, True
            ),
        )
    finally:
        model._process_batch_task.cancel()
        await asyncio.gather(model._process_batch_task, return_exceptions=True)

    # Both requests went through one batch: per-document counts sit on each
    # request's first document.
    assert sorted(model._token_tracking_data.input_tokens) == [0, 0, 0, 7, 28]
    assert sorted(native.queries) == ["q", "query"]
    # forward() is restored after each request.
    assert "forward" not in vars(native)
    assert short["meta"]["tokens"] == {"input_tokens": 7, "output_tokens": 7}
    assert long["meta"]["tokens"] == {"input_tokens": 28, "output_tokens": 28}


def test_jina_reranker_v3_loads_tied_config_with_identity_lm_head(
    tmp_path, monkeypatch
):
    # The checkpoint config enables tie_word_embeddings while JinaForRanking
    # replaces lm_head with nn.Identity() and ships no lm_head weight.
    import transformers
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3Model

    from ..rerank_family import BUILTIN_RERANK_MODELS
    from ..sentence_transformers.core import SentenceTransformerRerankModel

    config = dict(
        model_type="qwen3",
        architectures=["JinaForRanking"],
        auto_map={"AutoModel": "modeling.JinaForRanking"},
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        tie_word_embeddings=True,
        torch_dtype="float32",
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "modeling.py").write_text(
        "from torch import nn\n"
        "from transformers.models.qwen3 import modeling_qwen3\n\n\n"
        "class JinaForRanking(modeling_qwen3.Qwen3ForCausalLM):\n"
        "    def __init__(self, config):\n"
        "        super().__init__(config)\n"
        "        self.lm_head = nn.Identity()\n"
        "        self.post_init()\n"
    )
    untied = {k: v for k, v in config.items() if k not in ("auto_map", "architectures")}
    untied["tie_word_embeddings"] = False
    weights = Qwen3Model(Qwen3Config(**untied)).state_dict()
    save_file(
        {"model." + k: v.contiguous() for k, v in weights.items()},
        str(tmp_path / "model.safetensors"),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: object()
    )

    family = BUILTIN_RERANK_MODELS["jina-reranker-v3"][0].copy(deep=True)
    model = SentenceTransformerRerankModel(
        "uid", str(tmp_path), family, "none", device="cpu"
    )
    model.load()

    assert type(model._model).__name__ == "JinaForRanking"
    assert type(model._model.lm_head).__name__ == "Identity"
    assert model._model.config.tie_word_embeddings is False


@pytest.mark.parametrize("device, device_map", [("cpu", "cpu"), (None, "auto")])
@pytest.mark.parametrize(
    "model_name, loader",
    [
        ("Qwen3-Reranker-0.6B", "AutoModelForCausalLM"),
        ("jina-reranker-v3", "AutoModel"),
    ],
)
def test_reranker_loads_on_requested_device(
    monkeypatch, model_name, loader, device, device_map
):
    import transformers

    from ..rerank_family import match_rerank
    from ..sentence_transformers import core

    load_model = Mock()
    monkeypatch.setattr(core, "is_flash_attn_available", lambda: True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", Mock())
    monkeypatch.setattr(getattr(transformers, loader), "from_pretrained", load_model)
    model = core.SentenceTransformerRerankModel(
        "mock", "/unused", match_rerank(model_name), "none", device=device
    )
    model.load()

    options = load_model.call_args.kwargs
    assert options["device_map"] == device_map
    assert ("attn_implementation" in options) == (device != "cpu")


@pytest.mark.parametrize("model_name", ["bge-reranker-v2-m3", "bge-reranker-base"])
@pytest.mark.parametrize(
    "model_engine",
    [
        "sentence_transformers",
        pytest.param(
            "vllm",
            marks=pytest.mark.skipif(
                sys.platform != "linux", reason="vLLM requires Linux"
            ),
        ),
    ],
)
@pytest.mark.platform_slow
def test_restful_api(model_name, model_engine, request):
    if model_name == "bge-reranker-base" and model_engine == "vllm":
        pytest.skip("bge-reranker-base exceeds the max_model_len( 560 > 512 ) of vllm")
    if model_engine == "vllm":
        pytest.importorskip("vllm", reason="vllm is not installed")

    # Skip network-intensive tests on CI to avoid timeout issues
    if os.environ.get("CI") and model_engine == "sentence_transformers":
        pytest.skip("Skip network-intensive rerank test on CI to avoid timeout")
    endpoint, _ = request.getfixturevalue("setup")
    client = Client(endpoint)

    model_uid = client.launch_model(
        model_name=model_name,
        model_type="rerank",
        model_engine=model_engine,
    )
    assert len(client.list_models()) == 1
    model = client.get_model(model_uid)
    # We want to compute the similarity between the query sentence
    query = "A man is eating pasta."

    # With all sentences in the corpus
    corpus = [
        "A man is eating food.",
        "A man is eating a piece of bread.",
        "The girl is carrying a baby.",
        "A man is riding a horse.",
        "A woman is playing violin.",
        "Two men pushed carts through the woods.",
        "A man is riding a white horse on an enclosed ground.",
        "A monkey is playing drums.",
        "A cheetah is running behind its prey.",
    ]

    scores = model.rerank(corpus, query, return_documents=True)
    assert scores["results"][0]["index"] == 0
    assert scores["results"][0]["document"]["text"] == corpus[0]

    scores = model.rerank(corpus, query, top_n=3, return_documents=True)
    assert len(scores["results"]) == 3
    assert scores["results"][0]["index"] == 0
    assert scores["results"][0]["document"]["text"] == corpus[0]

    scores = model.rerank(corpus, query, return_len=True)
    assert (
        scores["meta"]["tokens"]["input_tokens"]
        == scores["meta"]["tokens"]["output_tokens"]
    )

    scores = model.rerank(corpus, query)
    assert scores["meta"]["tokens"] is None

    # testing long input
    corpus2 = corpus.copy()
    corpus2[-1] = corpus2[-1] * 50
    scores = model.rerank(corpus2, query, top_n=3, return_documents=True)
    assert len(scores["results"]) == 3
    assert scores["results"][0]["index"] == 0
    assert scores["results"][0]["document"]["text"] == corpus2[0]

    kwargs = {
        "invalid": "invalid",
    }
    with pytest.raises(RuntimeError):
        model.rerank(corpus, query, **kwargs)


def test_from_local_uri():
    from ..cache_manager import RerankCacheManager
    from ..core import TransformersRerankSpecV1
    from ..custom import CustomRerankModelFamilyV2

    tmp_dir = tempfile.mkdtemp()

    model_family = CustomRerankModelFamilyV2(
        model_name="custom_test_rerank_a",
        max_tokens=2048,
        language=["zh"],
        model_specs=[
            TransformersRerankSpecV1(
                model_format="pytorch",
                model_id="test/custom_test_a",
                model_uri=os.path.abspath(tmp_dir),
                quantization="none",
            )
        ],
    )

    cache_dir = RerankCacheManager(model_family=model_family).cache()
    assert os.path.exists(cache_dir)
    assert os.path.islink(cache_dir)
    os.remove(cache_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_register_custom_rerank():
    from ....constants import XINFERENCE_CACHE_DIR
    from ..cache_manager import RerankCacheManager
    from ..core import TransformersRerankSpecV1
    from ..custom import CustomRerankModelFamilyV2, register_rerank, unregister_rerank

    tmp_dir = tempfile.mkdtemp()

    # correct
    model_family = CustomRerankModelFamilyV2(
        model_name="custom_test_rerank_b",
        max_tokens=2048,
        language=["zh"],
        model_specs=[
            TransformersRerankSpecV1(
                model_format="pytorch",
                model_id="test/custom_test_b",
                model_uri=os.path.abspath(tmp_dir),
                quantization="none",
            )
        ],
    )

    register_rerank(model_family, False)
    RerankCacheManager(model_family=model_family).cache()
    model_cache_path = os.path.join(
        XINFERENCE_CACHE_DIR, "v2/" + model_family.model_name + "-pytorch-none"
    )
    assert os.path.exists(model_cache_path)
    assert os.path.islink(model_cache_path)
    os.remove(model_cache_path)

    # Invalid path
    model_family = CustomRerankModelFamilyV2(
        model_name="custom_test_rerank_c",
        max_tokens=2048,
        language=["zh"],
        model_specs=[
            TransformersRerankSpecV1(
                model_format="pytorch",
                model_id="test/custom_test_b",
                model_uri="file:///sssad/faf",
                quantization="none",
            )
        ],
    )
    with pytest.raises(ValueError):
        register_rerank(model_family, False)

    # name conflict
    model_family = CustomRerankModelFamilyV2(
        model_name="custom_test_rerank_c",
        max_tokens=2048,
        language=["zh"],
        model_specs=[
            TransformersRerankSpecV1(
                model_format="pytorch",
                model_id="test/custom_test_b",
                model_uri=os.path.abspath(tmp_dir),
                quantization="none",
            )
        ],
    )
    register_rerank(model_family, False)
    with pytest.raises(ValueError):
        register_rerank(model_family, False)

    # unregister
    unregister_rerank("custom_test_rerank_b")
    unregister_rerank("custom_test_rerank_c")
    with pytest.raises(ValueError):
        unregister_rerank("custom_test_rerank_d")

    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.mark.parametrize(
    "tokenizer_name,expected",
    [
        ("LlamaTokenizer", "LLM-based layerwise"),
        ("LlamaTokenizerFast", "LLM-based layerwise"),
        ("GemmaTokenizer", "LLM-based"),
        ("GemmaTokenizerFast", "LLM-based"),
        ("XLMRobertaTokenizer", "normal"),
        ("XLMRobertaTokenizerFast", "normal"),
        ("TokenizersBackend", "normal"),
        ("UnknownTokenizer", "normal"),
    ],
)
def test_auto_detect_tokenizer_types(monkeypatch, tokenizer_name, expected):
    from ..core import RerankModel

    tokenizer = type(tokenizer_name, (), {})()
    monkeypatch.setattr(RerankModel, "_get_tokenizer", lambda path: tokenizer)
    assert RerankModel._auto_detect_type("unused") == expected


@pytest.mark.parametrize(
    "model",
    load_model_catalog(os.path.join(os.path.dirname(__file__), "../models")),
    ids=lambda model: model["model_name"],
)
def test_auto_detect_type(model):
    from ..core import RerankModel
    from ..nemotron import NEMOTRON_RERANK_MODELS

    if model["model_name"] == "minicpm-reranker":
        pytest.skip("MiniCPM reranker type auto-detection is not supported yet")
    if model["model_name"] in NEMOTRON_RERANK_MODELS:
        from transformers import __version__ as transformers_version

        # The shared CI stack uses Transformers 4 for FlagEmbedding. Exercise
        # this tokenizer in the model's Transformers 5.20 environment instead.
        if Version(transformers_version) < Version("5.20.0"):
            pytest.skip(
                "Nemotron tokenizer requires its Transformers 5.20 model environment"
            )
    try:
        assert model["type"] == RerankModel._auto_detect_type(
            model["model_specs"][0]["model_src"]["huggingface"]["model_id"]
        )
    except EnvironmentError:
        pytest.skip("Tokenizer repository is gated or unavailable")


@pytest.mark.parametrize(
    ("model_name", "model_revision"),
    [
        (
            "Qwen3-Reranker-0.6B",
            "eb9ad47d4e53c2a6abd6158b505f1539d1c5650c",
        ),
        ("Qwen3-Reranker-4B", "1b452c803342e73ac3644551b727dfd51a09fd5b"),
        ("Qwen3-Reranker-8B", "646e3a1fc04936cab940ad02e18ee6b14af46263"),
    ],
)
@pytest.mark.parametrize(
    ("quantization", "separator"),
    [("Q4_K_M", "-"), ("Q8_0", ".")],
)
def test_qwen3_reranker_gguf_uses_llama_cpp_compatible_models(
    model_name, model_revision, quantization, separator
):
    from .. import register_builtin_model
    from ..rerank_family import match_rerank

    register_builtin_model()
    family = match_rerank(
        model_name,
        model_format="ggufv2",
        quantization=quantization,
        download_hub="modelscope",
    )
    spec = family.model_specs[0]

    assert spec.model_hub == "huggingface"
    assert spec.model_id == f"Voodisss/{model_name}-GGUF-llama_cpp"
    assert spec.model_revision == model_revision
    assert spec.model_file_name_template == (
        f"{model_name}{separator}{quantization}.gguf"
    )


def test_register_builtin_model_is_idempotent():
    # Worker.update_model_type() calls register_builtin_model() again on
    # every runtime hub-refresh, on the same already-imported process. It
    # must leave the engine registry as if it had only run once.
    from .. import register_builtin_model
    from ..rerank_family import BUILTIN_RERANK_MODELS, RERANK_ENGINES, SUPPORTED_ENGINES

    register_builtin_model()
    model_name = next(iter(RERANK_ENGINES))
    baseline_classes = {
        engine: list(classes) for engine, classes in SUPPORTED_ENGINES.items()
    }
    baseline_engine_entries = sum(
        len(specs) for specs in RERANK_ENGINES[model_name].values()
    )
    baseline_model_table = sum(len(specs) for specs in BUILTIN_RERANK_MODELS.values())

    for _ in range(3):
        register_builtin_model()

    assert {
        engine: list(classes) for engine, classes in SUPPORTED_ENGINES.items()
    } == baseline_classes
    assert (
        sum(len(specs) for specs in RERANK_ENGINES[model_name].values())
        == baseline_engine_entries
    )
    # BUILTIN_RERANK_MODELS itself must not grow either: load_model_family_from_json
    # unconditionally appended a fresh spec per model name on every refresh, independent
    # of the engine-class and engine-entry guards above.
    assert (
        sum(len(specs) for specs in BUILTIN_RERANK_MODELS.values())
        == baseline_model_table
    )


def test_register_builtin_model_downloaded_catalog_merge_is_idempotent(
    tmp_path, monkeypatch
):
    # Worker.update_model_type() re-parses a downloaded catalog file and
    # merges it into the built-in table on every refresh. A downloaded entry
    # that is value-identical to the built-in one (same content, same
    # updated_at) must not keep padding the family list on repeat refreshes.
    import xinference.model.rerank as rerank_module

    from .... import constants
    from .. import register_builtin_model
    from ..rerank_family import BUILTIN_RERANK_MODELS

    # Patch both: rerank/__init__.py binds this at import time (unlike
    # embedding's per-call import), and utils.py's loader re-imports it
    # from constants.py fresh, so either one alone still hits the real dir.
    monkeypatch.setattr(rerank_module, "XINFERENCE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path))

    spec_path = os.path.join(os.path.dirname(__file__), "..", "models")
    raw_entry = load_model_catalog(spec_path)[0]
    model_name = raw_entry["model_name"]

    register_builtin_model()

    builtin_dir = os.path.join(str(tmp_path), "v2", "builtin", "rerank")
    os.makedirs(builtin_dir, exist_ok=True)
    catalog_path = os.path.join(builtin_dir, "rerank_models.json")
    with open(catalog_path, "w") as f:
        json.dump([raw_entry], f)

    register_builtin_model()
    baseline_count = len(BUILTIN_RERANK_MODELS[model_name])

    for _ in range(3):
        register_builtin_model()

    assert len(BUILTIN_RERANK_MODELS[model_name]) == baseline_count
    # the vetted built-in entry must still be present, not shadowed out
    # by the freshly re-parsed downloaded duplicate.
    assert any(f.is_builtin for f in BUILTIN_RERANK_MODELS[model_name])


def test_register_builtin_model_preserves_equal_timestamp_family_engines(
    tmp_path, monkeypatch
):
    import xinference.model.rerank as rerank_module

    from .... import constants
    from .. import register_builtin_model
    from ..rerank_family import BUILTIN_RERANK_MODELS, RERANK_ENGINES

    monkeypatch.setattr(rerank_module, "XINFERENCE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_ENABLE_VIRTUAL_ENV", True)

    spec_path = os.path.join(os.path.dirname(__file__), "..", "models")
    downloaded_entry = next(
        entry
        for entry in load_model_catalog(spec_path)
        if entry["model_name"] == "bge-reranker-v2-m3"
    )
    downloaded_entry["model_specs"] = [downloaded_entry["model_specs"][1]]

    builtin_dir = os.path.join(str(tmp_path), "v2", "builtin", "rerank")
    os.makedirs(builtin_dir, exist_ok=True)
    catalog_path = os.path.join(builtin_dir, "rerank_models.json")
    with open(catalog_path, "w") as f:
        json.dump([downloaded_entry], f)

    register_builtin_model()
    assert len(BUILTIN_RERANK_MODELS["bge-reranker-v2-m3"]) == 2
    engine_formats = {
        param["model_format"]
        for params in RERANK_ENGINES["bge-reranker-v2-m3"].values()
        for param in params
    }
    assert {"pytorch", "ggufv2"}.issubset(engine_formats)
    baseline_engines = {
        engine: list(params)
        for engine, params in RERANK_ENGINES["bge-reranker-v2-m3"].items()
    }
    register_builtin_model()
    assert RERANK_ENGINES["bge-reranker-v2-m3"] == baseline_engines


def test_register_builtin_model_prunes_stale_derived_entries_on_catalog_removal(
    tmp_path, monkeypatch
):
    # A downloaded-only model still in RERANK_ENGINES/RERANK_MODEL_DESCRIPTIONS
    # after it drops out of a later catalog refresh keeps advertising a launch
    # config and a description, even though BUILTIN_RERANK_MODELS (the table
    # both derive from) no longer has it.
    import xinference.model.rerank as rerank_module

    from .... import constants
    from .. import register_builtin_model
    from ..core import RERANK_MODEL_DESCRIPTIONS
    from ..rerank_family import BUILTIN_RERANK_MODELS, RERANK_ENGINES

    monkeypatch.setattr(rerank_module, "XINFERENCE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path))

    spec_path = os.path.join(os.path.dirname(__file__), "..", "models")
    raw_entry = load_model_catalog(spec_path)[0]
    downloaded_only = dict(raw_entry)
    downloaded_only["model_name"] = "downloaded-only-catalog-removal-test"

    builtin_dir = os.path.join(str(tmp_path), "v2", "builtin", "rerank")
    os.makedirs(builtin_dir, exist_ok=True)
    catalog_path = os.path.join(builtin_dir, "rerank_models.json")
    with open(catalog_path, "w") as f:
        json.dump([downloaded_only], f)

    register_builtin_model()
    assert "downloaded-only-catalog-removal-test" in BUILTIN_RERANK_MODELS
    assert "downloaded-only-catalog-removal-test" in RERANK_ENGINES
    assert "downloaded-only-catalog-removal-test" in RERANK_MODEL_DESCRIPTIONS

    # A later refresh's catalog no longer lists the model (removed upstream).
    with open(catalog_path, "w") as f:
        json.dump([], f)

    register_builtin_model()
    assert "downloaded-only-catalog-removal-test" not in BUILTIN_RERANK_MODELS
    assert "downloaded-only-catalog-removal-test" not in RERANK_ENGINES
    assert "downloaded-only-catalog-removal-test" not in RERANK_MODEL_DESCRIPTIONS
