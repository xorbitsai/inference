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
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from .....core.exceptions import InvalidModelRequestError
from .... import vllm_load
from ....llm.context_length import ContextLengthExceeded
from ..core import VLLMEmbeddingModel


@pytest.fixture
def make_model(monkeypatch):
    vllm = ModuleType("vllm")
    vllm.__version__ = "0.19.0"
    vllm.PoolingParams = SimpleNamespace
    vllm.LLM = Mock()
    outputs = ModuleType("vllm.outputs")
    outputs.EmbeddingRequestOutput = SimpleNamespace(from_base=lambda output: output)
    engine_module = ModuleType("vllm.v1.engine.async_llm")
    engine = Mock()
    engine_module.AsyncLLM = SimpleNamespace(from_engine_args=Mock(return_value=engine))
    args_module = ModuleType("vllm.engine.arg_utils")
    args_module.AsyncEngineArgs = SimpleNamespace
    for name, module in {
        "vllm": vllm,
        "vllm.outputs": outputs,
        "vllm.v1.engine.async_llm": engine_module,
        "vllm.engine.arg_utils": args_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        "xinference.model.embedding.vllm.core.is_vacc_available", lambda: False
    )
    family = SimpleNamespace(model_name="bge-m3", model_specs=[None])

    def create(*, report_load=False):
        model = VLLMEmbeddingModel(
            "replica", "/model", family, batch_size=8, batch_interval=0.1
        )
        if report_load:
            model.enable_engine_load_reporting()
        model.load()
        model._clean_cache_if_needed = Mock(
            side_effect=AssertionError("native worker owns cache")
        )
        return model

    return create


@pytest.fixture
def model(make_model):
    return make_model()


def output(prompt):
    return SimpleNamespace(
        outputs=SimpleNamespace(embedding=[float(len(prompt))]),
        prompt_token_ids=list(range(len(prompt))),
    )


@pytest.mark.asyncio
async def test_native_requests_overlap_and_keep_caller_order_and_usage(model):
    started = []
    all_started = asyncio.Event()
    release = asyncio.Event()

    async def encode(prompt, params, request_id):
        started.append((prompt, params, request_id))
        if len(started) == 3:
            all_started.set()
        await release.wait()
        if prompt == "long":
            await asyncio.sleep(0)
        yield output(prompt)

    model._model.encode = encode
    first = asyncio.create_task(
        model.create_embedding(
            ["long", "a"], model_uid="public", dimensions=1, normalize_embedding=False
        )
    )
    second = asyncio.create_task(model.create_embedding("bb", model_uid="public"))
    try:
        await asyncio.wait_for(all_started.wait(), 1)
        assert model._process_batch_task is None
        release.set()
        one, two = await asyncio.gather(first, second)
    finally:
        for task in (first, second):
            task.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
    assert [x["embedding"] for x in one["data"]] == [[4.0], [1.0]]
    assert [x["index"] for x in one["data"]] == [0, 1]
    assert two["data"][0]["index"] == 0
    assert one["usage"]["prompt_tokens"] == 5
    assert two["usage"]["prompt_tokens"] == 2
    assert one["model"] == "public" and one["model_replica"] == "replica"
    assert len({x[2] for x in started}) == 3
    params = {prompt: params for prompt, params, _ in started}
    assert params["long"].dimensions == 1
    assert params["long"].use_activation is False
    assert params["bb"].use_activation is True
    assert all(p.task == "embed" for p in params.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_native_cancellation_and_failure_stop_sibling_inputs(model, fail):
    active = set()
    ready = asyncio.Event()
    cancelled = set()

    async def encode(prompt, params, request_id):
        active.add(prompt)
        if len(active) == 2:
            ready.set()
        try:
            await ready.wait()
            if fail and prompt == "bad":
                raise ValueError("invalid input")
            await asyncio.Event().wait()
            yield output(prompt)
        except asyncio.CancelledError:
            cancelled.add(prompt)
            raise
        finally:
            active.remove(prompt)

    model._model.encode = encode
    task = asyncio.create_task(model.create_embedding(["bad", "pending"]))
    await asyncio.wait_for(ready.wait(), 1)
    if not fail:
        task.cancel()
    with pytest.raises(ValueError if fail else asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not active
    assert "pending" in cancelled


@pytest.mark.asyncio
async def test_native_truncation_and_stop(model):
    model._truncate_sentences = Mock(return_value=["cut"])

    async def encode(prompt, params, request_id):
        assert prompt == "cut"
        yield output(prompt)

    model._model.encode = encode
    result = await model.create_embedding(["long input"], truncate_prompt_tokens=3)
    model._truncate_sentences.assert_called_once_with(["long input"], 3)
    assert result["usage"]["total_tokens"] == 3
    model.stop()
    model._model.shutdown.assert_called_once()


_RENDERER_CONTEXT_ERROR = (
    "This model's maximum context length is 32768 tokens. However, your prompt "
    "contains at least 32769 input tokens, which exceeds this limit even without "
    "any output tokens. Please reduce the length of the input prompt."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("unfinished", [False, True])
async def test_sync_context_rejection_in_shared_batch(make_model, unfinished):
    family = SimpleNamespace(model_name="bge-m3", model_specs=[None])
    model = VLLMEmbeddingModel("replica", "/model", family, batch_interval=0.05)
    engine_error = ValueError(_RENDERER_CONTEXT_ERROR)
    batches = []

    def embed(prompts, **kwargs):
        batches.append(prompts)
        if "overlong" in prompts:
            raise engine_error
        return [output(prompt) for prompt in prompts]

    model._model = SimpleNamespace(
        embed=embed,
        llm_engine=SimpleNamespace(has_unfinished_requests=lambda: unfinished),
    )
    try:
        invalid, valid = await asyncio.gather(
            model.create_embedding(["overlong", "ok"], model_uid="public"),
            model.create_embedding(["abc", "de"], model_uid="public"),
            return_exceptions=True,
        )
    finally:
        task = model._process_batch_task
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert sorted(batches[0]) == ["abc", "de", "ok", "overlong"]
    if unfinished:
        assert invalid is engine_error and valid is engine_error
        assert len(batches) == 1
    else:
        assert isinstance(invalid, ContextLengthExceeded)
        assert invalid.input_tokens == 32769 and invalid.max_model_len == 32768
        assert invalid.__context__ is None
        assert sorted(batches[1:]) == [["abc", "de"], ["overlong", "ok"]]
        assert valid["model"] == "public"
        assert [item["index"] for item in valid["data"]] == [0, 1]
        assert [item["embedding"] for item in valid["data"]] == [[3.0], [2.0]]
        assert valid["usage"]["prompt_tokens"] == 5


@pytest.fixture
def vllm_validation_error(monkeypatch):
    """A vLLM exception type importable only in the model process."""
    exceptions = ModuleType("vllm.exceptions")
    error_type = type(
        "VLLMValidationError", (ValueError,), {"__module__": "vllm.exceptions"}
    )
    exceptions.VLLMValidationError = error_type
    monkeypatch.setitem(sys.modules, "vllm.exceptions", exceptions)
    return error_type


async def _cross_actor_boundary_without_vllm(error: BaseException):
    """Serialize like a model actor, then decode where vLLM is not importable."""
    import xoscar.backends.message  # noqa: F401  (installs tblib chain pickling)
    from xoscar.serialization import deserialize, serialize

    serialized = serialize(error)
    if asyncio.iscoroutine(serialized):
        serialized = await serialized
    with patch.dict(sys.modules, {"vllm": None, "vllm.exceptions": None}):
        result = deserialize(*serialized)
        if asyncio.iscoroutine(result):
            result = await result
    return result


@pytest.mark.asyncio
async def test_native_overlong_input_raises_context_length_error(
    model, vllm_validation_error
):
    cancelled = set()
    pending_started = asyncio.Event()

    async def encode(prompt, params, request_id):
        if prompt == "overlong":
            await pending_started.wait()
            raise vllm_validation_error(_RENDERER_CONTEXT_ERROR)
        pending_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.add(prompt)
            raise
        yield output(prompt)

    model._model.encode = encode
    with pytest.raises(ContextLengthExceeded) as raised:
        await asyncio.wait_for(
            model.create_embedding(["overlong", "pending"], model_uid="public"), 1
        )

    error = raised.value
    assert (error.input_tokens, error.max_model_len) == (32769, 32768)
    assert error.diagnostic_code == "VLLM_PROMPT_LENGTH_REJECTED"
    assert "max_model_len=32768" in str(error)
    assert error.__cause__ is None and error.__context__ is None
    assert cancelled == {"pending"}

    # The raw engine error cannot be decoded where vLLM is not importable.
    with pytest.raises(ModuleNotFoundError):
        await _cross_actor_boundary_without_vllm(
            vllm_validation_error(_RENDERER_CONTEXT_ERROR)
        )
    crossed = await _cross_actor_boundary_without_vllm(error)
    assert isinstance(crossed, ContextLengthExceeded)
    assert (crossed.input_tokens, crossed.max_model_len) == (32769, 32768)


@pytest.mark.asyncio
async def test_native_other_engine_errors_are_not_normalized(
    model, vllm_validation_error
):
    engine_error = vllm_validation_error(
        "max_tokens=8192 cannot be greater than max_model_len=4096."
    )

    async def encode(prompt, params, request_id):
        raise engine_error
        yield  # pragma: no cover

    model._model.encode = encode
    with pytest.raises(vllm_validation_error) as raised:
        await model.create_embedding(["input"])
    assert raised.value is engine_error


def test_native_load_removes_xinference_batch_options(model):
    args = sys.modules[
        "vllm.v1.engine.async_llm"
    ].AsyncLLM.from_engine_args.call_args.args[0]
    assert args.model == "/model"
    assert args.runner == "pooling"
    assert not hasattr(args, "batch_size")
    assert not hasattr(args, "batch_interval")
    model.wait_for_load()
    sys.modules["vllm"].LLM.assert_not_called()


def test_older_vllm_keeps_existing_batch_path(model):
    sys.modules["vllm"].__version__ = "0.18.0"
    legacy = VLLMEmbeddingModel("legacy", "/model", model.model_family)
    legacy.load()
    assert not legacy._native_pooling
    assert legacy.create_embedding.__func__ != legacy._async_create_embedding.__func__
    sys.modules["vllm"].LLM.assert_called_once_with(model="/model", runner="pooling")


@pytest.mark.parametrize("engine_version, vacc", [("0.11.0", False), ("0.19.0", True)])
def test_vllm_without_v1_telemetry_rejects_autoscaling(
    make_model, monkeypatch, engine_version, vacc
):
    sys.modules["vllm"].__version__ = engine_version
    if vacc:
        monkeypatch.setitem(sys.modules, "vllm_vacc", ModuleType("vllm_vacc"))
        monkeypatch.setattr(
            "xinference.model.embedding.vllm.core.is_vacc_available", lambda: True
        )
    with pytest.raises(ValueError, match="autoscaling requires vLLM V1"):
        make_model(report_load=True)
    sys.modules["vllm"].LLM.assert_not_called()
    make_model()
    sys.modules["vllm"].LLM.assert_called_once()


@pytest.mark.asyncio
async def test_native_scheduler_load_exposes_waiting_below_http_limit(
    make_model, monkeypatch
):
    now = 10.0
    monkeypatch.setattr(vllm_load, "time", SimpleNamespace(monotonic=lambda: now))
    model = make_model(report_load=True)
    args = sys.modules["vllm.v1.engine.async_llm"].AsyncLLM.from_engine_args.call_args
    (factory,) = args.kwargs["stat_loggers"]
    metrics = factory(None, 0)
    started = asyncio.Event()

    async def encode(prompt, params, request_id):
        started.set()
        await asyncio.Event().wait()
        yield output(prompt)

    model._model.encode = encode
    task = asyncio.create_task(model.create_embedding("pending"))
    try:
        await asyncio.wait_for(started.wait(), 1)
        metrics.record(
            SimpleNamespace(
                num_waiting_reqs=3, num_running_reqs=1, num_skipped_waiting_reqs=2
            ),
            None,
        )
        assert model.get_engine_load() == (5, 0.0, 1)
        now += 2
        metrics.record(SimpleNamespace(num_waiting_reqs=1, num_running_reqs=2), None)
        assert model.get_engine_load() == (1, 2.0, 2)
        metrics.record(SimpleNamespace(num_waiting_reqs=0, num_running_reqs=2), None)
        assert model.get_engine_load() == (0, 0.0, 2)
        now += 2
        metrics.record(SimpleNamespace(num_waiting_reqs=2, num_running_reqs=1), None)
        assert model.get_engine_load() == (2, 0.0, 1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert model.get_engine_load() == (0, 0.0, 0)


@pytest.mark.parametrize(
    "engine_version, model_name, load_options",
    [
        ("0.18.0", "bge-m3", {}),
        (
            "0.19.0",
            "Qwen3-VL-Embedding-2B",
            {"hf_overrides": {"is_matryoshka": True}},
        ),
    ],
)
def test_sync_pooling_reports_scheduler_metrics_while_batch_runs(
    make_model, monkeypatch, engine_version, model_name, load_options
):
    vllm = sys.modules["vllm"]
    vllm.__version__ = engine_version
    family = SimpleNamespace(model_name=model_name, model_specs=[None])
    model = VLLMEmbeddingModel("replica", "/model", family)
    model.enable_engine_load_reporting()
    backend = vllm.LLM.return_value
    backend.llm_engine.vllm_config.scheduler_config.max_num_seqs = 2
    model.load()
    vllm.LLM.assert_called_once_with(
        model="/model", runner="pooling", disable_log_stats=False, **load_options
    )
    backend.get_metrics.return_value = []
    assert model.get_engine_load() is None

    def metrics(waiting=0, running=0):
        return [
            SimpleNamespace(name="vllm:num_requests_waiting", value=waiting),
            SimpleNamespace(name="vllm:num_requests_running", value=running),
        ]

    backend.get_metrics.return_value = metrics()
    assert model.get_engine_load() == (0, 0.0, 0)
    monotonic = 200.0
    monkeypatch.setattr("xinference.model.vllm_load.time.monotonic", lambda: monotonic)

    def embed(prompts, *, use_tqdm):
        nonlocal monotonic
        assert use_tqdm(prompts, desc="Adding requests") is prompts
        progress = use_tqdm(total=len(prompts))
        assert model.get_engine_load() == (6, 0.0, 0)
        monotonic += 0.5
        progress.update(4)
        assert model.get_engine_load() == (2, 0.5, 0)
        backend.get_metrics.return_value = metrics(waiting=3, running=1)
        assert model.get_engine_load() == (3, 0.5, 1)
        progress.update(4)
        backend.get_metrics.return_value = []
        assert model.get_engine_load() is None
        return []

    backend.embed.side_effect = embed
    assert model._embed_sync(["queued"] * 8) == []
    assert model.get_engine_load() == (0, 0.0, 0)


@pytest.mark.asyncio
async def test_native_accepts_normalize_embeddings_false(model):
    seen = []

    async def encode(prompt, params, request_id):
        seen.append(params)
        yield output(prompt)

    model._model.encode = encode
    await model.create_embedding("a", model_uid="public", normalize_embeddings=False)
    assert seen[0].use_activation is False


@pytest.mark.parametrize(
    "options, size, normalized",
    [
        ({}, 2048, True),
        ({"dimensions": 1024}, 1024, True),
        ({"dimensions": 64, "normalize_embeddings": False}, 64, False),
    ],
)
def test_qwen3_vl_honours_dimensions_and_normalization(
    make_model, monkeypatch, options, size, normalized
):
    utils = ModuleType("vllm.multimodal.utils")
    utils.fetch_image = Mock()
    monkeypatch.setitem(sys.modules, "vllm.multimodal", ModuleType("vllm.multimodal"))
    monkeypatch.setitem(sys.modules, "vllm.multimodal.utils", utils)
    llm = sys.modules["vllm"].LLM

    def embed(prompts, *, use_tqdm, pooling_params=None):
        # Like vLLM: no parameters means full size and normalized, and dimensions
        # are refused unless the model is known to support them.
        params = pooling_params or SimpleNamespace(dimensions=None, use_activation=True)
        if params.dimensions is not None:
            assert llm.call_args.kwargs["hf_overrides"]["is_matryoshka"]
        scale = 1.0 if params.use_activation else 3.0
        embedding = [scale] * (params.dimensions or 2048)
        outputs = SimpleNamespace(embedding=embedding)
        return [SimpleNamespace(outputs=outputs, prompt_token_ids=[0]) for _ in prompts]

    llm.return_value.embed.side_effect = embed
    family = SimpleNamespace(
        model_name="Qwen3-VL-Embedding-2B", model_specs=[None], dimensions=2048
    )
    model = VLLMEmbeddingModel("replica", "/model", family)
    model.load()
    (item,) = model._create_embedding("a cat", **options)["data"]
    assert len(item["embedding"]) == size
    assert item["embedding"][0] == (1.0 if normalized else 3.0)

    for invalid in (0, -1, 2049, True, "64"):
        with pytest.raises(InvalidModelRequestError, match="at most 2048"):
            model._create_embedding("a cat", dimensions=invalid)
