# CI: linux
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from xinference.model.llm.context_length import (
    CONTEXT_LENGTH_EXCEEDED_DETAIL,
    ContextLengthExceeded,
)
from xinference.model.llm.decision import (
    DecisionRequest,
    DecisionScoringError,
    run_decision,
)


@pytest.mark.parametrize(
    "chat_template", [None, "", " \n", "registered-model-template"]
)
@pytest.mark.parametrize(
    "scores", [(-3, -2), (float("-inf"), float("-inf")), (-3, float("nan"))]
)
def test_decision_uses_first_token_logprobs(chat_template, scores):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            assert kwargs["chat_template"] == (
                chat_template if chat_template and chat_template.strip() else None
            )
            return "prompt"

        def encode(self, text, **kwargs):
            return [1] if text == "prompt" else [1, ord(text[-1])]

    async def generate(prompt, label_ids):
        assert prompt == {"prompt_token_ids": [1], "cache_salt": "test"}
        a, b = label_ids
        assert (a, b) == (ord("A"), ord("B"))
        output = SimpleNamespace(
            logprobs=[
                {
                    a: SimpleNamespace(logprob=scores[0]),
                    b: SimpleNamespace(logprob=scores[1]),
                }
            ],
            token_ids=[99],
        )
        yield SimpleNamespace(outputs=[output])

    request = DecisionRequest(
        model="qwen",
        state="",
        cache_salt="test",
        questions={
            "team": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"billing": None, "shipping": None},
            }
        },
    )
    operation = run_decision(
        request, Tokenizer(), "decision-test", generate, chat_template=chat_template
    )
    if scores != (-3, -2):
        with pytest.raises(
            DecisionScoringError, match="no usable decision probabilities"
        ):
            asyncio.run(operation)
        return
    result = asyncio.run(operation)
    answer = result["answers"]["team"]
    assert answer["choice"] == "shipping"
    assert sum(answer["probabilities"].values()) == pytest.approx(1)
    assert answer["confidence"] == answer["probabilities"]["shipping"]
    assert not result["diagnostics"]["team"]["argmax_is_label"]
    assert result["usage"] == {"input_tokens": 1, "output_tokens": 1}


@pytest.mark.parametrize("logprobs", (None, [], [None], [{}]))
def test_decision_rejects_missing_logprobs(logprobs):
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "prompt"

        def encode(self, text, **kwargs):
            return {"prompt": [1], "promptyes": [1, 2], "promptno": [1, 3]}[text]

    async def generate(prompt, label_ids):
        yield SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=[2], logprobs=logprobs)]
        )

    request = DecisionRequest(
        model="qwen",
        state="",
        questions={"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    )
    with pytest.raises(DecisionScoringError, match="probabilities"):
        asyncio.run(run_decision(request, Tokenizer(), "decision-test", generate))


def test_decision_checks_context_before_encoding_labels():
    event_loop_thread = threading.get_ident()
    encoded = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert threading.get_ident() != event_loop_thread
            return "prompt"

        def encode(self, text, **kwargs):
            assert threading.get_ident() != event_loop_thread
            encoded.append(text)
            return [1, 2]

    def generate(prompt, label_ids):
        pytest.fail("Overlong prompt must not reach the engine")

    request = DecisionRequest(
        model="qwen",
        state="",
        questions={"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    )
    with pytest.raises(ContextLengthExceeded) as error:
        asyncio.run(
            run_decision(
                request, Tokenizer(), "decision-test", generate, context_length=2
            )
        )
    assert (error.value.input_tokens, error.value.max_model_len) == (2, 2)
    assert encoded == ["prompt"]


@pytest.mark.parametrize("autoscaled", [False, True])
def test_decision_cancellation_stops_remaining_label_encodes(monkeypatch, autoscaled):
    from xinference.core.model import ModelActor
    from xinference.model.llm import decision

    async def exercise():
        loop = asyncio.get_running_loop()
        first_label_started = asyncio.Event()
        worker_finished = asyncio.Event()
        release_first_label = threading.Event()
        encoded = []
        original_encode = decision._encode_decision_prompt

        def observe_worker(*args):
            try:
                return original_encode(*args)
            finally:
                loop.call_soon_threadsafe(worker_finished.set)

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def encode(self, text, **kwargs):
                encoded.append(text)
                if text == "prompt":
                    return [1]
                if text == "promptyes":
                    loop.call_soon_threadsafe(first_label_started.set)
                    assert release_first_label.wait(timeout=3)
                return [1, 2]

        def generate(prompt, label_ids):
            pytest.fail("Cancelled request must not reach the engine")

        monkeypatch.setattr(decision, "_encode_decision_prompt", observe_worker)
        request = DecisionRequest(
            model="qwen",
            state="",
            questions={"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        )
        args = (request, Tokenizer(), "decision-test", generate)
        if autoscaled:
            actor = SimpleNamespace(
                _replica_concurrency=1,
                _lock=None,
                _model=SimpleNamespace(),
                _has_redistributable_batch=lambda: False,
            )
            operation = ModelActor._call_wrapper_inner(
                actor, "json", run_decision, *args, _cancel_async_on_abort=True
            )
        else:
            operation = run_decision(*args)
        task = asyncio.create_task(operation)
        try:
            await asyncio.wait_for(first_label_started.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release_first_label.set()
        await asyncio.wait_for(worker_finished.wait(), timeout=2)
        assert encoded == ["prompt", "promptyes"]

    asyncio.run(exercise())


def test_systemone_http_route(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from xinference import extensions
    from xinference.api import restful_api
    from xinference.api.routers import llm

    internal_ids = []
    model_error = None

    async def decision(payload, request_id):
        if model_error is not None:
            raise model_error
        assert request_id.startswith("decision-")
        assert request_id != "decision-test"
        assert "request_id" not in payload
        internal_ids.append(request_id)
        return json.dumps(
            {"model": payload["model"], "salt": payload["cache_salt"]}
        ).encode()

    async def require_model(supervisor, model, report_error):
        assert model == "loaded-qwen"
        return SimpleNamespace(decision=decision)

    monkeypatch.setattr(restful_api, "require_model", require_model)
    monkeypatch.setattr(restful_api, "XINFERENCE_REQUIRE_CACHE_SALT", True)
    monkeypatch.setattr(extensions, "resolve_cache_salt", lambda request: None)
    api = object.__new__(restful_api.RESTfulAPI)
    api._router = FastAPI()
    api._auth_service = None
    api.is_authenticated = lambda: False
    api._set_trace_model = lambda *args: None
    api._set_trace_model_type = lambda *args: None
    api._check_model_access = lambda *args: None
    from unittest.mock import AsyncMock

    api.describe_model = AsyncMock(
        return_value=restful_api.JSONResponse({"model_type": "LLM"})
    )
    llm.register_routes(api)

    with TestClient(api._router) as client:
        request = {"model": "loaded-qwen", "state": "", "questions": {}}
        assert client.post("/v1/systemone", json=request).status_code == 400
        request["questions"] = {
            "urgent": {"type": "noul", "instructions": "Is it urgent?"}
        }
        assert client.post("/v1/systemone", json=request).status_code == 400
        monkeypatch.setattr(
            extensions,
            "resolve_cache_salt",
            lambda request: SimpleNamespace(value="server-salt"),
        )
        request["cache_salt"] = "client-salt"
        invalid = client.post(
            "/v1/systemone", json={**request, "request_id": "decision-test"}
        )
        assert invalid.status_code == 400
        assert "request_id" in invalid.json()["detail"]
        response = client.post("/v1/systemone", json=request)
        assert response.status_code == 200
        assert response.json() == {"model": "loaded-qwen", "salt": "server-salt"}
        assert client.post("/v1/systemone", json=request).status_code == 200
        assert len(set(internal_ids)) == 2

        model_error = ContextLengthExceeded("internal vLLM context failure")
        response = client.post("/v1/systemone", json=request)
        assert response.status_code == 400
        assert response.json() == {"detail": CONTEXT_LENGTH_EXCEEDED_DETAIL}

        model_error = DecisionScoringError("internal model diagnostic")
        response = client.post("/v1/systemone", json=request)
        assert response.status_code == 500
        assert response.json() == {
            "detail": "Model returned no usable decision probabilities"
        }


def test_systemone_disconnect_aborts_the_decision_request(monkeypatch):
    from starlette.requests import Request

    from xinference.api import restful_api

    async def exercise():
        started = asyncio.Event()
        stopped = asyncio.Event()
        aborted = []
        admitted = []
        body = json.dumps(
            {
                "model": "loaded-qwen",
                "state": "",
                "questions": {
                    "urgent": {"type": "noul", "instructions": "Is it urgent?"}
                },
            }
        ).encode()

        async def receive():
            if not started.is_set():
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        class Model:
            async def decision(self, payload, request_id):
                admitted.append(request_id)
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    stopped.set()

            async def abort_request(self, request_id, **kwargs):
                aborted.append(request_id)

        async def require_model(*args):
            return Model()

        monkeypatch.setattr(restful_api, "require_model", require_model)
        api = object.__new__(restful_api.RESTfulAPI)
        api._set_trace_model = lambda *args: None
        api._set_trace_model_type = lambda *args: None
        api._check_model_access = lambda *args: None
        api._apply_cache_salt = lambda *args: None
        from unittest.mock import AsyncMock

        api.describe_model = AsyncMock(
            return_value=restful_api.JSONResponse({"model_type": "LLM"})
        )
        request = Request(
            {"type": "http", "method": "POST", "path": "/v1/systemone"}, receive
        )
        response = await asyncio.wait_for(api.create_systemone(request), timeout=2)
        assert response.status_code == 499
        assert aborted == admitted
        assert len(aborted) == 1
        assert aborted[0].startswith("decision-")
        assert stopped.is_set()

    asyncio.run(exercise())


@pytest.mark.parametrize("engine_supports_decision", [False, True])
def test_worker_publishes_decision_only_after_actor_is_ready(engine_supports_decision):
    from unittest.mock import AsyncMock

    from xinference.core.model import ModelActor
    from xinference.core.worker import WorkerActor

    async def exercise():
        loading = asyncio.Event()
        ready = asyncio.Event()

        async def finish_loading():
            loading.set()
            await ready.wait()

        def supports_decision():
            assert actor._model_state == "ready"
            return engine_supports_decision

        actor = SimpleNamespace(
            _model_state="loading",
            _model=SimpleNamespace(supports_decision=supports_decision),
            _start_realtime_runtime=finish_loading,
        )
        actor._require_ready = lambda: ModelActor._require_ready(actor)
        actor.supports_decision = lambda: ModelActor.supports_decision(actor)
        ref = SimpleNamespace(wait_for_load=lambda: ModelActor.wait_for_load(actor))
        description = {"model_type": "LLM", "model_ability": ["chat"]}
        guard = SimpleNamespace(update_instance_info=AsyncMock())
        worker = SimpleNamespace(
            _model_uid_to_model={"gemma-4": ref},
            _model_uid_to_model_spec={"gemma-4": description},
            _status_guard_ref=guard,
            _update_model_state=AsyncMock(),
        )

        task = asyncio.create_task(WorkerActor.wait_for_load(worker, "gemma-4"))
        try:
            await asyncio.wait_for(loading.wait(), timeout=2)
            assert description["model_ability"] == ["chat"]
            guard.update_instance_info.assert_not_awaited()
        finally:
            ready.set()
        await asyncio.wait_for(task, timeout=2)
        worker._update_model_state.assert_awaited_once_with("gemma-4", "ready")
        if engine_supports_decision:
            assert description["model_ability"] == ["chat", "decision"]
            guard.update_instance_info.assert_awaited_once_with(
                "gemma-4", {"model_ability": ["chat", "decision"]}
            )
        else:
            assert description["model_ability"] == ["chat"]
            guard.update_instance_info.assert_not_awaited()

    asyncio.run(exercise())


@pytest.mark.asyncio
async def test_systemone_returns_501_for_pd_actor_reference(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    import xoscar as xo
    from starlette.requests import Request

    from xinference.api import restful_api
    from xinference.core.pd_model import PDModelActor
    from xinference.core.supervisor import SupervisorActor
    from xinference.core.utils import build_replica_model_uid

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            PDModelActor, "qwen-pd", address=pool.external_address
        )
        physical_abilities = ["chat", "decision"]
        worker = SimpleNamespace(
            describe_model=AsyncMock(
                return_value={"model_type": "LLM", "model_ability": physical_abilities}
            )
        )
        supervisor = SimpleNamespace(
            _pd_model_mapping={"qwen-pd": ref},
            _model_uid_to_replica_info={
                "qwen-pd": SimpleNamespace(active_replica_ids=[0], replica=1)
            },
            _replica_model_uid_to_worker={
                build_replica_model_uid("qwen-pd", 0): worker
            },
        )
        description = await SupervisorActor.describe_model(supervisor, "qwen-pd")
        assert description["model_ability"] == ["chat"]
        assert physical_abilities == ["chat", "decision"]

        monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=ref))
        api = object.__new__(restful_api.RESTfulAPI)
        api._set_trace_model_type = Mock()
        api._check_model_access = Mock()
        api._apply_cache_salt = Mock()

        async def receive():
            await asyncio.Future()

        request = Request({"type": "http"}, receive=receive)
        with pytest.raises(restful_api.HTTPException) as error:
            await api._create_llm_systemone(
                request,
                "qwen-pd",
                {
                    "model": "qwen-pd",
                    "state": "",
                    "questions": {
                        "urgent": {"type": "noul", "instructions": "Is it urgent?"}
                    },
                },
            )
        assert error.value.status_code == 501
        assert "prefill/decode" in error.value.detail
