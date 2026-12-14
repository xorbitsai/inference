# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from xinference.api import restful_api
from xinference.core.exceptions import InvalidModelRequestError, RequestQueueFullError
from xinference.core.model import ModelActor
from xinference.core.replica_load import EngineLoad
from xinference.model.decision.core import create_decision_model_instance


def _model(tmp_path, name="d3-edge", engine="Transformers", **kwargs):
    return create_decision_model_instance(
        "service-0", name, engine, None, None, str(tmp_path), None, **kwargs
    )


def _payload(state):
    return {
        "model": "service",
        "state": state,
        "questions": {"q": {"type": "noul", "instructions": "Is it red?"}},
    }


async def _actor(model, **kwargs):
    actor = ModelActor("supervisor", "worker", model, "service-0", **kwargs)
    actor.record_metrics = AsyncMock()
    await actor.wait_for_load()
    return actor


async def _shutdown(model):
    task = model._process_batch_task
    if task is not None:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def test_decision_batch_options(tmp_path):
    model = _model(tmp_path, batch_size=1, batch_interval=0)
    assert model.batch_size == 1 and model.batch_interval == 0
    for size in (0, -1, 1.5):
        with pytest.raises(ValueError):
            _model(tmp_path, batch_size=size)
    for interval in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="batch_interval"):
            _model(tmp_path, batch_interval=interval)


@pytest.mark.asyncio
async def test_batch_size_one_keeps_concurrent_requests_separate(tmp_path):
    model = _model(tmp_path, batch_size=1)
    model.decide = Mock(side_effect=lambda payload: payload)
    model._decide_batch = Mock(side_effect=AssertionError("batching disabled"))
    requests = [_payload("a"), _payload("b")]
    try:
        assert (
            await asyncio.gather(*(model.async_decide(p) for p in requests)) == requests
        )
        assert model.decide.call_count == 2
        model._decide_batch.assert_not_called()
    finally:
        await _shutdown(model)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["d3-edge", "clef-flash"])
async def test_image_kernel_error_does_not_disable_single_requests(tmp_path, name):
    model = _model(tmp_path, name, batch_size=2)
    image = {**_payload("photo"), "images": ["data:image/png;base64,AAAA"]}
    model.decide = Mock(side_effect=[NotImplementedError("missing kernel"), image])
    model._decide_batch = Mock(side_effect=lambda payloads: payloads)
    try:
        with pytest.raises(RuntimeError, match="missing kernel") as error:
            await model.async_decide(image)
        assert isinstance(error.value.__cause__, NotImplementedError)
        first, second = _payload("a"), _payload("b")
        results = await asyncio.gather(
            *(model.async_decide(p) for p in (first, second, image))
        )
        assert results == [first, second, image]
        model._decide_batch.assert_called_once_with([first, second])
        assert [call.args[0] for call in model.decide.call_args_list] == [image, image]
    finally:
        await _shutdown(model)


@pytest.mark.asyncio
async def test_d3_concurrent_systemone_requests(tmp_path, monkeypatch):
    model = _model(tmp_path, batch_size=3, batch_interval=0.05, max_model_len=8)
    model._lock = threading.Lock()

    def prepare(state, questions):
        if state == "bad":
            raise ValueError("invalid input")
        keys = list(questions)
        return SimpleNamespace(
            runnable=keys,
            questions={k: SimpleNamespace(keys=["yes", "no"]) for k in keys},
            sequences={k: [len(state)] * len(state) for k in keys},
        )

    probabilities = Mock(side_effect=lambda rows, counts: [[r[0], 0] for r in rows])
    model._model = SimpleNamespace(
        prepare=prepare,
        batch_size=8,
        probabilities=probabilities,
        respond=lambda prepared, scores, tokens: {
            "answers": scores,
            "usage": {"input_tokens": tokens},
        },
    )
    actor = await _actor(model)
    api = object.__new__(restful_api.RESTfulAPI)
    api._set_trace_model = api._set_trace_model_type = api._check_model_access = Mock()
    api.describe_model = AsyncMock(
        return_value=restful_api.JSONResponse({"model_type": "decision"})
    )
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=actor))
    app = FastAPI()
    app.post("/v1/systemone")(api.create_systemone)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            replies = await asyncio.gather(
                *(
                    client.post("/v1/systemone", json=_payload(state))
                    for state in ("a", "bad", "bb")
                )
            )
        assert [r.status_code for r in replies] == [200, 400, 200]
        assert replies[1].json()["detail"] == "invalid input"
        probabilities.assert_called_once_with([[1], [2, 2]], [2, 2])
        for reply, n in [(replies[0], 1), (replies[2], 2)]:
            assert reply.json() == {
                "model": "service",
                "answers": {"q": [n, 0]},
                "usage": {"input_tokens": n},
            }
        # A padded batch must stay within its token budget, including multi-field requests.
        probabilities.reset_mock()
        request = _payload("a")
        request["questions"]["second"] = request["questions"]["q"]
        short, long = await asyncio.gather(
            model.async_decide(request), model.async_decide(_payload("1234567"))
        )
        assert (
            short["usage"]["input_tokens"] == 2 and long["usage"]["input_tokens"] == 7
        )
        assert [len(c.args[0]) for c in probabilities.call_args_list] == [2, 1]
        # Three one-token questions fit the token budget but exceed the row cap.
        probabilities.reset_mock()
        model._model.batch_size = 2
        await asyncio.gather(
            model.async_decide(request), model.async_decide(_payload("b"))
        )
        assert [len(c.args[0]) for c in probabilities.call_args_list] == [2, 1]
    finally:
        await _shutdown(model)


@pytest.mark.asyncio
async def test_clef_batches_whole_records_and_isolates_images(tmp_path):
    import torch

    model = _model(tmp_path, "clef-flash", batch_interval=0.02)
    model._lock = threading.Lock()
    model._processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))

    def encode(tokenizer, payload, **kwargs):
        if payload["state"] == "bad":
            raise ValueError("too long")
        return SimpleNamespace(
            input_ids=payload["state"],
            questions=[
                SimpleNamespace(question_id=key, option_ids=["yes", "no"])
                for key in payload["questions"]
            ],
        )

    model._reference = SimpleNamespace(
        encode_record=encode,
        collate_records=lambda records, pad, device: records,
        systemone_answer=lambda question, probabilities: probabilities["yes"],
    )
    model._model = Mock(
        side_effect=lambda records: [
            [torch.tensor([len(r.input_ids), 1])] * len(r.questions) for r in records
        ]
    )
    model._model.parameters.return_value = iter([torch.zeros(1)])
    model.decide = Mock(return_value={"image": True})
    first = _payload("a")
    first["questions"]["extra"] = first["questions"]["q"]
    image = {**first, "images": ["data:image/png;base64,AAAA"]}
    try:
        one, error, two, single = await asyncio.gather(
            *(
                model.async_decide(payload)
                for payload in (first, _payload("bad"), _payload("bb"), image)
            ),
            return_exceptions=True,
        )
        assert isinstance(error, InvalidModelRequestError)
        assert one["answers"] == {"q": 0.5, "extra": 0.5}
        assert two["answers"]["q"] > 0.5
        assert [result["usage"]["input_tokens"] for result in (one, two)] == [1, 2]
        assert single == {"image": True}
        model.decide.assert_called_once_with(image)
        model._model.assert_called_once()
        assert len(model._model.call_args.args[0]) == 2
    finally:
        await _shutdown(model)


@pytest.mark.asyncio
async def test_fixed_decision_batch_cancellation(tmp_path):
    model = _model(tmp_path, batch_size=2, batch_interval=0.05)
    actor = await _actor(model, request_limits=3)
    started = asyncio.Event()
    finish = threading.Event()
    loop = asyncio.get_running_loop()

    def predict(payloads):
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(5)
        return payloads

    model._decide_batch = Mock(side_effect=predict)
    model.decide = Mock(side_effect=AssertionError("cancelled waiter ran"))
    tasks = [
        asyncio.create_task(actor.decide(_payload(s), request_id=s)) for s in ("a", "b")
    ]
    try:
        await asyncio.wait_for(started.wait(), 2)
        tasks.append(asyncio.create_task(actor.decide(_payload("c"), request_id="c")))
        await asyncio.sleep(0)
        assert await actor.abort_request("c", block_duration=0) == "DONE"
        with pytest.raises(asyncio.CancelledError):
            await tasks[2]
        assert await actor.abort_request("a", block_duration=0) == "DONE"
        await asyncio.sleep(0)
        assert not tasks[0].done()
        assert actor._serve_count == 2
    finally:
        finish.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await _shutdown(model)
    assert tasks[0].cancelled()
    assert json.loads(tasks[1].result())["state"] == "b"
    model.decide.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
@pytest.mark.parametrize("autoscaled", [False, True])
async def test_native_decision_engine_receives_concurrent_requests(
    tmp_path, engine, autoscaled
):
    model = _model(tmp_path, "clef-flash", engine)
    loop = asyncio.get_running_loop()
    if autoscaled:
        # Two admitted HTTP calls must run even with just one default thread,
        # and that thread must remain available for the load probe.
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    model._read_engine_load = Mock(return_value=EngineLoad())
    admission = {
        "concurrency_per_replica": 2,
        "queue_capacity": 1,
        "queue_timeout_ms": 2000,
    }
    actor = await _actor(model, replica_admission=admission if autoscaled else None)
    ready = asyncio.Event()
    finish = threading.Event()
    received = []

    def handle(request):
        body = json.loads(request.content)
        received.append(body["state"])
        if len(received) == 2:
            loop.call_soon_threadsafe(ready.set)
        assert finish.wait(5)
        return httpx.Response(200, json=body)

    with httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(handle)
    ) as model._client:
        tasks = [asyncio.create_task(actor.decide(_payload(s))) for s in ("a", "b")]
        try:
            await asyncio.wait_for(ready.wait(), 2)
            if autoscaled:
                tasks.append(asyncio.create_task(actor.decide(_payload("c"))))
                await asyncio.sleep(0)
                load = await asyncio.wait_for(actor.get_replica_load(), 1)
                assert (load.engine_running, load.spare, load.queued) == (2, 0, 1)
                with pytest.raises(RequestQueueFullError):
                    await actor.decide(_payload("d"))
        finally:
            finish.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await actor._close_engine_load_reporting()
    assert [json.loads(t.result())["state"] for t in tasks] == list(
        "abc" if autoscaled else "ab"
    )
