# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from ..pipeline import initialize_pipeline


@pytest.mark.parametrize("load_error", [False, True])
def test_pipeline_orders_load_forward_save_and_source_release(monkeypatch, load_error):
    calls = []
    future = Future()
    if load_error:
        future.set_exception(RuntimeError("load failed after writes drained"))
    else:
        future.set_result(None)
    state = SimpleNamespace(
        load_future=future, engine_request_id=7, tokens=(1, 2, 3), imported_tokens=0
    )
    stream = object()
    monkeypatch.setattr("torch.cuda.current_stream", lambda: stream)
    worker = SimpleNamespace(
        _loading={7: state},
        start_load_kv=lambda value: calls.append(("load", value)),
        get_connector_meta=lambda: SimpleNamespace(pd_loads=[(state, [0])]),
        wait_for_save=lambda value: calls.append(("save", value)),
    )

    def native_forward(batch):
        calls.append(("forward", batch))
        worker.wait_for_save(stream)
        return "logits"

    executor = SimpleNamespace(
        kv_connector_manager=SimpleNamespace(
            worker=worker, handle_metadata=lambda: calls.append("metadata")
        ),
        dist=SimpleNamespace(is_last_pp_rank=True),
        _forward_step=native_forward,
        _handle_responses=lambda: calls.append("responses") or "response",
        _pp_schedule_and_propagate=lambda microbatch: calls.append(
            ("schedule", microbatch)
        )
        or "batch",
        _save_kv_to_connector_async=lambda requests: calls.append(("hold", requests)),
        _kv_connector_terminate_requests=lambda: calls.append("poll"),
        active_requests=[7],
    )
    initialize_pipeline(executor)
    wrapped = executor._forward_step
    initialize_pipeline(executor)
    assert executor._forward_step is wrapped
    if load_error:
        with pytest.raises(RuntimeError, match="writes drained"):
            executor._forward_step("batch")
        assert calls == ["metadata", ("load", stream)]
        return
    assert executor._forward_step("batch") == "logits"
    assert not worker._loading and state.imported_tokens == 2
    assert executor._handle_responses() == "response"
    assert executor._pp_schedule_and_propagate(0) == "batch"
    assert calls == [
        "metadata",
        ("load", stream),
        ("forward", "batch"),
        ("save", stream),
        ("hold", [7]),
        "responses",
        "poll",
        ("schedule", 0),
    ]
