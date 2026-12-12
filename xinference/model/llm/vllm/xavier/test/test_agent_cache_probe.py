# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace


def test_reusing_probe_output_uses_fresh_readiness_and_trace(
    tmp_path, monkeypatch, connector_module
):
    monkeypatch.setitem(
        sys.modules, "xinference.model.llm.vllm.xavier.v1_connector", connector_module
    )
    probe = runpy.run_path(
        str(Path(__file__).parents[6] / "benchmark" / "agent_cache_parallel_probe.py")
    )
    output = tmp_path / "result.json"
    stale = output.with_suffix(".json.actors.json")
    old_info = {"address": "old-pool", "tracker": "old-tracker"}
    stale.write_text(json.dumps(old_info))
    output.write_text("prior result")
    stale_trace = tmp_path / "old-trace.jsonl"
    stale_trace.write_text('{"moved": 99}\n')

    readiness = []
    traces = []
    exercised = []

    def process(*, target, args):
        readiness.append(Path(args[0]))
        return SimpleNamespace(
            start=lambda: None,
            is_alive=lambda: not readiness[-1].exists(),
            terminate=lambda: None,
            join=lambda *args: None,
        )

    def publish_ready(_):
        readiness[-1].write_text(
            json.dumps({"address": "new-pool", "tracker": "tracker"})
        )

    async def exercise(args, info, trace_path):
        exercised.append(info)
        assert args.output == str(output)
        assert trace_path.read_text() == ""
        traces.append(trace_path)

        connector = object.__new__(probe["ProbeConnector"])
        connector._xavier_config = {"probe_trace_path": str(trace_path)}
        connector._snapshot_shards = 4
        connector._session_cache = SimpleNamespace(
            order=lambda *args, **kwargs: 1, chains={"session": []}, block_count=1
        )
        connector._order_snapshot_sessions()
        assert json.loads(trace_path.read_text())["moved"] == 1

    def order_sessions(connector):
        pool = SimpleNamespace(get_num_free_blocks=lambda: 2)
        connector._session_cache.order(pool, {"session": "waiting"})

    monkeypatch.setattr(
        connector_module.XavierConnector, "_order_snapshot_sessions", order_sessions
    )
    monkeypatch.setattr(
        probe["multiprocessing"],
        "get_context",
        lambda _: SimpleNamespace(Process=process),
    )
    monkeypatch.setattr(probe["time"], "sleep", publish_ready)
    monkeypatch.setitem(probe["main"].__globals__, "exercise", exercise)
    monkeypatch.setattr(
        sys, "argv", ["probe", "--model-path", "unused", "--output", str(output)]
    )

    monkeypatch.delenv("AGENT_CACHE_PROBE_TRACE", raising=False)
    probe["main"]()
    monkeypatch.setenv("AGENT_CACHE_PROBE_TRACE", str(stale_trace))
    probe["main"]()
    assert exercised == [{"address": "new-pool", "tracker": "tracker"}] * 2
    assert readiness[0] != readiness[1]
    assert traces[0] != traces[1]
    assert all(not path.parent.exists() for path in readiness)
    assert all(not path.exists() for path in traces)
    assert json.loads(stale.read_text()) == old_info
    assert stale_trace.read_text() == '{"moved": 99}\n'
    assert output.read_text() == "prior result"
