# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace


def test_reusing_probe_output_waits_for_this_runs_actor_pool(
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

    readiness = []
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

    async def exercise(args, info):
        exercised.append(info)
        assert args.output == str(output)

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

    probe["main"]()
    probe["main"]()
    assert exercised == [{"address": "new-pool", "tracker": "tracker"}] * 2
    assert readiness[0] != readiness[1]
    assert all(not path.parent.exists() for path in readiness)
    assert json.loads(stale.read_text()) == old_info
    assert output.read_text() == "prior result"
