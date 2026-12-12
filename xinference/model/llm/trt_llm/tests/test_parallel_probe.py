# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""CPU regressions for the standalone parallel GPU probe's run isolation."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def probe():
    return runpy.run_path(
        str(Path(__file__).parents[5] / "benchmark" / "xavier_trt_parallel_probe.py")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_run", [False, True])
async def test_probe_rejects_existing_output_before_starting(
    tmp_path, monkeypatch, probe, stale_run
):
    root = tmp_path / "probe"
    root.mkdir()
    signals = ("ready", "handoff.json", "result.json", "release") if stale_run else ()
    for name in signals:
        (root / name).write_text("previous run")

    async def unexpected_pool(*args, **kwargs):
        raise AssertionError("A reused output directory must not start the probe")

    monkeypatch.setattr(probe["xo"], "create_actor_pool", unexpected_pool)
    with pytest.raises(FileExistsError):
        await probe["exercise"](SimpleNamespace(output=str(root)))

    assert {p.name: p.read_text() for p in root.iterdir()} == {
        name: "previous run" for name in signals
    }


@pytest.mark.asyncio
async def test_probe_creates_fresh_output_before_starting(tmp_path, monkeypatch, probe):
    root = tmp_path / "new-parent" / "probe"

    class PoolReached(Exception):
        pass

    async def stop_before_pool(*args, **kwargs):
        raise PoolReached

    monkeypatch.setattr(probe["xo"], "create_actor_pool", stop_before_pool)
    with pytest.raises(PoolReached):
        await probe["exercise"](SimpleNamespace(output=str(root)))

    assert root.is_dir()
    assert not list(root.iterdir())
