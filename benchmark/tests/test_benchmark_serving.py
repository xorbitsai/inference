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

import asyncio
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def serving(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("benchmark_serving")


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency, latency", [(1, 0.125), (3, 0.125), (1, 0.75)])
async def test_arrivals_use_one_schedule_across_workers(
    serving, monkeypatch, concurrency, latency
):
    requests = [(str(i), 1, 1) for i in range(4)]
    runner = serving.ServingBenchmarkRunner(
        "unused", "test", requests, False, concurrency, request_rate=2.0
    )
    now = 0.0
    starts = []
    scales = []
    sleep = asyncio.sleep

    def sample(scale):
        scales.append(scale)
        return 0.5

    async def advance(delay):
        nonlocal now
        now += delay

    async def send(request, warming_up=False):
        nonlocal now
        if not warming_up:
            starts.append((request, now))
            now += latency
            await sleep(0)

    monkeypatch.setattr(serving, "perf_counter", lambda: now, raising=False)
    monkeypatch.setattr(serving.np.random, "exponential", sample)
    monkeypatch.setattr(asyncio, "sleep", advance)
    monkeypatch.setattr(runner, "send_request", send)
    await runner.run()

    assert scales == [0.5] * 3
    interval = max(0.5, latency)
    assert starts == [(request, i * interval) for i, request in enumerate(requests)]
    assert now == 3 * interval + latency


@pytest.mark.asyncio
async def test_unlimited_rate_waits_for_all_workers(serving, monkeypatch):
    requests = [(str(i), 1, 1) for i in range(5)]
    runner = serving.ServingBenchmarkRunner(
        "unused", "test", requests, False, concurrency=2, request_rate=float("inf")
    )
    workers = set()
    completed = []
    both_running = asyncio.Event()

    async def send(request, warming_up=False):
        if not warming_up:
            workers.add(asyncio.current_task())
            if len(workers) == 2:
                both_running.set()
            await asyncio.wait_for(both_running.wait(), timeout=5)
            completed.append(request)

    monkeypatch.setattr(runner, "send_request", send)
    await runner.run()

    assert sorted(completed) == requests
    assert len(workers) == 2
    assert all(task.done() for task in workers)
