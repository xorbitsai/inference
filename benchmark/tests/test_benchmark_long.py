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
import importlib
import re
from argparse import Namespace
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Collection
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession

from xinference.benchmark.runner import RequestOutput


@pytest.fixture
def runner_class(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("benchmark_long").LongBenchmarkRunner


async def cancel_tasks(tasks: Collection[asyncio.Task]) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompts,concurrency",
    [
        pytest.param(["a", "b", "c"], 3, id="full-wave"),
        pytest.param(["a", "a", "b", "c", "c"], 2, id="partial-wave-with-repeats"),
        pytest.param(["a"], 3, id="one-input"),
    ],
)
async def test_long_runner_claims_each_input_once(runner_class, prompts, concurrency):
    requests = [(prompt, 1, 1) for prompt in prompts]
    warmed_up = []
    started = []
    finished = []
    active = 0
    peak = 0

    class Runner(runner_class):
        async def send_request(self, request, warming_up=False):
            nonlocal active, peak
            if warming_up:
                warmed_up.append(request)
                return

            started.append(request)
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                finished.append(request)
                self.outputs.append(RequestOutput(success=True))
            finally:
                active -= 1

    runner = Runner("http://unused", "m", requests, False, concurrency=concurrency)
    await runner.run()

    assert Counter(started) == Counter(requests)
    assert Counter(finished) == Counter(requests)
    assert len(runner.outputs) == len(requests)
    assert active == 0
    assert peak <= concurrency
    assert warmed_up == requests[:5]


@pytest.mark.asyncio
async def test_long_runner_waits_for_last_worker(runner_class):
    release_first_request = asyncio.Event()
    fast_worker_done = asyncio.Event()
    workers = []

    class Runner(runner_class):
        async def send_request(self, request, warming_up=False):
            if warming_up:
                return
            task = asyncio.current_task()
            assert task is not None
            if task not in workers:
                workers.append(task)
                if len(workers) == 2:
                    task.add_done_callback(lambda _: fast_worker_done.set())
            if task is workers[0]:
                await release_first_request.wait()
            self.outputs.append(RequestOutput(success=True))

    runner = Runner("http://unused", "m", [("a", 1, 1), ("b", 1, 1)], False, 2)
    run_task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(fast_worker_done.wait(), timeout=5)
        # Give the runner a turn to observe the completed worker.
        await asyncio.sleep(0)
        assert not run_task.done()

        release_first_request.set()
        await asyncio.wait_for(run_task, timeout=5)
        assert all(task.done() for task in workers)
        assert len(runner.outputs) == 2
    finally:
        await cancel_tasks((run_task, *workers))


@pytest.mark.asyncio
async def test_long_runner_records_http_failure_once(runner_class, monkeypatch, capsys):
    @asynccontextmanager
    async def post(self, url, *, headers, json):
        await asyncio.sleep(0)
        prompt = json["messages"][0]["content"]
        response = AsyncMock(status=503 if prompt == "overloaded" else 200)
        response.text.return_value = "unavailable"
        response.json.return_value = {
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}
        }
        yield response

    monkeypatch.setattr(ClientSession, "post", post)
    requests = [(prompt, 1, 1) for prompt in ["a", "overloaded", "b"]]
    runner = runner_class("http://unused", "m", requests, False, concurrency=3)
    await runner.run()

    statuses = Counter(output.http_status for output in runner.outputs)
    assert statuses == Counter({200: 2, 503: 1})
    assert sum(output.success for output in runner.outputs) == 2
    assert [output.error for output in runner.outputs if not output.success] == [
        "HTTP 503: unavailable"
    ]
    progress = capsys.readouterr().out
    assert progress.count("\n") == 1
    assert re.findall(r"left (\d+)", progress) == ["2", "1", "0"]


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", ["worker-error", "worker-cancelled", "run-cancelled"])
async def test_long_runner_joins_workers_on_abort(runner_class, abort):
    both_started = asyncio.Event()
    blocked = asyncio.Event()
    failure = RuntimeError("worker failed")
    workers = []
    session_open_at_cleanup = []

    class Runner(runner_class):
        async def send_request(self, request, warming_up=False):
            if warming_up:
                return
            task = asyncio.current_task()
            assert task is not None
            workers.append(task)
            if len(workers) == 2:
                both_started.set()
            try:
                if abort == "worker-error" and task is workers[0]:
                    await both_started.wait()
                    raise failure
                await blocked.wait()
            finally:
                if task is not workers[0]:
                    # Keep one worker in cleanup while the first exits.
                    await asyncio.wait([workers[0]])
                session_open_at_cleanup.append(
                    self._session is not None and not self._session.closed
                )

    runner = Runner("http://unused", "m", [("a", 1, 1), ("b", 1, 1)], False, 2)
    run_task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(both_started.wait(), timeout=5)
        if abort == "worker-cancelled":
            workers[0].cancel()
        elif abort == "run-cancelled":
            run_task.cancel()

        expected_error = (
            RuntimeError if abort == "worker-error" else asyncio.CancelledError
        )
        with pytest.raises(expected_error) as raised:
            await asyncio.wait_for(run_task, timeout=5)
        if abort == "worker-error":
            assert raised.value is failure
        assert all(task.done() for task in workers)
        assert session_open_at_cleanup == [True, True]
        assert runner._session is None
    finally:
        await cancel_tasks((run_task, *workers))


@pytest.mark.parametrize(
    "num_prompts,concurrency", [(5, 1), (32, 16), (8, 16), (5, 0), (5, -1)]
)
def test_long_main_uses_num_prompts(monkeypatch, capsys, num_prompts, concurrency):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module("benchmark_long")

    workload_sizes: list[int] = []
    in_flight = 0
    peak_in_flight = 0

    def tokenizer(prompts: list[str]) -> SimpleNamespace:
        workload_sizes.append(len(prompts))
        return SimpleNamespace(input_ids=[[1] for _ in prompts])

    response = AsyncMock(status=200)
    response.json.return_value = {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    @asynccontextmanager
    async def post(self, url, *, headers, json):
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            await asyncio.sleep(0)
            yield response
        finally:
            in_flight -= 1

    monkeypatch.setattr(module, "get_tokenizer", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(ClientSession, "post", post)
    args = Namespace(
        concurrency=concurrency,
        num_prompts=num_prompts,
        seed=0,
        host="unused",
        port=1,
        model_uid="m",
        tokenizer="unused",
        trust_remote_code=False,
        context_length=128,
        stream=False,
        api_key=None,
        print_error=False,
    )
    if concurrency < 1:
        with pytest.raises(ValueError, match="--concurrency must be positive"):
            module.main(args)
        assert peak_in_flight == 0
        return

    module.main(args)

    assert workload_sizes == [num_prompts]
    output = capsys.readouterr().out
    measured = re.findall(r"^Successful requests: +(\d+)", output, re.MULTILINE)
    assert measured == [str(num_prompts)]
    assert response.json.await_count == num_prompts + min(5, num_prompts)
    assert args.concurrency == min(num_prompts, concurrency)
    assert peak_in_flight <= args.concurrency
