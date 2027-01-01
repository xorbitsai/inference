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
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web


@pytest.fixture
def runner_class(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("benchmark_rerank").RerankBenchmarkRunner


@asynccontextmanager
async def rerank_server(handler):
    app = web.Application()
    app.router.add_post("/v1/rerank", handler)
    server = web.AppRunner(app)
    await server.setup()
    site = web.TCPSite(server, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"http://127.0.0.1:{server.addresses[0][1]}/v1/rerank"
    finally:
        await server.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 3, 12])
async def test_rerank_processes_each_query_once(runner_class, concurrency):
    inputs = [{"query": str(i), "positive": [f"doc-{i}"]} for i in range(8)]
    seen = []
    connections = set()
    limit = min(concurrency, len(inputs))
    first_wave = asyncio.Event()

    async def handle(request):
        body = await request.json()
        query = body["query"]
        assert body["documents"] == [f"doc-{query}"]
        assert body["model"] == "reranker" and body["top_n"] == 1
        assert request.headers["Authorization"] == "Bearer test"
        seen.append(query)
        connections.add(request.transport)
        # Let the sequential warmup finish before synchronizing the first wave.
        if len(seen) > 5:
            if len(seen) == 5 + limit:
                first_wave.set()
            await asyncio.wait_for(first_wave.wait(), timeout=5)
        return web.json_response({"results": [{"index": 0, "relevance_score": 1.0}]})

    async with rerank_server(handle) as url:
        runner = runner_class(url, "reranker", inputs, False, 1, concurrency, "test")
        await runner.run()
        assert seen[:5] == [str(i) for i in range(5)]
        assert Counter(seen[5:]) == Counter(row["query"] for row in inputs)
        assert len(connections) <= limit
        assert len(runner.outputs) == len(inputs)
        assert all(output.success for output in runner.outputs)
        assert runner.left == 0


@pytest.mark.asyncio
async def test_rerank_throughput_excludes_failures(runner_class, capsys):
    inputs = [
        {"query": name, "positive": ["doc"]} for name in ("ok", "busy", "bad", "error")
    ]

    async def handle(request):
        query = (await request.json())["query"]
        if query == "busy":
            return web.Response(status=503, text="busy")
        if query == "bad":
            return web.Response(text="{", content_type="application/json")
        if query == "error":
            return web.json_response({"error": "failed"})
        return web.json_response({"results": [{"index": 0, "relevance_score": 1.0}]})

    async with rerank_server(handle) as url:
        runner = runner_class(url, "reranker", inputs, False, 1, 2)
        await runner.run()
    assert len(runner.outputs) == len(inputs)
    runner.benchmark_time = 2.0
    runner.print_stats()
    stats = capsys.readouterr().out
    assert "Successful requests: 1" in stats
    assert "Failed requests: 3" in stats
    assert "Throughput: 0.50 requests/s" in stats


@pytest.mark.parametrize(
    "inputs, concurrency", [([], 1), ([{"query": "x", "positive": ["a"]}], 0)]
)
def test_invalid_rerank_workload(runner_class, inputs, concurrency):
    with pytest.raises(ValueError):
        runner_class(
            "http://localhost/v1/rerank", "reranker", inputs, False, 1, concurrency
        )


@pytest.mark.asyncio
async def test_cancelling_rerank_drains_workers(runner_class, monkeypatch):
    inputs = [{"query": "q", "positive": ["a"]}] * 3
    runner = runner_class("http://localhost/v1/rerank", "reranker", inputs, False, 1, 2)
    workers = []
    started = asyncio.Event()

    async def send(request, warming_up=False):
        if not warming_up:
            workers.append(asyncio.current_task())
            if len(workers) == 2:
                started.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(runner, "send_request", send)
    task = asyncio.create_task(runner.run())
    await asyncio.wait_for(started.wait(), timeout=5)
    session = runner._session
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(worker.done() for worker in workers)
    assert session.closed and runner._session is None
