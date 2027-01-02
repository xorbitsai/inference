# CI: linux
"""Exercise the benchmark REST routes and child process against a loopback chat API."""

import asyncio
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aiohttp import web
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.security import SecurityScopes

from xinference.api.restful_api import _request_credential
from xinference.api.routers import benchmarks
from xinference.benchmark.consistency import PROMPTS
from xinference.benchmark.service import BenchmarkService


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [False, True], ids=["absent", "incompatible"])
async def test_unavailable_runner_never_queues(monkeypatch, installed):
    legacy = SimpleNamespace(__version__="0.4.0", inspect_service=Mock())
    monkeypatch.setitem(sys.modules, "kvretrace", legacy if installed else None)
    supervisor = SimpleNamespace(
        describe_running_model=AsyncMock(
            return_value={"model_type": "LLM", "model_ability": ["chat"]}
        ),
        get_model_runtime_info=AsyncMock(return_value={"runtime_context_length": 512}),
        get_model_reload_config=AsyncMock(return_value={}),
        get_instance_info=AsyncMock(return_value=[]),
        get_cluster_device_info=AsyncMock(return_value=[]),
    )
    create = Mock(return_value={"id": "ordinary"})
    api = SimpleNamespace(
        _router=APIRouter(),
        _advanced_auth_service=None,
        _benchmark_service=SimpleNamespace(create=create),
        is_authenticated=lambda: False,
        _check_model_access=Mock(),
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        _host="127.0.0.1",
        _port=9997,
    )
    app = FastAPI()
    benchmarks.register_routes(api)
    app.include_router(api._router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://api"
    ) as client:
        path = "/v1/benchmarks"
        cfg = {"model_uid": "local", "runner": "kvretrace"}
        api._check_model_access.side_effect = HTTPException(403)
        assert (await client.post(path, json=cfg)).status_code == 403
        api._check_model_access.side_effect = None
        response = await client.post(path, json=cfg)
        assert response.status_code == 422
        assert response.headers["x-xinference-error-code"] == "kvretrace_unavailable"
        assert "Install a compatible KV Retrace" in response.json()["detail"]
        create.assert_not_called()
        legacy.inspect_service.assert_not_called()
        assert (await client.post(path, json={"model_uid": "local"})).status_code == 201
        create.assert_called_once()


@pytest.mark.asyncio
async def test_consistency_job_via_rest(tmp_path):
    kvretrace = pytest.importorskip("kvretrace")
    live = set()
    seen = []
    pair = asyncio.Barrier(2)

    @contextmanager
    def lease(principal, model, ttl):
        assert principal == {"user_id": 1} and model == "local" and ttl > 0
        live.add("Bearer temporary-job-key")
        try:
            yield "temporary-job-key"
        finally:
            live.clear()

    async def auth(request: Request, security_scopes: SecurityScopes):
        scopes = {"models:read"}
        if _request_credential(request) == "writer-session":
            scopes.add("models:write")
        if not set(security_scopes.scopes).issubset(scopes):
            raise HTTPException(403)

    async def chat(request):
        if request.headers.get("Authorization") not in live:
            raise web.HTTPUnauthorized()
        body = await request.json()
        assert body["model"] == "local" and body["temperature"] == 0
        seen.append(body["messages"][0]["content"])
        index = len(seen)
        if index > 2:
            await asyncio.wait_for(pair.wait(), 5)
        text = "private reply B" if index == 4 else "private reply A"
        choice = {
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }
        return web.json_response({"choices": [choice]})

    target = web.Application()
    target.router.add_post("/v1/chat/completions", chat)
    server = web.AppRunner(target)
    service = BenchmarkService(tmp_path)
    await server.setup()
    try:
        await web.TCPSite(server, "127.0.0.1", 0).start()
        supervisor = SimpleNamespace(
            describe_running_model=AsyncMock(
                return_value={"model_type": "LLM", "model_ability": ["chat"]}
            ),
            get_model_runtime_info=AsyncMock(
                return_value={"runtime_context_length": 4096}
            ),
            get_model_reload_config=AsyncMock(return_value={}),
            get_instance_info=AsyncMock(return_value=[]),
            get_cluster_device_info=AsyncMock(return_value=[]),
        )
        api = SimpleNamespace(
            _router=APIRouter(),
            _auth_service=auth,
            is_authenticated=lambda: True,
            _advanced_auth_service=SimpleNamespace(
                verify_access_token=Mock(return_value={"user_id": 1}),
                benchmark_credential=lease,
            ),
            _benchmark_service=service,
            _check_model_access=Mock(),
            _get_supervisor_ref=AsyncMock(return_value=supervisor),
            _host="127.0.0.1",
            _port=server.addresses[0][1],
        )
        app = FastAPI()
        benchmarks.register_routes(api)
        app.include_router(api._router)
        config = {
            "model_uid": "local",
            "runner": "kvretrace",
            "case_ids": ["water"],
            "concurrency": [2],
            "output_tokens": 64,
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://api"
        ) as client:
            path = "/v1/benchmarks"
            client.headers["Authorization"] = "Bearer reader-session"
            assert (await client.post(path, json=config)).status_code == 403
            assert not service.jobs
            client.headers["Authorization"] = "Bearer writer-session"
            response = await client.post(path, json=config)
            assert response.status_code == 201, response.text
            job_id = response.json()["id"]
            path += "/" + job_id
            await asyncio.wait_for(service.tasks[job_id], 30)
            job = (await client.get(path)).json()
            assert job["state"] == "completed" and job["progress"] == 100
            (stage,) = job["results"]
            assert stage["kvretrace_version"] == kvretrace.__version__
            assert "raw_requests" not in stage and stage["partial_overlap"] == 0
            assert stage["changed"] == stage["matched"] == 1
            assert "water at character 15" in job["logs"][-1]
            rows = (await client.get(path + "/export")).json()["results"][0][
                "raw_requests"
            ]
            (changed,) = [row for row in rows if row["status"] == "changed"]
            assert changed["first_char"] == 15 and changed["first_token"] is None
            assert seen == [PROMPTS["water"]] * 4 and not live
            api._check_model_access.assert_called_once()
            api._advanced_auth_service.verify_access_token.assert_called_once_with(
                "writer-session"
            )
            for file in tmp_path.iterdir():
                for value in (
                    "writer-session",
                    "temporary-job-key",
                    "private reply",
                    PROMPTS["water"],
                ):
                    assert value not in file.read_text()
    finally:
        await service.close()
        await server.cleanup()
