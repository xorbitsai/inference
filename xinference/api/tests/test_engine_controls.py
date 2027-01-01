# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import xoscar as xo
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.security import SecurityScopes
from fastapi.testclient import TestClient

from ...client.restful.async_restful_client import AsyncRESTfulChatModelHandle
from ...client.restful.restful_client import RESTfulChatModelHandle
from ...core.engine_control import dispatch
from ...core.supervisor import SupervisorActor
from ...core.utils import build_replica_model_uid
from ..restful_api import RESTfulAPI
from ..routers.models import register_routes


def deployment(roles=None):
    ids = [2, 5]
    models = [AsyncMock(), AsyncMock()]
    workers = [SimpleNamespace(get_model=AsyncMock(return_value=m)) for m in models]
    for model in models:
        model.engine_control.return_value = {"engine": "vLLM", "success": True}
    owner = SimpleNamespace(
        _model_uid_to_replica_info={"team/a": SimpleNamespace(active_replica_ids=ids)},
        _pd_roles={"team/a": roles} if roles else {},
        _replica_instances={},
        _xavier_cache_mapping={},
        _block_tracker_mapping={},
        _replica_model_uid_to_worker={
            build_replica_model_uid("team/a", 2): workers[0],
            build_replica_model_uid("team/a", 5): [workers[1], AsyncMock()],
        },
    )
    owner._replica_is_routable = SupervisorActor._replica_is_routable.__get__(owner)
    owner.engine_control = SupervisorActor.engine_control.__get__(owner)
    return owner, models


def endpoint(owner, monkeypatch):
    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "0")
    api = RESTfulAPI("localhost", "localhost", 9997)
    api._router = APIRouter()
    api._get_supervisor_ref = AsyncMock(return_value=owner)
    api._check_model_access = Mock()
    scopes = []

    async def auth(security_scopes: SecurityScopes):
        scopes.append(security_scopes.scopes)

    api.is_authenticated = lambda: True
    api._auth_service = auth
    register_routes(api)
    app = FastAPI()
    app.include_router(api._router)
    return TestClient(app), api, scopes


def test_public_controls(monkeypatch):
    owner, (prefill, decode) = deployment({2: "prefill", 5: "decode"})
    client, api, scopes = endpoint(owner, monkeypatch)
    base = "/v1/model-instances/"
    uid = "?model_uid=team%2Fa"
    with client:
        assert client.get("/v1/models/missing/engine_capabilities").status_code == 404
        r = client.get(base + "engine_capabilities" + uid + "&replica_id=2")
        assert r.json()["replicas"][0]["role"] == "prefill"
        assert scopes[-1] == ["models:list"]
        assert (
            client.post(base + "flush_cache" + uid + "&replica_id=2").status_code == 400
        )
        for url in (
            "/v1/models/missing/flush_cache?model_uid=team%2Fa",
            base + "flush_cache?model_uid=other&model_uid=team%2Fa",
        ):
            assert client.post(url).status_code == 400
        decode.engine_control.assert_not_awaited()
        r = client.post(
            base + "start_profile" + uid, json={"role": "decode", "num_steps": 3}
        )
        assert r.json()["success"]
        assert scopes[-1] == ["models:write"]
        decode.engine_control.assert_awaited_once_with(
            "start_profile", {"num_steps": 3}
        )
        assert (
            client.post(
                base + "stop_profile" + uid, json={"replica_id": 5, "role": "prefill"}
            ).status_code
            == 404
        )
        r = client.post(base + "flush_cache" + uid)
        assert [row["replica_id"] for row in r.json()["replicas"]] == [2, 5]
        assert client.post(base + "stop_profile" + uid).json()["success"]
        assert api._check_model_access.call_args.args[1:] == ("team/a", "LLM")
        for op, body in (
            ("flush_cache", {"replica_id": True}),
            ("flush_cache", {"scope": "other"}),
            ("start_profile", {"num_steps": 0}),
            ("start_profile", {"activities": ["bad"]}),
            ("stop_profile", {"method": "arbitrary"}),
            ("stop_profile", {"role": "bad"}),
        ):
            assert client.post(base + op + uid, json=body).status_code == 422
        for op, body in (
            ("flush_cache", {"role": "decode", "scope": "all"}),
            ("start_profile", {"output_dir": "../outside"}),
        ):
            assert client.post(base + op + uid, json=body).status_code == 400
        api._check_model_access.side_effect = HTTPException(403, "denied")
        assert client.post(base + "flush_cache" + uid).status_code == 403


async def test_xavier_and_partial_failure():
    owner, (a, b) = deployment()
    cache = owner._xavier_cache_mapping["team/a"] = AsyncMock()
    cache.supports_shared_flush.return_value = False
    with pytest.raises(ValueError, match="single-pool"):
        await dispatch(
            owner, "team/a", "flush_cache", {"scope": "all", "cache_type": "prefix"}
        )
    a.engine_control.assert_not_called()
    cache.supports_shared_flush.return_value = True
    assert (await dispatch(owner, "team/a", "engine_capabilities", {}))["shared_flush"]
    cache.flush_shared_cache.return_value = 3
    options = {"scope": "all", "cache_type": "prefix"}
    result = await dispatch(owner, "team/a", "flush_cache", {})
    assert result["shared_cache"] == "preserved"
    cache.flush_shared_cache.assert_not_called()
    b.engine_control.side_effect = RuntimeError("private error")
    result = await dispatch(owner, "team/a", "flush_cache", options)
    assert result["replicas"][0]["success"] and not result["success"]
    assert "private error" not in str(result)
    cache.flush_shared_cache.assert_not_called()
    b.engine_control.side_effect = None
    result = await dispatch(owner, "team/a", "flush_cache", options)
    assert result["success"] and result["shared_pages"] == 3
    cache.flush_shared_cache.assert_awaited_once()
    cache.flush_shared_cache.side_effect = RuntimeError("pinned")
    result = await dispatch(owner, "team/a", "flush_cache", options)
    assert not result["success"] and result["shared_cache"] == "preserved"
    owner._block_tracker_mapping["team/a"] = Mock()
    with pytest.raises(ValueError, match="history"):
        await dispatch(owner, "team/a", "flush_cache", options)
    with pytest.raises(ValueError, match="all replicas"):
        await dispatch(owner, "team/a", "flush_cache", dict(options, replica_id=2))


async def test_role_fanout_and_replaced_replica():
    owner, (first, second) = deployment({2: "prefill", 5: "prefill"})
    owner._xavier_cache_mapping["team/a"] = AsyncMock()
    owner._replica_model_uid_to_worker[build_replica_model_uid("team/a", 2)] = None
    result = await dispatch(owner, "team/a", "flush_cache", {"role": "prefill"})
    assert not result["success"] and result["shared_cache"] == "preserved"
    first.engine_control.assert_not_called()
    second.engine_control.assert_awaited_once()
    with pytest.raises(ValueError, match="P/D"):
        await dispatch(
            owner, "team/a", "flush_cache", {"scope": "all", "cache_type": "prefix"}
        )

    second.engine_control.reset_mock()
    worker = owner._replica_model_uid_to_worker[build_replica_model_uid("team/a", 5)][0]

    def replace(**kwargs):
        owner._replica_instances["team/a", 5] = 1
        return second

    worker.get_model.side_effect = replace
    result = await dispatch(owner, "team/a", "start_profile", {"replica_id": 5})
    assert not result["success"]
    second.engine_control.assert_not_called()


async def test_control_timeout_does_not_wait_for_actor_cancellation(monkeypatch):
    owner, (first, second) = deployment()
    release = asyncio.Event()
    completed = asyncio.Event()

    async def slow(*args):
        try:
            await release.wait()
        except asyncio.CancelledError:
            # A model must finish native work before releasing its lock.
            await release.wait()
        finally:
            completed.set()
        return {"success": True}

    wait_for = xo.wait_for

    async def short_deadline(call, timeout):
        return await wait_for(call, 0.05 if timeout == 120 else timeout)

    monkeypatch.setattr(xo, "wait_for", short_deadline)
    first.engine_control.side_effect = slow
    task = asyncio.create_task(dispatch(owner, "team/a", "flush_cache", {}))
    try:
        done, _ = await asyncio.wait([task], timeout=2)
        assert task in done
        result = task.result()
        assert not result["success"] and "unknown" in result["replicas"][0]["error"]
        assert result["replicas"][1]["success"]
        second.engine_control.assert_awaited_once()
    finally:
        release.set()
        await task
        await asyncio.wait_for(completed.wait(), 2)


async def test_xavier_replacement_during_probe():
    owner, (a, b) = deployment()
    cache = owner._xavier_cache_mapping["team/a"] = AsyncMock()

    def probe():
        owner._replica_instances["team/a", 5] = 1
        return True

    cache.supports_shared_flush.side_effect = probe
    report = await dispatch(
        owner, "team/a", "flush_cache", {"scope": "all", "cache_type": "prefix"}
    )
    assert not report["success"] and report["shared_cache"] == "preserved"
    b.engine_control.assert_not_called()
    cache.flush_shared_cache.assert_not_called()


async def test_xavier_replacement_during_shared_reset():
    owner, _ = deployment()
    cache = owner._xavier_cache_mapping["team/a"] = AsyncMock()
    cache.supports_shared_flush.return_value = True

    def reset():
        owner._xavier_cache_mapping["team/a"] = AsyncMock()
        return 5

    cache.flush_shared_cache.side_effect = reset
    report = await dispatch(
        owner, "team/a", "flush_cache", {"scope": "all", "cache_type": "prefix"}
    )
    assert not report["success"] and report["shared_cache"] == "unknown"


async def test_replacement_during_control_and_drain():
    owner, (first, second) = deployment()
    owner._manual_replica_drains = {
        "team/a": SimpleNamespace(replica_id=2, status="draining")
    }
    assert not (await dispatch(owner, "team/a", "start_profile", {"replica_id": 2}))[
        "success"
    ]
    first.engine_control.assert_not_called()
    assert (await dispatch(owner, "team/a", "stop_profile", {"replica_id": 2}))[
        "success"
    ]
    first.engine_control.assert_awaited_once_with("stop_profile", {})

    def replace(*args):
        owner._replica_instances["team/a", 5] = 1
        return {"success": True}

    second.engine_control.side_effect = replace
    report = await dispatch(owner, "team/a", "flush_cache", {"replica_id": 5})
    assert not report["success"] and not report["replicas"][0]["success"]


async def test_clients():
    model = RESTfulChatModelHandle("team/a", "http://test", {"auth": "test"})
    model.session = Mock()
    model.session.get.return_value.status_code = 200
    model.session.post.return_value.status_code = 200
    model.get_engine_capabilities(replica_id=5)
    model.session.get.assert_called_once_with(
        "http://test/v1/model-instances/engine_capabilities?model_uid=team%2Fa",
        params={"role": "all", "replica_id": 5},
        headers=model.auth_headers,
    )
    model.flush_cache(role="decode")
    assert model.session.post.call_args.kwargs["json"]["role"] == "decode"
    async_model = AsyncRESTfulChatModelHandle("test", "http://test", {})
    await async_model.close()
    async_model.session = AsyncMock()
    response = async_model.session.post.return_value
    response.status = 200
    response.json.return_value = {"success": True}
    assert await async_model.start_profile(num_steps=3) == {"success": True}
    assert async_model.session.post.call_args.kwargs["json"] == {
        "role": "all",
        "num_steps": 3,
    }
    await async_model.stop_profile(replica_id=5)
    assert async_model.session.post.call_args.args[0].endswith(
        "/models/test/stop_profile"
    )
    await async_model.close()
