# CI: linux
import asyncio
import base64
import json
import os
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from xinference.api.handlers import models as model_handler
from xinference.api.routers import generation_tasks as routes

BASE = "/v1/generation-tasks"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8A"
    "AQUBAScY42YAAAAASUVORK5CYII="
)
MP4 = bytes.fromhex("000000186674797069736f6d0000020069736f6d6d703432")
pytestmark = pytest.mark.asyncio


def _payload(kind="text_to_image"):
    return {
        "type": kind,
        "model_name": "model",
        "client_request_id": str(uuid4()),
        "parameters": {
            "model": "uid",
            "prompt": "sunset",
            "kwargs": json.dumps({"seed": 42}),
        },
    }


@asynccontextmanager
async def _client(tmp_path, monkeypatch, authenticated=False):
    monkeypatch.setattr(routes, "XINFERENCE_HOME", str(tmp_path))
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def auth(request: Request):
        if request.headers.get("x-api-key"):
            request.state.authenticated_api_key = "test-key"
        user_id = int(request.headers.get("x-user", "1"))
        username = "admin" if user_id == 2 else "alice"
        request.state.audit_identity = {"user": username}
        return {"id": user_id, "username": username}

    async def generate(request, content):
        body = await request.json()
        calls.append(body)
        started.set()
        await release.wait()
        if body["prompt"] == "fail":
            raise RuntimeError("engine unavailable")
        data = [{"b64_json": base64.b64encode(content).decode("ascii")}]
        return JSONResponse({"created": 1, "data": data})

    async def images(request):
        return await generate(request, PNG)

    async def videos(request):
        return await generate(request, MP4)

    supervisor = SimpleNamespace(
        get_progress_snapshot=AsyncMock(return_value={"progress": 0.25})
    )
    app = FastAPI()
    api = SimpleNamespace(
        _app=app,
        _router=APIRouter(),
        _auth_service=auth,
        is_authenticated=lambda: authenticated,
        _check_model_access=Mock(),
        create_images=images,
        create_videos=videos,
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        abort_request=AsyncMock(return_value=JSONResponse({"msg": "done"})),
    )
    routes.register_routes(api)
    app.include_router(api._router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        if not authenticated:
            client.headers["X-Generation-Session"] = str(uuid4())
        try:
            yield client, api, started, release, calls
        finally:
            release.set()
            await app.state.generation_tasks.close()


async def _wait_for_status(client, url, expected):
    async def poll():
        while True:
            response = await client.get(url)
            assert response.status_code == 200, response.text
            task = response.json()
            if task["status"] not in ("running", "cancelling"):
                assert task["status"] == expected, task
                return task
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(poll(), timeout=5)


@pytest.mark.parametrize(
    "kind, mime_type, content",
    [("text_to_image", "image/png", PNG), ("text_to_video", "video/mp4", MP4)],
)
async def test_recover_result_and_delete(
    tmp_path, monkeypatch, kind, mime_type, content
):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        payload = _payload(kind)
        response = await client.post(BASE, json=payload)
        assert response.status_code == 202, response.text
        task = response.json()
        url = f"{BASE}/{task['task_id']}"
        await asyncio.wait_for(started.wait(), timeout=5)
        assert json.loads(calls[0]["kwargs"])["request_id"] == task["request_id"]

        # A new browser page can recover the active task without posting again.
        items = (await client.get(BASE)).json()["items"]
        assert [item["task_id"] for item in items] == [task["task_id"]]
        detail = (await client.get(url)).json()
        assert detail["status"] == "running"
        assert detail["parameters"]["prompt"] == "sunset"
        release.set()
        finished = await _wait_for_status(client, url, "succeeded")
        (artifact,) = finished["artifacts"]
        assert artifact["mime_type"] == mime_type
        downloaded = await client.get(artifact["url"])
        assert downloaded.status_code == 200
        assert downloaded.content == content
        assert len(calls) == 1
        api.abort_request.assert_not_called()

        assert (await client.delete(url)).status_code == 204
        assert (await client.get(url)).status_code == 404
        assert (await client.get(artifact["url"])).status_code == 404
        assert (await client.get(BASE)).json()["items"] == []


async def test_duplicate_and_competing_submissions(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, _, started, release, calls):
        payload = _payload()
        first, second = await asyncio.gather(
            client.post(BASE, json=payload), client.post(BASE, json=payload)
        )
        assert first.status_code == second.status_code == 202
        assert first.json()["task_id"] == second.json()["task_id"]
        await asyncio.wait_for(started.wait(), timeout=5)
        changed = dict(payload, parameters=dict(payload["parameters"], prompt="new"))
        assert (await client.post(BASE, json=changed)).status_code == 409
        assert (await client.post(BASE, json=_payload())).status_code == 409
        assert len((await client.get(BASE)).json()["items"]) == 1
        release.set()
        await _wait_for_status(client, f"{BASE}/{first.json()['task_id']}", "succeeded")
        retry = await client.post(BASE, json=payload)
        assert retry.json()["task_id"] == first.json()["task_id"]
        assert len(calls) == 1


@pytest.mark.parametrize("kind", ["text_to_image", "text_to_video"])
async def test_failure_reason_in_history_and_detail(tmp_path, monkeypatch, kind):
    async with _client(tmp_path, monkeypatch) as (client, api, _, _, _):
        reason = "index 51 is out of bounds for dimension 0 with size 51"
        error = routes.HTTPException(500, f"[address=127.0.0.1:1234, pid=42] {reason}")
        api.create_images = api.create_videos = AsyncMock(side_effect=error)
        task = (await client.post(BASE, json=_payload(kind))).json()
        detail = await _wait_for_status(client, f"{BASE}/{task['task_id']}", "failed")
        assert detail["error"] == reason
        assert (await client.get(BASE)).json()["items"][0]["error"] == reason


async def test_failure_reason_omits_private_details():
    for message in (
        "Traceback (most recent call last):\nsecret",
        "Cannot read /private/weights",
        "See https://example.com/weights",
        "Authorization: Bearer private",
        "api_key=private",
        "input_value='private'",
        "prompt=private text",
    ):
        error = routes.HTTPException(500, message)
        assert routes._failure_reason(error) == "Generation failed (HTTP 500)"
    assert routes._failure_reason(RuntimeError("private")) == "Generation failed"
    oom = routes.HTTPException(500, "CUDA out of memory. Tried to allocate 2 GiB")
    assert routes._failure_reason(oom) == "GPU out of memory"
    # Ordinary engine validation messages stay readable in the history.
    for message in (
        "LTX-2.5 fps/frame_rate must be at least 1",
        "Invalid prompt: must not be empty",
    ):
        error = routes.HTTPException(400, message)
        assert routes._failure_reason(error) == message


async def test_stop_survives_interrupted_handler(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, _, _):
        abort_started = asyncio.Event()
        confirm = asyncio.Event()

        async def abort(*args):
            abort_started.set()
            await confirm.wait()
            return JSONResponse({"msg": "DONE"})

        api.abort_request.side_effect = abort
        task = (await client.post(BASE, json=_payload())).json()
        url = f"{BASE}/{task['task_id']}"
        await asyncio.wait_for(started.wait(), timeout=5)
        request = asyncio.create_task(client.post(f"{url}/cancel"))
        try:
            await asyncio.wait_for(abort_started.wait(), timeout=5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            retry = await client.post(f"{url}/cancel")
            assert retry.json()["status"] == "cancelling"
        finally:
            confirm.set()
        await _wait_for_status(client, url, "cancelled")
        api.abort_request.assert_awaited_once()


async def test_abort_and_failure_release_slot(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        task = (await client.post(BASE, json=_payload())).json()
        url = f"{BASE}/{task['task_id']}"
        await asyncio.wait_for(started.wait(), timeout=5)
        response = await client.post(f"{url}/cancel")
        assert response.is_success, response.text
        release.set()
        cancelled = await _wait_for_status(client, url, "cancelled")
        assert not cancelled["artifacts"]
        api.abort_request.assert_awaited_once()

        failing = _payload()
        failing["parameters"]["prompt"] = "fail"
        response = await client.post(BASE, json=failing)
        assert response.status_code == 202, response.text
        failed = await _wait_for_status(
            client, f"{BASE}/{response.json()['task_id']}", "failed"
        )
        assert not failed["artifacts"]
        response = await client.post(BASE, json=_payload())
        assert response.status_code == 202
        await _wait_for_status(
            client, f"{BASE}/{response.json()['task_id']}", "succeeded"
        )
        assert len(calls) == 3


@pytest.mark.parametrize("authenticated", [True, False])
async def test_owner_isolation(tmp_path, monkeypatch, authenticated):
    async with _client(tmp_path, monkeypatch, authenticated) as ctx:
        client, api, started, release, calls = ctx
        session = client.headers.get("X-Generation-Session")
        if authenticated:
            client.headers["x-api-key"] = "test-key"
        else:
            del client.headers["X-Generation-Session"]
        assert (await client.get(BASE)).status_code == 403
        assert (await client.post(BASE, json=_payload())).status_code == 403
        if authenticated:
            del client.headers["x-api-key"]
        else:
            client.headers["X-Generation-Session"] = session
        release.set()
        response = await client.post(BASE, json=_payload())
        assert response.status_code == 202, response.text
        url = f"{BASE}/{response.json()['task_id']}"
        task = await _wait_for_status(client, url, "succeeded")
        if authenticated:
            client.headers["x-user"] = "2"
        else:
            client.headers["X-Generation-Session"] = str(uuid4())
        assert (await client.get(BASE)).json()["items"] == []
        assert (await client.get(url)).status_code == 404
        assert (await client.post(f"{url}/cancel")).status_code == 404
        assert (await client.delete(url)).status_code == 404
        assert (await client.get(task["artifacts"][0]["url"])).status_code == 404
        assert len(calls) == 1
        api.abort_request.assert_not_called()


@pytest.mark.parametrize(
    "kind,path",
    [
        ("text_to_image", "/v1/images/generations"),
        ("text_to_video", "/v1/video/generations"),
    ],
)
async def test_original_handler_and_public_route(tmp_path, monkeypatch, kind, path):
    from xinference.api import restful_api

    async with _client(tmp_path, monkeypatch) as (client, api, *rest):
        image = kind == "text_to_image"
        content = PNG if image else MP4
        output = json.dumps(
            {"data": [{"b64_json": base64.b64encode(content).decode()}]}
        )
        method = AsyncMock(return_value=output)
        model = SimpleNamespace(text_to_image=method, text_to_video=method)
        monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
        for name in (
            "_set_trace_model",
            "_set_trace_model_type",
            "_add_running_task",
            "_report_error_event",
        ):
            setattr(api, name, Mock())
        name = "create_images" if image else "create_videos"
        handler = getattr(restful_api.RESTfulAPI, name).__get__(api)
        setattr(api, name, handler)
        api._app.post(path)(handler)
        payload = _payload(kind)
        payload["parameters"]["negative_prompt"] = "blurry"
        direct = await client.post(path, json=payload["parameters"])
        assert direct.status_code == 200 and direct.json() == json.loads(output)
        assert (await client.get(BASE)).json() == {"items": []}
        res = await client.post(BASE, json=payload)
        assert res.status_code == 202, res.text
        job = await _wait_for_status(
            client, BASE + "/" + res.json()["task_id"], "succeeded"
        )
        assert job["client_request_id"] == payload["client_request_id"]
        assert job["parameters"]["negative_prompt"] == "blurry"
        kwargs = method.await_args.kwargs
        assert kwargs["request_id"] == job["request_id"]
        assert kwargs["negative_prompt"] == "blurry"
        assert kwargs["response_format"] == "b64_json"
        assert kwargs["seed"] == 42
        assert method.await_count == 2


async def test_expiry_and_trace_ownership(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch, True) as (
        client,
        api,
        started,
        release,
        calls,
    ):

        @asynccontextmanager
        async def observer(task):
            assert task["owner"] == "user:2"
            assert task["username"] == "admin"
            assert "response_body" not in task
            yield "a" * 32
            assert task["parameters"]["prompt"] == "sunset"
            output = json.loads(task["response_body"])
            assert base64.b64decode(output["data"][0]["b64_json"]) == PNG

        client.headers["x-user"] = "2"
        api._app.state.generation_task_observer = observer
        api._app.state.generation_task_retention_seconds = 3600
        release.set()
        response = await client.post(BASE, json=_payload())
        url = BASE + "/" + response.json()["task_id"]
        item = await _wait_for_status(client, url, "succeeded")
        assert item["trace_id"] == "a" * 32
        assert "owner" not in item
        assert "username" not in item
        assert "response_body" not in item
        assert item["expires_at"] - item["created_at"] == pytest.approx(3600, abs=5)
        store = api._app.state.generation_tasks.store
        with store.connect() as db:
            db.execute("UPDATE tasks SET expires_at=1")
        assert (await client.get(url)).status_code == 404
        assert (await client.get(item["artifacts"][0]["url"])).status_code == 404
        store.cleanup(3600)
        assert not (store.root / item["task_id"]).exists()
        with store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


async def test_restart_and_active_ownership(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        jobs = api._app.state.generation_tasks
        await jobs.start()
        store = jobs.store
        item, _ = store.create(
            "owner", "one", "text_to_image", "demo", {"model": "uid"}
        )
        store.cleanup(60)
        assert store.get("owner", item["task_id"])["status"] == "running"
        with store.connect() as db:
            db.execute("UPDATE tasks SET created_at=1")
        store.cleanup(60)
        assert store.get("owner", item["task_id"])["status"] == "interrupted"
        _, created = store.create(
            "owner", "two", "text_to_image", "demo", {"model": "uid"}
        )
        assert created


async def test_progress_interruption_and_invalid_inputs(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        assert (
            await client.get(BASE, headers={"Authorization": "Bearer example"})
        ).status_code == 403
        bad = _payload()
        bad["parameters"]["kwargs"] = "[]"
        assert (await client.post(BASE, json=bad)).status_code == 400
        item = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), 5)
        url = BASE + "/" + item["task_id"]
        detail = (await client.get(url)).json()
        assert detail["progress"] == 0.25
        assert (await client.delete(url)).status_code == 409
        jobs = api._app.state.generation_tasks
        await jobs.close()
        assert (await client.get(url)).json()["status"] == "interrupted"
        assert len(calls) == 1


async def test_noop_abort_keeps_slot_until_engine_finishes(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        from xinference.api import restful_api

        monkeypatch.setattr(
            model_handler, "actor_call", AsyncMock(return_value={"msg": "NO_OP"})
        )
        api._cancel_running_task = Mock()
        api.abort_request = restful_api.RESTfulAPI.abort_request.__get__(api)
        task = (await client.post(BASE, json=_payload("text_to_video"))).json()
        url = f"{BASE}/{task['task_id']}"
        await asyncio.wait_for(started.wait(), timeout=5)
        result = (await client.post(url + "/cancel")).json()
        api._cancel_running_task.assert_not_called()
        assert result["status"] == "cancelling"
        assert result["error"] == "abort_unsupported"

        # A public abort of a task-owned request id is rejected instead of
        # cancelling the waiter the task still needs.
        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        public = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/models/uid/requests/rid/abort",
                "headers": [],
                "query_string": b"",
            },
            receive,
        )
        with pytest.raises(restful_api.HTTPException) as rejected:
            await api.abort_request(public, task["model_uid"], task["request_id"])
        assert rejected.value.status_code == 409
        api._cancel_running_task.assert_not_called()
        assert (
            await client.post(BASE, json=_payload("text_to_video"))
        ).status_code == 409
        release.set()
        done = await _wait_for_status(client, url, "succeeded")
        assert done["artifacts"] and not done["error"]
        assert len(calls) == 1


async def test_retry_terminal_write_and_reconcile(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        task = (await client.post(BASE, json=_payload())).json()
        jobs = api._app.state.generation_tasks
        store = jobs.store
        finish = store.finish
        attempts = []

        def flaky(*args):
            attempts.append(args)
            if len(attempts) == 1:
                raise routes.sqlite3.OperationalError("busy")
            return finish(*args)

        monkeypatch.setattr(store, "finish", flaky)
        release.set()
        done = await _wait_for_status(client, f"{BASE}/{task['task_id']}", "succeeded")
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert (await client.get(done["artifacts"][0]["url"])).content == PNG
        orphan, _ = store.create(
            "owner", "lost", "text_to_image", "model", {"model": "uid"}
        )
        await jobs.reconcile()
        assert store.get("owner", orphan["task_id"])["status"] == "interrupted"


@pytest.mark.parametrize(
    "name",
    [
        "Ming-Image-0.2-Design",
        "iris-3b-turbo",
        "MiniMax-H3-Image",
        "DreamLite2-mobile",
        "DreamLite2-base",
        "Qwen-Image",
    ],
)
async def test_negative_prompt_support(name):
    body = _payload()
    body["model_name"] = name
    body["parameters"]["negative_prompt"] = "blur"
    params = routes._parameters(routes.Submission(**body))
    assert json.loads(params["kwargs"]).get("negative_prompt") == (
        "blur" if name in {"Qwen-Image", "DreamLite2-base"} else None
    )


@pytest.mark.parametrize("prompt,status", [("sunset", "success"), ("fail", "failed")])
async def test_background_request_events(tmp_path, monkeypatch, prompt, status):
    events = AsyncMock()
    monkeypatch.setattr(
        routes.request_log, "XINFERENCE_MODEL_REQUEST_LOG_ENABLED", True
    )
    monkeypatch.setattr(routes.request_log, "_write_event_async", events)
    async with _client(tmp_path, monkeypatch, authenticated=True) as (
        client,
        api,
        started,
        release,
        calls,
    ):
        api._advanced_auth_service = True
        api._record_admin_audit = Mock()
        body = _payload()
        body["parameters"]["prompt"] = prompt
        task = (await client.post(BASE, json=body)).json()
        await asyncio.wait_for(started.wait(), timeout=5)
        assert events.await_count == 1
        release.set()
        await _wait_for_status(
            client,
            f"{BASE}/{task['task_id']}",
            "succeeded" if status == "success" else status,
        )
        assert events.await_count == 2
        for call in events.await_args_list:
            assert task["request_id"] in call.args[0].values()
            assert "/v1/images/generations" in call.args[0].values()
        audit = api._record_admin_audit.call_args
        assert audit.args[0].state.audit_identity["user"] == "alice"
        # The audit vocabulary stays success/error, not task status strings.
        assert audit.args[1] == ("success" if status == "success" else "error")


async def test_reconcile_keeps_live_generation(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        task = (await client.post(BASE, json=_payload())).json()
        jobs = api._app.state.generation_tasks
        store = jobs.store
        url = f"{BASE}/{task['task_id']}"
        await asyncio.wait_for(started.wait(), timeout=5)
        # A maintenance tick must not interrupt a task this process still runs.
        await jobs.reconcile()
        await jobs.reconcile()
        assert (await client.get(url)).json()["status"] == "running"
        store.cleanup(60, {task["task_id"]})
        with store.connect() as db:
            kept = db.execute(
                "SELECT status FROM tasks WHERE task_id=?", (task["task_id"],)
            ).fetchone()
        assert kept["status"] == "running"
        release.set()
        done = await _wait_for_status(client, url, "succeeded")
        assert done["artifacts"]
        # An owned row that this process does not run is interrupted instead.
        orphan, _ = store.create(
            "other", "lost", "text_to_image", "model", {"model": "uid"}
        )
        store.cleanup(60, set())
        assert store.get("other", orphan["task_id"])["status"] == "interrupted"


async def test_terminal_write_survives_shutdown(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        task = (await client.post(BASE, json=_payload())).json()
        jobs = api._app.state.generation_tasks
        store = jobs.store
        finish = store.finish
        attempts = []

        def flaky(*args):
            attempts.append(args)
            if len(attempts) <= 2:
                raise routes.sqlite3.OperationalError("busy")
            return finish(*args)

        monkeypatch.setattr(store, "finish", flaky)
        await asyncio.wait_for(started.wait(), timeout=5)
        jobs.closing = True
        release.set()
        done = await _wait_for_status(client, f"{BASE}/{task['task_id']}", "succeeded")
        assert len(attempts) == 3
        # The saved media is still downloadable, not dropped by the shutdown.
        assert (await client.get(done["artifacts"][0]["url"])).content == PNG


async def test_close_bounds_hung_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SHUTDOWN_CONTROL_TIMEOUT", 0.2)
    async with _client(tmp_path, monkeypatch) as (client, api, started, _, _):
        confirm = asyncio.Event()
        abort_started = asyncio.Event()

        async def abort(*args):
            abort_started.set()
            await confirm.wait()
            return JSONResponse({"msg": "DONE"})

        api.abort_request.side_effect = abort
        task = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), timeout=5)
        request = asyncio.create_task(client.post(f"{BASE}/{task['task_id']}/cancel"))
        await asyncio.wait_for(abort_started.wait(), timeout=5)
        jobs = api._app.state.generation_tasks
        stopped_at = time.monotonic()
        await asyncio.wait_for(jobs.close(), timeout=2)
        assert time.monotonic() - stopped_at >= 0.2
        confirm.set()
        assert (await request).is_success


async def test_retention_ttl_configuration(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, *_):
        jobs = api._app.state.generation_tasks
        monkeypatch.setattr(
            routes, "XINFERENCE_GENERATION_TASK_RETENTION_SECONDS", 7200
        )
        assert jobs.ttl == 7200
        api._app.state.generation_task_retention_seconds = 60
        assert jobs.ttl == 60


async def test_close_bounds_hung_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SHUTDOWN_EXECUTOR_TIMEOUT", 0.2)
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        jobs = api._app.state.generation_tasks
        unblock = asyncio.Event()

        async def outcome(*args):
            await unblock.wait()

        await client.post(BASE, json=_payload())
        await asyncio.wait_for(started.wait(), timeout=5)
        monkeypatch.setattr(jobs, "_record_outcome", outcome)
        release.set()
        closed_at = time.monotonic()
        await asyncio.wait_for(jobs.close(), timeout=3)
        # One unbounded observer/log write must not keep the app from exiting.
        assert time.monotonic() - closed_at >= 0.2
        unblock.set()


async def test_expired_submission_id_is_reused(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        release.set()
        payload = _payload()
        first = (await client.post(BASE, json=payload)).json()
        await _wait_for_status(client, f"{BASE}/{first['task_id']}", "succeeded")
        store = api._app.state.generation_tasks.store
        with store.connect() as db:
            db.execute("UPDATE tasks SET expires_at=1")
        second = await client.post(BASE, json=payload)
        assert second.status_code == 202, second.text
        assert second.json()["task_id"] != first["task_id"]
        await _wait_for_status(
            client, f"{BASE}/{second.json()['task_id']}", "succeeded"
        )
        assert not (store.root / first["task_id"]).exists()


async def test_observer_exit_failure_keeps_result(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):

        @asynccontextmanager
        async def observer(task):
            yield "b" * 32
            raise RuntimeError("collector unavailable")

        api._app.state.generation_task_observer = observer
        release.set()
        task = (await client.post(BASE, json=_payload())).json()
        done = await _wait_for_status(client, f"{BASE}/{task['task_id']}", "succeeded")
        assert done["artifacts"] and done["error"] is None
        assert (await client.get(done["artifacts"][0]["url"])).content == PNG


@pytest.mark.parametrize("kind", ["text_to_image", "text_to_video"])
async def test_invalid_media_count_is_rejected(tmp_path, monkeypatch, kind):
    async with _client(tmp_path, monkeypatch) as (
        client,
        api,
        _started,
        _release,
        calls,
    ):
        body = _payload(kind)
        body["parameters"]["n"] = 0
        response = await client.post(BASE, json=body)
        assert response.status_code == 400, response.text
        assert calls == []


async def test_abort_conflict_maps_to_cancelled(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, _started, _release, _):
        jobs = api._app.state.generation_tasks

        async def conflict(request):
            task_id = next(iter(jobs.running))
            with jobs.store.connect() as db:
                db.execute(
                    "UPDATE tasks SET status='cancelling' WHERE task_id=?", (task_id,)
                )
            raise routes.HTTPException(409, f"The request has been aborted: {task_id}")

        api.create_images = conflict
        task = (await client.post(BASE, json=_payload())).json()
        done = await _wait_for_status(client, f"{BASE}/{task['task_id']}", "cancelled")
        assert done["error"] is None


async def test_submit_racing_reconcile_keeps_task(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        jobs = api._app.state.generation_tasks
        await client.get(BASE)  # start the store before scanning it
        submitted, _ = await asyncio.gather(
            client.post(BASE, json=_payload()), jobs.reconcile()
        )
        assert submitted.status_code == 202, submitted.text
        await asyncio.wait_for(started.wait(), timeout=5)
        url = f"{BASE}/{submitted.json()['task_id']}"
        assert (await client.get(url)).json()["status"] == "running"
        release.set()
        done = await _wait_for_status(client, url, "succeeded")
        assert done["artifacts"]


async def test_save_media_sniffs_jpeg_and_rejects_bad_payloads(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, *_):
        await client.get(BASE)  # start the store
        store = api._app.state.generation_tasks.store
        jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 8
        body = json.dumps(
            {"data": [{"b64_json": base64.b64encode(jpeg).decode("ascii")}]}
        ).encode()
        (artifact,) = store.save_media("jpeg", body, "text_to_image")
        assert artifact["mime_type"] == "image/jpeg"
        assert artifact["url"].endswith("/jpeg/artifacts/0.jpg")
        assert (store.root / "jpeg" / artifact["id"]).read_bytes() == jpeg
        for task_id, payload in (
            ("malformed", b"{not json"),
            ("empty-data", json.dumps({"data": []}).encode()),
            ("empty-media", json.dumps({"data": [{"b64_json": ""}]}).encode()),
            ("bad-base64", json.dumps({"data": [{"b64_json": "!!"}]}).encode()),
        ):
            with pytest.raises(Exception):
                store.save_media(task_id, payload, "text_to_image")
            assert not (store.root / task_id).exists()


async def test_shutdown_cancel_keeps_completed_result(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SHUTDOWN_EXECUTOR_TIMEOUT", 0.1)
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        jobs = api._app.state.generation_tasks
        entered, gate = asyncio.Event(), asyncio.Event()

        async def outcome(*args):
            entered.set()
            await gate.wait()

        task = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), timeout=5)
        monkeypatch.setattr(jobs, "_record_outcome", outcome)
        release.set()
        await asyncio.wait_for(entered.wait(), timeout=5)
        # close() abandons the executor once the timeout expires and cancels it.
        await asyncio.wait_for(jobs.close(), timeout=3)
        gate.set()
        store = jobs.store
        for _ in range(200):
            with store.connect() as db:
                row = db.execute(
                    "SELECT status, artifacts FROM tasks WHERE task_id=?",
                    (task["task_id"],),
                ).fetchone()
            if row["status"] == "succeeded":
                break
            await asyncio.sleep(0.01)
        assert row["status"] == "succeeded"
        assert json.loads(row["artifacts"])


async def test_generation_store_uses_wal(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, *_):
        await client.get(BASE)  # start the store
        store = api._app.state.generation_tasks.store
        with store.connect() as db:
            mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"


async def test_stop_passes_abort_block_duration(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        seen = {}

        async def abort(request, model_uid, request_id):
            seen.update(await request.json())
            seen["task_abort"] = getattr(request.state, "generation_abort", False)
            return JSONResponse({"msg": "DONE"})

        api.abort_request = abort
        task = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), timeout=5)
        await client.post(f"{BASE}/{task['task_id']}/cancel")
        assert seen["task_abort"] is True
        assert (
            seen["block_duration"] == routes.XINFERENCE_GENERATION_ABORT_BLOCK_DURATION
        )


async def test_cancel_classification_failure_is_interrupted(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        jobs = api._app.state.generation_tasks
        task = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), timeout=5)
        real_get = jobs.store.get

        def broken(owner, task_id):
            raise routes.sqlite3.OperationalError("busy")

        # A failed classification read must not turn a Stop into a failure.
        jobs.store.get = broken
        try:
            jobs.invocations[task["task_id"]].cancel()
            await asyncio.sleep(0.05)
        finally:
            jobs.store.get = real_get
        for _ in range(200):
            with jobs.store.connect() as db:
                row = db.execute(
                    "SELECT status FROM tasks WHERE task_id=?", (task["task_id"],)
                ).fetchone()
            if row["status"] not in ("running", "cancelling"):
                break
            await asyncio.sleep(0.01)
        assert row["status"] == "interrupted"


async def test_outcome_logging_failure_keeps_result(tmp_path, monkeypatch, caplog):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        jobs = api._app.state.generation_tasks
        release.set()

        async def broken(*args):
            raise RuntimeError("log backend down")

        monkeypatch.setattr(jobs, "_record_outcome", broken)
        task = (await client.post(BASE, json=_payload())).json()
        done = await _wait_for_status(client, f"{BASE}/{task['task_id']}", "succeeded")
        assert done["artifacts"] and not done["error"]
        # The awaited path reports the failure inline; the done callback must not
        # add a second report of the same exception.
        failures = [
            record
            for record in caplog.records
            if "Failed to log generation outcome" in record.getMessage()
        ]
        assert len(failures) == 1


async def test_public_abort_of_task_owned_request_is_rejected(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        from xinference.api import restful_api

        # The engine abort cancels the worker-side RPC task, so it must never be
        # forwarded for a request id that a generation task owns: text-to-image
        # keeps the id in its kwargs and would lose its detached await.
        abort = AsyncMock(return_value={"msg": "DONE"})
        monkeypatch.setattr(model_handler, "actor_call", abort)
        api._cancel_running_task = Mock()
        api.abort_request = restful_api.RESTfulAPI.abort_request.__get__(api)
        task = (await client.post(BASE, json=_payload("text_to_image"))).json()
        await asyncio.wait_for(started.wait(), timeout=5)

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        public = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/models/uid/requests/rid/abort",
                "headers": [],
                "query_string": b"",
            },
            receive,
        )
        with pytest.raises(restful_api.HTTPException) as rejected:
            await api.abort_request(public, task["model_uid"], task["request_id"])
        assert rejected.value.status_code == 409
        abort.assert_not_called()
        api._cancel_running_task.assert_not_called()

        # The rejected public abort leaves the task's result intact.
        release.set()
        done = await _wait_for_status(client, f"{BASE}/{task['task_id']}", "succeeded")
        assert done["artifacts"] and not done["error"]
        assert len(calls) == 1


async def test_public_abort_of_other_models_never_reads_the_generation_store(
    tmp_path, monkeypatch
):
    async with _client(tmp_path, monkeypatch) as (client, api, *_):
        from xinference.api import restful_api

        await client.get(BASE)  # start the store
        jobs = api._app.state.generation_tasks
        abort = AsyncMock(return_value={"msg": "DONE"})
        monkeypatch.setattr(model_handler, "actor_call", abort)
        api._cancel_running_task = Mock()
        api.abort_request = restful_api.RESTfulAPI.abort_request.__get__(api)

        def broken_connect():
            raise AssertionError("abort must not query the generation history")

        # Ownership is an in-memory lookup, so an LLM/audio/embedding abort cannot
        # wait on, or fail because of, a broken history database.
        monkeypatch.setattr(jobs.store, "connect", broken_connect)

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        public = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/models/uid/requests/rid/abort",
                "headers": [],
                "query_string": b"",
            },
            receive,
        )
        response = await api.abort_request(public, "llm-uid", "rid")
        assert response.status_code == 200
        abort.assert_awaited_once()
        api._cancel_running_task.assert_called_once()


async def test_stop_before_dispatch_is_not_reported_as_unsupported(
    tmp_path, monkeypatch
):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        from xinference.api import restful_api

        # The worker has not registered the request yet, so the engine abort is a
        # NO_OP even though it installed the cancel tombstone.
        monkeypatch.setattr(
            model_handler, "actor_call", AsyncMock(return_value={"msg": "NO_OP"})
        )
        api._cancel_running_task = Mock()
        api.abort_request = restful_api.RESTfulAPI.abort_request.__get__(api)
        task = (await client.post(BASE, json=_payload("text_to_image"))).json()
        await asyncio.wait_for(started.wait(), timeout=5)

        result = (await client.post(f"{BASE}/{task['task_id']}/cancel")).json()
        # The tombstone rejects the late dispatch, so the row settles `cancelled`;
        # reporting `abort_unsupported` here would contradict that terminal state.
        assert result["status"] == "cancelling"
        assert result["error"] is None


async def test_request_ownership_is_registered_before_the_row_commits(
    tmp_path, monkeypatch
):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        await client.get(BASE)  # start the store
        jobs = api._app.state.generation_tasks
        real_create = jobs.store.create
        seen = {}

        def spy(owner, client_id, kind, name, params, request_id):
            # A list poll can observe the committed row while create() is still
            # removing expired artifacts, so ownership must already be visible.
            seen["owned"] = jobs.owns_request(request_id, params["model"])
            seen["request_id"] = request_id
            return real_create(owner, client_id, kind, name, params, request_id)

        monkeypatch.setattr(jobs.store, "create", spy)
        task = (await client.post(BASE, json=_payload())).json()
        assert seen["owned"] is True
        assert task["request_id"] == seen["request_id"]


async def test_public_abort_is_scoped_by_model_uid(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        from xinference.api import restful_api

        abort = AsyncMock(return_value={"msg": "DONE"})
        monkeypatch.setattr(model_handler, "actor_call", abort)
        api._cancel_running_task = Mock()
        api.abort_request = restful_api.RESTfulAPI.abort_request.__get__(api)
        task = (await client.post(BASE, json=_payload("text_to_image"))).json()
        await asyncio.wait_for(started.wait(), timeout=5)

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        public = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/models/other/requests/rid/abort",
                "headers": [],
                "query_string": b"",
            },
            receive,
        )
        # Same request-id string, different model: that abort is not about our task
        # and must still reach the engine.
        response = await api.abort_request(public, "other-model", task["request_id"])
        assert response.status_code == 200
        abort.assert_awaited_once()
        api._cancel_running_task.assert_called_once()


async def test_abandoned_outcome_error_is_retrieved(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(routes, "SHUTDOWN_EXECUTOR_TIMEOUT", 0.1)
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        jobs = api._app.state.generation_tasks
        entered, gate = asyncio.Event(), asyncio.Event()

        async def outcome(*args):
            entered.set()
            await gate.wait()
            raise RuntimeError("log backend down")

        task = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), timeout=5)
        monkeypatch.setattr(jobs, "_record_outcome", outcome)
        release.set()
        await asyncio.wait_for(entered.wait(), timeout=5)
        # Shutdown abandons the executor while the outcome write is still
        # pending, so only the done callback can retrieve the later failure.
        await asyncio.wait_for(jobs.close(), timeout=2)
        gate.set()

        def logged() -> bool:
            return any(
                "Failed to log generation outcome" in record.getMessage()
                for record in caplog.records
            )

        for _ in range(200):
            with jobs.store.connect() as db:
                row = db.execute(
                    "SELECT status, artifacts FROM tasks WHERE task_id=?",
                    (task["task_id"],),
                ).fetchone()
            if logged() and row["status"] not in ("running", "cancelling"):
                break
            await asyncio.sleep(0.01)
        # The done callback retrieved the error of the abandoned outcome task...
        assert logged()
        # ...and the terminal write still committed the finished result.
        assert row["status"] == "succeeded"
        assert json.loads(row["artifacts"])


async def test_cleanup_sweeps_orphan_artifact_directories(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, *_):
        await client.get(BASE)  # start the store
        store = api._app.state.generation_tasks.store
        old = time.time() - 2 * 3600

        # A crash between create()'s delete commit and the rmtree leaves this
        # behind; so does a failed rmtree in _remove().
        orphan = store.root / "orphan"
        orphan.mkdir()
        (orphan / "0.png").write_bytes(PNG)
        os.utime(orphan, (old, old))

        # A directory whose row still exists belongs to a live task.
        live, _ = store.create(
            "owner", "one", "text_to_image", "demo", {"model": "uid"}
        )
        artifacts = store.root / live["task_id"]
        artifacts.mkdir()
        os.utime(artifacts, (old, old))

        # A directory inside the grace window may belong to a create in flight.
        recent = store.root / "recent"
        recent.mkdir()

        store.cleanup(60)
        assert not orphan.exists()
        assert artifacts.exists()
        assert recent.exists()
