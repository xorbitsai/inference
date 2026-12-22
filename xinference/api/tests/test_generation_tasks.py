# CI: linux
import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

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
        describe_model=AsyncMock(return_value={"model_name": "model"}),
        get_progress_snapshot=AsyncMock(return_value={"progress": 0.25}),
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
        if hasattr(routes.FileResponse, "_parse_range_header"):
            multi = await client.get(
                artifact["url"], headers={"Range": "bytes=0-1,8-11"}
            )
            assert multi.status_code == 206
            assert multi.headers["content-type"].startswith("multipart/byteranges;")
            for start, end in [(0, 1), (8, 11)]:
                part = f"Content-Range: bytes {start}-{end}/{len(content)}\r\n\r\n".encode()
                assert part + content[start : end + 1] + b"\r\n" in multi.content
            for header, code in [("bytes=9999-", 416), ("other=0-1", 400)]:
                invalid = await client.get(artifact["url"], headers={"Range": header})
                assert invalid.status_code == code
            stale = await client.get(
                artifact["url"], headers={"Range": "bytes=0-1", "If-Range": '"stale"'}
            )
            assert stale.status_code == 200
            assert stale.content == content
        assert len(calls) == 1
        api.abort_request.assert_not_called()

        assert (await client.delete(url)).status_code == 204
        assert (await client.get(url)).status_code == 404
        assert (await client.get(artifact["url"])).status_code == 404
        assert (await client.get(BASE)).json()["items"] == []


async def test_duplicate_and_competing_submissions(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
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
        api._get_supervisor_ref.return_value.describe_model.side_effect = ValueError(
            "gone"
        )
        retry = await client.post(BASE, json=payload)
        assert retry.json()["task_id"] == first.json()["task_id"]
        assert (
            await client.post(BASE, json=dict(payload, model_name="other"))
        ).status_code == 409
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
        "Authorization: Bearer private",
        "api_key=private",
        "input_value='private'",
    ):
        error = routes.HTTPException(500, message)
        assert routes._failure_reason(error) == "Generation failed (HTTP 500)"
    assert routes._failure_reason(RuntimeError("private")) == "Generation failed"
    oom = routes.HTTPException(500, "CUDA out of memory. Tried to allocate 2 GiB")
    assert routes._failure_reason(oom) == "GPU out of memory"


async def test_abort_and_failure_release_slot(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        task = (await client.post(BASE, json=_payload())).json()
        url = f"{BASE}/{task['task_id']}"
        await asyncio.wait_for(started.wait(), timeout=5)
        response = await client.post(f"{url}/cancel")
        assert response.is_success, response.text
        jobs = api._app.state.generation_tasks
        assert not jobs.invocations[task["task_id"]].task.done()
        # Simulate the engine finishing cooperative cancellation after DONE.
        jobs.invocations[task["task_id"]].task.cancel()
        await asyncio.gather(jobs.running[task["task_id"]], return_exceptions=True)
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

        async def generate_media(operation, params, *, expected_model_name):
            assert expected_model_name == "model"
            assert operation == kind
            return await method(**params)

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
        old = (await client.post(BASE, json=payload)).json()
        rejected = await _wait_for_status(client, BASE + "/" + old["task_id"], "failed")
        assert "Upgrade the worker" in rejected["error"]
        assert method.await_count == 1
        model.generate_media = generate_media
        payload["client_request_id"] = str(uuid4())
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
        closing = asyncio.create_task(jobs.close())
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        await closing
        assert (await client.get(url)).json()["status"] == "interrupted"
        assert len(calls) == 1


async def test_noop_abort_keeps_slot_until_engine_finishes(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, calls):
        from xinference.api import restful_api

        monkeypatch.setattr(
            restful_api, "actor_call", AsyncMock(return_value={"msg": "NO_OP"})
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
        "Ideogram-4.6-dev",
        "ideogram46",
        "Qwen-Image",
    ],
)
async def test_negative_prompt_support(name):
    body = _payload()
    body["model_name"] = name
    body["parameters"]["negative_prompt"] = "blur"
    params = routes._parameters(routes.Submission(**body))
    assert json.loads(params["kwargs"]).get("negative_prompt") == (
        "blur" if name == "Qwen-Image" else None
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
        assert audit.args[1] == status


async def test_history_cursor_preserves_active_and_older_tasks(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch, authenticated=True) as (client, api, *_):
        await api._app.state.generation_tasks.start()
        store = api._app.state.generation_tasks.store

        def create(uid):
            return store.create(
                "user:1", uuid4().hex, "text_to_image", "demo", {"model": uid}
            )[0]["task_id"]

        active = create("busy")
        history = set()
        for _ in range(104):
            key = create("other")
            store.finish(key, "succeeded", 3600)
            history.add(key)
        with store.connect() as conn:
            conn.execute(
                "UPDATE tasks SET finished_at=123 WHERE finished_at IS NOT NULL"
            )
        first = (await client.get(BASE)).json()
        ids = [row["task_id"] for row in first["items"]]
        assert ids[0] == active and len(ids) == 101
        store.delete("user:1", ids[-1])
        older = next(iter(history.difference(ids)))
        check = {"check": f"{older},{ids[-1]}"}
        assert (await client.get(BASE, params=check)).json()["missing"] == [ids[-1]]
        other = await client.get(BASE, params=check, headers={"x-user": "2"})
        assert set(other.json()["missing"]) == {older, ids[-1]}
        params = {"cursor": first["next_cursor"]}
        assert (
            await client.get(BASE, params=params, headers={"x-user": "2"})
        ).json() == {"items": []}
        more = (await client.get(BASE, params=params)).json()
        assert "next_cursor" not in more
        assert {row["task_id"] for row in more["items"]} == history.difference(ids)
        assert (await client.get(BASE, params={"cursor": "invalid"})).status_code == 422


async def test_failed_delete_keeps_media(tmp_path):
    import sqlite3

    store = routes.GenerationStore(tmp_path)
    row, _ = store.create(
        "owner", uuid4().hex, "text_to_image", "demo", {"model": "uid"}
    )
    key = row["task_id"]
    files = store.save_media(
        key,
        JSONResponse({"data": [{"b64_json": base64.b64encode(PNG).decode()}]}).body,
        "text_to_image",
    )
    store.finish(key, "succeeded", 3600, files)
    with store.connect() as conn:
        conn.execute(
            "CREATE TRIGGER reject BEFORE DELETE ON tasks BEGIN SELECT RAISE(ABORT, 'busy'); END"
        )
    with pytest.raises(sqlite3.Error):
        store.delete("owner", key)
    assert store.get("owner", key)["status"] == "succeeded"
    assert (tmp_path / key / files[0]["id"]).read_bytes() == PNG


@pytest.mark.parametrize(
    "stop,status,code", [(True, "cancelled", 499), (False, "interrupted", 503)]
)
async def test_retry_cancel_read(tmp_path, monkeypatch, stop, status, code):
    import sqlite3

    async with _client(tmp_path, monkeypatch, authenticated=True) as (
        client,
        api,
        started,
        release,
        *_,
    ):
        api._advanced_auth_service = True
        api._record_admin_audit = Mock()
        jobs = api._app.state.generation_tasks
        task = (await client.post(BASE, json=_payload())).json()
        key = task["task_id"]
        await asyncio.wait_for(started.wait(), 5)
        owner = "user:1"
        if stop:
            assert jobs.store.cancelling(owner, key)
        get = jobs.store.get
        read = Mock(side_effect=[sqlite3.OperationalError("busy"), get(owner, key)])
        monkeypatch.setattr(jobs.store, "get", read)
        if stop:
            jobs.invocations[key].task.cancel()
            await jobs.running[key]
        else:
            release.set()
            await jobs.close()
        assert read.call_count == (2 if stop else 0)
        assert get(owner, key)["status"] == status
        assert api._record_admin_audit.call_args.kwargs["status_code"] == code


async def test_model_lookup_correlation_without_logging(tmp_path, monkeypatch):
    from xinference.api import utils

    monkeypatch.setattr(
        routes.request_log, "XINFERENCE_MODEL_REQUEST_LOG_ENABLED", False
    )
    rpc = AsyncMock(return_value=SimpleNamespace())
    monkeypatch.setattr(utils, "actor_call", rpc)
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        original = api.create_images

        async def generate(request):
            await utils.require_model(api._get_supervisor_ref, "uid")
            return await original(request)

        api.create_images = generate
        task = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), 5)
        release.set()
        await _wait_for_status(client, BASE + "/" + task["task_id"], "succeeded")
        rpc.assert_awaited_once_with(
            api._get_supervisor_ref.return_value,
            "get_model",
            "uid",
            _rpc_correlation_id=task["request_id"],
        )
        assert utils.get_current_model_request_id() is None


def _fixed_actor(adapter):
    from contextlib import nullcontext

    from xinference.core.model import ModelActor

    actor = ModelActor.__new__(ModelActor)
    actor._replica_model_uid = "demo-0"
    actor._model = adapter
    actor._model_state = "ready"
    actor._realtime_file_streams = []
    actor._get_progressor = AsyncMock(return_value=nullcontext())
    actor._realtime_runtime = None
    actor._lock = asyncio.Lock()
    actor._running_tasks = {}
    return actor


@pytest.mark.parametrize("shutdown", [False, True])
@pytest.mark.parametrize("async_adapter", [False, True])
async def test_image_stop_retains_slot_until_thread_returns(
    tmp_path, monkeypatch, async_adapter, shutdown
):
    import inspect
    import threading

    from xinference.api import restful_api
    from xinference.core.model import ModelActor

    async with _client(tmp_path, monkeypatch) as (client, api, started, *_):
        actor = _fixed_actor(SimpleNamespace())
        loop = asyncio.get_running_loop()
        release = threading.Event()

        def sample(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(10)
            return {"data": [{"b64_json": base64.b64encode(PNG).decode()}]}

        async def generate(request):
            key = json.loads((await request.json())["kwargs"])["request_id"]

            async def threaded(*args, **kwargs):
                return await asyncio.to_thread(sample, *args, **kwargs)

            actor._model.text_to_image = threaded if async_adapter else sample
            # Exercise the real image entry and thread wrapper without metrics.
            actor.text_to_image = inspect.unwrap(ModelActor.text_to_image).__get__(
                actor
            )
            result = await actor.generate_media(
                "text_to_image", {"prompt": "sunset", "request_id": key}
            )
            return JSONResponse(json.loads(result))

        async def abort(supervisor, method, uid, key, duration, **kwargs):
            assert method == "abort_request"
            return {"msg": await actor.abort_request(key, duration)}

        api.create_images = generate
        monkeypatch.setattr(restful_api, "actor_call", abort)
        api._cancel_running_task = Mock()
        api.abort_request = restful_api.RESTfulAPI.abort_request.__get__(api)
        task = (await client.post(BASE, json=_payload())).json()
        url = BASE + "/" + task["task_id"]
        try:
            await asyncio.wait_for(started.wait(), 5)
            jobs = api._app.state.generation_tasks
            if shutdown:
                closing = asyncio.create_task(jobs.close())
                await asyncio.sleep(0)
                assert not closing.done()
                assert (await client.get(url)).json()["status"] == "running"
            else:
                result = (await client.post(url + "/cancel")).json()
                assert result["status"] == "cancelling"
                assert result["error"] == "abort_unsupported"
            api._cancel_running_task.assert_not_called()
            assert actor._lock.locked()
            if shutdown:
                from fastapi import HTTPException

                with jobs.store.connect() as conn:
                    owner = conn.execute("SELECT owner FROM tasks").fetchone()[0]
                replacement = routes.GenerationStore(jobs.root)
                with pytest.raises(HTTPException) as conflict:
                    replacement.create(
                        owner, "another", "text_to_image", "demo", {"model": "uid"}
                    )
                assert conflict.value.status_code == 409
            else:
                assert (await client.post(BASE, json=_payload())).status_code == 409
        finally:
            release.set()
        if shutdown:
            await closing
        await _wait_for_status(client, url, "interrupted" if shutdown else "succeeded")
        assert not actor._dispatched_media_requests
        assert not actor._lock.locked()


async def test_media_delete_is_retried_after_restart(tmp_path, monkeypatch):
    from xinference.api import generation_store

    store = routes.GenerationStore(tmp_path)
    row, _ = store.create(
        "owner", uuid4().hex, "text_to_image", "demo", {"model": "uid"}
    )
    key = row["task_id"]
    (tmp_path / key).mkdir()
    store.finish(key, "succeeded", 3600)
    with monkeypatch.context() as patch:
        patch.setattr(
            generation_store.shutil, "rmtree", Mock(side_effect=PermissionError())
        )
        store.delete("owner", key)
    assert store.recent("owner")["items"] == []
    assert (tmp_path / key).exists()
    reopened = routes.GenerationStore(tmp_path)
    reopened.cleanup(3600)
    assert not (tmp_path / key).exists()
    with reopened.connect() as conn:
        assert not conn.execute("SELECT * FROM pending_removals").fetchall()


@pytest.mark.parametrize("kind", ["text_to_image", "text_to_video"])
async def test_abort_before_registration(tmp_path, monkeypatch, kind):
    import inspect

    from xinference.core.exceptions import RequestIdConflictError
    from xinference.core.model import ModelActor

    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        api._advanced_auth_service = True
        api._record_admin_audit = Mock()
        sample = Mock()
        actor = _fixed_actor(
            SimpleNamespace(text_to_video=sample, text_to_image=sample)
        )

        async def early_abort(request, uid, key):
            return JSONResponse({"msg": await actor.abort_request(key, 30)})

        api.abort_request = early_abort

        async def generate(request):
            key = json.loads((await request.json())["kwargs"])["request_id"]
            started.set()
            await release.wait()
            try:
                await inspect.unwrap(getattr(ModelActor, kind))(
                    actor, "sunset", request_id=key
                )
            except RequestIdConflictError as exc:
                import io
                import pickle

                import cloudpickle

                class OldConflict(Exception):
                    pass

                class OldReceiver(pickle.Unpickler):
                    def find_class(self, module, name):
                        if module == RequestIdConflictError.__module__:
                            # The old API only has the original conflict type.
                            assert name == "RequestIdConflictError"
                            return OldConflict
                        return super().find_class(module, name)

                # Xoscar sends both the exception class and the instance.
                payload = cloudpickle.dumps((type(exc), exc))
                cls, error = OldReceiver(io.BytesIO(payload)).load()
                assert cls is type(error) is OldConflict
                assert error.args == exc.args
                from xoscar.backends.message import ErrorMessage

                cls, received = cloudpickle.loads(payload)
                wrapped = ErrorMessage(
                    address="worker", pid=1, error_type=cls, error=received
                ).as_instanceof_cause()
                assert wrapped.aborted
                assert not getattr(RequestIdConflictError(), "aborted", False)
                raise routes.request_log.InferenceRequestRejected(
                    409, wrapped.client_message, reason="request_id_conflict"
                ) from wrapped
            finally:
                actor._running_tasks[key].cancel()
            raise AssertionError("admission should reject a stopped request")

        api.create_images = api.create_videos = generate
        task = (await client.post(BASE, json=_payload(kind))).json()
        url = BASE + "/" + task["task_id"]
        await asyncio.wait_for(started.wait(), 5)
        assert (await client.post(url + "/cancel")).json()["status"] == "cancelling"
        release.set()
        result = await _wait_for_status(client, url, "cancelled")
        sample.assert_not_called()
        assert not result["error"]
        assert api._record_admin_audit.call_args.kwargs["status_code"] == 499


async def test_stop_video_waiting_for_lock():
    import inspect

    from xinference.core.model import ModelActor

    sample = Mock()
    actor = _fixed_actor(SimpleNamespace(text_to_video=sample))
    async with actor._lock:
        call = asyncio.create_task(
            inspect.unwrap(ModelActor.text_to_video)(
                actor, "sunset", request_id="waiting"
            )
        )
        await asyncio.sleep(0)
        assert actor._running_tasks["waiting"] is call
        assert await actor.abort_request("waiting", 0) == "DONE"
        with pytest.raises(asyncio.CancelledError):
            await call
    sample.assert_not_called()


@pytest.mark.parametrize("before_open", [False, True])
async def test_delete_during_artifact_download(tmp_path, monkeypatch, before_open):
    async with _client(tmp_path, monkeypatch) as (client, _, started, release, _):
        item = (await client.post(BASE, json=_payload())).json()
        release.set()
        url = BASE + "/" + item["task_id"]
        task = await _wait_for_status(client, url, "succeeded")
        artifact = task["artifacts"][0]["url"]
        original = routes.anyio.open_file
        opening, resume = asyncio.Event(), asyncio.Event()

        async def delayed(*args, **kwargs):
            handle = None if before_open else await original(*args, **kwargs)
            opening.set()
            await resume.wait()
            return handle or await original(*args, **kwargs)

        monkeypatch.setattr(routes.anyio, "open_file", delayed)
        download = asyncio.create_task(
            client.get(artifact, headers={"Range": "bytes=2-7"})
        )
        try:
            await asyncio.wait_for(opening.wait(), 5)
            assert (await client.delete(url)).status_code == 204
        finally:
            resume.set()
        response = await download
        if before_open:
            assert response.status_code == 404
        elif not hasattr(routes.FileResponse, "_parse_range_header"):
            assert response.status_code == 200
            assert response.content == PNG
        else:
            assert response.status_code == 206
            assert response.content == PNG[2:8]
            assert response.headers["content-range"] == f"bytes 2-7/{len(PNG)}"
        assert (await client.get(artifact)).status_code == 404


@pytest.mark.parametrize("code", [400, 429])
async def test_rejection_code_in_log_and_audit(tmp_path, monkeypatch, code):
    log = AsyncMock()
    monkeypatch.setattr(
        routes.request_log.ModelRequestLoggingRoute, "_log_response", log
    )
    async with _client(tmp_path, monkeypatch) as (client, api, *_):
        api._advanced_auth_service = True
        api._record_admin_audit = Mock()
        api.create_images = AsyncMock(
            side_effect=routes.HTTPException(code, "Rejected")
        )
        job = (await client.post(BASE, json=_payload())).json()
        await _wait_for_status(client, BASE + "/" + job["task_id"], "failed")
        assert api._record_admin_audit.call_args.kwargs["status_code"] == code
        assert log.await_args.args[5] == code


async def test_shutdown_overrides_unsupported_stop(tmp_path, monkeypatch):
    async with _client(tmp_path, monkeypatch) as (client, api, started, release, _):
        api._advanced_auth_service = True
        api._record_admin_audit = Mock()
        api.abort_request = AsyncMock(return_value=JSONResponse({"msg": "NO_OP"}))
        job = (await client.post(BASE, json=_payload())).json()
        await asyncio.wait_for(started.wait(), 5)
        url = BASE + "/" + job["task_id"]
        assert (await client.post(url + "/cancel")).json()[
            "error"
        ] == "abort_unsupported"
        jobs = api._app.state.generation_tasks
        closing = asyncio.create_task(jobs.close())
        await asyncio.sleep(0)
        release.set()
        await closing
        assert api._record_admin_audit.call_args.kwargs["status_code"] == 503
        assert (await client.get(url)).json()["status"] == "interrupted"


@pytest.mark.parametrize("kind", ["text_to_video", "text_to_image"])
async def test_stop_during_progress_registration(kind):
    import inspect

    from xinference.core.model import ModelActor

    sample = Mock()
    actor = _fixed_actor(SimpleNamespace(**{kind: sample}))
    started = asyncio.Event()

    async def wait(_):
        started.set()
        await asyncio.Event().wait()

    actor._get_progressor = wait
    call = asyncio.create_task(
        inspect.unwrap(getattr(ModelActor, kind))(actor, "cat", request_id="register")
    )
    await asyncio.wait_for(started.wait(), 5)
    await actor.abort_request("register", 0)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, 2)
    sample.assert_not_called()


async def test_stop_before_adapter_task_starts(monkeypatch):
    import inspect

    from xinference.core.model import ModelActor

    sample = AsyncMock()
    actor = _fixed_actor(SimpleNamespace(text_to_image=sample))
    actor.text_to_image = inspect.unwrap(ModelActor.text_to_image).__get__(actor)
    create = asyncio.create_task

    def schedule(coro, **kwargs):
        if coro.__name__ == "dispatch":
            create(actor.abort_request("batch", 0))
        return create(coro, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", schedule)
    with pytest.raises(asyncio.CancelledError):
        await create(
            actor.generate_media(
                "text_to_image", {"prompt": "cat", "request_id": "batch"}
            )
        )
    sample.assert_not_called()


async def test_media_rpc_registers_before_admission_and_preserves_context():
    from xinference.core.rpc_context import (
        correlate_model_ref,
        get_current_rpc_metadata,
    )

    actor = _fixed_actor(None)

    async def video(request_id):
        assert actor._running_tasks[request_id] is asyncio.current_task()
        return get_current_rpc_metadata()

    actor.text_to_video = video
    ref = correlate_model_ref(actor, "http-id")
    meta = await ref.generate_media("text_to_video", {"request_id": "job-id"})
    assert meta.correlation_id == "http-id"
    assert meta.operation_request_id == "job-id"


async def test_public_abort_stops_serial_image_samples():
    import inspect

    from xinference.core.model import ModelActor

    entered, release = asyncio.Event(), asyncio.Event()
    samples = []

    async def sample(prompt, n, *args, **kwargs):
        for seed in range(n):
            samples.append(seed)
            entered.set()
            await release.wait()
        return {"data": []}

    actor = _fixed_actor(SimpleNamespace(text_to_image=sample))
    call = asyncio.create_task(
        inspect.unwrap(ModelActor.text_to_image)(actor, "cat", n=2, request_id="public")
    )
    try:
        await asyncio.wait_for(entered.wait(), 3)
        assert await actor.abort_request("public", 0) == "DONE"
    finally:
        release.set()
        await asyncio.gather(call, return_exceptions=True)
    assert call.cancelled()
    assert samples == [0]


async def test_shutdown_stops_detached_lock_waiter(tmp_path, monkeypatch):
    import inspect

    from xinference.core.model import ModelActor

    async with _client(tmp_path, monkeypatch) as (client, api, started, *_):
        sample = AsyncMock()
        actor = _fixed_actor(SimpleNamespace(text_to_image=sample))
        actor.text_to_image = inspect.unwrap(ModelActor.text_to_image).__get__(actor)

        async def generate(request):
            key = json.loads((await request.json())["kwargs"])["request_id"]
            started.set()
            await actor.generate_media(
                "text_to_image", {"prompt": "cat", "request_id": key}
            )

        async def abort(request, uid, key):
            assert request.state.generation_abort
            return JSONResponse({"msg": await actor.abort_request(key, 0)})

        api.create_images = generate
        api.abort_request = AsyncMock(side_effect=abort)
        async with actor._lock:
            job = (await client.post(BASE, json=_payload())).json()
            await asyncio.wait_for(started.wait(), 3)
            await asyncio.wait_for(api._app.state.generation_tasks.close(), 3)
        api.abort_request.assert_awaited_once()
        sample.assert_not_called()
        assert (await client.get(BASE + "/" + job["task_id"])).json()[
            "status"
        ] == "interrupted"


@pytest.mark.parametrize("kind", ["text_to_image", "text_to_video"])
async def test_replaced_model_rejects_stale_submission(tmp_path, monkeypatch, kind):
    async with _client(tmp_path, monkeypatch) as (client, api, _, _, calls):
        api._get_supervisor_ref.return_value.describe_model.return_value = {
            "model_name": "replacement"
        }
        response = await client.post(BASE, json=_payload(kind))
        assert response.status_code == 409
        assert not calls
        assert (await client.get(BASE)).json()["items"] == []


async def test_abort_continues_past_stopping_sibling(monkeypatch):
    from xinference.core.supervisor import SupervisorActor

    supervisor = SimpleNamespace(
        _pd_model_mapping={},
        _model_uid_to_replica_info={"uid": True},
        _iter_active_replica_model_uids=lambda uid: ["first", "second"],
        _replica_model_uid_to_worker={"first": "stopping", "second": "live"},
    )
    call = AsyncMock(side_effect=[ValueError("stopping"), "actor", "DONE"])
    monkeypatch.setattr("xinference.core.supervisor.actor_call", call)
    assert await SupervisorActor.abort_request(supervisor, "uid", "job", 0) == {
        "msg": "DONE"
    }
    assert call.await_args.args == ("actor", "abort_request", "job", 0)
    call.side_effect = [ValueError("stopping"), "actor", "NO_OP"]
    with pytest.raises(ValueError, match="stopping"):
        await SupervisorActor.abort_request(supervisor, "uid", "job", 0)
