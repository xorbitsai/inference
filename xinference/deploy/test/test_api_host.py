# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import io
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import xoscar as xo

from ...core.system_settings_store import SystemSettingsStore
from ..api_host import (
    API_HOST_ENV,
    DIAGNOSTIC_LIMIT,
    APIDiagnostics,
    APIHost,
    _forward_output,
    _wait_process,
    host_request,
)


@pytest.mark.asyncio
async def test_missing_upgrade_tool_returns_a_host_error(monkeypatch):
    from .. import upgrade

    host = APIHost(MagicMock(), {}, MagicMock())
    host.active = SimpleNamespace(
        executable=sys.executable, version="4.1.0", environment={}
    )
    monkeypatch.setattr(
        upgrade,
        "check_update",
        AsyncMock(side_effect=FileNotFoundError("uv is unavailable")),
    )
    server = await asyncio.start_server(host._connection, "127.0.0.1", 0)
    async with server:
        monkeypatch.setenv(
            API_HOST_ENV,
            json.dumps(
                {"port": server.sockets[0].getsockname()[1], "token": host.token}
            ),
        )
        with pytest.raises(RuntimeError, match="uv is unavailable"):
            await host_request("updates")


def test_live_process_monitor_does_not_starve_an_exited_sibling(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        processes, watchers = [], []
        started = threading.Event()
        try:
            live = subprocess.Popen(
                [sys.executable, "-S", "-c", "import time; time.sleep(60)"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            processes.append(live)
            original_wait = live.wait

            def wait():
                started.set()
                return original_wait()

            monkeypatch.setattr(live, "wait", wait)
            watchers.append(asyncio.create_task(_wait_process(live, APIDiagnostics())))
            deadline = loop.time() + 5
            while not started.is_set() and loop.time() < deadline:
                await asyncio.sleep(0.01)
            assert started.is_set()
            exited = subprocess.Popen(
                [sys.executable, "-S", "-c", "pass"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            processes.append(exited)
            watchers.append(
                asyncio.create_task(_wait_process(exited, APIDiagnostics()))
            )
            assert await asyncio.wait_for(asyncio.shield(watchers[-1]), 5) == 0
            assert live.poll() is None
            assert await asyncio.wait_for(asyncio.to_thread(lambda: True), 5)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
            await asyncio.gather(*watchers, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.asyncio
async def test_process_wait_does_not_starve_serving_executor():
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    process = subprocess.Popen(
        [sys.executable, "-S", "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    waiting = asyncio.create_task(_wait_process(process, APIDiagnostics()))
    try:
        await asyncio.sleep(0.1)
        assert await asyncio.wait_for(asyncio.to_thread(lambda: True), 2)
    finally:
        process.terminate()
        await asyncio.wait_for(waiting, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [RuntimeError("lost serving acknowledgement"), asyncio.TimeoutError()]
)
async def test_failure_after_activation_drains_target_without_terminating(
    tmp_path, error
):
    host = APIHost(
        MagicMock(), {}, SystemSettingsStore(str(tmp_path / "settings.json"))
    )
    source, target = MagicMock(), MagicMock()
    source.environment = {}
    target.observability = {}
    target.wait = AsyncMock(side_effect=[None, error])
    target.send = AsyncMock()
    target.process.poll.return_value = None
    target.exited = asyncio.get_running_loop().create_future()
    host.active = source
    host.spawn = AsyncMock(return_value=target)
    operation = {"requested_executable": None, "python_executable": sys.executable}
    await host.replace(operation)
    assert operation["status"] == "failed"
    assert host.active is source
    target.send.assert_awaited_once_with("activate")
    target.wait.assert_any_await(target.serving)
    target.writer.close.assert_called_once_with()
    target.process.terminate.assert_not_called()
    target.process.kill.assert_not_called()
    source.send.assert_not_called()
    assert not target.exited.cancelled()


@pytest.mark.asyncio
async def test_exited_process_does_not_wait_for_descendant_pipe_holder(tmp_path):
    import psutil

    script = (
        "import subprocess,sys\nfrom pathlib import Path\n"
        "p=subprocess.Popen([sys.executable,'-S','-c','import time; time.sleep(60)'])\n"
        f"Path({str(tmp_path / 'holder')!r}).write_text(str(p.pid))\n"
        "print('last parent output',flush=True)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-S", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    diagnostics = APIDiagnostics()
    try:
        assert await asyncio.wait_for(_wait_process(process, diagnostics), 5) == 0
        assert "last parent output" in diagnostics.read()
        assert process.stdout.closed and process.stderr.closed
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        if (tmp_path / "holder").exists():
            try:
                psutil.Process(int((tmp_path / "holder").read_text())).kill()
            except psutil.NoSuchProcess:
                pass


class Backend(xo.StatelessActor):
    def identity(self):
        return os.getpid()


class Supervisor(xo.StatelessActor):
    def __init__(self, backend):
        super().__init__()
        self.backend = backend

    def get_supervisor_info(self):
        return {"pid": os.getpid()}

    def get_backend(self):
        return self.backend

    def list_models(self):
        return {}

    def update_system_settings(self, settings):
        self.settings = settings

    def get_system_settings(self):
        return self.settings


EXTENSION = """
import asyncio, os, sys
from pathlib import Path
from contextlib import asynccontextmanager
from starlette.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

class Gate:
    def __init__(self, app):
        self.app = app
    async def __call__(self, scope, receive, send):
        gate = dict(scope.get("headers", [])).get(b"x-acceptance-gate")
        if gate:
            root = Path(os.environ["API_GATE_ROOT"])
            name = gate.decode()
            (root / (name + ".entered")).touch()
            while not (root / (name + ".release")).exists():
                await asyncio.sleep(.01)
        await self.app(scope, receive, send)

class Extension:
    name = "api-host-acceptance"
    api_version = 1
    def configure_api(self, context):
        context.app.add_middleware(Gate)
        original = context.app.router.lifespan_context
        @asynccontextmanager
        async def lifespan(app):
            async with original(app) as state:
                if os.getenv("FAIL_API_STARTUP"):
                    raise RuntimeError("deliberate ASGI startup failure")
                root = Path(os.environ["API_GATE_ROOT"])
                if (root / "prepare").exists():
                    (root / "prepared").touch()
                    while (root / "prepare").exists():
                        await asyncio.sleep(.01)
                yield state
        context.app.router.lifespan_context = lifespan
        async def info() -> JSONResponse:
            supervisor = await context.get_supervisor_ref()
            backend = await supervisor.get_backend()
            return JSONResponse({"api_pid": os.getpid(), "backend_pid": await backend.identity()})
        async def stream() -> EventSourceResponse:
            async def chunks():
                yield "start"
                while not Path(os.environ["API_STREAM_RELEASE"]).exists():
                    await asyncio.sleep(.01)
                # Exercise heartbeat comments without waiting for the ping timer.
                yield {"comment": "ping"}
                yield "finish"
            return EventSourceResponse(chunks())
        async def console() -> JSONResponse:
            from xinference.constants import XINFERENCE_HOME
            print(f"api-stdout-{os.getpid()}", flush=True)
            print(f"api-stderr-{os.getpid()}", file=sys.stderr, flush=True)
            return JSONResponse({"cwd": os.getcwd(), "home": str(Path(XINFERENCE_HOME).resolve())})
        context.router.add_api_route("/acceptance/info", info)
        context.router.add_api_route("/acceptance/stream", stream)
        context.router.add_api_route("/acceptance/console", console)

def create(): return Extension()
"""


async def until(function, timeout=30):
    async def wait():
        while True:
            result = await function()
            if result:
                return result
            await asyncio.sleep(0.02)

    return await asyncio.wait_for(wait(), timeout)


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="Inherited API listener requires POSIX")
@pytest.mark.parametrize("control_lost", [False, True])
async def test_api_cutover_preserves_stream_backend_and_failed_startup(
    tmp_path, monkeypatch, capfd, control_lost
):
    from ...api.oauth2.advanced.auth_service import AdvancedAuthService
    from ...api.oauth2.advanced.crypto import get_password_hash
    from ...core.supervisor import SupervisorActor

    (tmp_path / "acceptance_extension.py").write_text(EXTENSION)
    monkeypatch.syspath_prepend(str(tmp_path))
    release = tmp_path / "release"
    source_root = str(Path(__file__).resolve().parents[3])
    pythonpath = os.pathsep.join(
        [str(tmp_path), source_root, os.environ.get("PYTHONPATH", "")]
    )
    target_python = tmp_path / "target-python"
    target_python.write_text(
        "#!/bin/sh\nexport PYTHONPATH="
        + shlex.quote(pythonpath)
        + "\nexec "
        + shlex.quote(sys.executable)
        + ' "$@"\n'
    )
    target_python.chmod(0o700)
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    service_directory = tmp_path / "service"
    service_directory.mkdir()
    monkeypatch.chdir(service_directory)
    monkeypatch.setenv("XINFERENCE_HOME", "home")
    monkeypatch.setenv("XINFERENCE_AUTH_DB_PATH", "identities/auth.db")
    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "true")
    monkeypatch.setenv("XINFERENCE_AUTH_JWT_SECRET_KEY", "api-host-test-secret")
    monkeypatch.setenv("XINFERENCE_AUTH_ENCRYPTION_KEY", "api-host-test-encryption")
    monkeypatch.setenv("XINFERENCE_DISABLE_METRICS", "1")
    monkeypatch.setenv("XINFERENCE_TOKEN_ROUTER_ENABLED", "0")
    monkeypatch.setenv("XINFERENCE_EXTENSIONS", "acceptance_extension:create")
    monkeypatch.setenv("API_STREAM_RELEASE", str(release))
    monkeypatch.setenv("API_GATE_ROOT", str(tmp_path))
    monkeypatch.setenv("XINFERENCE_SYSTEM_SETTINGS_PATH", "home/system-settings.json")
    settings_store = SystemSettingsStore(
        str(service_directory / "home/system-settings.json"),
        environ={"XINFERENCE_MODEL_SRC": "huggingface", "HF_TOKEN": "hf_startup_token"},
    )
    saved = settings_store.get_public()
    saved.update(download_source="modelscope", hf_token="hf_saved_token")
    settings_store.save_public(saved)
    monkeypatch.setenv("XINFERENCE_MODEL_SRC", "modelscope")
    monkeypatch.setenv("HF_TOKEN", "hf_saved_token")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_saved_token")
    auth = AdvancedAuthService(
        str(service_directory / "identities/auth.db"),
        "api-host-test-secret",
        "api-host-test-encryption",
    )
    user_id = auth.db.create_user(
        "existing-admin",
        get_password_hash("password"),
        permissions=["admin", "models:list"],
    )
    api_key = auth.create_api_key_for_user(user_id, name="existing-key")["key"]
    keys = {
        name: auth.create_api_key_for_user(user_id, name=name)
        for name in ("deleted", "disabled", "restricted", "drained")
    }
    credentials = {"username": "existing-admin", "password": "password"}
    token = auth.login(**credentials)["access_token"]
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    async with await xo.create_actor_pool("127.0.0.1", n_process=1) as pool:
        from xoscar.backends.allocate_strategy import RandomSubPool

        backend = await xo.create_actor(
            Backend, address=pool.external_address, allocate_strategy=RandomSubPool()
        )
        backend_pid = await backend.identity()
        supervisor = await xo.create_actor(
            Supervisor,
            backend,
            address=pool.external_address,
            uid=SupervisorActor.default_uid(),
        )
        # The service cwd must remain the relative-path base without shadowing
        # the package selected by a replacement interpreter.
        shadow = service_directory / "xinference"
        shadow.mkdir()
        (shadow / "__init__.py").write_text(
            "raise RuntimeError('cwd package shadow')\n"
        )
        host = APIHost(
            listener,
            {
                "supervisor_address": supervisor.address,
                "host": "127.0.0.1",
                "port": port,
            },
            settings_store,
        )
        stopping = asyncio.Event()
        task = asyncio.create_task(host.run(stopping))
        errors = []
        requests = []
        load = None
        pending_requests = []
        try:

            async def ready():
                if task.done():
                    await task
                return host.active is not None and host.active.serving.is_set()

            await until(ready)
            first_pid = host.active.process.pid
            if control_lost:
                send = host.active.send

                async def fail_drain(command):
                    if command == "drain":
                        raise ConnectionError("Lost source control connection")
                    await send(command)

                monkeypatch.setattr(host.active, "send", fail_drain)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout=10,
                headers={"Authorization": "Bearer " + token},
            ) as client:

                async def check_identity_paths_and_console(pid):
                    login = await client.post("/token", json=credentials)
                    assert login.status_code == 200, login.text
                    models = await client.get(
                        "/v1/models", headers={"Authorization": "Bearer " + api_key}
                    )
                    assert models.status_code == 200, models.text
                    paths = (await client.get("/acceptance/console")).json()
                    assert paths == {
                        "cwd": str(service_directory),
                        "home": str(service_directory / "home"),
                    }
                    stdout, stderr = "", ""

                    async def visible():
                        nonlocal stdout, stderr
                        captured = capfd.readouterr()
                        stdout += captured.out
                        stderr += captured.err
                        return (
                            f"api-stdout-{pid}" in stdout
                            and f"api-stderr-{pid}" in stderr
                        )

                    await until(visible)

                first = (await client.get("/acceptance/info")).json()
                assert first == {"api_pid": first_pid, "backend_pid": backend_pid}
                await check_identity_paths_and_console(first_pid)

                async def traffic():
                    while not stopping.is_set():
                        try:
                            response = await client.get("/acceptance/info")
                            response.raise_for_status()
                            result = response.json()
                            assert result["backend_pid"] == backend_pid
                            requests.append(result["api_pid"])
                        except Exception as error:
                            errors.append(error)
                        await asyncio.sleep(0.005)

                load = asyncio.create_task(traffic())
                async with client.stream("GET", "/acceptance/stream") as response:
                    chunks = (
                        line
                        async for line in response.aiter_lines()
                        if line and not line.startswith(":")
                    )
                    assert await chunks.__anext__() == "data: start"
                    (tmp_path / "prepare").touch()
                    response = await client.post(
                        "/v1/api/relaunch",
                        json={
                            "request_id": "first",
                            "python_executable": str(target_python),
                        },
                    )
                    assert response.status_code == 202, response.text
                    operation = response.json()["operation_id"]

                    async def prepared():
                        return (tmp_path / "prepared").exists()

                    await until(prepared)
                    # These commits happen after the target has constructed
                    # its auth service and settings store, before activation.
                    for name, method, body in [
                        ("deleted", "DELETE", None),
                        ("disabled", "PUT", {"enabled": False}),
                        (
                            "restricted",
                            "PUT",
                            {
                                "model_permissions": [
                                    {
                                        "permission_type": "model_id",
                                        "permission_value": "allowed",
                                    }
                                ]
                            },
                        ),
                    ]:
                        result = await client.request(
                            method, f'/v1/admin/keys/{keys[name]["id"]}', json=body
                        )
                        assert result.status_code == 200, result.text
                    settings_url = "/v1/cluster/system_settings"
                    updated = (await client.get(settings_url)).json()
                    updated.update(
                        download_source="openmind_hub", hf_token="hf_prepare_token"
                    )
                    assert (
                        await client.put(settings_url, json=updated)
                    ).status_code == 200
                    late = dict(
                        updated, download_source="csghub", hf_token="hf_drain_token"
                    )
                    pending_requests = [
                        asyncio.create_task(
                            client.delete(
                                f'/v1/admin/keys/{keys["drained"]["id"]}',
                                headers={"x-acceptance-gate": "late-key"},
                            )
                        ),
                        asyncio.create_task(
                            client.put(
                                settings_url,
                                json=late,
                                headers={"x-acceptance-gate": "late-settings"},
                            )
                        ),
                    ]

                    async def admitted():
                        return all(
                            (tmp_path / (name + ".entered")).exists()
                            for name in ("late-key", "late-settings")
                        )

                    await until(admitted)
                    (tmp_path / "prepare").unlink()

                    async def switched():
                        result = (
                            await client.get(f"/v1/api-relaunches/{operation}")
                        ).json()
                        assert result["status"] != "failed", result
                        return result if result["status"] == "draining" else None

                    current = await until(switched)
                    # SSE shutdown watchers poll every 0.5s in newer versions.
                    await asyncio.sleep(0.7)
                    assert current["target_pid"] != first_pid
                    assert (
                        host.children[
                            next(
                                key
                                for key, child in host.children.items()
                                if child.process.pid == first_pid
                            )
                        ].process.poll()
                        is None
                    )
                    assert (await client.get("/acceptance/info")).json()[
                        "api_pid"
                    ] == current["target_pid"]
                    await check_identity_paths_and_console(current["target_pid"])
                    for name in ("deleted", "disabled"):
                        result = await client.get(
                            "/v1/models",
                            headers={"Authorization": "Bearer " + keys[name]["key"]},
                        )
                        assert result.status_code == 401, result.text
                    result = await client.post(
                        "/v1/completions",
                        json={"model": "forbidden", "prompt": "test"},
                        headers={
                            "Authorization": "Bearer " + keys["restricted"]["key"]
                        },
                    )
                    assert result.status_code == 403, result.text
                    assert (await client.get(settings_url)).json()[
                        "download_source"
                    ] == "openmind_hub"
                    # Both old requests were admitted before the switch and
                    # commit only while the source is draining.
                    for name in ("late-key", "late-settings"):
                        (tmp_path / (name + ".release")).touch()
                    for result in await asyncio.gather(*pending_requests):
                        assert result.status_code == 200, result.text
                    result = await client.get(
                        "/v1/models",
                        headers={"Authorization": "Bearer " + keys["drained"]["key"]},
                    )
                    assert result.status_code == 401, result.text
                    public = (await client.get(settings_url)).json()
                    assert public["download_source"] == "csghub"
                    public["download_max_attempts"] += 1
                    assert (
                        await client.put(settings_url, json=public)
                    ).status_code == 200
                    assert settings_store.get().hf_token == "hf_drain_token"
                    assert (
                        await supervisor.get_system_settings()
                        == settings_store.get().to_dict()
                    )
                    result = await client.post(settings_url + "/reset")
                    assert result.json() == settings_store.public_dict(
                        settings_store.get_startup()
                    )
                    assert settings_store.get().download_source == "huggingface"
                    assert not Path(settings_store.path).exists()
                    assert not list(host.directory.glob("*.log"))
                    release.touch()
                    assert [line async for line in chunks] == ["data: finish"]

                async def completed():
                    result = (
                        await client.get(f"/v1/api-relaunches/{operation}")
                    ).json()
                    return result if result["status"] == "succeeded" else None

                await until(completed)
                replay = await client.post(
                    "/v1/api/relaunch",
                    json={
                        "request_id": "first",
                        "python_executable": str(target_python),
                    },
                )
                assert replay.json()["operation_id"] == operation
                assert (await supervisor.get_supervisor_info())["pid"] == os.getpid()
                assert await backend.identity() == backend_pid

                bad = tmp_path / "bad-python"
                bad.write_text(
                    "#!/bin/sh\nexport PYTHONPATH="
                    + shlex.quote(pythonpath)
                    + "\nexport FAIL_API_STARTUP=1\nexec "
                    + shlex.quote(sys.executable)
                    + ' "$@"\n'
                )
                bad.chmod(0o700)
                response = await client.post(
                    "/v1/api/relaunch", json={"python_executable": str(bad)}
                )
                failed_id = response.json()["operation_id"]

                async def failed():
                    result = (
                        await client.get(f"/v1/api-relaunches/{failed_id}")
                    ).json()
                    return result if result["status"] == "failed" else None

                result = await until(failed)
                assert "deliberate ASGI startup failure" in result["error"]
                assert (await client.get("/acceptance/info")).json() == {
                    "api_pid": current["target_pid"],
                    "backend_pid": backend_pid,
                }
                release.unlink()
                async with client.stream("GET", "/acceptance/stream") as response:
                    chunks = (
                        line
                        async for line in response.aiter_lines()
                        if line and not line.startswith(":")
                    )
                    assert await chunks.__anext__() == "data: start"
                    second = (await client.post("/v1/api/relaunch", json={})).json()
                    assert second["python_executable"] == str(target_python)

                    async def second_draining():
                        result = (
                            await client.get(
                                f'/v1/api-relaunches/{second["operation_id"]}'
                            )
                        ).json()
                        return result if result["status"] == "draining" else None

                    await until(second_draining)
                    # Stopping the service during drain must still reap every
                    # child, even when the replacement task is cancelled.
                    stopping.set()
                    await asyncio.sleep(0.1)
                    release.touch()
                    assert [line async for line in chunks] == ["data: finish"]
                assert requests and not errors, errors
        finally:
            (tmp_path / "prepare").unlink(missing_ok=True)
            for name in ("late-key", "late-settings"):
                (tmp_path / (name + ".release")).touch()
            release.touch()
            stopping.set()
            await asyncio.gather(*pending_requests, return_exceptions=True)
            if load is not None:
                await load
            await asyncio.wait_for(task, 40)
            assert all(
                child.process.poll() is not None for child in host.children.values()
            )


def test_operation_replay_conflict_and_one_inflight_upgrade(tmp_path):
    executable = str(tmp_path / "python")
    host = APIHost(MagicMock(), {}, MagicMock())
    host.active = SimpleNamespace(
        executable=executable, version="version", process=MagicMock(pid=1)
    )
    host.operations["one"] = {
        "request_id": "request",
        "requested_executable": executable,
    }
    assert host.create(executable, "request") == host.operations["one"]
    with pytest.raises(RuntimeError, match="different API relaunch"):
        host.create(str(tmp_path / "other-python"), "request")
    host.operation_task = MagicMock(done=lambda: False)
    with pytest.raises(RuntimeError, match="already in progress"):
        host.create()


def test_diagnostics_are_bounded_without_truncating_service_output():
    diagnostics = APIDiagnostics()
    data = b"old output\n" * DIAGNOSTIC_LIMIT + b"latest failure\n"
    destination = io.StringIO()
    _forward_output(io.BytesIO(data), destination, diagnostics)
    assert destination.getvalue() == data.decode()
    assert diagnostics.read() == data[-DIAGNOSTIC_LIMIT:].decode()


def test_supervisor_cli_preserves_startup_baseline(tmp_path):
    path = tmp_path / "settings.json"
    startup = (
        SystemSettingsStore(
            str(path),
            environ={
                "XINFERENCE_MODEL_SRC": "huggingface",
                "HF_TOKEN": "hf_startup_token",
            },
        )
        .get_startup()
        .to_dict()
    )
    saved = dict(startup, download_source="modelscope", hf_token="hf_saved_token")
    path.write_text(json.dumps({"version": 1, "settings": saved}))
    source_root = str(Path(__file__).resolve().parents[3])
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([source_root, os.environ.get("PYTHONPATH", "")]),
        "XINFERENCE_HOME": str(tmp_path / "home"),
        "XINFERENCE_SYSTEM_SETTINGS_PATH": str(path),
        "XINFERENCE_MODEL_SRC": "huggingface",
        "HF_TOKEN": "hf_startup_token",
        "HUGGING_FACE_HUB_TOKEN": "hf_startup_token",
        "XINFERENCE_EXTENSIONS": "",
        "XINFERENCE_AUTH_ADVANCED": "false",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from types import SimpleNamespace
import xoscar as xo
from xinference.deploy import api_host, cmdline

updates = []
async def update(settings):
    updates.append(settings)
async def actor_ref(**kwargs):
    return SimpleNamespace(update_system_settings=update)
xo.actor_ref = actor_ref

async def check_host(self, stopping):
    try:
        assert os.environ["XINFERENCE_MODEL_SRC"] == "modelscope"
        assert self.settings_store.get_startup().download_source == "huggingface"
        assert self.settings_store.get().download_source == "modelscope"
        result = await self.settings("reset")
        assert result["download_source"] == "huggingface"
        assert updates[-1]["hf_token"] == "hf_startup_token"
        print("baseline reset verified", flush=True)
    finally:
        self.listener.close()
api_host.APIHost.run = check_host
cmdline.supervisor.main(args=["--host", "127.0.0.1", "--port", "0"], standalone_mode=False)
""",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        # Cold runtime imports on Windows CI can take longer than 30 seconds.
        timeout=120 if sys.platform == "win32" else 60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "baseline reset verified" in result.stdout
    assert not path.exists()


def test_api_worker_normalizes_legacy_system_settings_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy_system_settings_store,
    settings_api_host,
) -> None:
    from ...core import observability_settings_store, system_settings_store
    from .. import api_worker, utils

    path = tmp_path / "settings.json"
    legacy_store = legacy_system_settings_store(
        str(path),
        environ={
            "XINFERENCE_DOWNLOAD_MAX_ATTEMPTS": str(2**64),
            "XINFERENCE_MODEL_DOWNLOAD_WORKERS": "6",
        },
    )
    baseline = legacy_store.get_startup().to_dict()
    assert baseline["download_max_attempts"] == 2**64
    configuration = tmp_path / "worker.json"
    configuration.write_text(
        '{"supervisor_address": "127.0.0.1:1", "host": "127.0.0.1", '
        '"port": 0, "listener_fd": 0}',
        encoding="utf-8",
    )
    apply = MagicMock()
    monkeypatch.setattr(sys, "argv", ["api_worker", str(configuration)])
    monkeypatch.setattr(utils, "update_all_formatter_addresses", MagicMock())
    monkeypatch.setattr(api_worker, "RESTfulAPI", MagicMock())
    monkeypatch.setattr(api_worker, "inherited_listener", MagicMock())
    monkeypatch.setattr(system_settings_store, "apply_system_settings", apply)
    monkeypatch.setattr(
        observability_settings_store, "apply_observability_settings", MagicMock()
    )

    with settings_api_host(legacy_store):
        api_worker.main()

    apply.assert_called_once()
    assert apply.call_args.args[0].to_dict() == {**baseline, "download_max_attempts": 3}


def test_api_worker_starts_with_oversized_legacy_host_baseline(
    tmp_path: Path, legacy_observability_host
) -> None:
    configuration = tmp_path / "worker.json"
    configuration.write_text(
        json.dumps(
            {
                "supervisor_address": "127.0.0.1:1",
                "host": "127.0.0.1",
                "port": 0,
                "listener_fd": 0,
            }
        ),
        encoding="utf-8",
    )
    with legacy_observability_host(
        {
            "XINFERENCE_ENABLE_OTEL": "false",
            "XINFERENCE_OTEL_BATCH_EXPORT_SCHEDULE_DELAY": str(2**53),
            "XINFERENCE_OTEL_MAX_QUEUE_SIZE": str(2**53),
            "XINFERENCE_OTEL_MAX_EXPORT_BATCH_SIZE": "4096",
            "XINFERENCE_OTEL_METRIC_EXPORT_INTERVAL": "72000",
        }
    ) as host:
        baseline = host.observability_settings("baseline")["opentelemetry"]
        assert baseline["otel_batch_export_schedule_delay"] == 2**53
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
from fastapi.testclient import TestClient
from xinference.deploy import api_worker

def check_settings(self, sockets=None):
    runtime = self.api._observability_settings_store.get_runtime().opentelemetry
    assert runtime.otel_batch_export_schedule_delay == 5000
    assert runtime.otel_max_queue_size == runtime.otel_max_export_batch_size == 4096
    response = TestClient(self.api._app).get("/v1/cluster/observability_settings")
    assert response.status_code == 200, response.text
    settings = response.json()["opentelemetry"]
    assert settings["otel_batch_export_schedule_delay"] == 5000
    assert settings["otel_max_queue_size"] == runtime.otel_max_queue_size
    assert settings["otel_max_export_batch_size"] == runtime.otel_max_export_batch_size
    assert settings["otel_metric_export_interval"] == 72000

api_worker.inherited_listener = lambda fd: None
api_worker.HostedServer.run = check_settings
api_worker.main()
""",
                str(configuration),
            ],
            env={
                **os.environ,
                "XINFERENCE_HOME": str(tmp_path / "home"),
                "XINFERENCE_SYSTEM_SETTINGS_PATH": host.settings_store.path,
                "XINFERENCE_AUTH_ADVANCED": "false",
                "XINFERENCE_DISABLE_METRICS": "1",
                "XINFERENCE_EXTENSIONS": "",
            },
            capture_output=True,
            text=True,
            timeout=300,  # Includes cold REST API imports on Windows.
        )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.asyncio
async def test_startup_timeout_does_not_bound_api_drain(tmp_path, monkeypatch):
    from .. import api_host

    monkeypatch.setattr(api_host, "STARTUP_TIMEOUT", 0.05)
    host = APIHost(
        MagicMock(), {}, SystemSettingsStore(str(tmp_path / "settings.json"))
    )
    exited = asyncio.get_running_loop().create_future()
    source = api_host.APIProcess(
        "source",
        MagicMock(**{"poll.return_value": None}),
        sys.executable,
        {},
        APIDiagnostics(),
        exited,
        writer=MagicMock(),
    )

    async def drain(command):
        async def finish():
            await asyncio.sleep(0.15)
            source.draining.set()
            await asyncio.sleep(0)
            exited.set_result(0)

        asyncio.get_running_loop().create_task(finish())

    source.send = drain
    target = MagicMock(observability={})
    target.wait, target.send = AsyncMock(), AsyncMock()
    host.active = source
    host.spawn = AsyncMock(return_value=target)
    operation = {"requested_executable": None, "python_executable": sys.executable}
    await host.replace(operation)
    assert operation["status"] == "succeeded", operation.get("error")
    assert host.active is target
    # A drain wait that timed out would fall back to closing the control link.
    source.writer.close.assert_not_called()
