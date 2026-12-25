# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Provision the Xinference Assistant on local or existing services."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urlsplit

import click
import httpx
import yaml
from filelock import FileLock, Timeout

from .._compat import BaseModel, Field
from ..constants import (
    XINFERENCE_AUTH_DB_PATH,
    XINFERENCE_HOME,
    XINFERENCE_SYSTEM_SETTINGS_PATH,
    is_auth_advanced,
)
from ..core.assistant_settings import (
    ASSISTANT_ADMISSION_HEADER,
    ASSISTANT_INFERENCE_PATH,
    ASSISTANT_MIN_CONTEXT,
    ASSISTANT_RELAUNCH_MODEL,
    assistant_preferences,
)
from ..core.autostart import (
    ASSISTANT_AUTOSTART_HOLD_ENV,
    assistant_autostart_owner,
    normalize_launch_payload,
)

_RESOURCE = "xinference-assistant"
_AGENT_NAME = "Xinference Assistant"
_AGENT_INSTRUCTIONS = (
    "You are the Xinference Assistant (Xinference 助手). You help users inspect "
    "and manage models and clusters in Xinference. For self-introductions, answer "
    "directly with your assistant name and purpose, in the language of the user's "
    "current message.\n"
    "中文自我介绍可以说「我是 Xinference 助手，帮你查看和管理 Xinference 中的模型与集群。」\n"
    "An English self-introduction can be “I am the Xinference Assistant. "
    "I help you inspect and manage models and clusters in Xinference.”\n\n"
    "For deployment recommendations, call recommend_model directly for the model "
    "the user names, using its catalog name. Do not substitute a running model or "
    "the model powering this assistant. If the tool has no recommendation for "
    "the requested model, say so or ask for clarification. For a recommendation, "
    "copy the engine, format, size, and quantization from its config exactly. "
    "Write size in B, for example model_size_in_billions=2 means 2B. "
    "Do not convert tokens to bytes or size to memory. Leave out memory and other "
    "estimates unless the user asks for them and the result provides them.\n"
    "For running models, use list_running_models and copy the instance IDs and "
    "parameter_size values verbatim. For model launches, check progress before "
    "reporting readiness. Reply briefly in the user's language."
)


class AssistantReuseContextError(click.ClickException):
    """Reject a context change before replacing the published binding."""


class AssistantSettings(BaseModel):
    xagent_url: Optional[str] = None
    xagent_widget_url: Optional[str] = None
    xagent_widget_probe_url: Optional[str] = None
    xagent_executable: str = "xagent"
    xagent_port: int = Field(8000, ge=1, le=65535)
    xinference_url: Optional[str] = None
    binding_file: Optional[Path] = None
    bootstrap: bool = False
    startup_timeout: int = Field(600, gt=0)
    model: dict[str, Any] = Field(default_factory=dict)
    model_alias: str = Field(_RESOURCE, regex=r"^[a-zA-Z0-9_.:-]{1,100}$")
    context_window: Optional[int] = Field(None, ge=ASSISTANT_MIN_CONTEXT)

    class Config:
        extra = "forbid"

    def launch(self) -> dict[str, Any]:
        launch: dict[str, Any] = {
            "model_uid": _RESOURCE,
            "model_name": "qwen3.5",
            "model_type": "LLM",
        }
        if self.model.get("model_name", "qwen3.5") == "qwen3.5":
            launch.update(
                model_engine="llama.cpp",
                model_format="ggufv2",
                model_size_in_billions="0_8",
                quantization="Q4_K_M",
                n_gpu_layers=-1 if sys.platform == "darwin" else 0,
                enable_thinking=False,
                n_parallel=1,
            )
            if self.model.get("model_engine", "llama.cpp") == "llama.cpp":
                launch["n_gpu"] = None
            if self.model.get("context_length") is None:
                launch["n_ctx"] = 65536
        return normalize_launch_payload({**launch, **self.model})


def _write(path: Path, values: dict[str, Any], *, mode: int = 0o600) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            temporary.chmod(mode)
            json.dump(values, output)
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _update_binding(path: Path, **changes: Any) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(changes)
    _write(path, data, mode=0o600 if data.get("shared_secret") else 0o644)


def _url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise click.ClickException("Assistant service URLs must be HTTP(S) base URLs.")
    return value.rstrip("/")


def _local_url(host: str, port: int) -> str:
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _request(client: httpx.Client, method: str, path: str, **kwargs: Any) -> Any:
    response = client.request(method, path, **kwargs)
    if response.is_error:
        # Setup requests may carry credentials in validation errors.
        raise click.ClickException(
            f"{method} {path} returned HTTP {response.status_code}."
        )
    try:
        return response.json()
    except ValueError as error:
        raise click.ClickException(f"{method} {path} did not return JSON.") from error


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _administrator(
    prefix: str, label: str, *, confirm: bool = False
) -> tuple[str, str]:
    user = os.getenv(f"{prefix}_USERNAME")
    password = os.getenv(f"{prefix}_PASSWORD")
    if password:
        return user or "admin", password
    if not sys.stdin.isatty():
        raise click.ClickException(f"Set {prefix}_PASSWORD for unattended setup.")
    return (
        user or click.prompt(f"{label} administrator", default="admin"),
        click.prompt(
            f"{label} administrator password",
            hide_input=True,
            confirmation_prompt=confirm,
        ),
    )


def _xinference_login(
    client: httpx.Client, admin_file: Optional[Path]
) -> dict[str, str]:
    needs_setup = _request(client, "GET", "/v1/admin/setup/status")["needs_setup"]
    if os.getenv("XINFERENCE_ASSISTANT_ADMIN_PASSWORD"):
        admin_file = None
    if needs_setup and admin_file and not admin_file.exists():
        _write(
            admin_file,
            {
                "username": os.getenv("XINFERENCE_ASSISTANT_ADMIN_USERNAME") or "admin",
                "password": secrets.token_urlsafe(32) + "aA1!",
            },
        )
    if admin_file and admin_file.exists():
        credentials = json.loads(admin_file.read_text())
        click.echo(f"Xinference administrator credentials: {admin_file}")
    else:
        user, password = _administrator(
            "XINFERENCE_ASSISTANT_ADMIN", "Xinference", confirm=needs_setup
        )
        credentials = {"username": user, "password": password}
    if needs_setup:
        from ..api.oauth2.advanced.auth_store import create_auth_store

        setup_token = create_auth_store(
            XINFERENCE_AUTH_DB_PATH
        ).get_or_create_setup_token()
        _request(
            client,
            "POST",
            "/v1/admin/setup",
            json={**credentials, "setup_token": setup_token},
        )
    return _bearer(_request(client, "POST", "/token", json=credentials)["access_token"])


def _wait(
    probe: Callable[[], bool],
    timeout: int,
    processes: list[subprocess.Popen],
    target: str,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for process in processes:
            if process.poll() is not None:
                raise click.ClickException(
                    f"A local service exited with status {process.returncode}. "
                    "See the assistant logs under XINFERENCE_HOME."
                )
        try:
            if probe():
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise click.ClickException(f"Timed out waiting for {target}.")


def _start(
    stack: ExitStack,
    command: list[str],
    environment: dict[str, str],
    log: Path,
    url: str,
    cwd: Optional[Path] = None,
) -> subprocess.Popen:
    parsed = urlsplit(url)
    try:
        with socket.create_connection(
            (parsed.hostname or "localhost", parsed.port or 80), timeout=0.5
        ):
            raise click.ClickException(f"{url} is already in use.")
    except OSError:
        pass
    with log.open("a") as output:
        process = subprocess.Popen(
            command,
            env=environment,
            cwd=cwd,
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
        )

    def stop() -> None:
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait()

    stack.callback(stop)
    return process


def _ensure_model(
    xinf: httpx.Client,
    launch: dict[str, Any],
    saved: dict[str, Any],
    state_path: Path,
    timeout: int,
    processes: list[subprocess.Popen],
    admin_file: Optional[Path] = None,
    *,
    wait_ready: bool = True,
) -> str:
    uid = launch["model_uid"]
    progress_path = f"/v1/models/{quote(uid, safe='')}/progress"
    old_launch = saved.get("launch")
    owned = old_launch is not None and old_launch["model_uid"] == uid
    key = saved.get("model_key") if owned else None
    setup_id = saved.get("setup_id") if owned else None
    pending = saved.get("pending_model")
    if pending:
        if pending["launch"] != launch:
            raise click.ClickException(
                "Finish the pending assistant model setup with its original launch configuration before changing it."
            )
        key = pending["model_key"]
    autostart_enabled = False
    if key and not pending:
        summary = xinf.get("/v1/autostart/models/summary", headers=_bearer(key))
        if summary.status_code in (401, 403):
            key = None
        elif summary.is_success:
            autostart_enabled = any(
                item["model_uid"] == uid and item["enabled"]
                for item in summary.json()["models"]
            )

    updating = bool(pending) or old_launch != launch or not key or not autostart_enabled
    if updating:
        admin = _xinference_login(xinf, admin_file)
        if not pending and not owned:
            summary = _request(
                xinf, "GET", "/v1/autostart/models/summary", headers=admin
            )
            if any(item["model_uid"] == uid for item in summary["models"]):
                raise click.ClickException(
                    f"Model UID {uid} already has an autostart entry. Choose an unused assistant model UID."
                )
        if not pending and old_launch != launch:
            details = _request(xinf, "GET", progress_path, headers=admin)
            if details["replicas"]:
                raise click.ClickException(
                    f"Model UID {uid} is already loaded or launching. "
                    + (
                        "Stop it before applying the changed assistant launch configuration."
                        if owned
                        else "Choose an unused assistant model UID."
                    )
                )
        if not key:
            key = _request(
                xinf,
                "POST",
                "/v1/admin/keys",
                headers=admin,
                json={
                    "name": f"Xinference assistant {secrets.token_hex(6)}",
                    "model_permissions": [
                        {"permission_type": "model_id", "permission_value": uid}
                    ],
                },
            )["key"]
        entry = {"enabled": True, "launch": launch}
        if pending or old_launch != launch or setup_id is not None:
            if not pending:
                pending = {
                    "launch": launch,
                    "model_key": key,
                    "setup_id": (
                        setup_id
                        if old_launch == launch and setup_id
                        else secrets.token_hex(16)
                    ),
                }
                saved["pending_model"] = pending
                _write(state_path, saved)
            response = xinf.post(
                "/v1/autostart/models/assistant-claim",
                headers=admin,
                json={
                    **entry,
                    "setup_id": pending["setup_id"],
                    "previous_launch": old_launch,
                    "previous_setup_id": saved.get("setup_id"),
                    "keep_paused": not wait_ready,
                },
            )
            if response.status_code == 409:
                saved.pop("pending_model")
                _write(state_path, saved)
                raise click.ClickException(
                    f"Model UID {uid} is already in use or its autostart configuration changed."
                )
            if response.status_code == 404:
                raise click.ClickException(
                    "The target Xinference cluster needs an upgrade to support assistant model setup."
                )
            if not response.is_success:
                raise click.ClickException(
                    f"Assistant model reservation returned HTTP {response.status_code}."
                )
            setup_id = pending["setup_id"]
        else:
            _request(xinf, "POST", "/v1/autostart/models", headers=admin, json=entry)

    if not isinstance(key, str) or not key:
        raise click.ClickException("Xinference did not provide an assistant model key.")

    last_line = ""
    headers = _bearer(key)
    if setup_id:
        headers["X-Xinference-Assistant-Setup"] = setup_id

    def progress() -> bool:
        nonlocal last_line
        data = _request(xinf, "GET", progress_path, headers=headers)
        message = f"Assistant model  {data['stage']} {data['progress']:.0%}"
        if message != last_line:
            click.echo(message)
            last_line = message
        ready = any(replica.get("status") == "READY" for replica in data["replicas"])
        if not wait_ready and any(
            replica.get("status") not in {"READY", "ERROR"}
            for replica in data["replicas"]
        ):
            raise click.ClickException(
                f"Model UID {uid} is in use by a launch that setup cannot verify."
            )
        if ready and setup_id and data.get("assistant_setup_verified") is not True:
            raise click.ClickException(
                "The target Xinference cluster did not verify the assistant model launch."
            )
        return ready

    if wait_ready:
        _wait(progress, timeout, processes, "the assistant model")
    else:
        progress()
    if updating:
        if old_launch and not owned:
            _request(
                xinf,
                "POST",
                "/v1/autostart/models/assistant-release",
                headers=admin,
                json={
                    "model_uid": old_launch["model_uid"],
                    "owner": assistant_autostart_owner(
                        normalize_launch_payload(old_launch), saved.get("setup_id")
                    ),
                },
            )
        saved.pop("pending_model", None)
        saved.update(launch=launch, model_key=key, setup_id=setup_id)
        _write(state_path, saved)
    return key


def _ensure_xagent(
    xagent: httpx.Client,
    managed: bool,
    saved: dict[str, Any],
    state_path: Path,
    model_alias: str,
    inference_key: str,
    xinference_url: str,
    context_window: int,
    protect_agent: Callable[[int], None],
    *,
    credentials: Optional[dict[str, str]] = None,
    widget_secret: Optional[str] = None,
) -> int:
    if credentials is None:
        if managed and not os.getenv("XAGENT_ASSISTANT_ADMIN_PASSWORD"):
            user, password = "xinference", saved["xagent_password"]
        else:
            user, password = _administrator("XAGENT_ASSISTANT_ADMIN", "Xagent")
        credentials = {"username": user, "password": password}
    if widget_secret is not None:
        capability = xagent.get("/api/integrations/xinference/capabilities")
        try:
            supported = (
                capability.is_success and capability.json().get("agent_binding") is True
            )
        except (ValueError, AttributeError):
            supported = False
        if not supported:
            raise click.ClickException(
                "Upgrade Xagent to a version that supports automatic assistant setup."
            )
    if (managed or widget_secret is not None) and _request(
        xagent, "GET", "/api/auth/setup-status"
    )["needs_setup"]:
        response = _request(xagent, "POST", "/api/auth/setup-admin", json=credentials)
        if not response.get("success"):
            raise click.ClickException("Xagent administrator setup did not complete.")
    login = _request(xagent, "POST", "/api/auth/login", json=credentials)
    if (
        widget_secret is not None
        and (login.get("user") or {}).get("is_admin") is not True
    ):
        raise click.ClickException("Xagent administrator access is required.")
    owner = _bearer(login["access_token"])
    personal = saved.get("xagent_key")
    if personal and xagent.get("/v1/agents", headers=_bearer(personal)).status_code in (
        401,
        403,
    ):
        personal = None
    if not personal:
        personal = _request(xagent, "POST", "/api/me/personal-keys", headers=owner)[
            "full_key"
        ]
        saved["xagent_key"] = personal
        _write(state_path, saved)
    management = _bearer(personal)

    resource = saved["xagent_resource"]
    agent_name = _AGENT_NAME if managed else f"{_AGENT_NAME} ({resource[-8:]})"
    models = _request(xagent, "GET", "/v1/models", headers=management)
    model = next((item for item in models if item["model_id"] == resource), None)
    desired_model = {
        "model_name": model_alias,
        "base_url": xinference_url + ASSISTANT_INFERENCE_PATH,
        "api_key": inference_key,
        "context_window": context_window,
        "abilities": ["chat", "tool_calling"],
    }
    if model:
        if model["model_provider"] != "xinference":
            raise click.ClickException(f"Xagent model ID {resource} is already in use.")
        _request(
            xagent, "PUT", f"/api/models/{resource}", headers=owner, json=desired_model
        )
    else:
        _request(
            xagent,
            "POST",
            "/api/models/register",
            headers=owner,
            json={
                "model_id": resource,
                "model_provider": "xinference",
                "category": "llm",
                **desired_model,
            },
        )
    if model:
        model_id = model["id"]
    else:
        models = _request(xagent, "GET", "/v1/models", headers=management)
        model_id = next(item["id"] for item in models if item["model_id"] == resource)

    url = xinference_url + "/v1/assistant/mcp"
    connectors = _request(xagent, "GET", "/v1/mcp-servers", headers=management)
    connector = next((item for item in connectors if item["name"] == resource), None)
    if not connector:
        connector = _request(
            xagent,
            "POST",
            "/v1/mcp-servers",
            headers=management,
            json={"name": resource, "url": url, "transport": "streamable_http"},
        )
    elif connector["url"] != url:
        _request(
            xagent,
            "PATCH",
            f"/v1/mcp-servers/{connector['id']}",
            headers=management,
            json={"url": url},
        )
    if widget_secret is not None:
        try:
            tools = _request(
                xagent,
                "GET",
                f"/v1/mcp-servers/{connector['id']}/tools",
                headers=management,
            )
            if not tools.get("tools"):
                raise click.ClickException("The connector returned no tools.")
        except (click.ClickException, httpx.HTTPError) as error:
            raise click.ClickException(
                "Xagent could not load the Xinference MCP tools. "
                "Check the Xinference URL and Xagent's private endpoint settings."
            ) from error

    agents = _request(xagent, "GET", "/v1/agents", headers=management)
    agent = next((item for item in agents if item["id"] == saved.get("agent_id")), None)
    if agent is None:
        agent = next((item for item in agents if item["name"] == agent_name), None)
    if agent is None:
        agent = _request(
            xagent,
            "POST",
            "/v1/agents",
            headers=management,
            json={
                "name": agent_name,
                "instructions": _AGENT_INSTRUCTIONS,
                "execution_mode": "balanced",
                "models": {"general": model_id},
                "generate_runtime_key": False,
                "tool_categories": [f"mcp:{resource}"],
            },
        )["agent"]
    agent_id = agent["id"]
    saved["agent_id"] = agent_id
    _write(state_path, saved)
    protect_agent(agent_id)
    if widget_secret is not None:
        _request(
            xagent,
            "PUT",
            f"/api/integrations/xinference/agents/{agent_id}/binding",
            headers=owner,
            json={"connector_id": connector["id"], "shared_secret": widget_secret},
        )
    _request(
        xagent,
        "PATCH",
        f"/v1/agents/{agent_id}",
        headers=management,
        json={"models": {"general": model_id}},
    )
    _request(
        xagent,
        "PUT",
        f"/v1/agents/{agent_id}/connectors",
        headers=management,
        json={"connectors": [resource], "all_connectors": False},
    )
    if not agent.get("widget_enabled"):
        _request(
            xagent,
            "PUT",
            f"/api/agents/{agent_id}",
            headers=owner,
            json={"widget_enabled": True},
        )
    _request(xagent, "POST", f"/api/agents/{agent_id}/publish", headers=owner)
    return agent_id


def prepare_manual_assistant(
    binding: Path,
    state_path: Path,
    *,
    xagent_url: str,
    widget_url: str,
    xinference_url: str,
    credentials: dict[str, str],
    model_uid: str,
    context_window: int,
) -> tuple[int, str]:
    """Prepare a signed Widget binding for an already running model."""
    binding.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    saved = json.loads(state_path.read_text()) if state_path.is_file() else {}
    target = [xagent_url, credentials["username"]]
    if saved and saved["target"] != target:
        raise click.ClickException(
            "Retry with the Xagent service and account used to start this setup."
        )
    saved.setdefault("target", target)
    saved.setdefault("xagent_resource", f"{_RESOURCE}-{secrets.token_hex(4)}")
    inference_key = saved.setdefault("inference_key", secrets.token_urlsafe(32))
    shared_secret = saved.setdefault("shared_secret", secrets.token_urlsafe(48))
    with httpx.Client(base_url=xagent_url, timeout=15, trust_env=False) as xagent:
        _write(
            binding,
            {
                "xagent_url": xagent_url,
                "widget_url": widget_url,
                "manual_model_uid": model_uid,
                "model_alias": _RESOURCE,
                "context_window": context_window,
                "inference_key_hash": hashlib.sha256(
                    inference_key.encode()
                ).hexdigest(),
                "shared_secret": shared_secret,
                "agent_id": saved.get("agent_id"),
                "ready": False,
            },
        )
        agent_id = _ensure_xagent(
            xagent,
            False,
            saved,
            state_path,
            _RESOURCE,
            inference_key,
            xinference_url,
            context_window,
            lambda agent_id: _update_binding(binding, agent_id=agent_id),
            credentials=credentials,
            widget_secret=shared_secret,
        )
    return agent_id, shared_secret


def _terminate_stack(_signal: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def _child_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if name
        not in {
            "XINFERENCE_ASSISTANT_ADMIN_PASSWORD",
            "XAGENT_ASSISTANT_ADMIN_PASSWORD",
        }
    }


def _load_assistant_settings(
    config_path: Optional[str],
) -> tuple[AssistantSettings, dict[str, Any]]:
    try:
        values = yaml.safe_load(Path(config_path).read_text()) if config_path else None
        settings = AssistantSettings.parse_obj({} if values is None else values)
        return settings, settings.launch()
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise click.ClickException(
            f"Invalid assistant configuration. {error}"
        ) from error


def _widget_url(settings: AssistantSettings, xagent_url: str) -> str:
    return _url(
        settings.xagent_widget_url
        or os.getenv("XINFERENCE_ASSISTANT_XAGENT_URL")
        or xagent_url
    )


def _deferred_context_window(launch: dict[str, Any], published: int | None) -> int:
    from ..model.llm.context_length import (
        CONTEXT_LENGTH_KEYS,
        normalize_runtime_positive_int,
    )

    engine = str(launch.get("model_engine", "")).lower()
    requested = normalize_runtime_positive_int(launch.get("context_length"))
    if requested is None:
        requested = normalize_runtime_positive_int(
            launch.get(CONTEXT_LENGTH_KEYS.get(engine, ""))
        )
        if engine == "llama.cpp" and requested is not None:
            slots = normalize_runtime_positive_int(launch.get("n_parallel"))
            if slots is not None:
                requested //= slots
            elif requested >= ASSISTANT_MIN_CONTEXT:
                # Unknown slot count. Keep the minimum budget if the
                # eight-slot estimate is lower and verify it at runtime.
                requested = max(ASSISTANT_MIN_CONTEXT, requested // 8)
    # This cap can reduce the registered budget while the model is paused.
    # Live capacity is still verified before serving with the default model.
    return min(
        published or ASSISTANT_MIN_CONTEXT,
        requested if requested is not None else ASSISTANT_MIN_CONTEXT,
    )


def _provision_assistant(
    xinf: httpx.Client,
    *,
    settings: AssistantSettings,
    launch: dict[str, Any],
    saved: dict[str, Any],
    state_path: Path,
    binding: Path,
    xagent_url: str,
    xinference_url: str,
    widget_probe_url: str,
    managed: bool,
    processes: list[subprocess.Popen],
) -> None:
    protected = False
    model_binding: dict[str, Any]

    def protect_agent(agent_id: int) -> None:
        nonlocal protected
        data = {**model_binding, "agent_id": agent_id, "ready": False, "failed": False}
        if settings.bootstrap:
            data["shared_secret"] = saved["shared_secret"]
        _update_binding(binding, **data)
        protected = True

    with (
        httpx.Client(base_url=xagent_url, timeout=30, trust_env=False) as xagent,
        httpx.Client(base_url=widget_probe_url, timeout=10, trust_env=False) as widget,
        ExitStack() as binding_rollback,
    ):
        _wait(
            lambda: xagent.get("/ready").is_success,
            settings.startup_timeout,
            processes,
            "Xagent",
        )
        click.echo("Xagent           ready")
        if (
            not (managed or settings.bootstrap)
            and _request(xagent, "GET", "/api/auth/setup-status")["needs_setup"]
        ):
            raise click.ClickException(
                "Initialize the existing Xagent administrator before assistant setup."
            )
        previous = json.loads(binding.read_text()) if binding.is_file() else {}
        existing_binding = bool(previous.get("model_alias"))
        if existing_binding and previous.get("ready") is not False:
            _update_binding(binding, ready=False, failed=False)
            binding_rollback.callback(
                _write,
                binding,
                previous,
                mode=0o600 if previous.get("shared_secret") else 0o644,
            )
        status = _request(xinf, "GET", "/v1/assistant")
        inference_key = saved.setdefault("inference_key", secrets.token_urlsafe(32))
        inference_key_hash = hashlib.sha256(inference_key.encode()).hexdigest()
        uid = launch["model_uid"]
        admin_file = state_path.parent / "admin.json" if settings.bootstrap else None
        saved.setdefault(
            "xagent_resource",
            _RESOURCE if saved.get("agent_id") else settings.model_alias,
        )
        runtime_context = None
        verify_default_context = False
        if status.get("reuses_model") and previous.get("model_uid"):
            runtime_context = previous.get("context_window")
            launch_changed = (
                saved.get("launch") != launch
                or bool(saved.get("pending_model"))
                or previous.get("model_setup_id") != saved.get("setup_id")
            )
            verify_default_context = launch_changed or previous.get(
                "verify_default_context", False
            )
            if (
                settings.context_window is not None
                and settings.context_window != runtime_context
            ):
                admin = _xinference_login(xinf, admin_file)
                reuse_uid = _request(
                    xinf, "GET", "/v1/assistant/settings", headers=admin
                ).get("reuse_model_uid")
                if not reuse_uid:
                    raise AssistantReuseContextError(
                        "The selected assistant model changed. Run setup again."
                    )
                try:
                    capacity = _request(
                        xinf,
                        "GET",
                        f"/v1/models/{quote(reuse_uid, safe='')}/runtime",
                        headers=admin,
                    ).get("runtime_context_length")
                except click.ClickException as error:
                    raise AssistantReuseContextError(
                        "The selected assistant model's runtime context is unavailable."
                    ) from error
                if capacity is None or capacity < settings.context_window:
                    raise AssistantReuseContextError(
                        "The selected assistant model cannot serve the requested context_window."
                    )
            if launch_changed:
                if settings.context_window is None:
                    runtime_context = _deferred_context_window(launch, runtime_context)
                    if runtime_context < ASSISTANT_MIN_CONTEXT:
                        raise AssistantReuseContextError(
                            f"The assistant needs at least {ASSISTANT_MIN_CONTEXT} context tokens per request."
                        )
                # Update the paused reservation without waiting for a model
                # that cannot start until the administrator selects Default.
                _ensure_model(
                    xinf,
                    launch,
                    saved,
                    state_path,
                    settings.startup_timeout,
                    processes,
                    admin_file=admin_file,
                    wait_ready=False,
                )
        else:
            model_key = _ensure_model(
                xinf,
                launch,
                saved,
                state_path,
                settings.startup_timeout,
                processes,
                admin_file=admin_file,
            )
            runtime_path = f"/v1/models/{quote(uid, safe='')}/runtime"
            runtime_headers = {**_bearer(model_key), ASSISTANT_ADMISSION_HEADER: "true"}
            needs_runtime_context = (
                str(launch.get("model_engine", "")).lower() == "llama.cpp"
            )

            def read_context() -> bool:
                nonlocal runtime_context
                runtime = _request(xinf, "GET", runtime_path, headers=runtime_headers)
                if runtime.get("assistant_admission_unsupported"):
                    raise click.ClickException(ASSISTANT_RELAUNCH_MODEL)
                if "assistant_admission_verified" not in runtime:
                    raise click.ClickException(
                        "Upgrade the target Xinference API to support assistant model compatibility checks."
                    )
                runtime_context = runtime.get("runtime_context_length")
                return runtime["assistant_admission_verified"] is True and (
                    not needs_runtime_context or runtime_context is not None
                )

            _wait(
                read_context,
                settings.startup_timeout,
                processes,
                "the assistant model's serving context",
            )
            verify_default_context = runtime_context is not None
            if (
                settings.context_window is not None
                and runtime_context is not None
                and settings.context_window > runtime_context
            ):
                raise click.ClickException(
                    "The assistant context_window exceeds the default model's runtime context."
                )
        context_window = (
            settings.context_window or runtime_context or ASSISTANT_MIN_CONTEXT
        )
        if context_window < ASSISTANT_MIN_CONTEXT:
            raise click.ClickException(
                f"The assistant needs at least {ASSISTANT_MIN_CONTEXT} context tokens per request."
            )
        model_binding = {
            "model_uid": uid,
            "model_setup_id": saved.get("setup_id"),
            "model_alias": settings.model_alias,
            "context_window": context_window,
            "verify_default_context": verify_default_context,
            "inference_key_hash": inference_key_hash,
        }
        _write(state_path, saved)

        def binding_ready() -> bool:
            current = _request(xinf, "GET", "/v1/assistant")
            return current["enabled"] or current.get("configured", False)

        # Xagent may change before it acknowledges the update. From here
        # onward, leave a failed binding closed until setup can be retried.
        binding_rollback.pop_all()
        try:
            agent_id = _ensure_xagent(
                xagent,
                managed or settings.bootstrap,
                saved,
                state_path,
                settings.model_alias,
                inference_key,
                xinference_url,
                context_window,
                protect_agent,
            )
            _wait(
                lambda: widget.get(f"/widget/chat/{agent_id}").is_success,
                settings.startup_timeout,
                processes,
                "the Xagent Widget",
            )
            _update_binding(binding, ready=True, failed=False)
            _wait(
                binding_ready,
                settings.startup_timeout,
                processes,
                f"the Xinference API to read the assistant binding at {binding}",
            )
        except (click.ClickException, httpx.HTTPError, OSError):
            if protected or existing_binding:
                _update_binding(binding, ready=False, failed=True)
            raise


def setup_assistant(
    endpoint: str,
    xagent_url: Optional[str],
    config_path: Optional[str],
    binding_file: Optional[Path] = None,
) -> None:
    """Provision the assistant against a running Xinference cluster and Xagent."""
    settings, launch = _load_assistant_settings(config_path)
    endpoint = _url(endpoint)
    xinference_url = _url(settings.xinference_url or endpoint)
    xagent_url = xagent_url or settings.xagent_url
    if not xagent_url:
        raise click.UsageError("Specify --xagent-url or set xagent_url in the config.")
    xagent_url = _url(xagent_url)
    if settings.bootstrap:
        raise click.UsageError(
            "Assistant setup requires initialized Xinference and Xagent services."
        )

    home = Path(XINFERENCE_HOME).resolve() / "assistant"
    binding = Path(
        binding_file
        or settings.binding_file
        or os.getenv("XINFERENCE_ASSISTANT_BINDING_FILE")
        or home / "binding.json"
    ).resolve()
    # Keep administrative setup state out of the shared binding directory.
    binding_key = hashlib.sha256(os.fsencode(binding)).hexdigest()[:16]
    state_dir = home / "existing" / binding_key
    state_path = state_dir / "setup.json"
    try:
        state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        binding.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (
            FileLock(binding.with_name(binding.name + ".lock"), timeout=0),
            httpx.Client(base_url=endpoint, timeout=30, trust_env=False) as xinf,
        ):
            saved = json.loads(state_path.read_text()) if state_path.exists() else {}
            target = {"xinference_endpoint": endpoint, "xagent_url": xagent_url}
            if saved and any(saved.get(name) != url for name, url in target.items()):
                raise click.ClickException(
                    "This assistant binding belongs to different service endpoints. "
                    "Select a binding file for this deployment."
                )
            if binding.exists():
                existing = json.loads(binding.read_text())
                if not isinstance(existing, dict):
                    raise click.ClickException(
                        f"Invalid assistant binding at {binding}."
                    )
                existing_agent_id = existing.get("agent_id")
                if existing_agent_id is not None and existing_agent_id != saved.get(
                    "agent_id"
                ):
                    raise click.ClickException(
                        "This assistant binding already belongs to another setup."
                    )
            if _request(xinf, "GET", "/v1/admin/setup/status")["needs_setup"]:
                raise click.ClickException(
                    "Initialize the existing Xinference administrator before assistant setup."
                )
            mcp = xinf.post(
                "/v1/assistant/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            if not mcp.is_success:
                raise click.ClickException(
                    "Enable the assistant on the Xinference API with its Xagent URLs, "
                    "shared secret and binding file before running setup."
                )
            saved.update(target)
            saved.setdefault("xagent_resource", f"{_RESOURCE}-{secrets.token_hex(4)}")
            _write(state_path, saved)
            _provision_assistant(
                xinf,
                settings=settings,
                launch=launch,
                saved=saved,
                state_path=state_path,
                binding=binding,
                xagent_url=xagent_url,
                xinference_url=xinference_url,
                widget_probe_url=_url(
                    settings.xagent_widget_probe_url
                    or _widget_url(settings, xagent_url)
                ),
                managed=False,
                processes=[],
            )
    except Timeout as error:
        raise click.ClickException(
            f"Assistant setup is already running for {binding}."
        ) from error
    except (httpx.HTTPError, OSError, ValueError) as error:
        raise click.ClickException(f"Assistant setup failed. {error}") from error
    click.echo(f"Assistant        ready  {endpoint}")


def run_assistant_stack(
    host: str,
    port: int,
    log_level: str,
    metrics_host: str,
    metrics_port: Optional[int],
    config_path: Optional[str],
) -> None:
    if not is_auth_advanced():
        raise click.ClickException("The assistant requires Xinference authentication.")
    settings, launch = _load_assistant_settings(config_path)
    endpoint = _local_url(host, port)
    xinference_url = _url(settings.xinference_url or endpoint)
    managed = settings.xagent_url is None
    executable = shutil.which(settings.xagent_executable) if managed else None
    if managed and executable is None:
        raise click.ClickException(
            "Install the assistant-compatible Xagent build or set xagent_executable."
        )
    xagent_url = _url(settings.xagent_url or f"http://127.0.0.1:{settings.xagent_port}")
    widget_url = _widget_url(settings, xagent_url)
    widget_probe_url = _url(settings.xagent_widget_probe_url or widget_url)

    home = Path(XINFERENCE_HOME).resolve() / "assistant"
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    state_path = home / "setup.json"
    binding = (settings.binding_file or home / "binding.json").resolve()
    binding.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    try:
        with (
            FileLock(home / "stack.lock", timeout=0),
            FileLock(binding.with_name(binding.name + ".lock"), timeout=0),
            ExitStack() as stack,
        ):
            previous_handler = signal.signal(signal.SIGTERM, _terminate_stack)
            stack.callback(signal.signal, signal.SIGTERM, previous_handler)
            saved = json.loads(state_path.read_text()) if state_path.exists() else {}
            supplied_secret = os.getenv("XINFERENCE_ASSISTANT_SHARED_SECRET")
            if not (managed or settings.bootstrap) and not (
                supplied_secret or saved.get("shared_secret")
            ):
                raise click.ClickException(
                    "Set XINFERENCE_ASSISTANT_SHARED_SECRET to the existing Xagent widget secret."
                )
            if supplied_secret:
                saved["shared_secret"] = supplied_secret
            secrets_to_keep = {
                "shared_secret": os.getenv("XINFERENCE_ASSISTANT_SHARED_SECRET")
                or secrets.token_urlsafe(48),
                "xagent_password": secrets.token_urlsafe(32),
                "xagent_jwt": secrets.token_urlsafe(48),
                "xagent_encryption": base64.urlsafe_b64encode(
                    secrets.token_bytes(32)
                ).decode(),
            }
            for name, value in secrets_to_keep.items():
                saved.setdefault(name, value)
            if (
                saved.get("xagent_url") not in (None, xagent_url)
                or saved.get("xagent_managed", True) != managed
            ):
                saved.pop("xagent_key", None)
                saved.pop("agent_id", None)
            if not (managed or settings.bootstrap):
                saved.setdefault(
                    "xagent_resource", f"{_RESOURCE}-{secrets.token_hex(4)}"
                )
            saved["xagent_url"] = xagent_url
            saved["xagent_managed"] = managed
            if len(saved["shared_secret"].encode()) < 32:
                raise click.ClickException(
                    "The assistant shared secret must have at least 32 bytes."
                )
            _write(state_path, saved)
            previous_binding = (
                json.loads(binding.read_text()) if binding.exists() else None
            )
            if previous_binding is not None:
                _update_binding(binding, ready=False, failed=False)

            environment = _child_environment()
            environment.pop("XINFERENCE_ASSISTANT_AGENT_ID", None)
            environment.pop(ASSISTANT_AUTOSTART_HOLD_ENV, None)
            old_launch = saved.get("launch")
            preferences = assistant_preferences(Path(XINFERENCE_SYSTEM_SETTINGS_PATH))
            paused = (
                old_launch
                and saved.get("setup_id")
                and preferences.get("reuse_model_uid")
                and preferences.get("dedicated_model_uid") == old_launch["model_uid"]
                and preferences.get("dedicated_setup_id") == saved["setup_id"]
            )
            if old_launch and old_launch != launch and not paused:
                # Hold the old entry until its autostart configuration is updated.
                environment[ASSISTANT_AUTOSTART_HOLD_ENV] = json.dumps(
                    [
                        old_launch["model_uid"],
                        assistant_autostart_owner(
                            normalize_launch_payload(old_launch), saved.get("setup_id")
                        ),
                    ]
                )
            environment.update(
                XINFERENCE_HOME=str(home.parent),
                XINFERENCE_ASSISTANT_XAGENT_URL=widget_url,
                XINFERENCE_ASSISTANT_XAGENT_API_URL=xagent_url,
                XINFERENCE_ASSISTANT_SHARED_SECRET=saved["shared_secret"],
                XINFERENCE_ASSISTANT_BINDING_FILE=str(binding),
            )
            command = [
                sys.executable,
                "-c",
                "from xinference.deploy.cmdline import local; local()",
                "--host",
                host,
                "--port",
                str(port),
                "--log-level",
                log_level,
                "--metrics-exporter-host",
                metrics_host,
            ]
            if metrics_port is not None:
                command.extend(["--metrics-exporter-port", str(metrics_port)])
            processes = [
                _start(stack, command, environment, home / "xinference.log", endpoint)
            ]

            xinf = stack.enter_context(
                httpx.Client(base_url=endpoint, timeout=30, trust_env=False)
            )
            _wait(
                lambda: xinf.get("/v1/admin/setup/status").is_success,
                settings.startup_timeout,
                processes,
                "Xinference",
            )
            click.echo(f"Xinference       ready  {endpoint}")
            try:
                if executable is not None:
                    xagent_home = home / "xagent"
                    xagent_home.mkdir(exist_ok=True, mode=0o700)
                    xagent_env = _child_environment()
                    xagent_env.pop("XAGENT_XINFERENCE_WIDGET_AGENT_ID", None)
                    for name in (
                        "HTTP_PROXY",
                        "HTTPS_PROXY",
                        "ALL_PROXY",
                        "http_proxy",
                        "https_proxy",
                        "all_proxy",
                    ):
                        xagent_env.pop(name, None)
                    host_info = urlsplit(xinference_url)
                    addresses = {
                        str(row[4][0])
                        for row in socket.getaddrinfo(
                            host_info.hostname, host_info.port
                        )
                    }
                    cidrs = ",".join(
                        f"{ip}/{128 if ':' in ip else 32}" for ip in sorted(addresses)
                    )
                    origin = f"{host_info.scheme}://{host_info.netloc}"
                    xagent_env.update(
                        DATABASE_URL=f"sqlite:///{xagent_home / 'xagent.db'}",
                        XAGENT_STORAGE_ROOT=str(xagent_home),
                        XAGENT_UPLOADS_DIR=str(xagent_home / "uploads"),
                        XAGENT_JWT_SECRET=saved["xagent_jwt"],
                        ENCRYPTION_KEY=saved["xagent_encryption"],
                        XAGENT_CELERY_ENABLED="false",
                        XAGENT_MCP_PRIVATE_ENDPOINTS=origin,
                        XAGENT_MCP_PRIVATE_CIDRS=cidrs,
                        XAGENT_MODEL_PRIVATE_ENDPOINTS=origin,
                        XAGENT_MODEL_PRIVATE_CIDRS=cidrs,
                        XAGENT_XINFERENCE_WIDGET_BINDING_FILE=str(binding),
                        XAGENT_XINFERENCE_WIDGET_MCP_URL=xinference_url
                        + "/v1/assistant/mcp",
                        XAGENT_XINFERENCE_WIDGET_SHARED_SECRET=saved["shared_secret"],
                    )
                    processes.append(
                        _start(
                            stack,
                            [
                                executable,
                                "--host",
                                "127.0.0.1",
                                "--port",
                                str(settings.xagent_port),
                            ],
                            xagent_env,
                            home / "xagent.log",
                            xagent_url,
                            xagent_home,
                        )
                    )

                _provision_assistant(
                    xinf,
                    settings=settings,
                    launch=launch,
                    saved=saved,
                    state_path=state_path,
                    binding=binding,
                    xagent_url=xagent_url,
                    xinference_url=xinference_url,
                    widget_probe_url=widget_probe_url,
                    managed=managed,
                    processes=processes,
                )
                click.echo(f"Assistant        ready  {endpoint}")
                _wait(lambda: False, 2**31, processes, "local services")
            except (click.ClickException, httpx.HTTPError, OSError) as error:
                if (
                    isinstance(error, AssistantReuseContextError)
                    and previous_binding is not None
                ):
                    _write(
                        binding,
                        previous_binding,
                        mode=0o600 if previous_binding.get("shared_secret") else 0o644,
                    )
                else:
                    _update_binding(binding, ready=False, failed=True)
                click.echo(f"Assistant unavailable. {error}", err=True)
                if processes[0].poll() is not None:
                    raise
                processes[0].wait()
    except Timeout as error:
        raise click.ClickException(
            "An assistant stack is already using this XINFERENCE_HOME."
        ) from error
