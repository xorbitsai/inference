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

import hashlib
import io
import json
import os
import select
import shlex
import signal
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
import requests

from .....client import Client
from .....core.exceptions import RequestQueueFullError
from .....core.supervisor import SupervisorActor
from .....core.utils import build_replica_model_uid
from .....core.worker import WorkerActor
from ....utils import CancellableDownloader
from ...cache_manager import LLMCacheManager
from ...core import create_llm_model_instance
from ...llm_family import CustomLLMFamilyV2, match_llm
from .. import core as strata_core
from .. import terminal
from ..core import StrataChatModel, _check_profile_devices, resolve_strata_profile

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Strata uses POSIX process supervision"
)

_REGISTRATION: dict[str, Any] = {
    "version": 2,
    "model_name": "test-strata",
    "model_lang": ["en"],
    "model_ability": ["chat", "tools"],
    "model_specs": [
        {
            "model_format": "strata",
            "model_size_in_billions": 35,
            "quantization": "Q4",
            "strata_profile": "strata-test.json",
        }
    ],
}

_SERVER = r"""
import argparse
import json
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["serve"])
parser.add_argument("--profile", type=Path, required=True)
parser.add_argument("--host", choices=["127.0.0.1"], required=True)
parser.add_argument("--port", type=int, choices=[0], required=True)
parser.add_argument("--ready-file", type=Path, required=True)
parser.add_argument("--shutdown-timeout", type=int, required=True)
args = parser.parse_args()
profile = json.loads(args.profile.read_text())
mode = profile.get("mode")
key = os.environ["STRATA_API_KEY"]
assert os.environ["STRATA_EXIT_WITH_PARENT"] == "1"
if mode == "timeout":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(profile["record"]).write_text(json.dumps({"pid": os.getpid()}))
if mode == "exit":
    raise SystemExit(17)
if mode == "timeout":
    time.sleep(120)
if mode == "bad-ready-file":
    args.ready_file.write_bytes(b"\xff")
    time.sleep(120)

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.respond(200, {"status": "ok", "loaded": True, "api_key": True,
                           "model": "upstream-id", "max_context": 32768})

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer " + key:
            self.respond(401, {"error": {"message": "authentication required"}})
            return
        assert self.path == "/v1/chat/completions"
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["model"] == "strata-test-uid"
        assert "request_id" not in payload
        prompt = payload["messages"][-1]["content"]
        errors = {
            "reject": (400, "bad Strata request"),
            "busy": (429, "Strata is at capacity"),
            "internal error": (503, "Strata engine is unavailable"),
        }
        if prompt in errors:
            status, message = errors[prompt]
            self.respond(status, {"error": {"message": message}})
            return
        usage = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5,
                 "prompt_tokens_details": {"cached_tokens": 2}}
        completion = {"id": "chatcmpl-test", "model": "upstream-id", "created": 1}
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for choices, final_usage in (
                ([{"index": 0, "delta": {"content": prompt}, "finish_reason": None}], None),
                ([{"index": 0, "delta": {}, "finish_reason": "stop"}], None),
                ([], usage),
            ):
                chunk = dict(completion, object="chat.completion.chunk", choices=choices, usage=final_usage)
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()
                if prompt == "hold stream" and choices and choices[0]["delta"].get("content"):
                    release = args.profile.with_name("release-stream")
                    while not release.exists():
                        time.sleep(0.02)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.respond(200, dict(completion, object="chat.completion", usage=usage, choices=[
                {"index": 0, "message": {"role": "assistant", "content": prompt},
                 "finish_reason": "stop"}
            ]))

server = ThreadingHTTPServer((args.host, args.port), Handler)
record = {"schema_version": 1, "pid": os.getpid(), "bound_port": server.server_port,
          "bound_host": args.host, "api_state": "ready", "model_state": "ready"}
Path(profile["record"]).write_text(json.dumps({**record, "profile": str(args.profile)}))
args.ready_file.write_text(json.dumps(record))
server.serve_forever()
"""


@pytest.fixture
def strata_environment(tmp_path, monkeypatch):
    executable = tmp_path / "strata"
    server = tmp_path / "server.py"
    server.write_text(_SERVER, encoding="utf-8")
    executable.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(server))} "$@"\n',
        encoding="utf-8",
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("XINFERENCE_STRATA_PROFILE_DIR", str(tmp_path))
    record = tmp_path / "instance.json"
    profile = tmp_path / "strata-test.json"
    profile.write_text(
        json.dumps({"backend": "cpu", "record": str(record)}), encoding="utf-8"
    )
    return profile, record


def test_profile_resolution_rejects_symlink_outside_worker_directory(
    strata_environment,
):
    profile, _ = strata_environment
    assert resolve_strata_profile(profile.name) == profile.resolve()
    link = profile.parent / "outside.json"
    link.symlink_to(sys.executable)
    with pytest.raises(ValueError, match="not found"):
        resolve_strata_profile(link.name)


@pytest.mark.parametrize(
    "backend,mask,quant",
    [
        ("cuda", "CUDA_VISIBLE_DEVICES", "Compact"),
        ("hip", "HIP_VISIBLE_DEVICES", "UD-Q4_K_XL"),
        ("metal", None, "UD-Q4_K_XL"),
    ],
)
@pytest.mark.asyncio
async def test_strata_prepares_once_at_launch(
    strata_environment, monkeypatch, backend, mask, quant
):
    profile, record = strata_environment
    monkeypatch.delenv("XINFERENCE_STRATA_PROFILE_DIR")
    monkeypatch.setattr(
        strata_core, "sys", SimpleNamespace(platform="linux" if mask else "darwin")
    )
    monkeypatch.setattr(
        "xinference.device_utils.get_available_device",
        lambda: "cuda" if mask else "mps",
    )
    monkeypatch.setattr(
        "xinference.device_utils.get_available_device_env_name", lambda: mask
    )
    if mask:
        monkeypatch.setenv(mask, "0,1,2")
    root = profile.parent / "native"
    model = "qwen4-35b-a3b"
    family = match_llm(model, "strata", 35, quant)
    filename = family.model_specs[0].strata_profile
    script = profile.parent / "server.py"
    script.write_text(
        f"""
import json, os, sys
from pathlib import Path
root = Path({str(root)!r})
args = sys.argv[1:]
if args == ["models", "list", "--installed", "--output", "json"]:
    print(json.dumps({{"ok": True, "install_dir": str(root)}}))
    sys.exit(0)
assert args[:3] == ["install", "--", "--yes"]
assert "--no-start" in args
assert args[args.index("--family") + 1] == {model!r}
assert args[args.index("--model") + 1] == {quant!r}
mask = {mask!r}
if mask:
    assert args[-4:] == ["--backend", {backend!r}, "--gpu", "2"]
    assert os.environ[mask] == "2"
with open({str(record)!r}, "x") as f:
    f.write("installed")
(Path(os.environ["STRATA_INSTALL_DIR"]) / {filename!r}).write_text(json.dumps({{"model_name": "{model}-{quant.lower()}", "backend": "{backend}"}}))
"""
    )
    device = "cuda" if mask else "mps"
    placements = strata_core.get_strata_recommendation_placements
    assert placements({(): family}, device, mask)[()]["prepare"]
    assert not root.exists()
    worker = SimpleNamespace(
        _upload_download_progress=Mock(), update_cache_status=AsyncMock()
    )
    for _ in range(2):
        instance, _ = await WorkerActor._download_model_files(
            worker,
            operation_uid="strata-test-uid",
            request_id="test",
            download_info=SimpleNamespace(cancel_event=threading.Event()),
            progressor=nullcontext(),
            model_type="LLM",
            model_name=model,
            model_engine="Strata",
            model_format="strata",
            model_size_in_billions=35,
            quantization=quant,
            peft_model_config=None,
            download_hub=None,
            model_path=None,
            model_kwargs={
                "enable_virtual_env": True,
                "_xinference_model_env": {"CUDA_VISIBLE_DEVICES": "0"},
            },
            completion_stage="loading",
            model_env={mask: "2"} if mask else {},
        )
        assert instance.model_path == str(root / filename)
        assert "vision" not in instance.model_family.model_ability
    assert record.read_text() == "installed"
    assert not placements({(): family}, device, mask)[()].get("prepare")


@pytest.mark.parametrize(
    "backend,mask,build",
    [
        ("cuda", "CUDA_VISIBLE_DEVICES", "Compact"),
        ("hip", "HIP_VISIBLE_DEVICES", "UD-Q4_K_XL"),
    ],
)
def test_strata_shared_install_uses_each_replicas_gpu(
    strata_environment, monkeypatch, backend, mask, build
):
    from concurrent.futures import ThreadPoolExecutor

    profile, record = strata_environment
    root = profile.parent / "native"
    monkeypatch.delenv("XINFERENCE_STRATA_PROFILE_DIR")
    monkeypatch.setattr(strata_core, "_profile_directory", lambda *_: root)
    monkeypatch.setattr(strata_core, "_prepare_backend", lambda *_: backend)
    monkeypatch.setattr(strata_core, "XINFERENCE_LOG_DIR", str(profile.parent))
    family = match_llm("qwen4-35b-a3b", "strata", 35, build)
    path = root / family.model_specs[0].strata_profile
    # The second worker starts after the native installer saves its GPU,
    # while the first launch is still waiting for setup to finish.
    ready = profile.parent / "ready"
    script = profile.parent / "server.py"
    script.write_text(
        f"""
import json, os, sys, time
from pathlib import Path
if sys.argv[1] == "install":
    gpu = int(sys.argv[sys.argv.index("--gpu")+1])
    assert os.environ[{mask!r}] == str(gpu)
    config = dict(backend={backend!r}, gpu=gpu, gpus_asked=True,
                  model_name="qwen4-35b-a3b-{build.lower()}", record={str(record)!r})
    if config["backend"] == "hip":
        config["hip_ordinal"] = gpu
    with open(Path(os.environ["STRATA_INSTALL_DIR"]) / {path.name!r}, "x") as out:
        json.dump(config, out)
    Path({str(ready)!r}).touch()
    time.sleep(0.3)
    sys.exit(0)
"""
        + _SERVER
    )

    def prepare(gpu):
        return strata_core.prepare_strata_profile(family, {mask: str(gpu)})

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(prepare, 0)
        for _ in range(500):
            if ready.exists() or first.done():
                break
            time.sleep(0.01)
        second = pool.submit(prepare, 1)
        assert second.result(timeout=10) == first.result(timeout=10) == path

    original = path.read_bytes()
    assert json.loads(original)["gpu"] == 0
    placement = strata_core.get_strata_recommendation_placements(
        {(): family}, "cuda", mask
    )[()]
    assert not placement.get("prepare")
    assert not placement.get("gpu_indices")
    assert placement["single_gpu"]

    models = []
    configs = []
    try:
        for replica, gpu in enumerate((0, 1, 1)):
            if replica == 2:
                assert prepare(gpu) == path
            monkeypatch.setenv(mask, str(gpu))
            instance = StrataChatModel(f"test-{replica}", family, str(path), {})
            models.append(instance)
            instance.load()
            runtime = Path(json.loads(record.read_text())["profile"])
            assert runtime != path and runtime not in configs
            configs.append(runtime)
            cfg = json.loads(runtime.read_text())
            assert cfg["gpu"] == gpu
            if backend == "hip":
                assert cfg.get("hip_ordinal", gpu) == gpu
            assert path.read_bytes() == original
    finally:
        for model in models:
            model.stop()
    assert not any(p.exists() for p in configs)

    # Explicit directories and edits to a generated profile are operator-owned.
    monkeypatch.setenv("XINFERENCE_STRATA_PROFILE_DIR", str(root))
    with pytest.raises(ValueError, match="allocated GPUs"):
        StrataChatModel("explicit", family, str(path), {}).load()
    monkeypatch.delenv("XINFERENCE_STRATA_PROFILE_DIR")
    path.write_text(json.dumps({**json.loads(original), "gpu": 2, "hip_ordinal": 2}))
    edited = path.read_bytes()
    assert prepare(1) == path
    with pytest.raises(ValueError, match="allocated GPUs"):
        StrataChatModel("edited", family, str(path), {}).load()
    assert path.read_bytes() == edited


@pytest.mark.parametrize(
    "build,ctx_arg", [("Compact", "--max-ctx"), ("UD-Q4_K_XL", "--max-context")]
)
def test_strata_prepared_memory_uses_profile_settings(
    strata_environment, build, ctx_arg
):
    profile, _ = strata_environment
    family = match_llm("qwen4-35b-a3b", "strata", 35, build)
    path = profile.with_name(family.model_specs[0].strata_profile)
    args = [ctx_arg, "32768", "--kv", "q4_0"]

    def memory(**overrides):
        path.write_text(
            json.dumps(
                dict(
                    model_name=f"qwen4-35b-a3b-{build.lower()}",
                    backend="cuda",
                    drafting="off",
                    args=args,
                    **overrides,
                )
            )
        )
        placements = strata_core.get_strata_recommendation_placements(
            {(): family}, "cuda", "CUDA_VISIBLE_DEVICES"
        )
        return placements[()]["memory"]

    small = memory()
    assert small["context"] == 32768
    assert small["kv"] == "q4_0"
    assert memory(user_args=[]) == small
    assert memory(user_args=[ctx_arg, "1048576", "--kv", "fp16"]) is None
    args[-1] = "fp16"
    full = memory()
    assert full["resident_mib"] > small["resident_mib"]
    if build == "UD-Q4_K_XL":
        args.extend(["--kv-resident", "16384"])
        assert memory()["host_mib"] > full["host_mib"]
        assert memory()["resident_mib"] < full["resident_mib"]
    assert memory(vision=True) is None
    assert memory(qwen4_mtp="draft") is None
    assert memory(parallel=2) is None
    args.extend(["--vram-budget", "2048"])
    assert memory() is None


def test_strata_never_prepares_custom_or_operator_profiles(
    strata_environment, monkeypatch
):
    builtin = match_llm("qwen4-35b-a3b", "strata", 35, "Compact")

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected Strata command")

    monkeypatch.setattr(strata_core.subprocess, "run", unexpected)
    with pytest.raises(ValueError, match="not found"):
        strata_core.prepare_strata_profile(builtin)
    monkeypatch.delenv("XINFERENCE_STRATA_PROFILE_DIR")
    custom = CustomLLMFamilyV2.parse_obj(_REGISTRATION)
    with pytest.raises(ValueError, match="XINFERENCE_STRATA_PROFILE_DIR"):
        strata_core.prepare_strata_profile(custom)


def test_strata_cold_start_fails_closed(strata_environment, monkeypatch):
    profile, _ = strata_environment
    family = match_llm("qwen4-35b-a3b", "strata", 35, "Compact")
    monkeypatch.delenv("XINFERENCE_STRATA_PROFILE_DIR")
    monkeypatch.setattr(strata_core, "_profile_directory", lambda *_: profile.parent)
    monkeypatch.setattr(strata_core, "_prepare_backend", lambda *_: "cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with pytest.raises(ValueError, match="one allocated GPU"):
        strata_core.prepare_strata_profile(family)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    (profile.parent / "server.py").write_text("raise SystemExit(9)")
    with pytest.raises(RuntimeError, match="Strata setup failed.*exit code 9"):
        strata_core.prepare_strata_profile(family)
    path = profile.with_name(family.model_specs[0].strata_profile)
    path.write_text("invalid")
    assert not strata_core.get_strata_recommendation_placements(
        {(): family}, "cuda", "CUDA_VISIBLE_DEVICES"
    )
    assert path.read_text() == "invalid"
    monkeypatch.setattr(strata_core.shutil, "which", lambda _: None)
    path.unlink()
    assert not strata_core.get_strata_recommendation_placements(
        {(): family}, "cuda", "CUDA_VISIBLE_DEVICES"
    )


@pytest.fixture
def terminal_bundle(tmp_path, monkeypatch):
    launcher = tmp_path / "launcher"
    launcher.write_text("#!/bin/sh\nexit 0\n")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(launcher, arcname="bin/strata")
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(terminal, "_bundle", lambda: ("strata-test", digest))
    monkeypatch.setattr(terminal, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False)
    monkeypatch.setattr(terminal, "shutil", SimpleNamespace(which=lambda _: None))
    response = Mock(headers={"Content-Length": str(len(data))})
    response.iter_content.return_value = [data]
    get = Mock(return_value=nullcontext(response))
    monkeypatch.setattr(terminal, "requests", SimpleNamespace(get=get))
    return get, response


def test_strata_managed_terminal_installs_once_and_reuses_offline(
    tmp_path, terminal_bundle, monkeypatch
):
    get, _ = terminal_bundle
    venv = str(tmp_path)
    with pytest.raises(ValueError, match="PATH"):
        terminal.ensure_terminal(None)
    assert terminal.find_terminal(venv) is None
    get.assert_not_called()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(terminal.ensure_terminal, [venv, venv]))
    binary = tmp_path / "strata-test" / "bin" / "strata"
    assert results == [str(binary)] * 2
    assert os.access(binary, os.X_OK)
    monkeypatch.setattr(terminal, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True)
    assert terminal.ensure_terminal(venv) == str(binary)
    get.assert_called_once()
    assert terminal.find_terminal(None) is None


def test_strata_managed_terminal_rejects_invalid_or_cancelled_download(
    tmp_path, terminal_bundle, monkeypatch
):
    get, response = terminal_bundle
    venv = str(tmp_path)
    response.iter_content.return_value = [b"truncated"]
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        terminal.ensure_terminal(venv)
    assert terminal.find_terminal(venv) is None
    cancel = threading.Event()

    def chunks():
        cancel.set()
        yield b"interrupted"

    response.iter_content.return_value = chunks()
    with (
        CancellableDownloader(cancelled_event=cancel, cancel_error_cls=RuntimeError),
        pytest.raises(RuntimeError, match="cancel"),
    ):
        terminal.ensure_terminal(venv)
    assert not list(tmp_path.glob(".strata-*/*"))
    assert terminal.find_terminal(venv) is None
    monkeypatch.setattr(terminal, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True)
    with pytest.raises(ValueError, match="PATH"):
        terminal.ensure_terminal(venv)
    assert get.call_count == 2


def test_strata_launch_and_inventory_use_managed_terminal(
    tmp_path, monkeypatch, terminal_bundle
):
    get, _ = terminal_bundle
    family = match_llm("qwen4-35b-a3b", "strata", 35, "Compact")
    profile = tmp_path / family.model_specs[0].strata_profile
    profile.write_text(
        json.dumps({"model_name": "qwen4-35b-a3b-compact", "backend": "cpu"})
    )
    monkeypatch.setenv("XINFERENCE_STRATA_PROFILE_DIR", str(tmp_path))

    def placement():
        return strata_core.get_strata_recommendation_placements(
            {(): family}, "cpu", None, str(tmp_path)
        )[()]

    assert placement()["install_terminal"]
    get.assert_not_called()
    model = create_llm_model_instance(
        "strata-test-uid",
        family.model_name,
        "Strata",
        quantization="Compact",
        enable_virtual_env=True,
        _xinference_strata_venv=str(tmp_path),
        _xinference_strata_executable="/untrusted/path",
    )
    assert model._executable == terminal.find_terminal(str(tmp_path))
    assert placement() == {"device": "cpu"}
    get.assert_called_once()


@pytest.mark.parametrize("operator", [False, True])
def test_strata_cancel_after_config_write_then_retry_on_another_gpu(
    strata_environment, monkeypatch, operator
):
    profile, ready = strata_environment
    root = profile.parent / "native"
    monkeypatch.delenv("XINFERENCE_STRATA_PROFILE_DIR")
    monkeypatch.setattr(strata_core, "_profile_directory", lambda *_: root)
    monkeypatch.setattr(strata_core, "_prepare_backend", lambda *_: "cuda")
    mask = "CUDA_VISIBLE_DEVICES"
    family = match_llm("qwen4-35b-a3b", "strata", 35, "Compact")
    path = root / family.model_specs[0].strata_profile
    (profile.parent / "server.py").write_text(
        f"""
import json, os, time
from pathlib import Path
gpu = int(os.environ[{mask!r}])
path = Path(os.environ["STRATA_INSTALL_DIR"]) / {path.name!r}
cfg = dict(model_name="qwen4-35b-a3b-compact", backend="cuda", gpu=gpu,
           log=str(path.with_suffix(".log")))
path.write_text(json.dumps(cfg))
if gpu == 0:
    Path({str(ready)!r}).write_text(str(path))
    time.sleep(30)
"""
    )
    cancel = threading.Event()

    def install():
        with CancellableDownloader(
            cancelled_event=cancel, cancel_error_cls=RuntimeError
        ):
            strata_core.prepare_strata_profile(family, {mask: "0"})

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(install)
        try:
            for _ in range(500):
                if first.done() or (ready.exists() and ready.read_text()):
                    break
                time.sleep(0.01)
            staged = Path(ready.read_text())
            assert json.loads(staged.read_text())["gpu"] == 0
            assert not path.exists()
            if operator:
                manual = json.dumps(
                    dict(model_name="qwen4-35b-a3b-compact", backend="cuda", gpu=0)
                )
                path.write_text(manual)
        finally:
            cancel.set()
        with pytest.raises(RuntimeError, match="Download cancelled"):
            first.result(timeout=5)

    assert not staged.exists()
    assert not strata_core._profile_marker(path).exists()
    if operator:
        assert strata_core.prepare_strata_profile(family, {mask: "1"}) == path
        assert path.read_text() == manual
        assert not strata_core._profile_marker(path).exists()
        return

    assert not path.exists()
    placements = strata_core.get_strata_recommendation_placements
    assert placements({(): family}, "cuda", mask)[()]["prepare"]
    assert strata_core.prepare_strata_profile(family, {mask: "1"}) == path
    cfg = json.loads(path.read_text())
    assert cfg["gpu"] == 1
    assert cfg["log"] == str(path.with_suffix(".log"))
    assert strata_core._managed_gpu_profile(path, family, cfg)
    assert placements({(): family}, "cuda", mask)[()]["single_gpu"]


def test_strata_publish_preserves_concurrent_operator_config(
    strata_environment, monkeypatch
):
    profile, _ = strata_environment
    root = profile.parent / "native"
    monkeypatch.delenv("XINFERENCE_STRATA_PROFILE_DIR")
    monkeypatch.setattr(strata_core, "_profile_directory", lambda *_: root)
    monkeypatch.setattr(strata_core, "_prepare_backend", lambda *_: "cuda")
    family = match_llm("qwen4-35b-a3b", "strata", 35, "Compact")
    path = root / family.model_specs[0].strata_profile
    settings = profile.parent / "settings.json"
    settings.write_text('{"data_dir": "/existing"}')
    monkeypatch.setenv("STRATA_SETTINGS_FILE", str(settings))
    manual = dict(model_name="qwen4-35b-a3b-compact", backend="cuda", gpu=1)

    def install(filename, args, env):
        private = Path(env["STRATA_SETTINGS_FILE"])
        assert private.read_bytes() == settings.read_bytes()
        private.write_text("{}")
        stage = Path(env["STRATA_INSTALL_DIR"])
        (stage / filename).write_text(json.dumps(dict(manual, gpu=0)))
        path.write_text(json.dumps(manual))

    monkeypatch.setattr(strata_core, "_install_strata_build", install)
    assert (
        strata_core.prepare_strata_profile(family, {"CUDA_VISIBLE_DEVICES": "0"})
        == path
    )
    assert settings.read_text() == '{"data_dir": "/existing"}'
    assert path.read_text() == json.dumps(manual)
    assert not strata_core._profile_marker(path).exists()


def test_strata_cancel_stops_the_installer(monkeypatch):
    processes = []
    popen = subprocess.Popen
    with CancellableDownloader(cancel_error_cls=RuntimeError) as downloader:

        def start(*args, **kwargs):
            process = popen(*args, **kwargs)
            processes.append(process)
            downloader.cancel()
            return process

        monkeypatch.setattr(strata_core.subprocess, "Popen", start)
        with pytest.raises(RuntimeError, match="Download cancelled"):
            strata_core._install_strata_build(
                "unused.json",
                [sys.executable, "-c", "import time; time.sleep(10)"],
                os.environ.copy(),
            )
    assert processes[0].returncode == -signal.SIGKILL


def test_strata_respects_worker_gpu_allocation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    _check_profile_devices({"backend": "cuda", "gpu": [2, 3]})
    with pytest.raises(ValueError, match="allocated GPUs"):
        _check_profile_devices({"backend": "cuda", "gpu": 0})
    with pytest.raises(ValueError, match="allocated GPUs"):
        _check_profile_devices(
            {"backend": "cuda", "env": {"CUDA_VISIBLE_DEVICES": "0"}}
        )


@pytest.mark.parametrize("backend", ["cpu", "metal", "cuda"])
@pytest.mark.parametrize("settings", [{"replicas": 2}, {"split_serve": True}])
def test_strata_rejects_extra_processes_on_all_backends(backend, settings):
    with pytest.raises(ValueError, match="one Strata process per Xinference replica"):
        _check_profile_devices({"backend": backend, **settings})


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"model_ability": ["generate"]}, "must describe a chat model"),
        (
            {
                "model_specs": [
                    {
                        **_REGISTRATION["model_specs"][0],
                        "strata_profile": "../strata.json",
                    }
                ]
            },
            "must be a run config filename",
        ),
        (
            {
                "model_specs": [
                    *_REGISTRATION["model_specs"],
                    {
                        "model_format": "pytorch",
                        "model_size_in_billions": 35,
                        "quantization": "none",
                        "model_id": "test/model",
                    },
                ]
            },
            "must contain only Strata specs",
        ),
    ],
)
def test_strata_registration_rejects_invalid_specs(update, message):
    with pytest.raises(ValueError, match=message):
        CustomLLMFamilyV2.parse_raw(json.dumps({**_REGISTRATION, **update}))


def test_strata_supervisor_keeps_local_specs():
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    specs, hubs = SupervisorActor._get_spec_dicts(None, family, LLMCacheManager)
    assert hubs == ["local"]
    assert specs[0]["model_format"] == "strata"
    assert specs[0]["strata_profile"] == "strata-test.json"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {
                "model_engine": "llama.cpp",
                "model_path": "/local/weights",
                "quantization": "UD-Q4_K_XL",
            },
            "Model not found",
        ),
        (
            {"model_engine": "llama.cpp", "model_format": "strata"},
            "requires a Strata model registration",
        ),
        ({"_xinference_cache_only": True}, "managed by the Strata installation"),
        ({"model_path": "/local/weights"}, "Configure Strata model files"),
        ({"multimodal_projector": "projector.gguf"}, "Configure Strata model files"),
    ],
)
def test_strata_model_factory_guards(options, message):
    kwargs = {"model_engine": "Strata", "quantization": "Compact", **options}
    with pytest.raises(ValueError, match=message):
        create_llm_model_instance(
            "strata-test-uid", "qwen4-35b-a3b", enable_virtual_env=True, **kwargs
        )


@pytest.mark.parametrize(
    ("mode", "timeout", "error", "message"),
    [
        ("exit", 10, RuntimeError, "status 17"),
        ("timeout", 1, TimeoutError, "Timed out"),
        ("bad-ready-file", 10, RuntimeError, "readiness record is not UTF-8"),
    ],
)
def test_failed_strata_start_reaps_process(
    strata_environment, monkeypatch, mode, timeout, error, message
):
    profile, record = strata_environment
    settings = json.loads(profile.read_text())
    profile.write_text(json.dumps({**settings, "mode": mode}))
    monkeypatch.setattr(strata_core, "_SHUTDOWN_TIMEOUT", 0.2)
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    model = StrataChatModel(
        "strata-test-uid-0", family, str(profile), {"strata_startup_timeout": timeout}
    )
    with pytest.raises(error, match=message):
        model.load()
    pid = json.loads(record.read_text())["pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert model._process is None
    assert model._url is None
    model.stop()


def test_strata_stop_kills_helpers_after_the_leader_exits(strata_environment):
    profile, _ = strata_environment
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    model = StrataChatModel("strata-test-uid-0", family, str(profile), {})
    # The helper inherits the pipe. EOF shows the helper closed it, even on a
    # runner whose PID 1 does not promptly reap orphaned children.
    helper = "import time; time.sleep(10)"
    leader = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {helper!r}]); print('ready')"
    with subprocess.Popen(
        [sys.executable, "-c", leader], stdout=subprocess.PIPE, start_new_session=True
    ) as process:
        assert process.stdout.readline() == b"ready\n"
        process.wait(timeout=5)
        assert not select.select([process.stdout], [], [], 0)[0]
        model._process = process
        model.stop()
        assert select.select([process.stdout], [], [], 2)[0]
        assert process.stdout.read(1) == b""


@pytest.mark.asyncio
async def test_strata_reports_an_exited_server(strata_environment):
    profile, _ = strata_environment
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    model = StrataChatModel("strata-test-uid-0", family, str(profile), {})
    model.load()
    try:
        model._process.terminate()
        model._process.wait(timeout=5)
        with pytest.raises(RuntimeError, match="Strata exited .* See the Strata log"):
            await model.async_chat([{"role": "user", "content": "hello"}])
    finally:
        model.stop()


@pytest.mark.asyncio
async def test_strata_preserves_upstream_error_details(strata_environment):
    profile, _ = strata_environment
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    model = StrataChatModel("strata-test-uid", family, str(profile), {})
    model.load()
    try:
        with pytest.raises(RequestQueueFullError, match="Strata is at capacity"):
            await model.async_chat([{"role": "user", "content": "busy"}])
        with pytest.raises(
            RuntimeError, match=r"HTTP 503\): Strata engine is unavailable"
        ):
            await model.async_chat([{"role": "user", "content": "internal error"}])
    finally:
        model.stop()


def test_strata_rejects_lazy_load(strata_environment):
    profile, _ = strata_environment
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    model = StrataChatModel("strata-test-uid-0", family, str(profile), {})
    profile.write_text(json.dumps({"backend": "cpu", "lazy_load": True}))
    with pytest.raises(ValueError, match="lazy_load must be disabled"):
        model.load()


def test_strata_anthropic_tool_controls(strata_environment):
    profile, _ = strata_environment
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    model = StrataChatModel("strata-test-uid-0", family, str(profile), {})
    with pytest.raises(NotImplementedError, match="parallel_tools"):
        model.prepare_anthropic_request(
            [], {"_anthropic_requested_features": ["parallel_tools"]}
        )
    prepared = model.prepare_anthropic_request([], {"tool_choice": "required"})
    assert prepared["generate_config"]["tool_choice"] == "required"


@pytest.mark.asyncio
async def test_strata_times_out_when_stream_stops_sending(
    strata_environment, monkeypatch
):
    profile, _ = strata_environment
    monkeypatch.setattr(strata_core, "_READ_TIMEOUT", 0.5)
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    replica_uid = build_replica_model_uid("strata-test-uid", 0)
    model = StrataChatModel(replica_uid, family, str(profile), {})
    model.load()
    try:
        stream = await model.async_chat(
            [{"role": "user", "content": "hold stream"}], {"stream": True}
        )
        first_chunk = await anext(stream)
        assert first_chunk["choices"][0]["delta"]["content"] == "hold stream"
        with pytest.raises(aiohttp.ServerTimeoutError):
            await anext(stream)
    finally:
        model.stop()


def test_strata_rest_forwards_concurrent_streams(strata_environment, request):
    profile, _ = strata_environment
    endpoint, _ = request.getfixturevalue("setup_real_actor_pool")
    client = Client(endpoint)
    model_name = _REGISTRATION["model_name"]
    client.register_model("LLM", json.dumps(_REGISTRATION), persist=False)
    try:
        uid = client.launch_model(
            model_name=model_name,
            model_uid="strata-test-uid",
            model_engine="Strata",
            n_gpu=None,
        )
        url = f"{endpoint}/v1/chat/completions"
        body = {"model": uid, "stream": True}
        try:
            with requests.post(
                url,
                json={**body, "messages": [{"role": "user", "content": "hold stream"}]},
                stream=True,
                timeout=10,
            ) as first:
                first.raise_for_status()
                lines = first.iter_lines(chunk_size=1)
                try:
                    assert b"hold stream" in next(lines)
                    second = requests.post(
                        url,
                        json={
                            **body,
                            "messages": [{"role": "user", "content": "fast"}],
                        },
                        timeout=10,
                    )
                    second.raise_for_status()
                    second_lines = [
                        line
                        for line in second.iter_lines()
                        if line.startswith(b"data: ")
                    ]
                    second_chunk = json.loads(second_lines[0][6:])
                    assert second_chunk["choices"][0]["delta"]["content"] == "fast"
                    assert second_lines[-1] == b"data: [DONE]"
                finally:
                    profile.with_name("release-stream").touch()
                assert b"data: [DONE]" in list(lines)
        finally:
            client.terminate_model(uid)
    finally:
        client.unregister_model("LLM", model_name)


@pytest.mark.parametrize("builtin", [False, True], ids=["custom", "qwen4"])
def test_strata_rest_launch_chat_and_terminate(strata_environment, request, builtin):
    profile, record = strata_environment
    if builtin:
        for name in ("ud-q4_k_xl", "compact"):
            profile_config = json.loads(profile.read_text(encoding="utf-8"))
            profile_config["model_name"] = f"qwen4-35b-a3b-{name}"
            if name != "compact":
                profile_config["mode"] = "exit"
                profile_config["model_name"] = "incorrect-build"
            profile.with_name(f"strata-qwen4-35b-a3b-{name}.json").write_text(
                json.dumps(profile_config), encoding="utf-8"
            )
    endpoint, _ = request.getfixturevalue("setup_real_actor_pool")
    client = Client(endpoint)
    model_name = "qwen4-35b-a3b" if builtin else _REGISTRATION["model_name"]
    if not builtin:
        client.register_model("LLM", json.dumps(_REGISTRATION), persist=False)
    try:
        registration = next(
            item
            for item in client.list_model_registrations("LLM", detailed=True)
            if item["model_name"] == model_name
        )
        assert "local" in registration["download_hubs"]
        assert any(
            spec["model_format"] == "strata" for spec in registration["model_specs"]
        )
        engines = client.query_engine_by_model_name(model_name, enable_virtual_env=True)
        strata = engines["Strata"][0]
        assert strata["model_format"] == "strata"
        if builtin:
            assert strata["quantizations"] == ["UD-Q4_K_XL", "Compact"]
            assert all(
                spec["model_format"] != "strata"
                for engine, specs in engines.items()
                if engine != "Strata" and isinstance(specs, list)
                for spec in specs
            )
            with pytest.raises(ValueError, match="must identify the model build"):
                create_llm_model_instance(
                    "strata-test-uid",
                    model_name,
                    "Strata",
                    quantization="UD-Q4_K_XL",
                    enable_virtual_env=True,
                )
        else:
            for placement in ({"n_worker": 2}, {"enable_xavier": True}):
                with pytest.raises(
                    RuntimeError, match="requires one worker per replica"
                ):
                    client.launch_model(
                        model_name=model_name, model_engine="Strata", **placement
                    )
        if not builtin:
            recommend_url = f"{endpoint}/v1/models/recommend"
            payload = {"model_name": model_name, "constraints": {"n_gpu": None}}
            response = requests.post(recommend_url, json=payload, timeout=10)
            response.raise_for_status()
            assert response.json()["config"]["model_engine"] == "Strata"
            assert response.json()["config"]["quantization"] == "Q4"
            missing = profile.rename(profile.with_suffix(".disabled"))
            try:
                response = requests.post(recommend_url, json=payload, timeout=10)
                response.raise_for_status()
                assert response.json()["status"] == "no_recommendation"
            finally:
                missing.rename(profile)
        model_uid = client.launch_model(
            model_name=model_name,
            model_uid="strata-test-uid",
            model_engine="Strata",
            quantization="Compact" if builtin else None,
            enable_virtual_env=None if builtin else False,
            n_gpu=None,
        )
        try:
            assert "vision" not in client.describe_model(model_uid)["model_ability"]
            body = {
                "model": model_uid,
                "messages": [{"role": "user", "content": "hello"}],
            }
            url = f"{endpoint}/v1/chat/completions"
            response = requests.post(url, json=body, timeout=10)
            response.raise_for_status()
            assert response.json()["model"] == model_uid
            assert response.json()["choices"][0]["message"]["content"] == "hello"
            assert (
                response.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
            )

            with requests.post(
                url,
                json={
                    **body,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                stream=True,
                timeout=10,
            ) as stream:
                stream.raise_for_status()
                lines = [
                    line for line in stream.iter_lines() if line.startswith(b"data: ")
                ]
            assert lines[-1] == b"data: [DONE]"
            chunks = [json.loads(line[6:]) for line in lines[:-1]]
            assert all(chunk["model"] == model_uid for chunk in chunks)
            assert chunks[0]["choices"][0]["delta"]["content"] == "hello"
            assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 2

            for prompt, code, message in (
                ("reject", 400, "bad Strata request"),
                ("busy", 429, "Rate limit reached"),
                ("internal error", 500, "The chat completion request failed"),
            ):
                body["messages"][0]["content"] = prompt
                response = requests.post(url, json=body, timeout=10)
                assert response.status_code == code
                assert message in response.text
        finally:
            client.terminate_model(model_uid)
        owned = json.loads(record.read_text(encoding="utf-8"))
        if builtin:
            environments = requests.get(
                f"{endpoint}/v1/virtualenvs",
                params={"model_name": model_name, "model_engine": "strata"},
                timeout=10,
            )
            environments.raise_for_status()
            assert environments.json()["list"]
        with pytest.raises(ProcessLookupError):
            os.kill(owned["pid"], 0)
    finally:
        if not builtin:
            client.unregister_model("LLM", model_name)
