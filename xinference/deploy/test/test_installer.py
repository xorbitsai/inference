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

import importlib.util
import io
import json
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from .. import service as service_module

_script = Path(__file__).resolve().parents[3] / "scripts/manage_install.py"
if not _script.is_file():
    pytest.skip("Installer scripts are not included in wheels", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("manage_install", _script)
assert _spec is not None and _spec.loader is not None
module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(module)


@pytest.fixture
def installer(tmp_path, monkeypatch):
    root = tmp_path / "tools with spaces"
    bins = tmp_path / "bin"
    bins.mkdir()

    def run(args, env=None, check=True):
        if args[:3] == ["uv", "tool", "dir"]:
            output = str(bins if "--bin" in args else root)
            return subprocess.CompletedProcess(args, 0, output, "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(module, "run", run)
    result = module.Installer({"XINFERENCE_BACKEND": "cpu"})
    result.target = "2.0.0"
    result.fail_prepare = False
    result.fail_install = False
    result.fail_start = False
    result.calls = []
    result.running = True
    monkeypatch.setattr(result, "permission", lambda: None)

    def write_environment(environment, bin_dir, version):
        python = module.python_path(environment)
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text(version)
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "xinference").write_text(version)
        (environment / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [{ name = "xinference", extras = ["embedding"] }]\n'
            f'entrypoints = [{{name = "xinference", install-path = {json.dumps(str(bin_dir / "xinference"))}}}]\n'
            '[tool.options]\ntorch-backend = "cpu"\n'
        )

    write_environment(result.environment, bins, "1.0.0")
    (result.environment / "preserve-dependency").write_text("old dependency")

    def info(python, service_pid=0):
        return {
            "version": python.read_text(),
            "python": "/original/python",
            "packages": [f"xinference=={python.read_text()}"],
            "busy": [],
        }

    monkeypatch.setattr(module, "runtime_info", info)

    def find_service():
        result.mode = "user"
        result.config = {
            "host": "127.0.0.1",
            "port": 19997,
            "home": str(tmp_path / "models"),
            "user": "original-account",
            "registered": True,
        }

    monkeypatch.setattr(result, "find_service", find_service)
    monkeypatch.setattr(result, "active", lambda: result.running)

    def install_tool(spec, python, backend, env, *extra):
        staged = "UV_TOOL_DIR" in env
        result.calls.append(("prepare" if staged else "install", spec, python, backend))
        if staged and result.fail_prepare:
            raise RuntimeError("dependency resolution failed")
        write_environment(
            Path(env["UV_TOOL_DIR"]) / "xinference" if staged else result.environment,
            Path(env["UV_TOOL_BIN_DIR"]) if staged else bins,
            result.target,
        )
        if not staged and result.fail_install:
            raise RuntimeError("installation interrupted")

    monkeypatch.setattr(result, "install_tool", install_tool)

    def service(action, *args, python=None):
        version = (python or result.python).read_text()
        result.calls.append((action, version))
        if action == "stop":
            result.running = False
        if action == "start":
            if result.fail_start and version != "1.0.0":
                raise RuntimeError("new service is not ready")
            result.running = True
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(result, "service", service)
    return result


def test_upgrade_prepares_then_stops_and_preserves_service_settings(installer):
    installer.update()
    assert [call[0] for call in installer.calls] == [
        "prepare",
        "stop",
        "install",
        "start",
    ]
    assert installer.calls[0][1:] == (
        "xinference[embedding]",
        "/original/python",
        "cpu",
    )
    assert installer.python.read_text() == "2.0.0"
    assert installer.config["port"] == 19997
    assert installer.config["user"] == "original-account"
    assert installer.running
    assert not installer.journal.exists()


def test_same_version_does_not_stop_or_rebuild(installer):
    installer.target = "1.0.0"
    installer.update()
    assert [call[0] for call in installer.calls] == ["prepare", "start"]
    assert (
        installer.environment / "preserve-dependency"
    ).read_text() == "old dependency"


def test_preparation_failure_keeps_running_service(installer):
    installer.fail_prepare = True
    with pytest.raises(RuntimeError, match="dependency resolution"):
        installer.update()
    assert [call[0] for call in installer.calls] == ["prepare"]
    assert installer.python.read_text() == "1.0.0"
    assert installer.running


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX directory permissions")
def test_unwritable_environment_fails_before_stopping_service(installer, monkeypatch):
    monkeypatch.setattr(module.os, "access", lambda path, flags: False)
    with pytest.raises(RuntimeError, match="Fix permissions"):
        installer.update()
    assert [call[0] for call in installer.calls] == ["prepare"]
    assert installer.running
    assert installer.python.read_text() == "1.0.0"


@pytest.mark.parametrize("failure", ["fail_install", "fail_start"])
@pytest.mark.parametrize("running", [False, True])
def test_failed_upgrade_restores_whole_environment_and_original_state(
    installer, failure, running
):
    setattr(installer, failure, True)
    installer.running = running
    with pytest.raises(RuntimeError):
        installer.update()
    assert installer.python.read_text() == "1.0.0"
    assert (
        installer.environment / "preserve-dependency"
    ).read_text() == "old dependency"
    assert (installer.bin_dir / "xinference").read_text() == "1.0.0"
    assert installer.running == running
    assert not installer.journal.exists()
    if running:
        assert installer.calls[-1] == ("start", "1.0.0")


def test_explicit_target_version_replaces_previous_pin(installer):
    installer.env["XINFERENCE_VERSION"] = "v2.0.0"
    installer.update()
    assert installer.calls[0][1] == "xinference[embedding]==2.0.0"


def test_foreground_process_blocks_in_place_upgrade(installer, monkeypatch):
    def no_service():
        installer.mode = "none"
        installer.config = None

    monkeypatch.setattr(installer, "find_service", no_service)
    original = module.runtime_info
    monkeypatch.setattr(
        module,
        "runtime_info",
        lambda python, service_pid=0: dict(original(python), busy=[123]),
    )
    with pytest.raises(RuntimeError, match="foreground"):
        installer.update()
    assert [call[0] for call in installer.calls] == ["prepare"]


def test_auto_detection_preserves_config_and_rejects_changed_port(
    installer, tmp_path, monkeypatch
):
    home = tmp_path / "account"
    path = home / ".xinference/service/config.json"
    path.parent.mkdir(parents=True)
    config = {
        "managed_by": "xinference",
        "platform": "Linux",
        "command": [str(installer.python)],
        "host": "127.0.0.1",
        "port": 12345,
        "home": "/original/models",
        "user": "original-account",
    }
    path.write_text(json.dumps(config))
    monkeypatch.setattr(module.Path, "home", lambda: home)
    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    installer.mode = "auto"
    module.Installer.find_service(installer)
    assert installer.mode == "user"
    assert installer.config == config
    installer.env.update(XINFERENCE_HOME="/original/models/", XINFERENCE_PORT="012345")
    module.Installer.find_service(installer)
    installer.env["XINFERENCE_HOME"] = "/original/models"
    installer.env["XINFERENCE_PORT"] = "9997"
    with pytest.raises(RuntimeError, match="differs"):
        module.Installer.find_service(installer)


def test_managed_constraint_lock_can_be_upgraded_again(installer):
    (installer.environment / ".xinference-install-options.json").write_text(
        json.dumps({"backend": "cpu", "constraint_lock": True})
    )
    old = module.runtime_info(installer.python)
    tool = module.receipt(installer.environment)
    tool["constraints"] = [{"name": "xinference", "specifier": "==1.0.0"}]
    assert installer.settings(old, tool)[0] == "xinference[embedding]"


def test_interrupted_upgrade_recovers_before_preparing_again(installer, monkeypatch):
    restore = installer.restore

    def interrupted_restore(transaction):
        raise RuntimeError("interrupted recovery")

    monkeypatch.setattr(installer, "restore", interrupted_restore)
    installer.fail_install = True
    with pytest.raises(RuntimeError, match="Recovery files were preserved"):
        installer.update()
    transaction = json.loads(installer.journal.read_text())
    backup = Path(transaction["backup"])
    assert (backup / "environment/preserve-dependency").read_text() == "old dependency"
    assert not installer.running

    monkeypatch.setattr(installer, "restore", restore)
    installer.calls.clear()
    installer.fail_install = False
    installer.fail_prepare = True
    with pytest.raises(RuntimeError, match="dependency resolution"):
        installer.update()
    assert installer.calls == [
        ("stop", "1.0.0"),
        ("start", "1.0.0"),
        ("prepare", "xinference[embedding]", "/original/python", "cpu"),
    ]
    assert installer.python.read_text() == "1.0.0"
    assert installer.running
    assert not installer.journal.exists()
    assert not backup.exists()


def test_failed_old_service_restart_keeps_recoverable_backup(installer, monkeypatch):
    service = installer.service

    def fail_restart(action, *args, python=None):
        if action == "start":
            raise RuntimeError("service temporarily unavailable")
        return service(action, *args, python=python)

    monkeypatch.setattr(installer, "service", fail_restart)
    installer.fail_install = True
    with pytest.raises(RuntimeError, match="Rollback failed"):
        installer.update()
    transaction = json.loads(installer.journal.read_text())
    assert (Path(transaction["backup"]) / "environment").is_dir()
    assert installer.python.read_text() == "1.0.0"


def test_interrupted_upgrade_recovers_after_service_was_uninstalled(
    installer, monkeypatch
):
    restore = installer.restore

    def interrupted_restore(transaction):
        raise RuntimeError("interrupted recovery")

    monkeypatch.setattr(installer, "restore", interrupted_restore)
    installer.fail_install = True
    with pytest.raises(RuntimeError, match="Recovery files were preserved"):
        installer.update()
    transaction = json.loads(installer.journal.read_text())

    def removed_service():
        installer.mode = "none"
        installer.config = None

    monkeypatch.setattr(installer, "find_service", removed_service)
    monkeypatch.setattr(installer, "restore", restore)
    installer.calls.clear()
    installer.fail_install = False
    installer.fail_prepare = True
    with pytest.raises(RuntimeError, match="dependency resolution"):
        installer.update()
    assert installer.calls == [
        ("prepare", "xinference[embedding]", "/original/python", "cpu")
    ]
    assert installer.python.read_text() == "1.0.0"
    assert (installer.bin_dir / "xinference").read_text() == "1.0.0"
    assert not installer.journal.exists()
    assert not Path(transaction["backup"]).exists()
    assert installer.config is None


def test_lock_rejects_concurrent_installer(tmp_path):
    with module.installation_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another"):
            with module.installation_lock(tmp_path):
                pass


def test_runtime_probe_excludes_its_windows_redirector_but_detects_server(monkeypatch):
    import psutil

    args = [str(Path(sys.prefix) / "python.exe"), "-c", "inspection"]
    redirector = SimpleNamespace(pid=101, cmdline=lambda: args)
    inspector = SimpleNamespace(
        pid=102, cmdline=lambda: args, parents=lambda: [redirector]
    )
    server = SimpleNamespace(
        pid=103,
        info={
            "cmdline": [str(Path(sys.prefix) / "xinference-local"), "--port", "9997"]
        },
    )
    processes = [
        SimpleNamespace(pid=101, info={"cmdline": args}),
        SimpleNamespace(pid=102, info={"cmdline": args}),
        server,
        SimpleNamespace(pid=104, info=server.info),
    ]
    managed = SimpleNamespace(pid=103, children=lambda recursive: [])
    monkeypatch.setattr(
        psutil, "Process", lambda pid=None: inspector if pid is None else managed
    )
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: processes)

    def inspect(args, env=None, check=True):
        output = io.StringIO()
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", ["-c", args[-1]])
            with redirect_stdout(output):
                exec(args[-2], {})
        return subprocess.CompletedProcess(args, 0, output.getvalue(), "")

    monkeypatch.setattr(module, "run", inspect)
    assert module.runtime_info(Path(sys.executable))["busy"] == [103, 104]
    assert module.runtime_info(Path(sys.executable), 103)["busy"] == [104]


def test_noop_foreground_repeat_keeps_busy_environment(installer, monkeypatch):
    def no_service():
        installer.mode = "none"
        installer.config = None

    monkeypatch.setattr(installer, "find_service", no_service)
    original = module.runtime_info
    monkeypatch.setattr(
        module,
        "runtime_info",
        lambda python, service_pid=0: dict(original(python), busy=[123]),
    )
    installer.target = "1.0.0"
    installer.update()
    assert [call[0] for call in installer.calls] == ["prepare"]


def test_separate_foreground_process_blocks_service_environment_replacement(
    installer, monkeypatch
):
    original = module.runtime_info
    monkeypatch.setattr(
        module,
        "runtime_info",
        lambda python, service_pid=0: dict(original(python), busy=[123]),
    )
    with pytest.raises(RuntimeError, match="foreground"):
        installer.update()
    assert [call[0] for call in installer.calls] == ["prepare"]
    assert installer.running


def test_first_install_removes_new_service_when_startup_fails(installer, monkeypatch):
    shutil.rmtree(installer.environment)
    installer.running = False
    registered = [False]
    find = installer.find_service
    service = installer.service

    def find_service():
        find()
        if not registered[0]:
            installer.config = None

    def control(action, *args, python=None):
        if action in {"install", "uninstall"}:
            registered[0] = action == "install"
        return service(action, *args, python=python)

    monkeypatch.setattr(installer, "find_service", find_service)
    monkeypatch.setattr(installer, "service", control)
    installer.fail_start = True
    with pytest.raises(RuntimeError, match="not ready"):
        installer.update()
    assert not registered[0]
    assert installer.calls[-1][0] == "uninstall"
    assert installer.python.read_text() == "2.0.0"
    assert not installer.journal.exists()


def test_unchanged_package_removes_new_service_when_startup_fails(
    installer, monkeypatch
):
    installer.target = "1.0.0"
    installer.running = False
    registered = [False]
    find, service = installer.find_service, installer.service

    def find_service():
        find()
        if not registered[0]:
            installer.config = None

    def control(action, *args, python=None):
        if action == "start":
            raise RuntimeError("service is not ready")
        if action in {"install", "uninstall"}:
            registered[0] = action == "install"
        return service(action, *args, python=python)

    monkeypatch.setattr(installer, "find_service", find_service)
    monkeypatch.setattr(installer, "service", control)
    with pytest.raises(RuntimeError, match="not ready"):
        installer.update()
    assert [call[0] for call in installer.calls] == ["prepare", "install", "uninstall"]
    assert not registered[0]
    assert installer.python.read_text() == "1.0.0"
    assert (installer.environment / "preserve-dependency").exists()
    assert not installer.journal.exists()


def test_incompatible_candidate_keeps_existing_service(installer, monkeypatch):
    run = module.run

    def check_candidate(args, env=None, check=True):
        if "-c" in args and "INSTALLER_API_VERSION" in args[-1]:
            raise RuntimeError("Incompatible service installer API")
        return run(args, env, check)

    monkeypatch.setattr(module, "run", check_candidate)
    with pytest.raises(RuntimeError, match="Incompatible service installer API"):
        installer.update()
    assert [call[0] for call in installer.calls] == ["prepare"]
    assert installer.python.read_text() == "1.0.0"
    assert installer.running
    assert not installer.journal.exists()


def test_windows_foreground_waits_and_propagates_exit_code(installer, monkeypatch):
    installer.mode = "none"
    monkeypatch.setattr(installer, "update", lambda: None)
    monkeypatch.setattr(module.platform, "system", lambda: "Windows")
    calls = []

    def foreground(args, env=None):
        calls.append(args)
        return subprocess.CompletedProcess(args, 17)

    monkeypatch.setattr(module.subprocess, "run", foreground)
    with pytest.raises(SystemExit) as result:
        installer.execute()
    assert result.value.code == 17
    assert calls[0][:4] == [str(installer.python), "-I", "-u", "-c"]


@pytest.mark.parametrize(
    "outcome",
    [
        "installed",
        "probe failed",
        "install failed",
        "start failed",
        "same-version start failed",
        "rollback failed",
    ],
)
def test_installer_prepares_an_isolated_xagent_before_stopping_xinference(
    installer, monkeypatch, outcome
):
    installed_tool = installer.install_tool
    root = installer.root / ".xinference-assistant-tools"
    command = "xagent.exe" if module.os.name == "nt" else "xagent"
    original_executable = root / "bin" / command
    original_executable.parent.mkdir(parents=True)
    original_executable.write_text("original")
    unrelated_runtime = root / "runtimes" / "candidate-unrelated"
    unrelated_runtime.mkdir(parents=True)
    (root / "package.txt").write_text("xagent-ai==1.0.0")
    config = root / "assistant.json"
    original = json.dumps(
        {"bootstrap": True, "xagent_executable": str(original_executable)}
    )
    config.write_text(original)
    installer.env["XINFERENCE_XAGENT_PACKAGE"] = "xagent-ai==9.8.7"
    service = installer.service
    if outcome == "same-version start failed":
        installer.target = "1.0.0"
    installer.fail_install = outcome == "install failed"
    installer.fail_start = outcome in {"start failed", "rollback failed"}

    def run(args, env=None, check=True):
        failed = not check and outcome == "probe failed"
        return subprocess.CompletedProcess(args, int(failed), "True\n", "")

    def install(spec, python, backend, env, *extra):
        if not spec.startswith("xagent-ai"):
            return installed_tool(spec, python, backend, env, *extra)
        runtime = Path(env["UV_TOOL_DIR"]).parent
        assert runtime.parent == root / "runtimes"
        assert Path(env["UV_TOOL_BIN_DIR"]) == runtime / "bin"
        assert config.read_text() == original
        installer.calls.append(("xagent", spec, python, backend))
        executable = runtime / "bin" / command
        executable.parent.mkdir(parents=True)
        executable.touch()
        candidate_python = module.python_path(runtime / "tools/xagent-ai")
        candidate_python.parent.mkdir(parents=True)
        candidate_python.touch()

    def control(action, *args, python=None):
        if outcome == "rollback failed" and action == "stop" and python is not None:
            raise RuntimeError("could not stop service for recovery")
        if (
            outcome == "same-version start failed"
            and action == "start"
            and config.read_text() != original
        ):
            raise RuntimeError("new service is not ready")
        return service(action, *args, python=python)

    monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(installer, "install_tool", install)
    monkeypatch.setattr(installer, "service", control)
    if outcome == "rollback failed":
        with pytest.raises(RuntimeError, match="Rollback failed"):
            installer.update()
        transaction = json.loads(installer.journal.read_text())
        retained = root / "runtimes" / transaction["assistant_candidate_runtime"]
        assert (retained / "bin" / command).is_file()
        monkeypatch.setattr(installer, "service", service)
        installer.restore(transaction)
        assert not retained.exists()
        assert config.read_text() == original
        assert installer.running
        assert not installer.journal.exists()
        assert unrelated_runtime.is_dir()
        return
    if outcome != "installed":
        with pytest.raises(
            RuntimeError, match="assistant-compatible|not ready|interrupted"
        ):
            installer.update()
        assert config.read_text() == original
        assert original_executable.read_text() == "original"
        assert installer.running
        assert not installer.journal.exists()
        assert list((root / "runtimes").iterdir()) == [unrelated_runtime]
        if outcome == "probe failed":
            assert [call[0] for call in installer.calls] == ["prepare", "xagent"]
        if outcome == "same-version start failed":
            assert all(call[0] != "install" for call in installer.calls)
            assert installer.python.read_text() == "1.0.0"
        return

    installer.update()
    assert [call[0] for call in installer.calls][:3] == ["prepare", "xagent", "stop"]
    selection = json.loads(installer.assistant_config.read_text())
    executable = Path(selection["xagent_executable"])
    assert executable.parent.parent.parent == root / "runtimes"
    assert executable.is_file()
    assert selection["bootstrap"]
    assert original_executable.read_text() == "original"
    installer.prepare_assistant(True)
    assert sum(call[0] == "xagent" for call in installer.calls) == 1


def test_installer_replaces_an_unpinned_xagent_runtime(installer, monkeypatch):
    command = "xagent.exe" if module.os.name == "nt" else "xagent"
    root = installer.root / ".xinference-assistant-tools"
    old_runtime = root / "runtimes" / "candidate-previous"

    def create_runtime(runtime):
        executable = runtime / "bin" / command
        python = module.python_path(runtime / "tools/xagent-ai")
        for path in (executable, python):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return executable

    old_executable = create_runtime(old_runtime)
    (old_runtime / "package.txt").write_text("xagent-ai\n")
    previous = json.dumps({"bootstrap": True, "xagent_executable": str(old_executable)})
    (root / "assistant.json").write_text(previous)

    def install(spec, python, backend, env):
        assert spec == "xagent-ai>=0.9.1"
        create_runtime(Path(env["UV_TOOL_DIR"]).parent)

    monkeypatch.setattr(installer, "install_tool", install)
    installer.prepare_assistant(True)
    new_executable = Path(
        json.loads(installer.assistant_candidate)["xagent_executable"]
    )
    assert new_executable != old_executable
    assert (root / "assistant.json").read_text() == previous
    assert (
        new_executable.parent.parent / "package.txt"
    ).read_text() == "xagent-ai>=0.9.1\n"


@pytest.mark.parametrize("registered", [False, True])
def test_installer_hands_native_assistant_credentials_over_stdin(
    installer, monkeypatch, registered
):
    installer.mode = "user"
    installer.assistant_config = installer.root / "assistant.json"
    if registered:
        installer.config = {
            "registered": True,
            "command": ["--assistant-config", str(installer.assistant_config)],
        }
    credentials = {"username": "existing-admin", "password": "private-password"}
    installer.env.update(
        XINFERENCE_ASSISTANT_ADMIN_USERNAME=credentials["username"],
        XINFERENCE_ASSISTANT_ADMIN_PASSWORD=credentials["password"],
        XINFERENCE_HOME=str(installer.root / "existing-data"),
    )
    requests = []

    def service(*args, input_text=None):
        requests.append((args, input_text))
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(installer, "service", service)
    installer.configure()
    args, payload = requests[0]
    assert "--assistant-credentials-stdin" in args
    if registered:
        assert args[0] == "start"
        assert len(requests) == 1
    else:
        assert args[0] == "install"
        assert "--assistant-config" in args
    assert all(credentials["password"] not in arg for arg in args)
    assert json.loads(payload) == credentials


def test_unchanged_install_preserves_running_service_with_disabled_assistant(
    installer, monkeypatch
):
    from ..cmdline import cli

    installer.target = "1.0.0"
    installer.env["XINFERENCE_ASSISTANT_ADMIN_PASSWORD"] = "supplied-password"
    root = installer.root / ".xinference-assistant-tools"
    runtime = root / "runtimes" / "current"
    executable = (
        runtime / "bin" / ("xagent.exe" if module.os.name == "nt" else "xagent")
    )
    for path in (executable, module.python_path(runtime / "tools/xagent-ai")):
        path.parent.mkdir(parents=True)
        path.touch()
    (runtime / "package.txt").write_text("xagent-ai>=0.9.1")
    assistant_config = root / "assistant.json"
    assistant_config.write_text(
        json.dumps({"bootstrap": True, "xagent_executable": str(executable)})
    )

    installer.find_service()
    installer.config["command"] = [
        str(installer.python),
        "--assistant-config",
        str(assistant_config),
    ]
    monkeypatch.setattr(installer, "find_service", lambda: None)
    Path(installer.config["home"]).mkdir()
    monkeypatch.setattr(service_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        service_module.ServiceManager, "load", lambda self: installer.config
    )
    monkeypatch.setattr(service_module, "_wait_ready", lambda *args: None)
    monkeypatch.setattr(service_module, "_check_port", lambda *args: None)

    def systemctl(args, check=True):
        if "start" in args or "stop" in args:
            installer.running = "start" in args
        code = 3 if "is-active" in args and not installer.running else 0
        return subprocess.CompletedProcess(args, code, "", "")

    probes = []

    def open_status(url: str, timeout: float) -> io.BytesIO:
        probes.append(url)
        return io.BytesIO(
            b'{"configured": true, "enabled": false, "initializing": false}'
        )

    monkeypatch.setattr(service_module, "_run", systemctl)
    monkeypatch.setattr(
        service_module.urllib.request,
        "build_opener",
        lambda *args: SimpleNamespace(open=open_status),
    )
    original_run = module.run

    def run(args, env=None, check=True, input_text=None):
        if args[5:6] == ["service"]:
            result = CliRunner().invoke(cli, args[5:], input=input_text)
            assert result.exit_code == 0, result.output
            return subprocess.CompletedProcess(args, 0, result.output, "")
        if args[1:3] == ["-I", "-c"]:
            return subprocess.CompletedProcess(args, 0, "True\n", "")
        return original_run(args, env, check)

    monkeypatch.delattr(installer, "service")
    monkeypatch.setattr(module, "run", run)
    installer.update()
    assert probes == ["http://127.0.0.1:19997/v1/assistant"]
