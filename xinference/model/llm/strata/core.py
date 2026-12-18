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
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator, Optional, Union

import aiohttp
import requests

from ....client.common import async_streaming_response_iterator
from ....constants import XINFERENCE_LOG_DIR
from ....core.exceptions import InvalidModelRequestError, RequestQueueFullError
from ..context_length import normalize_runtime_positive_int
from ..core import LLM
from .memory import qwen4_memory
from .terminal import (
    can_install_terminal,
    check_install_cancelled,
    find_terminal,
    install_lock,
)

if TYPE_CHECKING:
    from ..llm_family import LLMFamilyV2, LLMSpecV1

_LOOPBACK = "127.0.0.1"
_PROFILE_DIR_ENV = "XINFERENCE_STRATA_PROFILE_DIR"
_READ_TIMEOUT = 600
_SHUTDOWN_TIMEOUT = 10
_GPU_MASKS = {
    "cuda": "CUDA_VISIBLE_DEVICES",
    "hip": "HIP_VISIBLE_DEVICES",
    "sycl": "ZE_AFFINITY_MASK",
}
_GPU_VISIBILITY_KEYS = (
    *_GPU_MASKS.values(),
    "ROCR_VISIBLE_DEVICES",
    "ONEAPI_DEVICE_SELECTOR",
)
_CHAT_FIELDS = {
    "chat_template_kwargs",
    "frequency_penalty",
    "logprobs",
    "max_tokens",
    "presence_penalty",
    "reasoning_effort",
    "response_format",
    "seed",
    "stop",
    "stream",
    "stream_options",
    "temperature",
    "tool_choice",
    "tools",
    "top_k",
    "top_logprobs",
    "top_p",
}


def _can_prepare(family: "LLMFamilyV2") -> bool:
    # A configured directory is an operator-managed allowlist. Never install
    # into it, or use a custom registration to supply installer arguments.
    return (
        _PROFILE_DIR_ENV not in os.environ
        and family.is_builtin
        and family.model_name == "qwen4-35b-a3b"
        and family.model_specs[0].quantization in ("Compact", "UD-Q4_K_XL")
    )


def _profile_directory(executable: str, family: "LLMFamilyV2") -> Path:
    directory = os.environ.get(_PROFILE_DIR_ENV)
    if _can_prepare(family):
        # The terminal knows its own install location even on a fresh worker.
        result = subprocess.run(
            [executable, "models", "list", "--installed", "--output", "json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=10,
        )
        inventory = json.loads(result.stdout)
        if not isinstance(inventory, dict) or inventory.get("ok") is not True:
            raise ValueError("Cannot discover the Strata installation directory")
        directory = inventory.get("install_dir")
    return _absolute_directory(directory)


def _absolute_directory(directory: Optional[str]) -> Path:
    if not isinstance(directory, str) or not Path(directory).is_absolute():
        raise ValueError(
            f"Set {_PROFILE_DIR_ENV} to an absolute directory on the worker"
        )
    return Path(directory).resolve()


def resolve_strata_profile(filename: str, root: Optional[Path] = None) -> Path:
    if root is None:
        root = _absolute_directory(os.environ.get(_PROFILE_DIR_ENV))
    profile = (root / filename).resolve()
    if profile.parent != root or not profile.is_file():
        raise ValueError(f"Strata run config {filename!r} was not found in {root}")
    return profile


def _prepare_backend(device: str, mask: Optional[str]) -> Optional[str]:
    if device == "mps" and sys.platform == "darwin":
        return "metal"
    if device == "cuda" and sys.platform.startswith("linux"):
        for backend in ("cuda", "hip"):
            if mask == _GPU_MASKS[backend]:
                return backend
    return None


def _profile_marker(path: Path) -> Path:
    return path.with_name(f".xinference-{path.name}.sha256")


def _profile_digest(profile: dict) -> str:
    data = json.dumps(profile, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def _managed_gpu_profile(path: Path, family: "LLMFamilyV2", profile: dict) -> bool:
    # Never infer ownership from a filename or GPU pin. A manual edit returns
    # control to the operator, even in the default Strata installation.
    if not _can_prepare(family) or _profile_backend(profile) not in ("cuda", "hip"):
        return False
    try:
        return _profile_marker(path).read_text(encoding="ascii") == _profile_digest(
            profile
        )
    except (OSError, UnicodeError):
        return False


def _install_strata_build(filename: str, args: list[str], env: dict[str, str]) -> None:
    check_install_cancelled()
    with subprocess.Popen(
        args, stdin=subprocess.DEVNULL, env=env, start_new_session=True
    ) as process:
        try:
            while process.poll() is None:
                check_install_cancelled()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=0.5)
        except BaseException:
            # The terminal spawns setup.py, which owns the actual download.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise
        if process.returncode:
            raise RuntimeError(
                f"Strata setup failed for {filename} (exit code {process.returncode}). See the worker log."
            )


def prepare_strata_profile(
    family: "LLMFamilyV2",
    model_env: Optional[dict[str, str]] = None,
    executable: Optional[str] = None,
) -> Path:
    """Resolve an existing config or prepare a built-in build at launch only."""
    executable = executable or shutil.which("strata")
    if os.name != "posix" or not executable:
        raise ValueError(
            "Install the Strata terminal command on a Linux or macOS worker"
        )
    root = _profile_directory(executable, family)
    filename = family.model_specs[0].strata_profile
    lock_path = root / ".xinference-strata.lock"
    if not _can_prepare(family) or (
        os.path.lexists(root / filename) and not lock_path.exists()
    ):
        return resolve_strata_profile(filename, root)

    # Serialize automatic setup and publication of the ownership digest.
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with install_lock(lock_path):
        if os.path.lexists(root / filename):
            return resolve_strata_profile(filename, root)
        return _prepare_new_build(executable, root, family, model_env)


def _prepare_new_build(
    executable: str,
    root: Path,
    family: "LLMFamilyV2",
    model_env: Optional[dict[str, str]],
) -> Path:
    from ....device_utils import get_available_device, get_available_device_env_name

    spec = family.model_specs[0]
    filename = spec.strata_profile
    backend = _prepare_backend(get_available_device(), get_available_device_env_name())
    if backend is None:
        raise ValueError("Automatic Strata setup requires Metal, CUDA or HIP")
    args = [
        executable,
        "install",
        "--",
        "--yes",
        "--no-start",
        "--family",
        family.model_name,
        "--model",
        spec.quantization,
        "--vision",
        "no",
        "--mtp",
        "off",
    ]
    env = os.environ.copy()
    if backend == "metal":
        if model_env and model_env.get("CUDA_VISIBLE_DEVICES") == "-1":
            raise ValueError("Automatic Strata setup requires Metal, CUDA or HIP")
    else:
        mask = _GPU_MASKS[backend]
        gpu = (model_env if model_env is not None else os.environ).get(mask, "")
        if not gpu.isdecimal():
            raise ValueError("Automatic Strata setup requires one allocated GPU")
        env[mask] = gpu
        args.extend(["--backend", backend, "--gpu", gpu])

    # Terminal writes its GPU-pinned config before --no-start returns. Give
    # this attempt a private install directory, beside the real one so the
    # default sibling Strata-data folder (including partial downloads) is shared.
    with tempfile.TemporaryDirectory(
        dir=root.parent, prefix=".xinference-strata-"
    ) as tmp:
        stage = Path(tmp)
        _stage_install(executable, stage, env)
        _install_strata_build(filename, args, env)
        check_install_cancelled()
        config = resolve_strata_profile(filename, stage)
        profile = _read_strata_profile(str(config))
        _check_profile_model(profile, family)
        if _profile_backend(profile) != backend:
            raise ValueError(
                "Strata setup selected a different backend from the allocated device"
            )
        path = root / filename
        if profile.get("log") == str(config.with_suffix(".log")):
            profile["log"] = str(path.with_suffix(".log"))
            config.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        marker = stage / "digest"
        if backend != "metal":
            marker.write_text(_profile_digest(profile), encoding="ascii")
        try:
            # Publish without overwriting or claiming a concurrently created
            # operator profile. Only this attempt's files are ever cleaned up.
            os.link(config, path)
        except FileExistsError:
            return resolve_strata_profile(filename, root)
        if backend != "metal":
            marker.replace(_profile_marker(path))
        return path


def _stage_install(executable: str, stage: Path, env: dict[str, str]) -> None:
    # Terminal also looks for setup.py in STRATA_INSTALL_DIR. Link back to
    # the original installer so it still finds its bundled modules and tools.
    bundle = Path(executable).resolve().parent.parent
    source = Path(env.get("STRATA_INSTALL_DIR") or bundle)
    if (source / "setup.py").is_file():
        (stage / "setup.py").symlink_to(source / "setup.py")
    env["STRATA_INSTALL_DIR"] = str(stage)
    env["STRATA_CONTROL_INSTALL"] = "1"

    # Setup remembers the install directory before writing the config. Keep
    # the private directory out of discovery, but reuse the existing data_dir.
    default = Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    settings = Path(env.get("STRATA_SETTINGS_FILE") or default / "strata/settings.json")
    private = stage / "settings.json"
    if settings.is_file():
        shutil.copyfile(settings, private)
    env["STRATA_SETTINGS_FILE"] = str(private)


def _read_strata_profile(path: str) -> dict:
    profile = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(profile, dict):
        raise ValueError("Strata run config must be a JSON object")
    return profile


def _check_profile_mode(profile: dict) -> None:
    if profile.get("replicas", 1) not in (None, 1) or profile.get("split_serve"):
        raise ValueError(
            "Disable split_serve and use one Strata process per Xinference replica"
        )
    if profile.get("lazy_load"):
        raise ValueError(
            "Strata lazy_load must be disabled for a Xinference deployment"
        )


def _profile_backend(profile: dict) -> str:
    return profile.get("backend") or ("metal" if sys.platform == "darwin" else "cuda")


def _profile_gpu_selection(profile: dict, backend: str) -> set[str]:
    gpu = profile.get("gpu")
    explicit = (
        gpu if isinstance(gpu, list) else str(gpu).split(",") if gpu is not None else []
    )
    selected = {str(index).strip() for index in explicit if str(index).strip()}
    if not selected:
        selected = {
            index
            for index, role in (profile.get("gpu_roles") or {}).items()
            if role != "off"
        }
    if (
        backend == "hip"
        and profile.get("hip_ordinal") is not None
        and len(selected) <= 1
    ):
        selected = {str(profile["hip_ordinal"])}
    return selected


def _check_profile_devices(profile: dict) -> None:
    _check_profile_mode(profile)
    backend = _profile_backend(profile)
    mask_name = _GPU_MASKS.get(backend)
    if mask_name is None:
        return
    mask = os.environ.get(mask_name)
    if mask is None:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
            raise ValueError(f"The Strata {backend} profile requires an allocated GPU")
        return
    if mask in ("", "-1"):
        raise ValueError(f"The Strata {backend} profile requires an allocated GPU")

    env = profile.get("env") or {}
    if not _profile_gpu_selection(profile, backend).issubset(mask.split(",")) or any(
        key in env and str(env[key]) != os.environ.get(key)
        for key in _GPU_VISIBILITY_KEYS
    ):
        raise ValueError(
            "Strata run config GPU selection must match the worker's allocated GPUs"
        )


def _check_profile_model(profile: dict, model_family: "LLMFamilyV2") -> None:
    if model_family.is_builtin:
        expected = (
            model_family.model_specs[0]
            .strata_profile.removeprefix("strata-")
            .removesuffix(".json")
        )
        if str(profile.get("model_name", "")).lower() != expected:
            raise ValueError(
                f"Strata run config must identify the model build {expected!r}"
            )


def get_strata_recommendation_placements(
    specs: dict[tuple, "LLMFamilyV2"],
    worker_device: str,
    worker_gpu_mask: Optional[str],
    virtual_env_path: Optional[str] = None,
) -> dict[tuple, dict]:
    """Read the local inventory once. Never run the installer during Recommend."""
    if not specs or os.name != "posix":
        return {}
    executable = find_terminal(virtual_env_path)
    if not executable and not can_install_terminal(virtual_env_path):
        return {}
    try:
        # Only Terminal knows its default data directory. On a fresh worker,
        # estimate automatic setup without creating a venv or fetching files.
        family = next(iter(specs.values()))
        root = None
        if executable:
            root = _profile_directory(executable, family)
        elif not _can_prepare(family):
            root = _absolute_directory(os.environ.get(_PROFILE_DIR_ENV))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return {}
    placements = {}
    for key, family in specs.items():
        filename = family.model_specs[0].strata_profile
        if _can_prepare(family) and (
            root is None or not os.path.lexists(root / filename)
        ):
            backend = _prepare_backend(worker_device, worker_gpu_mask)
            if backend:
                placements[key] = {
                    "device": worker_device,
                    "prepare": True,
                    "memory": qwen4_memory(family.model_specs[0].quantization, backend),
                }
            continue
        if root is None:
            continue
        placement = _profile_placement(root, family, worker_device, worker_gpu_mask)
        if placement is not None:
            placements[key] = placement
    if not executable:
        for placement in placements.values():
            placement["install_terminal"] = True
    return placements


def _profile_placement(
    root: Path,
    model_family: "LLMFamilyV2",
    worker_device: str,
    worker_gpu_mask: Optional[str],
) -> Optional[dict]:
    try:
        path = resolve_strata_profile(model_family.model_specs[0].strata_profile, root)
        profile = _read_strata_profile(str(path))
        _check_profile_model(profile, model_family)
        _check_profile_mode(profile)
        backend = _profile_backend(profile)
        if backend == "cpu":
            return {"device": "cpu"}
        if backend == "metal":
            return {"device": "mps"} if worker_device == "mps" else None
        if worker_gpu_mask is None or worker_gpu_mask != _GPU_MASKS.get(backend):
            return None
        memory = None
        if model_family.is_builtin and model_family.model_name == "qwen4-35b-a3b":
            memory = qwen4_memory(
                model_family.model_specs[0].quantization, backend, profile
            )
        if _managed_gpu_profile(path, model_family, profile):
            return {"device": worker_device, "single_gpu": True, "memory": memory}
        env = profile.get("env") or {}
        if any(
            key != worker_gpu_mask
            and key in env
            and str(env[key]) != os.environ.get(key)
            for key in _GPU_VISIBILITY_KEYS
        ):
            return None
        return {
            "device": worker_device,
            "memory": memory,
            "gpu_indices": _profile_gpu_selection(profile, backend),
            "gpu_mask": str(env[worker_gpu_mask]) if worker_gpu_mask in env else None,
        }
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
        return None


class StrataChatModel(LLM):
    """Own one Strata server and relay Chat Completions to it on loopback."""

    # Forward requests concurrently so Strata can schedule its own batch slots.
    allow_batch = True
    supports_tool_controls = True
    supports_parallel_tool_controls = False
    supports_request_priority_fallback = False

    def __init__(
        self,
        replica_model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        model_config: dict,
    ) -> None:
        super().__init__(replica_model_uid, model_family, model_path)
        executable = model_config.get("_xinference_strata_executable") or shutil.which(
            "strata"
        )
        if os.name != "posix" or executable is None:
            raise ValueError(
                "Install the Strata terminal command on a Linux or macOS worker"
            )
        self._executable = os.path.abspath(executable)
        if model_family.is_builtin:
            profile = _read_strata_profile(model_path)
            _check_profile_model(profile, model_family)
            # Built-in models advertise architecture capabilities. Image input
            # also needs a picture reader in this worker's installed run config.
            if not profile.get("vision"):
                self.model_family = model_family.copy(
                    update={
                        "model_ability": [
                            ability
                            for ability in model_family.model_ability
                            if ability != "vision"
                        ]
                    }
                )
        try:
            self._startup_timeout = float(
                model_config.get("strata_startup_timeout", 600)
            )
        except (TypeError, ValueError):
            raise ValueError(
                "strata_startup_timeout must be a positive number of seconds"
            ) from None
        if not math.isfinite(self._startup_timeout) or self._startup_timeout <= 0:
            raise ValueError(
                "strata_startup_timeout must be a positive number of seconds"
            )
        self._process: Optional[subprocess.Popen] = None
        self._runtime: Optional[ExitStack] = None
        self._url: Optional[str] = None
        self._api_key: Optional[str] = None
        # Model UIDs can contain path separators and other filename characters.
        log_id = hashlib.sha256(replica_model_uid.encode("utf-8")).hexdigest()
        self._log_path = Path(XINFERENCE_LOG_DIR) / f"strata-{log_id}.log"

    @classmethod
    def check_lib(cls) -> bool:
        # Publish the engine in the catalog even if Strata is on a separate worker.
        return True

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> bool:
        return llm_spec.model_format == "strata" and "chat" in llm_family.model_ability

    def _runtime_profile(self, runtime: Path) -> str:
        path = Path(self.model_path)
        profile = _read_strata_profile(self.model_path)
        if not _managed_gpu_profile(path, self.model_family, profile):
            _check_profile_devices(profile)
            return self.model_path

        # The replica process has the final worker allocation. Strata derives
        # its child environment from the profile, overriding inherited masks.
        backend = _profile_backend(profile)
        gpu = os.environ.get(_GPU_MASKS[backend], "")
        if not gpu.isdecimal():
            raise ValueError("Automatic Strata setup requires one allocated GPU")
        profile["gpu"] = int(gpu)
        profile.pop("gpu_roles", None)
        profile.pop("hip_ordinal", None)
        if profile.get("env"):
            for key in _GPU_VISIBILITY_KEYS:
                profile["env"].pop(key, None)
        if "log" in profile:
            profile["log"] = str(self._log_path.with_suffix(".engine.log"))
        _check_profile_devices(profile)
        replica = runtime / path.name
        replica.write_text(json.dumps(profile), encoding="utf-8")
        return str(replica)

    def load(self) -> None:
        key = secrets.token_hex(32)
        env = {**os.environ, "STRATA_API_KEY": key, "STRATA_EXIT_WITH_PARENT": "1"}
        os.makedirs(XINFERENCE_LOG_DIR, exist_ok=True)
        with ExitStack() as stack:
            runtime = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="xinference-strata-")
                )
            )
            profile_path = self._runtime_profile(runtime)
            ready = runtime / "ready.json"
            log_fd = os.open(
                self._log_path,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(log_fd, "wb") as log:
                self._process = subprocess.Popen(
                    [
                        self._executable,
                        "serve",
                        "--profile",
                        profile_path,
                        "--host",
                        _LOOPBACK,
                        "--port",
                        "0",
                        "--ready-file",
                        str(ready),
                        "--shutdown-timeout",
                        "5",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
            try:
                url, health = self._wait_for_server(ready, key)
                if "vision" in self.model_family.model_ability and not health.get(
                    "images"
                ):
                    raise ValueError(
                        "The Strata run config does not have image input enabled"
                    )
                self._context_length = normalize_runtime_positive_int(
                    health.get("max_context")
                )
                self._api_key = key
                self._url = url
                self._runtime = stack.pop_all()
            except BaseException as exc:
                self.stop()
                if isinstance(exc, (ValueError, RuntimeError, TimeoutError)):
                    raise type(exc)(
                        f"{exc}. See the Strata log at {self._log_path}"
                    ) from exc
                raise

    def _wait_for_server(self, ready: Path, key: str) -> tuple[str, dict]:
        process = self._process
        assert process is not None
        deadline = time.monotonic() + self._startup_timeout
        with requests.Session() as session:
            session.trust_env = False
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Strata exited during startup (status {process.returncode})"
                    )
                try:
                    record = json.loads(ready.read_text(encoding="utf-8"))
                except UnicodeDecodeError as exc:
                    raise RuntimeError("Strata readiness record is not UTF-8") from exc
                except (FileNotFoundError, json.JSONDecodeError):
                    time.sleep(0.1)
                    continue
                if not isinstance(record, dict):
                    raise RuntimeError("Strata returned an invalid readiness record")
                port = record.get("bound_port")
                if (
                    record.get("schema_version") != 1
                    or record.get("pid") != process.pid
                    or record.get("bound_host") != _LOOPBACK
                    or record.get("api_state") != "ready"
                    or record.get("model_state") != "ready"
                    or type(port) is not int
                    or not 0 < port <= 65535
                ):
                    raise RuntimeError("Strata returned an invalid readiness record")
                url = f"http://{_LOOPBACK}:{port}"
                try:
                    response = session.get(
                        f"{url}/health",
                        headers={"Authorization": f"Bearer {key}"},
                        timeout=1,
                        allow_redirects=False,
                    )
                    response.raise_for_status()
                    health = response.json()
                except requests.RequestException:
                    time.sleep(0.1)
                    continue
                if (
                    isinstance(health, dict)
                    and health.get("status") == "ok"
                    and health.get("loaded")
                    and health.get("api_key")
                ):
                    return url, health
                raise RuntimeError(
                    "Strata did not report a loaded model with API authentication"
                )
        raise TimeoutError("Timed out waiting for Strata to load")

    def stop(self) -> None:
        self._url = None
        self._api_key = None
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.terminate()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=_SHUTDOWN_TIMEOUT)
        # The session can still contain engine helpers after the leader exits.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None

    def _check_process(self, process: subprocess.Popen) -> None:
        status = process.poll()
        if status is not None:
            raise RuntimeError(
                f"Strata exited (status {status}). See the Strata log at {self._log_path}"
            )

    @asynccontextmanager
    async def _chat_request(
        self, payload: dict
    ) -> AsyncIterator[aiohttp.ClientResponse]:
        process, url, key = self._process, self._url, self._api_key
        if process is None or url is None or key is None:
            raise RuntimeError("Strata is not running")
        self._check_process(process)
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=5, sock_read=_READ_TIMEOUT
        )
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    f"{url}/v1/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {key}"},
                    allow_redirects=False,
                ) as response:
                    if response.status == 200:
                        yield response
                    else:
                        await self._raise_response_error(response)
        except aiohttp.ClientConnectionError:
            self._check_process(process)
            raise

    @staticmethod
    async def _raise_response_error(response: aiohttp.ClientResponse) -> None:
        try:
            detail = await response.json(content_type=None)
        except ValueError:
            detail = None
        error = detail.get("error") if isinstance(detail, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        if not isinstance(message, str) or not message.strip():
            message = None
        status = response.status
        if status == 429:
            raise RequestQueueFullError(message or "The Strata request queue is full")
        if status in (400, 422):
            raise InvalidModelRequestError(
                message or "Strata rejected the chat request"
            )
        error_text = f"Strata failed to serve chat (HTTP {status})"
        if message:
            error_text = f"{error_text}: {message}"
        raise RuntimeError(error_text)

    async def _stream_chat(self, payload: dict) -> AsyncIterator[Optional[dict]]:
        async with self._chat_request(payload) as response:
            # Open the response before returning the iterator so closing an
            # unused stream also closes the underlying HTTP connection.
            yield None
            async for chunk in async_streaming_response_iterator(response.content):
                chunk["model"] = self.model_uid
                yield chunk

    async def async_chat(
        self,
        messages: list[dict],
        generate_config: Optional[dict] = None,
        *,
        request_id: Optional[str] = None,
    ) -> Union[dict, AsyncIterator[Optional[dict]]]:
        config = generate_config or {}
        if config.get("n", 1) not in (None, 1):
            raise InvalidModelRequestError("Strata supports one completion per request")
        if config.get("tools") and config.get("parallel_tool_calls") is False:
            raise InvalidModelRequestError(
                "Strata cannot enforce parallel_tool_calls=false"
            )
        payload = {
            k: v for k, v in config.items() if k in _CHAT_FIELDS and v is not None
        }
        payload.update(messages=messages, model=self.model_uid)
        if payload.get("stream"):
            stream = self._stream_chat(payload)
            await anext(stream)
            return stream
        async with self._chat_request(payload) as response:
            completion = await response.json()
            completion["model"] = self.model_uid
            return completion
