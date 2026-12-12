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
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator, Optional, Union

import aiohttp
import requests

from ....client.common import async_streaming_response_iterator
from ....constants import XINFERENCE_LOG_DIR
from ....core.exceptions import InvalidModelRequestError, RequestQueueFullError
from ..context_length import normalize_runtime_positive_int
from ..core import LLM

if TYPE_CHECKING:
    from ..llm_family import LLMFamilyV2, LLMSpecV1

_LOOPBACK = "127.0.0.1"
_PROFILE_DIR_ENV = "XINFERENCE_STRATA_PROFILE_DIR"
_READ_TIMEOUT = 600
_GPU_MASKS = {
    "cuda": "CUDA_VISIBLE_DEVICES",
    "hip": "HIP_VISIBLE_DEVICES",
    "sycl": "ZE_AFFINITY_MASK",
}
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


def resolve_strata_profile(filename: str) -> Path:
    directory = os.environ.get(_PROFILE_DIR_ENV)
    if not directory or not Path(directory).is_absolute():
        raise ValueError(
            f"Set {_PROFILE_DIR_ENV} to an absolute directory on the worker"
        )
    root = Path(directory).resolve()
    profile = (root / filename).resolve()
    if profile.parent != root or not profile.is_file():
        raise ValueError(
            f"Strata run config {filename!r} was not found in {_PROFILE_DIR_ENV}"
        )
    return profile


def _read_strata_profile(path: str) -> dict:
    profile = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(profile, dict):
        raise ValueError("Strata run config must be a JSON object")
    return profile


def _check_profile_devices(profile: dict) -> None:
    backend = profile.get("backend") or (
        "metal" if sys.platform == "darwin" else "cuda"
    )
    mask_name = _GPU_MASKS.get(backend)
    if mask_name is None:
        return
    if profile.get("replicas", 1) not in (None, 1) or profile.get("split_serve"):
        raise ValueError("Use Xinference replicas with individual Strata run configs")
    mask = os.environ.get(mask_name)
    if mask is None:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
            raise ValueError(f"The Strata {backend} profile requires an allocated GPU")
        return
    if mask in ("", "-1"):
        raise ValueError(f"The Strata {backend} profile requires an allocated GPU")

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
    env = profile.get("env") or {}
    if not selected.issubset(mask.split(",")) or any(
        key in env and str(env[key]) != os.environ.get(key)
        for key in (
            *_GPU_MASKS.values(),
            "ROCR_VISIBLE_DEVICES",
            "ONEAPI_DEVICE_SELECTOR",
        )
    ):
        raise ValueError(
            "Strata run config GPU selection must match the worker's allocated GPUs"
        )


class StrataChatModel(LLM):
    """Own one Strata server and relay Chat Completions to it on loopback."""

    # Forward requests concurrently so Strata can schedule its own batch slots.
    allow_batch = True
    supports_tool_controls = True
    supports_request_priority_fallback = False

    def __init__(
        self,
        replica_model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        model_config: dict,
    ) -> None:
        super().__init__(replica_model_uid, model_family, model_path)
        executable = shutil.which("strata")
        if os.name != "posix" or executable is None:
            raise ValueError(
                "Install the Strata terminal command on a Linux or macOS worker"
            )
        self._executable = os.path.abspath(executable)
        if model_family.is_builtin and self.model_spec.model_format == "strata":
            profile = _read_strata_profile(model_path)
            expected = self.model_spec.strata_profile.removeprefix(
                "strata-"
            ).removesuffix(".json")
            if str(profile.get("model_name", "")).lower() != expected:
                raise ValueError(
                    f"Strata run config must identify the model build {expected!r}"
                )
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
        self._url: Optional[str] = None
        self._api_key: Optional[str] = None

    @classmethod
    def check_lib(cls) -> bool:
        # Publish the engine in the catalog even if Strata is on a separate worker.
        return True

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> bool:
        return llm_spec.model_format == "strata" and "chat" in llm_family.model_ability

    def load(self) -> None:
        profile = _read_strata_profile(self.model_path)
        _check_profile_devices(profile)
        if profile.get("lazy_load"):
            raise ValueError(
                "Strata lazy_load must be disabled for a Xinference deployment"
            )

        key = secrets.token_hex(32)
        env = {**os.environ, "STRATA_API_KEY": key, "STRATA_EXIT_WITH_PARENT": "1"}
        os.makedirs(XINFERENCE_LOG_DIR, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="xinference-strata-") as runtime:
            ready = Path(runtime) / "ready.json"
            with tempfile.NamedTemporaryFile(
                dir=XINFERENCE_LOG_DIR, prefix="strata-", suffix=".log", delete=False
            ) as log:
                log_path = log.name
                self._process = subprocess.Popen(
                    [
                        self._executable,
                        "serve",
                        "--profile",
                        self.model_path,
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
            except BaseException as exc:
                self.stop()
                if isinstance(exc, (ValueError, RuntimeError, TimeoutError)):
                    raise type(exc)(f"{exc}. See the Strata log at {log_path}") from exc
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
        if process is None or process.poll() is not None:
            return
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    @asynccontextmanager
    async def _chat_request(
        self, payload: dict
    ) -> AsyncIterator[aiohttp.ClientResponse]:
        url, key = self._url, self._api_key
        if url is None or key is None:
            raise RuntimeError("Strata is not running")
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=5, sock_read=_READ_TIMEOUT
        )
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{url}/v1/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {key}"},
                allow_redirects=False,
            ) as response:
                if response.status == 429:
                    raise RequestQueueFullError("The Strata request queue is full")
                if response.status in (400, 422):
                    try:
                        detail = await response.json()
                    except (aiohttp.ContentTypeError, ValueError):
                        detail = {}
                    error = detail.get("error") if isinstance(detail, dict) else None
                    message = error.get("message") if isinstance(error, dict) else None
                    raise InvalidModelRequestError(
                        message or "Strata rejected the chat request"
                    )
                if response.status != 200:
                    raise RuntimeError(
                        f"Strata failed to serve chat (HTTP {response.status})"
                    )
                yield response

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
