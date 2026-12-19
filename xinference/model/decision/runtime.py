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
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import math
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from functools import cache
from pathlib import Path
from secrets import token_urlsafe
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, Optional

import httpx
from xoscar import extensible

from ...core.exceptions import InvalidModelRequestError
from ...core.replica_load import EngineLoad
from ..batch import BatchMixin
from .core import (
    DecisionSpec,
    _validate_max_model_len,
    _validate_mem_fraction_static,
    decision_engine_error,
)


@cache
def _bundled_reference_hashes() -> frozenset[tuple[str, str]]:
    # Custom registrations and downloaded catalogs must not authorize their own code.
    from ..._model_catalog import load_model_catalog
    from . import _BUNDLED_MODELS

    return frozenset(
        (filename, digest)
        for family in load_model_catalog(_BUNDLED_MODELS)
        for spec in family["model_specs"]
        for filename, digest in spec.get("reference_sha256", {}).items()
    )


def _load_reference(path: Path, spec: DecisionSpec, name: str) -> ModuleType:
    """Execute only the verified bytes, without importing from the model directory."""
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    # Older registrations without per-model hashes can still use bundled implementations.
    if (path.name, digest) not in _bundled_reference_hashes() or (
        spec.reference_sha256 is not None
        and spec.reference_sha256.get(path.name) != digest
    ):
        raise ValueError(
            f"Expected a pinned Decision reference implementation for {path.name}."
        )
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition(".")[0]
    # Dataclasses look up their defining module while the class is created.
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    finally:
        sys.modules.pop(name, None)
    return module


def _load_d3_reference(path: Path, spec: DecisionSpec) -> ModuleType:
    # Keep relative imports private to this replica. The optional ROCm extension
    # otherwise imports additional Python files from the checkpoint directory.
    name = "_xinference_d3_" + token_urlsafe(12)
    package = ModuleType(name)
    package.__path__ = []
    package.__dict__["d3_fast"] = SimpleNamespace(install=lambda model: None)
    sys.modules[name] = package
    try:
        fmt = _load_reference(path / "d3_format.py", spec, name + ".d3_format")
        sys.modules[fmt.__name__] = fmt
        return _load_reference(path / "d3_runtime.py", spec, name + ".d3_runtime")
    finally:
        sys.modules.pop(name + ".d3_format", None)
        sys.modules.pop(name, None)


class DecisionModel:
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_family: DecisionSpec,
        *,
        max_model_len: int = 16384,
        device: Optional[str] = None,
        **kwargs,
    ):
        self.model_uid = model_uid
        self.model_path = Path(model_path)
        self.model_family = model_family
        self.max_model_len = max_model_len
        self.device = device
        _validate_max_model_len(max_model_len)

    def load(self) -> None:
        raise NotImplementedError

    def decide(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def check_runtime(self) -> None:
        assert self.model_family.model_engine is not None
        error = decision_engine_error(
            self.model_family.model_engine, self.model_family, check_package=True
        )
        if error:
            raise RuntimeError(error)


class HTTPDecisionModel(DecisionModel):
    """Manage the upstream serving engine inside a normal Xinference replica."""

    replica_autoscaling = "native"
    # Forward concurrent requests to the engine's own scheduler.
    allow_batch = True

    def __init__(self, *args, mem_fraction_static: float = 0.88, **kwargs):
        super().__init__(*args, **kwargs)
        _validate_mem_fraction_static(
            self.model_family.model_engine, mem_fraction_static
        )
        self._mem_fraction_static = mem_fraction_static
        self._process: Optional[subprocess.Popen] = None
        self._client: Optional[httpx.Client] = None
        self._report_engine_load = False

    def enable_engine_load_reporting(self) -> None:
        self._report_engine_load = True

    async def get_engine_load(self) -> Optional[EngineLoad]:
        return await asyncio.to_thread(self._read_engine_load)

    def _read_engine_load(self) -> Optional[EngineLoad]:
        client = self._client
        process = self._process
        if client is None or process is None or process.poll() is not None:
            return None
        if self.model_family.model_engine == "SGLang":
            # The scheduler publishes snapshots even when no request has run.
            response = client.get("/v1/loads", params={"include": "core"}, timeout=0.2)
            response.raise_for_status()
            body = response.json()
            loads = body.get("loads") if isinstance(body, dict) else None
            if not isinstance(loads, list) or not loads:
                return None
            waiting_count = running_count = 0
            for load in loads:
                if not isinstance(load, dict):
                    return None
                queued = load.get("num_waiting_reqs")
                active = load.get("num_running_reqs")
                if type(queued) is not int or type(active) is not int:
                    return None
                if min(queued, active) < 0:
                    return None
                waiting_count += queued
                running_count += active
            return EngineLoad(waiting=waiting_count, running=running_count)

        from prometheus_client.parser import text_string_to_metric_families

        waiting = "vllm:num_requests_waiting"
        running = "vllm:num_requests_running"
        metrics = client.get("/metrics", timeout=0.2)
        metrics.raise_for_status()
        counts: Dict[str, int] = {}
        for family in text_string_to_metric_families(metrics.text):
            for sample in family.samples:
                if sample.name in (waiting, running):
                    if sample.value < 0 or not float(sample.value).is_integer():
                        return None
                    counts[sample.name] = counts.get(sample.name, 0) + int(sample.value)
        if waiting not in counts or running not in counts:
            return None
        return EngineLoad(waiting=counts[waiting], running=counts[running])

    def _command(self, port: int, api_key: str) -> list[str]:
        engine = self.model_family.model_engine
        if engine == "vLLM":
            command = [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                str(self.model_path),
                "--max-model-len",
                str(self.max_model_len),
                "--worker-extension-cls",
                "xinference.model.decision.worker.DecisionWorkerExtension",
            ]
            if self.model_family.vllm_online_quantization is not None:
                # Keep the decision readout and vision encoder in checkpoint precision.
                command += [
                    "--quantization",
                    self.model_family.vllm_online_quantization,
                    "--quantization-config",
                    json.dumps({"ignore": ["score", "re:visual.*"]}),
                ]
        else:
            command = [
                sys.executable,
                "-m",
                "sglang.launch_server",
                "--model-path",
                str(self.model_path),
                "--context-length",
                str(self.max_model_len),
                "--mem-fraction-static",
                str(self._mem_fraction_static),
            ]
        return [
            *command,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key",
            api_key,
            "--served-model-name",
            self.model_uid,
        ]

    def load(self) -> None:
        self.check_runtime()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]

        api_key = token_urlsafe(32)
        url = f"http://127.0.0.1:{port}"
        headers = {"Authorization": f"Bearer {api_key}"}
        self._process = subprocess.Popen(
            self._command(port, api_key), stdin=subprocess.DEVNULL
        )
        try:
            deadline = time.monotonic() + 900
            waiting_for_metrics = False
            load_probe_error: Optional[Exception] = None
            self._client = httpx.Client(
                base_url=url,
                headers=headers,
                trust_env=False,
                timeout=300,
                # Replica admission already bounds inference. Keep the metrics
                # endpoint reachable even when all slots are in use.
                limits=httpx.Limits(
                    max_connections=None if self._report_engine_load else 100,
                    max_keepalive_connections=20,
                ),
            )
            while time.monotonic() < deadline:
                code = self._process.poll()
                if code is not None:
                    raise RuntimeError(
                        f"{self.model_family.model_engine} exited during startup ({code})."
                    )
                try:
                    if not waiting_for_metrics:
                        response = self._client.get("/v1/models", timeout=2)
                        ready = response.is_success and any(
                            row["id"] == self.model_uid
                            for row in response.json()["data"]
                        )
                        if ready:
                            if not self._report_engine_load:
                                return
                            # Some engines publish the first sample after HTTP startup.
                            waiting_for_metrics = True
                            deadline = min(deadline, time.monotonic() + 30)
                    if waiting_for_metrics and self._read_engine_load() is not None:
                        return
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    if waiting_for_metrics:
                        load_probe_error = exc
                time.sleep(0.25)
            if waiting_for_metrics:
                raise TimeoutError(
                    f"{self.model_family.model_engine} did not publish replica load metrics."
                ) from load_probe_error
            raise TimeoutError(
                f"{self.model_family.model_engine} did not become ready."
            )
        except BaseException:
            self.stop()
            raise

    def decide(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._client is not None
        reply = self._client.post(
            "/v1/systemone", json={**payload, "model": self.model_uid}
        )
        if reply.status_code in (400, 413, 422):
            raise InvalidModelRequestError(_error_message(reply.json()))
        reply.raise_for_status()
        return {**reply.json(), "model": payload["model"]}

    def stop(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        process, self._process = self._process, None
        if process is None:
            return
        # Keep the engine in the actor's process tree for forced replica cleanup.
        import psutil

        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for child in children:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass


def _error_message(body: Dict[str, Any]) -> str:
    error = body.get("error", body.get("detail"))
    if isinstance(error, dict):
        error = error.get("message")
    return error if isinstance(error, str) else "Invalid decision request."


def _open_images(payload, stack):
    from PIL import Image

    try:
        return [
            stack.enter_context(
                Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2])))
            )
            for url in payload.get("images", [])
        ]
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidModelRequestError("Invalid decision image.") from exc


class GGUFDecisionModel(DecisionModel):
    replica_autoscaling = "serialized"

    def load(self) -> None:
        self.check_runtime()
        from xllamacpp import CommonParams, Server

        from .._llamacpp import configure_gpu_layers

        params = CommonParams()
        path = self.model_path
        if path.is_dir():
            path = path / str(self.model_family.model_file)
        if not path.is_file():
            raise ValueError(f"Clef Flash GGUF file is missing: {path.name}")
        projector = path.parent / str(self.model_family.projector_file)
        media_paths = [str(projector)] if projector.is_file() else []
        self._supports_images = bool(media_paths)
        params.model.path = str(path)
        if media_paths:
            params.mmproj.path = media_paths[0]
        params.port = 0
        params.api_keys = [token_urlsafe(32)]
        params.n_ctx = self.max_model_len
        params.n_batch = self.max_model_len
        params.n_ubatch = min(self.max_model_len, 4096)
        params.n_parallel = 1
        if self.device == "cpu":
            params.n_gpu_layers = 0
        else:
            configure_gpu_layers(params, str(path), media_paths)
        self._server = Server(params)

    def decide(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("images") and not self._supports_images:
            raise InvalidModelRequestError(
                "Clef Flash requires the GGUF vision projector for images."
            )
        result = self._server.handle_systemone(payload)
        if "error" in result:
            error = result["error"]
            message = _error_message(result)
            if error.get("code") in (400, 413, 422):
                raise InvalidModelRequestError(message)
            raise RuntimeError(message)
        return {**result, "model": payload["model"]}

    def stop(self) -> None:
        self._server = None


class TransformersDecisionModel(DecisionModel):
    replica_autoscaling = "serialized"

    def load(self) -> None:
        self.check_runtime()
        import torch

        from ...device_utils import get_available_device

        module = _load_reference(
            self.model_path / "joint_schema_model.py",
            self.model_family,
            "_xinference_clef_" + token_urlsafe(12),
        )

        device = self.device or get_available_device()
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self._model, self._processor = module.load_release_model(
            self.model_path, device=device, dtype=dtype
        )
        self._reference = module
        self._lock = threading.Lock()

    def decide(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, ExitStack() as stack:
            images = _open_images(payload, stack)
            if images:
                payload = {**payload, "images": images}
            try:
                return self._reference.systemone(
                    self._model, self._processor, payload, max_length=self.max_model_len
                )
            except ValueError as exc:
                raise InvalidModelRequestError(str(exc)) from exc


class _BatchedDecisionModel(DecisionModel, BatchMixin):
    wait_for_batch_on_cancel = True

    def __init__(
        self,
        *args,
        batch_size: int | str | None = None,
        batch_interval: float | str | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        BatchMixin.__init__(self, self.async_decide)  # type: ignore
        size, interval = self._parse_batch_options(batch_size, batch_interval)
        # The model subprocess can have different BatchMixin defaults.
        if batch_size is not None:
            self.batch_size = size
        if batch_interval is not None:
            self.batch_interval = interval

    @classmethod
    def _parse_batch_options(
        cls, batch_size: int | str | None, batch_interval: float | str | None
    ) -> tuple[int, float]:
        if isinstance(batch_size, (float, bool)):
            raise ValueError("Decision batch_size must be a positive integer.")
        size = cls.batch_size if batch_size is None else int(batch_size)
        interval = (
            cls.batch_interval if batch_interval is None else float(batch_interval)
        )
        if size < 1:
            raise ValueError("Decision batch_size must be a positive integer.")
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("Decision batch_interval must be finite and nonnegative.")
        return size, interval

    def _get_batch_size(self, payload):
        # Reserve an entire batch for media so the native image path stays isolated.
        return self.batch_size if payload.get("images") else 1

    @extensible
    async def async_decide(self, payload):
        try:
            return await asyncio.to_thread(self.decide, payload)
        except NotImplementedError as exc:
            # xoscar treats this exception as a missing single-request method
            # and would retry this and all later images as text batches.
            raise RuntimeError(str(exc)) from exc

    @async_decide.batch  # type: ignore
    async def async_decide(self, args_list, kwargs_list):
        payloads = [
            args[0] if args else kwargs["payload"]
            for args, kwargs in zip(args_list, kwargs_list)
        ]
        return await asyncio.to_thread(self._decide_batch, payloads)

    def _decide_batch(self, payloads):
        raise NotImplementedError


class ClefFlashTransformersDecisionModel(
    _BatchedDecisionModel, TransformersDecisionModel
):
    replica_autoscaling = "batch"

    def _decide_batch(self, payloads):
        from .batch import clef_text_batch

        with self._lock:
            return clef_text_batch(
                self._reference,
                self._model,
                self._processor,
                payloads,
                self.max_model_len,
            )


class D3TransformersDecisionModel(_BatchedDecisionModel):
    replica_autoscaling = "batch"

    def _decide_batch(self, payloads):
        from .batch import d3_text_batch

        with self._lock:
            return d3_text_batch(self._model, payloads, self.max_model_len)

    def load(self) -> None:
        self.check_runtime()
        runtime = _load_d3_reference(self.model_path, self.model_family)
        self._model = runtime.D3.from_pretrained(
            self.model_path,
            device=self.device,
            max_length=self.max_model_len,
            local_files_only=True,
        )
        self._lock = threading.Lock()

    def decide(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, ExitStack() as stack:
            images = _open_images(payload, stack)
            try:
                result = self._model.system_one(
                    state=payload["state"],
                    questions=payload["questions"],
                    images=images,
                )
            except ValueError as exc:
                raise InvalidModelRequestError(str(exc)) from exc
        return {**result, "model": payload["model"]}


class MLXDecisionModel(DecisionModel):
    replica_autoscaling = "serialized"

    def load(self) -> None:
        self.check_runtime()
        from mlx_vlm import load, predict

        self._model, self._processor = load(str(self.model_path))
        if not getattr(self._model, "decision_types", ()):
            raise ValueError("The MLX checkpoint has no Clef decision head.")
        self._predict = predict
        self._lock = threading.Lock()

    def decide(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, ExitStack() as stack:
            images = _open_images(payload, stack)
            options = {"images": images} if images else {}
            try:
                result = self._predict(
                    self._model,
                    self._processor,
                    payload["state"],
                    payload["questions"],
                    max_length=self.max_model_len,
                    **options,
                )
            except ValueError as exc:
                raise InvalidModelRequestError(str(exc)) from exc
        answers = {}
        for name, answer in result["answers"].items():
            kind = payload["questions"][name]["type"]
            if kind == "noul":
                answers[name] = {"type": kind, "noul": answer["probability"]}
            else:
                answers[name] = {
                    "type": kind,
                    kind: answer["value"],
                    "probabilities": answer["probabilities"],
                    **answer["metadata"],
                }
        return {**result, "answers": answers, "model": payload["model"]}


class MLXDecisionLibraryModel(DecisionModel):
    replica_autoscaling = "serialized"

    def load(self) -> None:
        self.check_runtime()
        from mlx_decision import DecisionError, load

        self._model = load(self.model_path, max_input_tokens=self.max_model_len)
        self._decision_error = DecisionError
        self._lock = threading.Lock()

    def decide(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            try:
                result = self._model.decide_request(payload).to_wire()
            except self._decision_error as exc:
                raise InvalidModelRequestError(str(exc)) from exc
        return {**result, "model": payload["model"]}
