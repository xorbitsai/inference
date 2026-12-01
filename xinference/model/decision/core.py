"""Run dedicated checkpoints through the native vLLM decision handler."""

import asyncio
import hashlib
import json
from contextlib import AsyncExitStack
from copy import deepcopy

from packaging.version import Version

from ..cache_manager import CacheManager
from ..core import CacheableModelSpec, VirtualEnvSettings
from ..utils import ModelInstanceInfoMixin


class DecisionModelSpec(CacheableModelSpec, ModelInstanceInfoMixin):
    class Config:
        extra = "forbid"

    model_revision: str | None = None
    cache_config: dict | None = None
    model_description: str | None = None
    model_uri: str | None = None
    model_src: dict[str, dict[str, str]] | None = None
    model_size_in_billions: float | None = None
    license: str | None = None
    input_modalities: list[str] | None = None
    architectures: list[str] | None = None
    inference_task: str | None = None
    context_length: int | None = None
    address: str | None = None

    def for_download_hub(self, hub: str | None):
        spec = deepcopy(self)
        if hub is None or hub == "auto":
            hub = self.model_hub
        sources = self.model_src or {}
        if hub not in {"huggingface", "modelscope"} or (sources and hub not in sources):
            raise ValueError(f"Unsupported download hub for {self.model_name}: {hub}")
        if hub in sources:
            spec.model_id = sources[hub]["model_id"]
            spec.model_revision = sources[hub].get(
                "model_revision", self.model_revision if hub == self.model_hub else None
            )
        spec.model_hub = hub
        return spec

    accelerators: list[int | str] | None = None
    virtualenv: VirtualEnvSettings = VirtualEnvSettings(packages=["vllm>=0.34,<0.35"])

    def download_identity(self, model_path: str | None = None) -> dict[str, str]:
        if model_path:
            return {"model_path": model_path}
        if self.model_uri:
            return {"model_uri": self.model_uri}
        return {
            "model_hub": self.model_hub,
            "model_id": self.model_id,
            "model_revision": self.model_revision or "",
        }

    @property
    def cache_name(self) -> str:
        identity = json.dumps(
            [self.model_hub, self.model_id, self.model_revision, self.model_uri]
        ).encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()[:24]
        return f"decision-{self.model_name}-{digest}"

    def to_description(self) -> dict:
        return {
            "model_type": "decision",
            "model_name": self.model_name,
            "model_description": self.model_description,
            "model_engine": "vLLM",
            "architectures": self.architectures,
            "context_length": self.context_length,
            "inference_task": self.inference_task,
            "model_size_in_billions": self.model_size_in_billions,
            "input_modalities": self.input_modalities,
            "model_ability": ["decision"],
            "address": getattr(self, "address", None),
            "accelerators": getattr(self, "accelerators", None),
        }

    def to_version_info(self) -> dict:
        cache = CacheManager(self)
        return {
            "model_version": self.cache_name,
            "model_type": "decision",
            "cache_status": cache.get_cache_status(),
            "model_file_location": cache.get_cache_dir(),
        }


class NativeDecisionError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(status_code, message)
        self.status_code = status_code
        self.message = message

    def __str__(self) -> str:
        return self.message


def resolve_decision_engine(engine: str | None) -> str:
    if engine is not None and engine.lower() != "vllm":
        raise ValueError("Dedicated decision models require the vLLM engine")
    return "vLLM"


def create_decision_model_instance(
    model_uid: str,
    model_name: str,
    model_path: str | None,
    model_engine: str | None,
    download_hub: str | None = None,
    *,
    _decision_download_repositories: list[dict[str, str]] | None = None,
    **kwargs,
):
    from . import match_decision_model

    resolve_decision_engine(model_engine)
    registration = match_decision_model(model_name)
    if registration is None:
        raise ValueError(f"Decision model {model_name} not found")
    spec = registration.for_download_hub(None if model_path else download_hub)
    if _decision_download_repositories is not None:
        identity = spec.download_identity(model_path)
        current = [identity]
        if not _decision_download_repositories or all(
            set(item) == {"model_hub", "model_id"}
            for item in _decision_download_repositories
        ):
            # Historical tasks recorded only Hub repositories.
            current = (
                [{"model_hub": identity["model_hub"], "model_id": identity["model_id"]}]
                if "model_hub" in identity
                else []
            )
        if current != _decision_download_repositories:
            raise ValueError(
                f"Download checkpoint for {model_name} changed after the task was "
                "created. Start a new task for the current registration."
            )
    return NativeDecisionModel(
        model_uid, spec, model_path or CacheManager(spec).cache(), **kwargs
    )


class NativeDecisionModel:
    _cancel_async_request_on_abort = True

    def __init__(
        self,
        model_uid: str,
        model_family: DecisionModelSpec,
        model_path: str,
        *,
        max_model_len: int | None = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        enforce_eager: bool = False,
        **kwargs,
    ):
        self.model_uid = model_uid
        self.model_family = model_family
        self.model_path = model_path
        self._engine_options = [
            "--worker-extension-cls",
            "xinference.model.decision.worker.DecisionWorkerExtension",
            "--tensor-parallel-size",
            str(tensor_parallel_size),
            "--gpu-memory-utilization",
            str(gpu_memory_utilization),
        ]
        if max_model_len is None:
            max_model_len = model_family.context_length
        if max_model_len is not None:
            self._engine_options.extend(["--max-model-len", str(max_model_len)])
        if enforce_eager:
            self._engine_options.append("--enforce-eager")
        self._loop = None
        self._startup = None
        self._resources = None
        self._client = None

    def set_loop(self, loop):
        self._loop = loop

    def load(self):
        assert self._loop is not None
        self._startup = asyncio.run_coroutine_threadsafe(self._start(), self._loop)
        self._startup.result()

    async def _start(self):
        import httpx
        import vllm

        if not Version("0.34") <= Version(vllm.__version__) < Version("0.35"):
            raise RuntimeError("Dedicated decision models require vLLM 0.34.x")

        from vllm.entrypoints.common.cli_args import make_arg_parser
        from vllm.entrypoints.launchers.api_server.app_state import init_app_state
        from vllm.entrypoints.launchers.api_server.entry import (
            build_async_engine_client,
        )
        from vllm.entrypoints.launchers.app import build_app
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        args = make_arg_parser(FlexibleArgumentParser()).parse_args(
            ["--model", self.model_path, "--served-model-name", self.model_uid]
            + self._engine_options
        )
        async with AsyncExitStack() as stack:
            engine = await stack.enter_async_context(build_async_engine_client(args))
            tasks = await engine.get_supported_tasks()
            if not {"classify", "token_classify"}.intersection(tasks):
                raise ValueError(
                    "The checkpoint does not expose a native decision head"
                )
            app = build_app(args, tasks, engine.model_config)
            await init_app_state(engine, app.state, args, tasks)
            if getattr(app.state, "serving_structured_decisions", None) is None:
                raise RuntimeError("vLLM did not register its native decision endpoint")
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                    base_url="http://vllm",
                )
            )
            self._resources = stack.pop_all()
            self._client = client

    def stop(self):
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._stop(), self._loop).result()

    async def _stop(self):
        if self._startup is not None and not self._startup.done():
            try:
                await asyncio.wrap_future(self._startup)
            except (Exception, asyncio.CancelledError):
                pass
        self._client = None
        resources, self._resources = self._resources, None
        if resources is not None:
            await resources.aclose()

    async def async_decision(self, payload: dict, request_id: str) -> dict:
        if self._client is None:
            raise RuntimeError("Dedicated decision engine is not ready")

        model = payload["model"]
        upstream = {key: value for key, value in payload.items() if value is not None}
        for key in ("instructions", "chat_template_kwargs"):
            if not upstream.get(key):
                upstream.pop(key, None)
        upstream.update(
            model=self.model_uid, state=payload.get("state"), request_id=request_id
        )
        response = await self._client.post("/v1/systemone", json=upstream)
        if response.is_error:
            if response.status_code in (400, 413, 422, 429, 501):
                body = response.json()
                error = body.get("error") or body
                message = error.get("message") or "Native decision request was rejected"
                raise NativeDecisionError(response.status_code, message)
            raise NativeDecisionError(502, "Native decision engine failed")
        result = response.json()
        result.update(id=request_id, model=model)
        return result
