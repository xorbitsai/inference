"""Benchmark job API, using the same model-management permissions as deployment."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Callable, ContextManager, Optional

from fastapi import HTTPException, Request, Security

from ... import __version__
from ...benchmark.consistency import CONSISTENCY_RUNNER, load_client
from ...benchmark.service import (
    BENCHMARK_TIMEOUT_SECONDS,
    BenchmarkConfig,
    BenchmarkService,
)
from ...constants import XINFERENCE_HOME
from ...core.exceptions import ModelNotReadyError
from ..responses import JSONResponse

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI


def service(api):
    if getattr(api, "_benchmark_service", None) is None:
        api._benchmark_service = BenchmarkService(Path(XINFERENCE_HOME) / "benchmarks")
    return api._benchmark_service


def register_routes(api: "RESTfulAPI") -> None:
    dependencies = (
        [Security(api._auth_service, scopes=["models:write", "models:read"])]
        if api.is_authenticated()
        else None
    )

    async def list_benchmarks() -> JSONResponse:
        return JSONResponse(content=service(api).list())

    async def create_benchmark(body: BenchmarkConfig, request: Request) -> JSONResponse:
        from ..dependencies import _request_credential

        api._check_model_access(request, body.model_uid, "LLM")
        token = _request_credential(request)
        credential_factory: Optional[Callable[[], ContextManager[str]]] = None
        auth = api._advanced_auth_service
        if auth is not None:
            principal = auth.verify_access_token(token)
            if principal is None:
                raise HTTPException(
                    status_code=401, detail="Invalid benchmark credential"
                )

            # Capture identity, not the expiring session token. A scoped lease
            # is created only when this job actually starts and revoked on exit.
            def acquire_credential():
                return auth.benchmark_credential(
                    principal, body.model_uid, BENCHMARK_TIMEOUT_SECONDS + 60
                )

            credential_factory = acquire_credential
            token = ""
        supervisor = await api._get_supervisor_ref()
        try:
            model = await supervisor.describe_running_model(body.model_uid)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=409, detail="Model is not ready") from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Model not found") from exc
        if model.get("model_type") != "LLM" or "chat" not in model.get(
            "model_ability", []
        ):
            raise HTTPException(
                status_code=422, detail="Benchmarks require a running chat LLM"
            )
        try:
            runtime_info = await supervisor.get_model_runtime_info(body.model_uid)
            context_length = runtime_info["runtime_context_length"]
        except (AttributeError, ValueError):
            # Older supervisors may lack this RPC, or the UID may lack replicas.
            context_length = None
        if context_length is None:
            context_length = model.get("context_length", 2**31)
        if body.input_tokens + body.output_tokens > context_length:
            raise HTTPException(
                status_code=422,
                detail="Input and output exceed the model context length",
            )
        if body.runner == CONSISTENCY_RUNNER:
            try:
                load_client()
            except ImportError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=str(exc),
                    headers={"X-Xinference-Error-Code": "kvretrace_unavailable"},
                ) from exc
        instances, hardware = await asyncio.gather(
            supervisor.get_instance_info(model_name=None, model_uid=body.model_uid),
            supervisor.get_cluster_device_info(detailed=True),
        )
        # Persist an explicit allowlist, never launch environments or credentials.
        fields = (
            "model_name",
            "model_type",
            "model_engine",
            "model_format",
            "model_size_in_billions",
            "quantization",
            "revision",
            "context_length",
            "replica",
            "address",
            "accelerators",
        )
        try:
            runtime = await supervisor.get_model_reload_config(body.model_uid)
            engine = {
                key: runtime.get(key)
                for key in ("engine", "engine_version", "model_config")
            }
        except (ValueError, NotImplementedError):
            # This runtime introspection is currently exposed by single-worker
            # vLLM/SGLang replicas. Other layouts retain model/placement metadata.
            engine = None
        snapshot = {
            "xinference_version": __version__,
            "engine": engine,
            "model": {k: model[k] for k in fields if k in model},
            "instances": [
                {
                    k: row[k]
                    for k in (
                        "model_uid",
                        "model_engine",
                        "replica",
                        "replica_statuses",
                        "n_worker",
                        "status",
                    )
                    if k in row
                }
                for row in instances
            ],
            "hardware": hardware,
            "target": "Xinference chat API (all replicas)",
            "input_length": "Approximate target calibrated with the model tokenizer; actual lengths from response usage",
            "cache_policy": "Independent prompts per stage; disjoint warmup prompts; server cache is not flushed",
        }
        if body.runner == CONSISTENCY_RUNNER:
            snapshot.update(
                input_length="Fixed public prompts. Input budget reserves 256 tokens.",
                cache_policy="Two serial controls per prompt and level. Server cache is not flushed.",
            )
        host = api._host
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        if ":" in host:
            host = f"[{host}]"
        result = service(api).create(
            body,
            snapshot,
            f"http://{host}:{api._port}",
            token,
            credential_factory=credential_factory,
        )
        return JSONResponse(content=result, status_code=201)

    def get_job(job_id, raw=False):
        try:
            return service(api).get(job_id, raw=raw)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Benchmark not found") from exc

    async def get_benchmark(job_id: str) -> JSONResponse:
        return JSONResponse(content=get_job(job_id))

    async def export_benchmark(job_id: str) -> JSONResponse:
        return JSONResponse(
            content=get_job(job_id, raw=True),
            headers={
                "Content-Disposition": f'attachment; filename="benchmark-{get_job(job_id)["id"]}.json"'
            },
        )

    async def stop_benchmark(job_id: str) -> JSONResponse:
        get_job(job_id)
        return JSONResponse(content=await service(api).stop(job_id))

    async def delete_benchmark(job_id: str) -> JSONResponse:
        get_job(job_id)
        try:
            service(api).delete(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(content={"status": "ok"})

    async def benchmark_logs(job_id: str) -> JSONResponse:
        get_job(job_id)
        return JSONResponse(content={"logs": service(api).logs(job_id)})

    for path, method, handler in (
        ("", "GET", list_benchmarks),
        ("", "POST", create_benchmark),
        ("/{job_id}", "GET", get_benchmark),
        ("/{job_id}", "DELETE", delete_benchmark),
        ("/{job_id}/stop", "POST", stop_benchmark),
        ("/{job_id}/export", "GET", export_benchmark),
        ("/{job_id}/logs", "GET", benchmark_logs),
    ):
        api._router.add_api_route(
            "/v1/benchmarks" + path,
            handler,
            methods=[method],
            dependencies=dependencies,
        )
