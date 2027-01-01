"""Management endpoints for running LLM replicas."""

from typing import Annotated, Literal, Optional

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .responses import JSONResponse


class Target(BaseModel):
    replica_id: Optional[Annotated[int, Field(strict=True, ge=0)]] = None
    role: Literal["all", "prefill", "decode"] = "all"

    model_config = ConfigDict(extra="forbid")


class Flush(Target):
    cache_type: Literal["prefix", "mm", "encoder"] = "prefix"
    scope: Literal["local", "all"] = "local"


class Profile(Target):
    num_steps: Optional[Annotated[int, Field(strict=True, gt=0)]] = None
    activities: Optional[list[Literal["CPU", "GPU"]]] = None
    # Only a single subdirectory of the server-managed trace root.
    output_dir: Optional[str] = Field(default=None, max_length=96)


def register_engine_controls(api, add_instance_route, dependencies, read_dependencies):
    async def run(request, model_uid, operation, options):
        # FastAPI otherwise takes the last query UID or silently prefers
        # the path. A management call must have one unambiguous target.
        supplied = request.query_params.getlist("model_uid")
        if supplied and (len(supplied) != 1 or supplied[0] != model_uid):
            raise HTTPException(400, "Ambiguous model_uid")
        api._check_model_access(request, model_uid, "LLM")
        if request.method == "POST" and set(request.query_params) - {"model_uid"}:
            # Ignoring a selector here could broadcast a targeted mutation.
            raise HTTPException(400, "Supply engine control options in the JSON body")
        try:
            supervisor = await api._get_supervisor_ref()
            result = await supervisor.engine_control(model_uid, operation, options)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if result is None:
            raise HTTPException(404, "No matching model replica")
        return JSONResponse(result)

    async def engine_capabilities(
        model_uid: str,
        request: Request,
        replica_id: Optional[int] = None,
        role: Literal["all", "prefill", "decode"] = "all",
    ) -> JSONResponse:
        return await run(
            request,
            model_uid,
            "engine_capabilities",
            dict(replica_id=replica_id, role=role),
        )

    async def flush_cache(
        model_uid: str, request: Request, body: Optional[Flush] = None
    ) -> JSONResponse:
        return await run(
            request,
            model_uid,
            "flush_cache",
            (body or Flush()).model_dump(exclude_none=True),
        )

    async def start_profile(
        model_uid: str, request: Request, body: Optional[Profile] = None
    ) -> JSONResponse:
        return await run(
            request,
            model_uid,
            "start_profile",
            (body or Profile()).model_dump(exclude_none=True),
        )

    async def stop_profile(
        model_uid: str, request: Request, body: Optional[Target] = None
    ) -> JSONResponse:
        return await run(
            request,
            model_uid,
            "stop_profile",
            (body or Target()).model_dump(exclude_none=True),
        )

    for handler in (engine_capabilities, flush_cache, start_profile, stop_profile):
        read = handler is engine_capabilities
        add_instance_route(
            "/v1/models/{model_uid}/" + handler.__name__,
            handler,
            methods=["GET" if read else "POST"],
            dependencies=read_dependencies if read else dependencies,
        )
