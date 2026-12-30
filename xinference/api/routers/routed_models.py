"""Admin management of routed chat models, independent of Token Router."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Callable, TypeVar

from fastapi import HTTPException, Request, Security

from ..responses import JSONResponse
from ..routed_model_store import RoutedModel, RoutedModelStore, RoutedModelUnavailable
from .providers import _payload, commit_gateway_claim

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


def _store(api: RESTfulAPI) -> RoutedModelStore:
    if api._provider_store is None:
        raise HTTPException(503, "Routed model management is unavailable")
    if api._routed_model_store is None:
        api._routed_model_store = RoutedModelStore(
            api._provider_store.path.parent / "routes"
        )
    return api._routed_model_store


async def _storage(operation: Callable[[], _T]) -> _T:
    try:
        return await asyncio.to_thread(operation)
    except (OSError, RoutedModelUnavailable) as exc:
        if isinstance(exc, OSError):
            logger.exception("Cannot access the routed model configuration")
        raise HTTPException(
            503, "Cannot access the routed model configuration"
        ) from None


async def lookup(api: RESTfulAPI, uid: str) -> RoutedModel | None:
    if not uid.startswith("routed:") or api._provider_store is None:
        return None
    store = _store(api)
    route = await _storage(lambda: store.get(uid))
    return route if route is not None and route.enabled else None


async def active_models(api: RESTfulAPI) -> dict[str, dict]:
    if api._provider_store is None:
        return {}
    try:
        models = await _storage(_store(api).models)
    except HTTPException:
        # Keep independent local models available for discovery.
        return {}
    return {route.uid: route.info() for route in models if route.enabled}


async def list_routes(request: Request) -> JSONResponse:
    models = await _storage(_store(request.app.state.api).models)
    return JSONResponse(content={"data": [model.config() for model in models]})


async def _validate_targets(api: RESTfulAPI, model: RoutedModel) -> None:
    for uid in model.targets:
        if not uid.startswith("external:"):
            continue
        if uid not in await api._gateway_targets(uid):
            raise HTTPException(422, "An enabled external alias is required")
        await api._check_gateway_alias(uid)
    local = model.candidates(local_only=True)
    try:
        async with asyncio.timeout(5):
            supervisor = await api._get_supervisor_ref()
            physical = await supervisor.list_models()
            runtimes = await asyncio.gather(
                *(supervisor.resolve_token_router_runtime(uid) for uid in local)
            )
    except Exception:
        logger.exception("Cannot verify routed model targets")
        raise HTTPException(503, "Cannot verify routed model targets") from None
    if await api._gateway_conflicts({model.uid}, physical):
        raise HTTPException(409, "Model UID already in use")
    # A local deployment may be offline when the route is configured.
    for uid, runtime in zip(local, runtimes):
        info = physical.get(uid)
        if runtime is not None or (
            info is not None
            and (
                info.get("model_type") != "LLM"
                or "chat" not in info.get("model_ability", ["chat"])
            )
        ):
            raise HTTPException(422, "Expected a local chat model")


async def _change(
    request: Request, route_id: str | None, revision: str | None = None
) -> JSONResponse:
    api = request.app.state.api
    store = _store(api)
    create = route_id is None
    model = None
    if request.method != "DELETE":
        data = await _payload(request)
        if not create:
            revision = data.pop("revision", None)
            if data.setdefault("id", route_id) != route_id:
                raise HTTPException(422, "Routed model ID cannot change")
        try:
            if "revision" in data:
                raise ValueError("Do not supply a revision on create")
            model = RoutedModel.parse({**data, "revision": uuid.uuid4().hex})
        except TypeError:
            raise HTTPException(
                422, "Missing or unexpected routed model fields"
            ) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        route_id = model.id
    if not create and (not isinstance(revision, str) or not revision):
        raise HTTPException(422, "Expected the current revision")
    uid = f"routed:{route_id}"

    async def commit() -> JSONResponse:
        current = await _storage(lambda: store.get(uid))
        if (current.revision if current else None) != revision:
            raise HTTPException(
                409, "Routed model already exists or revision has changed"
            )
        if model is None:
            await _storage(lambda: store.delete(uid))
            return JSONResponse(content={"deleted": True})
        if model.enabled:
            await _validate_targets(api, model)
        await _storage(lambda: store.write(model))
        return JSONResponse(content=model.config(), status_code=201 if create else 200)

    return await commit_gateway_claim(api._provider_store, {uid}, commit)


async def create_route(request: Request) -> JSONResponse:
    return await _change(request, None)


async def update_route(request: Request, route_id: str) -> JSONResponse:
    return await _change(request, route_id)


async def delete_route(request: Request, route_id: str, revision: str) -> JSONResponse:
    return await _change(request, route_id, revision)


def register_routes(api: RESTfulAPI) -> None:
    if not api.is_authenticated():
        return
    for path, method, handler in (
        ("/v1/routed_models", "GET", list_routes),
        ("/v1/routed_models", "POST", create_route),
        ("/v1/routed_models/{route_id}", "PUT", update_route),
        ("/v1/routed_models/{route_id}", "DELETE", delete_route),
    ):
        api._router.add_api_route(
            path,
            handler,
            methods=[method],
            dependencies=[Security(api._auth_service, scopes=["admin"])],
        )
