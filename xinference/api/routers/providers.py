"""Admin-only management of external OpenAI-compatible chat providers."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import httpx
from fastapi import HTTPException, Request, Security

from ..provider_store import (
    Provider,
    ProviderConflict,
    ProviderStore,
    ProviderUnavailable,
    connection,
)
from ..responses import JSONResponse

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI


async def _payload(request: Request) -> dict:
    # Parse after authorization. FastAPI validation errors can include the
    # complete input, which in this case can contain a credential.
    try:
        data = await request.json()
    except (ValueError, RecursionError):
        raise HTTPException(400, "Expected a JSON object") from None
    if not isinstance(data, dict):
        raise HTTPException(400, "Expected a JSON object")
    return data


def _store(request: Request) -> ProviderStore:
    store = request.app.state.api._provider_store
    if store is None:
        raise HTTPException(503, "Provider management is unavailable")
    return store


async def _write(
    store: ProviderStore, provider: Provider | None, previous: Provider | None
) -> None:
    try:
        await asyncio.to_thread(store.write, provider, previous)
    except ProviderConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except (OSError, ProviderUnavailable):
        raise HTTPException(503, "Cannot update the provider configuration") from None


def _current(store: ProviderStore, provider_id: str, revision: str) -> Provider:
    try:
        return store.get(provider_id, revision)
    except ProviderConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except (OSError, ProviderUnavailable):
        raise HTTPException(503, "Cannot load the provider configuration") from None


async def list_providers(request: Request) -> JSONResponse:
    try:
        providers = _store(request).providers()
    except (OSError, ProviderUnavailable):
        raise HTTPException(503, "Cannot load the provider configuration") from None
    return JSONResponse(
        content={
            "data": providers,
            "file_models": sorted(request.app.state.api._gateway_models or {}),
        }
    )


async def _save(request: Request, provider_id: str | None = None) -> JSONResponse:
    data = await _payload(request)
    store = _store(request)
    previous = (
        _current(store, provider_id, data.get("revision", "")) if provider_id else None
    )
    try:
        provider = Provider.parse(data, previous)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    active = {"external:" + row.alias for row in provider.models if row.enabled}
    if active:
        supervisor = await request.app.state.api._get_supervisor_ref()
        physical, virtual = await asyncio.gather(
            supervisor.list_models(), supervisor.list_virtual_models()
        )
        if active.intersection(physical) or active.intersection(virtual):
            raise HTTPException(
                409, "Gateway alias conflicts with a local or virtual model"
            )
    await _write(store, provider, previous)
    return JSONResponse(content=provider.public(), status_code=200 if previous else 201)


async def create_provider(request: Request) -> JSONResponse:
    return await _save(request)


async def update_provider(request: Request, provider_id: str) -> JSONResponse:
    return await _save(request, provider_id)


async def delete_provider(
    request: Request, provider_id: str, revision: str
) -> JSONResponse:
    store = _store(request)
    await _write(store, None, _current(store, provider_id, revision))
    return JSONResponse(content={"deleted": True})


async def discover_models(request: Request) -> JSONResponse:
    data = await _payload(request)
    current = None
    if "id" in data:
        if not isinstance(data["id"], str):
            raise HTTPException(422, "Invalid provider ID")
        current = _current(_store(request), data["id"], data.get("revision", ""))
    try:
        url, key = connection(data, current)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    # One explicit, bounded request. Never run a billable chat probe, follow
    # redirects, or expose the upstream response body to the management UI.
    try:
        async with (
            asyncio.timeout(20),
            httpx.AsyncClient(
                trust_env=False, follow_redirects=False, timeout=15
            ) as client,
            client.stream(
                "GET",
                url + "/models",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept-Encoding": "identity",
                },
            ) as response,
        ):
            if response.status_code in (401, 403):
                raise HTTPException(502, "Provider rejected the API key")
            if not response.is_success:
                raise HTTPException(
                    502, f"Provider returned HTTP {response.status_code}"
                )
            content = bytearray()
            async for chunk in response.aiter_bytes():
                if len(content) + len(chunk) > 8 * 1024 * 1024:
                    raise HTTPException(502, "Provider model catalog is too large")
                content.extend(chunk)
        catalog = json.loads(content)
        if not isinstance(catalog, dict) or not isinstance(catalog.get("data"), list):
            raise ValueError
        ids = sorted(
            {
                row["id"]
                for row in catalog["data"]
                if isinstance(row, dict)
                and isinstance(row.get("id"), str)
                and 0 < len(row["id"]) <= 512
                and row["id"].isprintable()
                and row["id"] != key
            }
        )
        if catalog["data"] and not ids:
            raise ValueError
    except (TimeoutError, httpx.TimeoutException):
        raise HTTPException(504, "Provider connection timed out") from None
    except httpx.HTTPError:
        raise HTTPException(502, "Cannot reach the provider") from None
    except (ValueError, RecursionError):
        raise HTTPException(502, "Invalid provider model catalog") from None
    return JSONResponse(content={"models": ids})


def register_routes(api: RESTfulAPI) -> None:
    # Without authenticated administrators, only the startup file is trusted.
    if not api.is_authenticated():
        return
    for path, method, handler in (
        ("/v1/providers", "GET", list_providers),
        ("/v1/providers", "POST", create_provider),
        ("/v1/providers/discover", "POST", discover_models),
        ("/v1/providers/{provider_id}", "PUT", update_provider),
        ("/v1/providers/{provider_id}", "DELETE", delete_provider),
    ):
        api._router.add_api_route(
            path,
            handler,
            methods=[method],
            dependencies=[Security(api._auth_service, scopes=["admin"])],
        )
