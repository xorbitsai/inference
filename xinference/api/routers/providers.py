"""Admin-only management of external OpenAI-compatible chat providers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import httpx
from fastapi import HTTPException, Request, Security
from filelock import AsyncFileLock

from ..._model_catalog import MODEL_KINDS, model_package_name
from ...core.lifecycle import finish_before_cancelling
from ..provider_store import (
    Provider,
    ProviderConflict,
    ProviderStore,
    ProviderUnavailable,
    connection,
    valid_model_id,
)
from ..responses import JSONResponse

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI


logger = logging.getLogger(__name__)
_T = TypeVar("_T")
_DISCOVERY_TIMEOUT = 20


async def commit_gateway_claim(
    store: ProviderStore | None,
    uids: set[str],
    commit: Callable[[], Coroutine[Any, Any, _T]],
) -> _T:
    """Serialize competing claims for the same UID across API processes."""
    if store is None or not uids:
        return await commit()
    locks = AsyncExitStack()
    try:
        # A launch can wait for model downloads. Only contend on overlapping
        # UIDs, in a stable order and with one timeout for a multi-alias save.
        try:
            async with asyncio.timeout(5):
                for uid in sorted(uids):
                    # UIDs can contain path separators and differ only by case.
                    name = hashlib.sha256(uid.encode()).hexdigest()
                    path = store.path.with_suffix(".claims") / f"{name}.lock"
                    await locks.enter_async_context(
                        AsyncFileLock(path, preserve_lock_file=True)
                    )
        except OSError:
            logger.exception("Cannot lock gateway model ownership")
            raise HTTPException(503, "Cannot lock gateway model ownership") from None
        return await finish_before_cancelling(commit())
    finally:
        await finish_before_cancelling(locks.aclose())


async def commit_local_claim(
    api: RESTfulAPI,
    model_uid: str | None,
    commit: Callable[[], Coroutine[Any, Any, _T]],
) -> _T:
    """Check and claim a local or virtual UID without racing a provider save."""
    if not isinstance(model_uid, str) or not model_uid.startswith(
        ("external:", "routed:")
    ):
        return await commit()

    async def checked() -> _T:
        from .routed_models import lookup

        if model_uid.startswith("routed:"):
            claimed = await lookup(api, model_uid) is not None
        else:
            claimed = model_uid in await api._gateway_targets(model_uid)
        if claimed:
            raise HTTPException(409, "Model UID already in use by the gateway")
        return await commit()

    return await commit_gateway_claim(api._provider_store, {model_uid}, checked)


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


def _store_error(exc: OSError | ProviderUnavailable, detail: str) -> HTTPException:
    # The store already reports a corrupt file once per version.
    if isinstance(exc, OSError):
        logger.exception(detail)
    return HTTPException(503, detail)


async def _write(
    store: ProviderStore, provider: Provider | None, previous: Provider | None
) -> None:
    try:
        await asyncio.to_thread(store.write, provider, previous)
    except ProviderConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except (OSError, ProviderUnavailable) as exc:
        raise _store_error(exc, "Cannot update the provider configuration") from None


async def _current(store: ProviderStore, provider_id: str, revision: str) -> Provider:
    try:
        return await asyncio.to_thread(store.get, provider_id, revision)
    except ProviderConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except (OSError, ProviderUnavailable) as exc:
        raise _store_error(exc, "Cannot load the provider configuration") from None


async def list_providers(request: Request) -> JSONResponse:
    try:
        providers = await asyncio.to_thread(_store(request).providers)
    except (OSError, ProviderUnavailable) as exc:
        raise _store_error(exc, "Cannot load the provider configuration") from None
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
        await _current(store, provider_id, data.get("revision", ""))
        if provider_id
        else None
    )
    try:
        provider = Provider.parse(data, previous)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    active = {"external:" + row.alias for row in provider.models if row.enabled}

    async def save() -> None:
        if active and await request.app.state.api._gateway_conflicts(active):
            raise HTTPException(
                409, "Gateway alias conflicts with a local or virtual model"
            )
        await _write(store, provider, previous)

    await commit_gateway_claim(store, active, save)
    return JSONResponse(content=provider.public(), status_code=200 if previous else 201)


async def create_provider(request: Request) -> JSONResponse:
    return await _save(request)


async def update_provider(request: Request, provider_id: str) -> JSONResponse:
    return await _save(request, provider_id)


async def delete_provider(
    request: Request, provider_id: str, revision: str
) -> JSONResponse:
    store = _store(request)
    await _write(store, None, await _current(store, provider_id, revision))
    return JSONResponse(content={"deleted": True})


@cache
def _non_llm_names() -> set[str]:
    # Split catalog filenames match model names. No need to load model engines
    # or parse hundreds of specs just to recognize IDs such as MiniMax-H3.
    root = Path(__file__).resolve().parents[2] / "model"
    return {
        path.stem.casefold()
        for kind in MODEL_KINDS
        if kind != "llm"
        for path in (root / model_package_name(kind) / "models").glob("*.json")
    }


_NON_CHAT_ID = re.compile(
    r"(?:^|[-_.:])(?:embed|embeddings?|rerank(?:er)?|moderation|whisper|transcribe|"
    r"tts|dall-e|gpt-image|sora)(?:$|[-_.:])"
)


def _is_chat_candidate(row: dict) -> bool:
    abilities = row.get("model_ability")
    if isinstance(abilities, list) and abilities:
        return "chat" in abilities
    kind = row.get("model_type") or row.get("type")
    if isinstance(kind, str) and kind.lower() in MODEL_KINDS:
        return kind.lower() == "llm"

    # OpenRouter describes outputs separately from multimodal inputs.
    architecture = row.get("architecture")
    if isinstance(architecture, dict):
        outputs = architecture.get("output_modalities")
        if isinstance(outputs, list) and outputs and "text" not in outputs:
            return False

    # OpenAI-compatible lists may only give an ID. Keep unfamiliar aliases
    # usable without making an inference request to test each one.
    name = row["id"].rsplit("/", 1)[-1].casefold()
    return name not in _non_llm_names() and not _NON_CHAT_ID.search(name)


async def discover_models(request: Request) -> JSONResponse:
    data = await _payload(request)
    current = None
    if "api_key" not in data and "id" in data:
        if not isinstance(data["id"], str):
            raise HTTPException(422, "Invalid provider ID")
        current = await _current(_store(request), data["id"], data.get("revision", ""))
    try:
        url, key = connection(data, current)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    # One explicit, bounded request. Never run a billable chat probe, follow
    # redirects, or expose the upstream response body to the management UI.
    try:
        async with (
            asyncio.timeout(_DISCOVERY_TIMEOUT),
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
        rows = [
            row
            for row in catalog["data"]
            if isinstance(row, dict)
            and valid_model_id(row.get("id"))
            and row["id"] != key
        ]
        if catalog["data"] and not rows:
            raise ValueError
        ids = sorted({row["id"] for row in rows if _is_chat_candidate(row)})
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
