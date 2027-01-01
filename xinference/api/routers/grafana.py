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
"""Same-origin, viewer-only access to the private Compose Grafana service."""

from typing import TYPE_CHECKING

import httpx
from fastapi import HTTPException, Request, Security
from fastapi.security import SecurityScopes
from fastapi.security.utils import get_authorization_scheme_param
from starlette.responses import Response

from ...core.monitor_config_store import GRAFANA_PATH, bundled_grafana_enabled

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI

GRAFANA_ORIGIN = "http://grafana:3000"
SESSION_COOKIE = "xinference_monitor"
SESSION_SECONDS = 120
_VIEWER_POST_PATHS = {
    "api/ds/query",
    "api/datasources/uid/prometheus/resources/api/v1/query",
    "api/datasources/uid/prometheus/resources/api/v1/query_range",
    "ofrep/v1/evaluate/flags",
    "api/frontend-metrics",
}


def register_routes(api: "RESTfulAPI") -> None:
    if not bundled_grafana_enabled():
        return

    from cryptography.fernet import Fernet, InvalidToken

    # Short-lived, opaque to the browser and valid only in this API process.
    # Re-run the live permission checks on every request, including after a
    # scope change. Never pass the Xinference credential to Grafana.
    sessions = Fernet(Fernet.generate_key())
    auth = api._auth_service if api.is_authenticated() else None

    async def start_session(request: Request) -> Response:
        # A fresh Grafana volume may still be migrating when the UI starts.
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
                health = await client.get(f"{GRAFANA_ORIGIN}{GRAFANA_PATH}/api/health")
                health.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Grafana unavailable") from exc
        response = Response(status_code=204, headers={"Cache-Control": "no-store"})
        if auth:
            _, token = get_authorization_scheme_param(
                request.headers.get("Authorization")
            )
            response.set_cookie(
                SESSION_COOKIE,
                sessions.encrypt(token.encode()).decode(),
                max_age=SESSION_SECONDS,
                path=f"{GRAFANA_PATH}/",
                secure=request.url.scheme == "https",
                httponly=True,
                samesite="strict",
            )
        return response

    async def proxy(request: Request, path: str) -> Response:
        if request.headers.get("sec-fetch-site", "same-origin") not in (
            "same-origin",
            "none",
        ):
            raise HTTPException(403, "Cross-origin dashboard request")
        if auth:
            try:
                token = sessions.decrypt(
                    request.cookies.get(SESSION_COOKIE, "").encode(),
                    ttl=SESSION_SECONDS,
                ).decode()
            except InvalidToken:
                raise HTTPException(401, "Monitoring session required")
            await auth(request, SecurityScopes(scopes=["monitor:view"]), token=token)

        # Only dashboard reads and the viewer POSTs are needed. Construct
        # the target from a fixed origin, never an admin-supplied dashboard URL.
        if (
            ".." in path.split("/")
            or "\\" in path
            or (
                request.method == "GET"
                and not path.startswith(("d/", "public/", "api/", "apis/", "avatar/"))
            )
            or (request.method == "POST" and path not in _VIEWER_POST_PATHS)
        ):
            raise HTTPException(404, "Unknown dashboard resource")
        target = httpx.URL(GRAFANA_ORIGIN).copy_with(
            path=f"{GRAFANA_PATH}/{path}", query=request.scope["query_string"]
        )
        headers = {
            name: request.headers[name]
            for name in ("accept", "content-type", "accept-language")
            if name in request.headers
        }
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
                upstream = await client.request(
                    request.method,
                    target,
                    headers=headers,
                    content=await request.body(),
                )
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Grafana unavailable") from exc

        headers = {
            "Content-Type": upstream.headers.get(
                "content-type", "application/octet-stream"
            ),
            "Cache-Control": (
                "private, max-age=3600" if path.startswith("public/") else "no-store"
            ),
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "SAMEORIGIN",
        }
        location = upstream.headers.get("location", "")
        if location.startswith(f"{GRAFANA_PATH}/"):
            headers["Location"] = location
        return Response(
            upstream.content, status_code=upstream.status_code, headers=headers
        )

    api._router.add_api_route(
        "/v1/cluster/monitor_session",
        start_session,
        methods=["POST"],
        dependencies=[Security(auth, scopes=["monitor:view"])] if auth else None,
    )
    api._router.add_api_route(
        f"{GRAFANA_PATH}/{{path:path}}",
        proxy,
        methods=["GET", "POST"],
        include_in_schema=False,
    )
