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

"""FastAPI dependency injection for REST API handlers.

The API instance is attached to the app in RESTfulAPI.serve() via app.state.api.
Handlers inject it via Depends(get_api); supervisor ref is obtained in-handler
with await api._get_supervisor_ref() when needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import Request

from ..core.replica_capabilities import RoutingOptions

if TYPE_CHECKING:
    from .restful_api import RESTfulAPI as APIHost
else:
    # Bound endpoints hide the host argument. Keep get_type_hints() usable
    # for extensions without importing the application while it is assembled.
    APIHost = Any


def get_api(request: Request) -> APIHost:
    """Return the RESTfulAPI instance for the current app (set in serve())."""
    return request.app.state.api


def _request_credential(request: Request) -> str:
    headers = {key.lower(): value for key, value in request.headers.items()}
    authorization = headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        bearer_token = authorization[7:].strip()
        if bearer_token:
            return bearer_token
    return headers.get("x-api-key", "").strip()


async def get_model(
    api: APIHost, model_uid: str, *, options: RoutingOptions | None = None
) -> Any:
    """Resolve a model through the API host's configured lookup."""
    # Resolve the existing module-level lookup at call time. Deployments can
    # override it before serving requests.
    from .restful_api import require_model

    return await require_model(
        api._get_supervisor_ref, model_uid, api._report_error_event, **(options or {})
    )
