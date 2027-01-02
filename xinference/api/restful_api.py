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

"""REST API application, shared services and handler bindings."""

import asyncio
import gc
import inspect
import ipaddress
import logging
import multiprocessing
import os
import pprint
import socket
import time
import uuid as uuid
import warnings
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, get_type_hints

import aiohttp
import httpx
import xoscar as xo
from aioprometheus import REGISTRY, MetricsMiddleware
from aioprometheus.asgi.starlette import metrics
from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.utils import is_body_allowed_for_status_code
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import PlainTextResponse
from uvicorn import Config, Server
from xoscar.utils import get_next_port

from .. import inference_diagnostics as inference_diagnostics
from ..constants import (
    XINFERENCE_ALLOWED_IPS,
    XINFERENCE_AUTH_DB_PATH,
    XINFERENCE_DEFAULT_ENDPOINT_PORT,
    XINFERENCE_HOME,
    XINFERENCE_HTTP_LIMIT_CONCURRENCY,
    XINFERENCE_HTTP_REQUEST_TIMEOUT,
    XINFERENCE_HTTP_TIMEOUT_KEEP_ALIVE,
    XINFERENCE_LAUNCH_HISTORY_DB_PATH,
    XINFERENCE_MONITOR_CONFIG_DB_PATH,
    XINFERENCE_REQUIRE_CACHE_SALT,
    XINFERENCE_SYSTEM_SETTINGS_PATH,
    XINFERENCE_TOKEN_ROUTER_ENABLED,
    get_auth_encryption_key,
    get_auth_jwt_secret_key,
    is_auth_advanced,
    is_metrics_disabled,
)
from ..core.event import Event, EventCollectorActor, EventType
from ..core.exceptions import InvalidModelRequestError as InvalidModelRequestError
from ..core.http_protocol import create_hardened_http_protocol
from ..core.supervisor import SupervisorActor
from ..core.utils import CancelMixin
from ..router.gateway import GatewayModel, load_gateway_models
from ..types import CreateChatCompletion as CreateChatCompletion
from . import gateway
from .dependencies import _request_credential
from .frontend_static import mount_frontend
from .handlers import (
    anthropic,
    audio,
    catalog,
    chat,
    completions,
    embeddings,
    errors,
    images,
    inference,
    llm,
    meshes,
    models,
    ocr,
    replicas,
    responses,
    sdapi,
    videos,
    worlds,
)
from .handlers.audio import _guard_speech_stream_failure
from .handlers.llm import INFERENCE_ADMISSION_VERSION as INFERENCE_ADMISSION_VERSION
from .handlers.llm import _parse_llm_request as _parse_llm_request
from .handlers.meshes import _guard_mesh_stream_failure
from .model_request_logging import (
    InferenceRequestRejected,
    ModelRequestLoggingRoute,
    get_model_request_id,
)
from .protocols import parse_anthropic_request as parse_anthropic_request
from .provider_store import ProviderStore
from .replica_drain import ReplicaDrainMiddleware, ReplicaDrainRequests
from .responses import JSONResponse as JSONResponse
from .routed_model_store import RoutedModelStore
from .routing_observability import ROUTER_HEADERS
from .schemas import CreateCompletionRequest as CreateCompletionRequest
from .streaming import _finish_model_stream_cleanup as _finish_model_stream_cleanup
from .streaming import _release_model_stream as _release_model_stream
from .utils import require_model as require_model

logger = logging.getLogger(__name__)


def _log_setup_required_notice(setup_token: str) -> None:
    """Show the operator's bootstrap secret only while initial setup is pending."""
    logger.warning(
        "\n"
        + "=" * 60
        + "\n"
        + "  FIRST-RUN SETUP REQUIRED\n"
        + "  Setup token: %s\n"
        + "  Create the initial admin account at POST /v1/admin/setup\n"
        + "  (or via the web UI's setup page).\n"
        + "=" * 60,
        setup_token,
    )


class RESTfulAPI(CancelMixin):
    _gateway_models: Optional[dict[str, GatewayModel]] = None
    _gateway_client: Optional[httpx.AsyncClient] = None
    _provider_store: Optional[ProviderStore] = None
    _routed_model_store: Optional[RoutedModelStore] = None
    _allowed_ip_list: Optional[List[ipaddress.IPv4Network]] = None
    _cluster_metrics_task: Optional[asyncio.Task[None]] = None

    @asynccontextmanager
    async def _lifespan(self, _app: FastAPI) -> AsyncIterator[None]:
        # Keep the large startup heap out of full collections while continuing
        # to collect cycles created by requests. Extend any existing freeze
        # with the API startup graph; unfreeze only when this lifespan owns it.
        owns_gc_freeze = gc.get_freeze_count() == 0
        # A runtime may already have frozen a small startup graph. Include the
        # libraries initialized for this API even then; only undo a freeze that
        # this lifespan owns, keeping the pre-existing owner's policy intact.
        gc.collect()
        gc.freeze()
        jobs = getattr(getattr(_app, "state", None), "generation_tasks", None)
        try:
            if self._gateway_models:
                # Keep the API available to resolve a conflict. Discovery and
                # inference recheck ownership, including after an admin edit.
                try:
                    async with asyncio.timeout(5):
                        autostart = await self._gateway_autostart_uids()
                    conflicts = self._gateway_models.keys() & autostart
                    if conflicts:
                        logger.warning(
                            "Startup gateway aliases blocked by enabled autostart models: %s",
                            sorted(conflicts),
                        )
                except Exception:
                    logger.warning(
                        "Cannot verify startup gateway aliases against autostart",
                        exc_info=True,
                    )
            if jobs is not None and (jobs.root / "tasks.db").is_file():
                try:
                    await jobs.start()
                except Exception:
                    logger.exception("Unable to initialize generation history")
            if not is_metrics_disabled():
                self._cluster_metrics_task = asyncio.create_task(
                    self._cluster_metrics_update_loop(),
                    name="cluster-metrics-updater",
                )
            yield
        finally:
            if jobs is not None:
                await jobs.close()
            if owns_gc_freeze:
                gc.unfreeze()
            if getattr(self, "_benchmark_service", None) is not None:
                await self._benchmark_service.close()
            try:
                task = self._cluster_metrics_task
                self._cluster_metrics_task = None
                if task is not None:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        logger.warning(
                            "Cluster metrics updater failed during shutdown",
                            exc_info=True,
                        )
            finally:
                async with AsyncExitStack() as clients:
                    if self._gateway_client is not None:
                        clients.push_async_callback(self._gateway_client.aclose)
                        self._gateway_client = None
                    clients.push_async_callback(self._close_token_router_client)
                    clients.push_async_callback(self._close_elasticsearch_client)

    def __init__(
        self,
        supervisor_address: str,
        host: str,
        port: int,
        *,
        api_key_cache_enabled: bool = True,
    ):
        super().__init__()
        self._gateway_models = load_gateway_models()
        self._supervisor_address = supervisor_address
        self._host = host
        self._port = port
        self._supervisor_ref = None
        self._event_collector_ref = None
        self._advanced_auth_service = None
        self._auth_service: Any = None
        self._uid_to_model_name: dict = {}
        self._benchmark_service: Any = None

        # Authentication has two modes: the database-backed advanced auth
        # (enabled by default via XINFERENCE_AUTH_ADVANCED), and no auth at
        # all (XINFERENCE_AUTH_ADVANCED=0/false/no). When advanced auth is
        # disabled, _advanced_auth_service stays None and every endpoint is
        # served without authentication.
        #
        # These are resolved at construction time (not from module-level
        # constants) so a server started in a forked subprocess honors the
        # XINFERENCE_AUTH_ADVANCED value in its environment rather than a value
        # frozen when the parent first imported constants.
        if is_auth_advanced():
            jwt_secret_key = get_auth_jwt_secret_key()
            encryption_key = get_auth_encryption_key()
            if not jwt_secret_key:
                raise SystemExit(
                    "ERROR: XINFERENCE_AUTH_JWT_SECRET_KEY must be set when using advanced auth."
                )
            if not encryption_key:
                raise SystemExit(
                    "ERROR: XINFERENCE_AUTH_ENCRYPTION_KEY must be set when using advanced auth."
                )
            from .oauth2.advanced.auth_service import AdvancedAuthService

            self._advanced_auth_service = AdvancedAuthService(
                db_path=XINFERENCE_AUTH_DB_PATH,
                jwt_secret_key=jwt_secret_key,
                encryption_key=encryption_key,
                api_key_cache_enabled=api_key_cache_enabled,
            )
            self._provider_store = ProviderStore(
                Path(XINFERENCE_HOME) / "gateway" / "providers.enc",
                encryption_key,
                set(self._gateway_models or {}),
            )
            self._auth_service = self._advanced_auth_service
            setup_token = self._advanced_auth_service.setup_token
            if setup_token is not None:
                _log_setup_required_notice(setup_token)

        from ..core.launch_history_store import create_launch_history_store
        from ..core.model_favorites_store import create_model_favorites_store

        self._model_favorites_store = create_model_favorites_store(
            XINFERENCE_AUTH_DB_PATH,
            self._advanced_auth_service.db if self._advanced_auth_service else None,
        )

        self._launch_history_store = create_launch_history_store(
            XINFERENCE_LAUNCH_HISTORY_DB_PATH,
            service="api",
            auth_store=(
                self._advanced_auth_service.db if self._advanced_auth_service else None
            ),
        )

        from ..core.monitor_config_store import MonitorConfigStore

        self._monitor_config_store = MonitorConfigStore(
            XINFERENCE_MONITOR_CONFIG_DB_PATH
        )

        from ..core.system_settings_store import initialize_system_settings

        self._system_settings_store = initialize_system_settings(
            XINFERENCE_SYSTEM_SETTINGS_PATH
        )

        from ..core.observability_settings_store import (
            initialize_observability_settings,
        )

        self._observability_settings_store = initialize_observability_settings(
            XINFERENCE_SYSTEM_SETTINGS_PATH
        )

        self._router = APIRouter(route_class=ModelRequestLoggingRoute)
        self._elasticsearch_client: Optional[aiohttp.ClientSession] = None
        self._token_router_client: Optional[httpx.AsyncClient] = None
        self._cluster_metrics_task = None
        self._app = FastAPI(lifespan=self._lifespan)
        self._replica_drain_requests = ReplicaDrainRequests()
        self._app.add_middleware(
            ReplicaDrainMiddleware, tracker=self._replica_drain_requests
        )
        # Initialize allowed IP list once
        self._init_allowed_ip_list()

    def _init_allowed_ip_list(self):
        """Initialize the allowed IP list from environment variable."""
        if RESTfulAPI._allowed_ip_list is None:
            # ie: export XINFERENCE_ALLOWED_IPS=192.168.1.0/24
            allowed_ips = XINFERENCE_ALLOWED_IPS
            if allowed_ips:
                RESTfulAPI._allowed_ip_list = []
                for ip in allowed_ips.split(","):
                    ip = ip.strip()
                    try:
                        # Try parsing as network/CIDR
                        if "/" in ip:
                            RESTfulAPI._allowed_ip_list.append(ipaddress.ip_network(ip))
                        else:
                            # Parse as single IP
                            RESTfulAPI._allowed_ip_list.append(
                                ipaddress.ip_network(f"{ip}/32")
                            )
                    except ValueError:
                        logger.error(
                            f"Invalid IP address or network: {ip}", exc_info=True
                        )
                        continue

    def _is_ip_allowed(self, ip: str) -> bool:
        """Check if an IP is allowed based on configured rules."""
        if not RESTfulAPI._allowed_ip_list:
            return True

        try:
            client_ip = ipaddress.ip_address(ip)
            return any(
                client_ip in allowed_net for allowed_net in RESTfulAPI._allowed_ip_list
            )
        except ValueError:
            return False

    def is_authenticated(self):
        return self._advanced_auth_service is not None

    def _check_model_access(
        self,
        request,
        model_uid: str,
        model_type: Optional[str] = None,
        *,
        token: Optional[str] = None,
    ):
        if not self._advanced_auth_service:
            return
        # An authenticated browser WebSocket can have no credential headers.
        entry = getattr(request.state, "authenticated_api_key", None)
        if entry is not None:
            allowed = entry.has_model_access(model_uid, model_type)
        else:
            token = token or _request_credential(request)
            if not token:
                return
            allowed = self._advanced_auth_service.validate_model_access(
                token, model_uid, model_type
            )
        if not allowed:
            request.state._audit_model_uid = model_uid
            request.state._audit_model_type = model_type or ""
            request.state.audit_status = "denied"
            raise InferenceRequestRejected(
                403,
                f"API key does not have access to model: {model_uid}",
                reason="model_access_denied",
            )
        # Store audit context for deferred recording after request completes
        request.state._audit_model_uid = model_uid
        request.state._audit_model_type = model_type or ""

    def _record_audit(
        self,
        request,
        model_uid: str,
        model_type: str,
        status: str,
        latency_s: float = 0.0,
    ):
        if not self._advanced_auth_service:
            return
        identity = getattr(request.state, "audit_identity", {}) or {}
        if identity.get("auth_type") != "api_key":
            return
        username = identity.get("user", "")
        api_key_name = identity.get("api_key_name", "")
        api_key_prefix = identity.get("api_key_prefix", "")

        model_name = (
            getattr(request.state, "model_name", "")
            or self._uid_to_model_name.get(model_uid, "")
            or ""
        )

        from ..core import metrics as _metrics
        from .oauth2.advanced.audit import record_audit_event

        record_audit_event(
            user=username,
            api_key_name=api_key_name,
            api_key_prefix=api_key_prefix,
            model_id=model_uid,
            model_name=model_name,
            model_type=model_type,
            endpoint=request.url.path,
            status=status,
            latency_ms=round(latency_s * 1000, 1),
            client_ip=request.client.host if request.client else "",
            category="inference",
            auth_type="api_key",
            method=request.method,
            status_code=getattr(request.state, "audit_status_code", 0),
            request_id=str(getattr(request.state, "model_request_id", "") or ""),
        )
        request.state.audit_recorded = True
        _requests_total = getattr(_metrics, "api_key_requests_total", None)
        if _requests_total is not None:
            _requests_total.inc(
                {
                    "user": username,
                    "api_key_name": api_key_name,
                    "model_id": model_uid,
                    "model_name": model_name,
                    "model_type": model_type,
                    "status": status,
                }
            )
        _duration = getattr(_metrics, "api_key_request_duration_seconds", None)
        if _duration is not None:
            _duration.observe(
                {
                    "model_id": model_uid,
                    "model_type": model_type,
                    "model_name": model_name,
                },
                latency_s,
            )

    def _record_admin_audit(
        self,
        request: Request,
        status: str,
        latency_s: float = 0.0,
        status_code: int = 0,
        category: str = "",
    ) -> None:
        if not self._advanced_auth_service:
            return
        identity = getattr(request.state, "audit_identity", {}) or {}
        username = str(identity.get("user", ""))
        api_key_name = str(identity.get("api_key_name", ""))
        api_key_prefix = str(identity.get("api_key_prefix", ""))
        auth_type = str(identity.get("auth_type", ""))
        if not username and not auth_type:
            token = request.headers.get("Authorization", "").replace("Bearer ", "")
            if token:
                payload = self._advanced_auth_service.verify_access_token(token)
                username = payload.get("sub", "") if payload else ""
                auth_type = "jwt" if payload else ""

        from .oauth2.advanced.audit import classify_endpoint, record_audit_event

        record_audit_event(
            user=username,
            api_key_name=api_key_name,
            api_key_prefix=api_key_prefix,
            model_id=str(getattr(request.state, "audit_model_id", "") or ""),
            model_name=str(getattr(request.state, "audit_model_name", "") or ""),
            model_type=str(getattr(request.state, "audit_model_type", "") or ""),
            endpoint=request.url.path,
            status=status,
            latency_ms=round(latency_s * 1000, 1),
            client_ip=request.client.host if request.client else "",
            category=category or classify_endpoint(request.url.path),
            auth_type=auth_type,
            method=request.method,
            status_code=status_code,
            request_id=str(getattr(request.state, "model_request_id", "") or ""),
        )
        request.state.audit_recorded = True

    async def _audit_middleware(self, request: Request, call_next):
        from .oauth2.advanced.audit import (
            classify_endpoint,
            should_skip_audit,
            should_skip_completed_audit,
        )

        started = time.perf_counter()
        request_id = get_model_request_id(request)
        try:
            response = await call_next(request)
        except Exception:
            if (
                self._advanced_auth_service
                and not should_skip_audit(request.url.path)
                and not getattr(request.state, "audit_recorded", False)
            ):
                request.state.audit_status_code = 500
                self._record_admin_audit(
                    request,
                    "error",
                    time.perf_counter() - started,
                    status_code=500,
                )
            raise

        response.headers.setdefault("X-Request-ID", request_id)
        if (
            not self._advanced_auth_service
            or should_skip_audit(request.url.path)
            or getattr(request.state, "audit_recorded", False)
        ):
            return response

        status_code = response.status_code
        if should_skip_completed_audit(request.method, request.url.path, status_code):
            return response

        latency_s = time.perf_counter() - started
        request.state.audit_status_code = status_code
        model_uid = getattr(request.state, "_audit_model_uid", "")
        audit_status = getattr(request.state, "audit_status", "")
        if not audit_status:
            if status_code < 400:
                audit_status = "success"
            elif model_uid and status_code == 404:
                audit_status = "model_not_found"
            elif request.method == "POST" and request.url.path == "/token":
                audit_status = "login_failed"
            else:
                audit_status = "error"

        if model_uid:
            model_type = getattr(request.state, "_audit_model_type", "")
            self._record_audit(request, model_uid, model_type, audit_status, latency_s)
        if not getattr(request.state, "audit_recorded", False):
            if model_uid:
                request.state.audit_model_id = model_uid
                request.state.audit_model_type = getattr(
                    request.state, "_audit_model_type", ""
                )
            self._record_admin_audit(
                request,
                audit_status,
                latency_s,
                status_code=status_code,
                category=classify_endpoint(request.url.path),
            )
        return response

    @staticmethod
    def _set_trace_model(model_uid: Optional[str]) -> None:
        if not model_uid:
            return

        try:
            from opentelemetry.trace import get_current_span

            span = get_current_span()
            if span is not None and span.is_recording():
                span.set_attribute("xinference.model_uid", model_uid)
        except ImportError:
            return
        except Exception:
            logger.debug("Failed to attach model uid to current trace span.")

    @staticmethod
    def _set_trace_model_type(model_type: Optional[str]) -> None:
        if not model_type:
            return

        try:
            from opentelemetry.trace import get_current_span

            span = get_current_span()
            if span is not None and span.is_recording():
                span.set_attribute("xinference.model_type", model_type)
        except ImportError:
            return
        except Exception:
            logger.debug("Failed to attach model type to current trace span.")

    async def _get_supervisor_ref(self) -> xo.ActorRefType[SupervisorActor]:
        if self._supervisor_ref is None:
            self._supervisor_ref = await xo.actor_ref(
                address=self._supervisor_address, uid=SupervisorActor.default_uid()
            )
        return self._supervisor_ref

    async def _get_event_collector_ref(self) -> xo.ActorRefType[EventCollectorActor]:
        if self._event_collector_ref is None:
            self._event_collector_ref = await xo.actor_ref(
                address=self._supervisor_address, uid=EventCollectorActor.default_uid()
            )
        return self._event_collector_ref

    async def _report_error_event(self, model_uid: Optional[str], content: str) -> None:
        if model_uid is None:
            return
        try:
            event_collector_ref = await self._get_event_collector_ref()
            await event_collector_ref.report_event(
                model_uid,
                Event(
                    event_type=EventType.ERROR,
                    event_ts=int(time.time()),
                    event_content=content,
                ),
            )
        except Exception:
            logger.exception(
                "Report error event failed, model: %s, content: %s", model_uid, content
            )

    def _get_elasticsearch_client(self) -> aiohttp.ClientSession:
        client = getattr(self, "_elasticsearch_client", None)
        if client is None or client.closed:
            client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
            self._elasticsearch_client = client
        return client

    async def _close_elasticsearch_client(self) -> None:
        client = getattr(self, "_elasticsearch_client", None)
        if client is not None:
            await client.close()
            self._elasticsearch_client = None

    def serve(
        self,
        logging_conf: Optional[dict] = None,
        *,
        server_factory: Optional[Callable[[Config], Server]] = None,
        sockets: Optional[List[socket.socket]] = None,
    ):
        # Optional fastapi-guard security middleware (no-op when disabled).
        # Attached FIRST so it nests INSIDE both CORS and the audited IP
        # middleware (Starlette runs the last-added middleware outermost):
        # the effective chain is audit/IP -> CORS -> guard -> app, so guard's
        # own rejections (403/429) leave with CORS headers (cross-origin
        # browser clients can read them) and still pass through the audit
        # wrapper keeping X-Request-ID, while the XINFERENCE_ALLOWED_IPS
        # allowlist stays first in line on the way in.
        from .guard_integration import attach_guard, uvicorn_forwarded_allow_ips

        attach_guard(self._app)

        self._app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[
                "X-Xinference-Error-Code",
                "Retry-After",
                "X-Request-ID",
                *ROUTER_HEADERS,
            ],
        )

        async def ip_restriction_middleware(request: Request, call_next):
            client_ip = request.client.host
            if not self._is_ip_allowed(client_ip):
                return PlainTextResponse(
                    status_code=403, content=f"Access denied for IP: {client_ip}\n"
                )
            response = await call_next(request)
            return response

        @self._app.middleware("http")
        async def audited_ip_middleware(request: Request, call_next):
            async def check_ip(inner_request):
                return await ip_restriction_middleware(inner_request, call_next)

            response = await self._audit_middleware(request, check_ip)
            if request.url.path == "/v1/meshes/generations":
                return _guard_mesh_stream_failure(request, response)
            return _guard_speech_stream_failure(request, response)

        # Initialise OpenTelemetry tracing & metrics (no-op when disabled)
        from .. import constants as xinference_constants

        if xinference_constants.XINFERENCE_ENABLE_OTEL:
            try:
                from ..core.otel import setup_otel

                setup_otel(self._app, register_worker_metrics=False)
            except Exception:
                logger.exception(
                    "Failed to initialise OpenTelemetry — continuing without OTEL."
                )

        @self._app.exception_handler(RequestValidationError)
        async def validation_exception_handler(
            request: Request, exc: RequestValidationError
        ):
            return JSONResponse(
                status_code=422,
                content={
                    "detail": errors._json_safe_errors(jsonable_encoder(exc.errors()))
                },
            )

        @self._app.exception_handler(StarletteHTTPException)
        async def http_exception_handler(request: Request, exc: StarletteHTTPException):
            headers = getattr(exc, "headers", None)
            if not is_body_allowed_for_status_code(exc.status_code):
                return Response(status_code=exc.status_code, headers=headers)
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": errors._json_safe_errors(exc.detail)},
                headers=headers,
            )

        @self._app.exception_handler(500)
        async def internal_exception_handler(request: Request, exc: Exception):
            logger.exception("Handling request %s failed: %s", request.url, exc)
            return PlainTextResponse(
                status_code=500, content=f"Internal Server Error: {exc}"
            )

        # Attach API instance for dependency injection (Depends(get_api), etc.)
        self._app.state.api = self
        self._app.state.advanced_auth = self._advanced_auth_service
        self._app.state.monitor_config_store = self._monitor_config_store
        self._app.state.system_settings_store = self._system_settings_store
        self._app.state.observability_settings_store = (
            self._observability_settings_store
        )

        # Register all domain routes from routers/ modules
        from .routers import register_all_routes

        register_all_routes(self)

        # Register advanced auth routes if enabled
        if self._advanced_auth_service:
            from .oauth2.advanced.routes import register_advanced_auth_routes

            # Security/rate-limit admin routes are registered by
            # register_advanced_auth_routes; do not register them twice.
            register_advanced_auth_routes(self)

            from ..constants import XINFERENCE_OIDC_ENABLED

            if XINFERENCE_OIDC_ENABLED:
                from .oauth2.advanced.oidc import (
                    register_oidc_routes,
                    validate_oidc_config,
                )

                validate_oidc_config()
                register_oidc_routes(self)

        from ..extensions import APIExtensionContext, configure_api, get_extensions

        if get_extensions():
            configure_api(
                APIExtensionContext(
                    app=self._app,
                    router=self._router,
                    auth_service=self._auth_service,
                    auth_enabled=self.is_authenticated(),
                    get_supervisor_ref=self._get_supervisor_ref,
                )
            )

        if is_metrics_disabled():
            logger.info(
                "Supervisor metrics is disabled due to the environment XINFERENCE_DISABLE_METRICS=1"
            )
            self._app.include_router(self._router)
        else:
            # Only remove MetricsMiddleware's HTTP counters to avoid duplicates
            # on restart; preserve xinference:* custom metrics registered at
            # module level in metrics.py.
            from ..core.metrics import _WORKER_ONLY_METRICS

            for collector in list(REGISTRY.get_all()):
                if not collector.name.startswith("xinference:"):
                    REGISTRY.deregister(collector.name)
                elif collector.name in _WORKER_ONLY_METRICS:
                    REGISTRY.deregister(collector.name)
            self._app.add_middleware(MetricsMiddleware)
            self._app.include_router(self._router)
            self._app.add_route("/metrics", metrics)

        # Check all the routes returns Response.
        # This is to avoid `jsonable_encoder` performance issue:
        # https://github.com/xorbitsai/inference/issues/647
        invalid_routes = []
        try:
            for router in self._router.routes:
                from starlette.routing import WebSocketRoute

                if isinstance(router, WebSocketRoute):
                    continue
                return_annotation = router.endpoint.__annotations__.get("return")
                # Resolve string annotations (e.g. under __future__ annotations)
                if isinstance(return_annotation, str):
                    try:
                        hints = get_type_hints(router.endpoint)
                        return_annotation = hints.get("return")
                    except Exception:
                        pass
                    # Fallback: resolve by name from the endpoint's module globals
                    if isinstance(return_annotation, str):
                        globals = getattr(router.endpoint, "__globals__", {})
                        return_annotation = globals.get(
                            return_annotation, return_annotation
                        )
                if not inspect.isclass(return_annotation) or not issubclass(
                    return_annotation, Response
                ):
                    invalid_routes.append(
                        (router.path, router.endpoint, return_annotation)
                    )
        except Exception:
            pass  # In case that some Python version does not have __annotations__
        if invalid_routes:
            raise Exception(
                f"The return value type of the following routes is not Response: \n"
                f"{pprint.pformat(invalid_routes)}"
            )

        try:
            package_file_path = __import__("xinference").__file__
            assert package_file_path is not None
            lib_location = os.path.abspath(os.path.dirname(package_file_path))
        except ImportError as e:
            raise ImportError(f"Xinference is imported incorrectly: {e}")

        ui_dist_location = os.environ.get(
            "XINFERENCE_FRONTEND_DIST_DIR",
            os.path.join(lib_location, "ui", "web", "dist"),
        )
        if not mount_frontend(self._app, Path(ui_dist_location)):
            warnings.warn(
                f"""
            The Xinference web UI is not built at expected directory: {ui_dist_location}
            The API keeps serving without the web UI. To enable it, build the
            frontend static export from the repository "frontend/" directory with
            "npm ci && npm run build" (this stages the export at the directory
            above), or set XINFERENCE_FRONTEND_DIST_DIR to an export directory,
            and restart. For frontend development, run "npm run dev" instead.
            """
            )

        config = Config(
            app=self._app,
            host=self._host,
            port=self._port,
            log_config=logging_conf,
            proxy_headers=True,
            # With the guard enabled, only explicitly trusted proxies may
            # rewrite the client address from X-Forwarded-For; trusting any
            # peer here would let a direct client forge its identity before
            # guard (or the allowlist above) ever sees the request.
            # No-op ("*") when the guard is disabled.
            forwarded_allow_ips=uvicorn_forwarded_allow_ips(),
            # Slow HTTP DoS (Slowloris) protection, see xinference/core/http_protocol.py
            http=create_hardened_http_protocol(XINFERENCE_HTTP_REQUEST_TIMEOUT),
            timeout_keep_alive=XINFERENCE_HTTP_TIMEOUT_KEEP_ALIVE,
            limit_concurrency=XINFERENCE_HTTP_LIMIT_CONCURRENCY,
        )
        server = (server_factory or Server)(config)
        if sockets is None:
            server.run()
        else:
            server.run(sockets=sockets)

    async def _cluster_metrics_update_loop(self):
        """Periodically refresh Supervisor-side Prometheus Gauges (every 15s)."""
        from ..core.metrics import update_cluster_metrics, update_security_gauges

        while True:
            try:
                supervisor_ref = await self._get_supervisor_ref()
                cluster_data = await supervisor_ref.get_cluster_metrics_data()
                models_data = await supervisor_ref.list_models()
                update_cluster_metrics(
                    cluster_data,
                    models_data,
                    supervisor_address=self._supervisor_address,
                )
                if self._advanced_auth_service:
                    update_security_gauges(self._advanced_auth_service)
            except asyncio.CancelledError:
                raise
            except (ConnectionError, xo.ActorNotExist, xo.ServerClosed) as e:
                logger.warning("Failed to update cluster metrics: %s", e)
            except Exception:
                logger.warning("Failed to update cluster metrics", exc_info=True)

            await asyncio.sleep(15)

    async def _get_model_last_error(self, replica_model_uid: bytes, e: Exception):
        if not isinstance(e, xo.ServerClosed):
            return e
        try:
            model_status = await (await self._get_supervisor_ref()).get_model_status(
                replica_model_uid.decode("utf-8")
            )
            if model_status is not None and model_status.last_error:
                return Exception(model_status.last_error)
        except Exception as ex:
            return ex
        return e

    @staticmethod
    def _apply_cache_salt(request: Request, source: dict, *targets: dict) -> None:
        from ..cache_isolation import validate_cache_salt
        from ..extensions import resolve_cache_salt

        try:
            provided = resolve_cache_salt(request)
        except Exception:
            # Extension errors may contain credentials; do not log or echo them.
            raise HTTPException(500, "Cache salt provider failed") from None
        try:
            salt = validate_cache_salt(
                provided.value if provided is not None else source.get("cache_salt")
            )
            if XINFERENCE_REQUIRE_CACHE_SALT and salt is None:
                raise ValueError("cache_salt is required")
        except ValueError as exc:
            raise InferenceRequestRejected(
                400, str(exc), reason="invalid_cache_salt"
            ) from None
        for target in (source, *targets):
            target.pop("cache_salt", None)
            if salt is not None:
                target["cache_salt"] = salt

    @property
    def _token_router_enabled(self) -> bool:
        return XINFERENCE_TOKEN_ROUTER_ENABLED

    # Bind handlers as ordinary methods so routers and extensions share the same
    # API instance, signatures and override points.

    _get_token_router_client = gateway._get_token_router_client
    _close_token_router_client = gateway._close_token_router_client
    _open_token_router_chat_completion = gateway._open_token_router_chat_completion
    _proxy_token_router_chat_completion = gateway._proxy_token_router_chat_completion
    _gateway_targets = gateway._gateway_targets
    _gateway_autostart_uids = gateway._gateway_autostart_uids
    _gateway_conflicts = gateway._gateway_conflicts
    _check_gateway_alias = gateway._check_gateway_alias

    _cache_session_tag = staticmethod(llm._cache_session_tag)
    _apply_multiple_choice_count = staticmethod(llm._apply_multiple_choice_count)
    _count_multimodal_items = staticmethod(llm._count_multimodal_items)
    extract_guided_params = staticmethod(llm.extract_guided_params)

    _is_context_length_error = staticmethod(errors._is_context_length_error)
    _get_model_operation_error = staticmethod(errors._get_model_operation_error)
    _handle_structured_preflight_error = staticmethod(
        errors._handle_structured_preflight_error
    )
    _model_request_error_detail = staticmethod(errors._model_request_error_detail)
    handle_request_limit_error = staticmethod(errors.handle_request_limit_error)
    _chat_completion_error_detail = staticmethod(errors._chat_completion_error_detail)

    _get_builtin_prompts = catalog._get_builtin_prompts
    _get_builtin_families = catalog._get_builtin_families
    build_llm_registration_from_config = catalog.build_llm_registration_from_config
    get_model_versions = catalog.get_model_versions
    recommend_model = catalog.recommend_model
    query_engines_by_model_name = catalog.query_engines_by_model_name
    register_model = catalog.register_model
    unregister_model = catalog.unregister_model
    update_model_type = catalog.update_model_type
    update_model_spec = catalog.update_model_spec
    list_model_registrations = catalog.list_model_registrations
    get_model_registrations = catalog.get_model_registrations
    list_vllm_supported_model_families = catalog.list_vllm_supported_model_families

    list_models = models.list_models
    get_model_runtime_info = models.get_model_runtime_info
    describe_model = models.describe_model
    update_cache_session = models.update_cache_session
    launch_model = models.launch_model
    get_instance_info = models.get_instance_info
    get_model_replicas = models.get_model_replicas
    get_model_reload_config = models.get_model_reload_config
    get_model_reload_status = models.get_model_reload_status
    reload_model = models.reload_model
    get_launch_model_progress = models.get_launch_model_progress
    cancel_launch_model = models.cancel_launch_model
    get_autostart_config = models.get_autostart_config
    get_autostart_model_summary = models.get_autostart_model_summary
    upsert_autostart_model = models.upsert_autostart_model
    release_assistant_autostart_model = models.release_assistant_autostart_model
    remove_autostart_model = models.remove_autostart_model
    launch_model_by_version = models.launch_model_by_version
    terminate_model = models.terminate_model
    get_model_events = models.get_model_events
    abort_request = models.abort_request

    add_model_replica = replicas.add_model_replica
    terminate_model_replica = replicas.terminate_model_replica
    begin_model_replica_drain = replicas.begin_model_replica_drain
    get_model_replica_drain = replicas.get_model_replica_drain
    cancel_model_replica_drain = replicas.cancel_model_replica_drain

    _coerce_chat_template_kwargs = staticmethod(chat._coerce_chat_template_kwargs)
    create_chat_completion = chat.create_chat_completion
    _create_chat_completion = chat._create_chat_completion

    create_completion = completions.create_completion

    anthropic_list_models = anthropic.anthropic_list_models
    anthropic_get_model = anthropic.anthropic_get_model
    _normalize_anthropic_messages = staticmethod(
        anthropic._normalize_anthropic_messages
    )
    _anthropic_error_type = staticmethod(anthropic._anthropic_error_type)
    _anthropic_error = classmethod(anthropic._anthropic_error)
    _anthropic_model_operation_error = classmethod(
        anthropic._anthropic_model_operation_error
    )
    count_anthropic_tokens = anthropic.count_anthropic_tokens
    create_message = anthropic.create_message
    _convert_openai_to_anthropic = anthropic._convert_openai_to_anthropic

    _responses_error = staticmethod(responses._responses_error)
    _responses_model_error = classmethod(responses._responses_model_error)
    create_response = responses.create_response

    create_embedding = embeddings.create_embedding
    convert_ids_to_tokens = embeddings.convert_ids_to_tokens
    rerank = embeddings.rerank

    _create_llm_systemone = inference._create_llm_systemone
    create_systemone = inference.create_systemone
    create_flexible_infer = inference.create_flexible_infer

    create_audio_embedding = audio.create_audio_embedding
    create_transcriptions = audio.create_transcriptions
    create_translations = audio.create_translations
    create_speech = audio.create_speech

    create_images = images.create_images
    create_variations = images.create_variations
    create_inpainting = images.create_inpainting
    create_image_edits = images.create_image_edits

    create_ocr = ocr.create_ocr
    create_doc_analyze = ocr.create_doc_analyze

    _parse_sdapi_request = staticmethod(sdapi._parse_sdapi_request)
    sdapi_options = sdapi.sdapi_options
    sdapi_sd_models = sdapi.sdapi_sd_models
    sdapi_samplers = sdapi.sdapi_samplers
    sdapi_txt2img = sdapi.sdapi_txt2img
    sdapi_img2img = sdapi.sdapi_img2img
    sdapi_upscalers = sdapi.sdapi_upscalers
    sdapi_progress = sdapi.sdapi_progress
    sdapi_controlnet_model_list = sdapi.sdapi_controlnet_model_list
    sdapi_controlnet_module_list = sdapi.sdapi_controlnet_module_list
    sdapi_controlnet_control_types = sdapi.sdapi_controlnet_control_types
    sdapi_controlnet_detect = sdapi.sdapi_controlnet_detect
    sdapi_loras = sdapi.sdapi_loras
    sdapi_interrupt = sdapi.sdapi_interrupt

    create_videos = videos.create_videos
    create_videos_from_images = videos.create_videos_from_images
    create_videos_from_first_last_frame = videos.create_videos_from_first_last_frame

    create_mesh = meshes.create_mesh

    create_world = worlds.create_world


def run(
    supervisor_address: str,
    host: str,
    port: int,
    logging_conf: Optional[dict] = None,
    api_role: str = "supervisor",
):
    from ..deploy.utils import (
        update_all_formatter_addresses,
        update_logging_config_addresses,
    )

    update_all_formatter_addresses(api_role, supervisor_address)
    update_logging_config_addresses(logging_conf, api_role, supervisor_address)
    logger.info("Starting Xinference at endpoint: http://%s:%s", host, port)
    try:
        api = RESTfulAPI(
            supervisor_address=supervisor_address,
            host=host,
            port=port,
        )
        api.serve(logging_conf=logging_conf)
    except SystemExit:
        logger.warning("Failed to create socket with port %d", port)
        # compare the reference to differentiate between the cases where the user specify the
        # default port and the user does not specify the port.
        if port is XINFERENCE_DEFAULT_ENDPOINT_PORT:
            port = get_next_port()
            logger.info(f"Found available port: {port}")
            logger.info("Starting Xinference at endpoint: http://%s:%s", host, port)
            api = RESTfulAPI(
                supervisor_address=supervisor_address,
                host=host,
                port=port,
            )
            api.serve(logging_conf=logging_conf)
        else:
            raise


def run_in_subprocess(
    supervisor_address: str,
    host: str,
    port: int,
    logging_conf: Optional[dict] = None,
    environment: Optional[Dict[str, str]] = None,
    api_role: str = "supervisor",
) -> multiprocessing.Process:
    p = multiprocessing.Process(
        target=_run_with_environment,
        args=(supervisor_address, host, port, logging_conf, environment, api_role),
    )
    p.daemon = True
    p.start()
    return p


def _run_with_environment(
    supervisor_address: str,
    host: str,
    port: int,
    logging_conf: Optional[dict],
    environment: Optional[Dict[str, str]],
    api_role: str = "supervisor",
):
    if environment:
        os.environ.update(environment)
    run(supervisor_address, host, port, logging_conf, api_role=api_role)
