"""Route registration modules for Xinference REST API.

Each module provides a ``register_routes(api)`` function that binds
domain-specific routes to ``api._router``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import (
    admin,
    assistant,
    audio,
    benchmarks,
    embeddings,
    generation_tasks,
    grafana,
    images,
    launch_history,
    llm,
    meshes,
    model_favorites,
    models,
    observability_settings,
    providers,
    realtime,
    rerank,
    routed_models,
    runtime_logs,
    system_settings,
    token_routers,
    videos,
    worlds,
)

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI


def register_all_routes(api: RESTfulAPI) -> None:
    """Register all domain routes on the given RESTfulAPI instance."""
    admin.register_routes(api)
    grafana.register_routes(api)
    assistant.register_routes(api)
    runtime_logs.register_routes(api)
    system_settings.register_routes(api)
    observability_settings.register_routes(api)
    providers.register_routes(api)
    routed_models.register_routes(api)
    models.register_routes(api)
    benchmarks.register_routes(api)
    model_favorites.register_routes(api)
    llm.register_routes(api)
    embeddings.register_routes(api)
    rerank.register_routes(api)
    audio.register_routes(api)
    realtime.register_routes(api)
    generation_tasks.register_routes(api)
    images.register_routes(api)
    videos.register_routes(api)
    meshes.register_routes(api)
    worlds.register_routes(api)
    launch_history.register_routes(api)
    from ...constants import XINFERENCE_TOKEN_ROUTER_ENABLED

    if XINFERENCE_TOKEN_ROUTER_ENABLED:
        token_routers.register_routes(api)
