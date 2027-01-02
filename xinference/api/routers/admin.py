"""Admin / cluster / infrastructure route registration and handlers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import uuid
from bisect import bisect_left
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, Optional

import aiohttp
from fastapi import Body, Depends, HTTPException, Query, Request, Security
from pydantic import BaseModel

from ... import __version__
from ...constants import XINFERENCE_TOKEN_ROUTER_ENABLED
from ...core.monitor_config_store import (
    BUNDLED_DASHBOARD_UIDS,
    GRAFANA_PATH,
    MonitorConfigStore,
    bundled_grafana_enabled,
)
from ...core.rpc_context import actor_call
from ...core.virtual_env_manager import VirtualEnvConflictError
from ...core.worker_relaunch import validate_relaunch_options
from ...core.worker_state import WorkerJournalError
from ...deploy.upgrade import validate_upgrade
from ...types import PeftModelConfig
from ..dependencies import get_api
from ..model_request_logging import get_model_request_id
from ..responses import JSONResponse

if TYPE_CHECKING:
    from ..replica_drain import ReplicaDrainRequests
    from ..restful_api import RESTfulAPI

logger = logging.getLogger(__name__)


# --- Handlers (top-level, inject dependencies via Depends) ---


async def get_status(api: "RESTfulAPI" = Depends(get_api)) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.get_status()
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_address(api: "RESTfulAPI" = Depends(get_api)) -> JSONResponse:
    return JSONResponse(content=api._supervisor_address)


async def is_cluster_authenticated(
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    return JSONResponse(content={"auth": api.is_authenticated()})


async def get_cluster_device_info(
    api: "RESTfulAPI" = Depends(get_api),
    detailed: bool = Query(False),
    include_routers: bool = Query(False),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.get_cluster_device_info(
            detailed=detailed, include_routers=include_routers
        )
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_cluster_version() -> JSONResponse:
    try:
        # keep the response keys the versioneer-era API exposed; the build
        # backend records the full 40-character SHA in _commit.py, with the
        # setuptools-scm short node as a fallback for artifacts built without
        # git metadata
        try:
            from ..._commit import full_revisionid
        except ImportError:
            try:
                from ..._version import commit_id
            except ImportError:
                commit_id = None
            full_revisionid = commit_id.lstrip("g") if commit_id else None
        data = {
            "version": __version__,
            "full-revisionid": full_revisionid,
        }
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_devices_count(
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.get_devices_count()
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_workers_info(
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        res = await supervisor_ref.get_workers_info()
        return JSONResponse(content=res)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_supervisor_info(
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        res = await supervisor_ref.get_supervisor_info()
        return JSONResponse(content=res)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _relaunch_body(raw: bytes) -> Any:
    try:
        return json.loads(raw) if raw else {}
    except RecursionError:
        # A body nested past the decoder's depth limit raises RecursionError,
        # a RuntimeError, which the relaunch routes answer as a conflict.
        raise ValueError("Request body must be valid JSON") from None


async def _relaunch_service(
    request: Request, command: str, tracker: Optional[ReplicaDrainRequests] = None
) -> JSONResponse:
    from ...deploy.api_host import host_request

    try:
        raw = await request.body()
        body = _relaunch_body(raw)
        if not isinstance(body, dict) or set(body) - {
            "python_executable",
            "request_id",
            "version",
        }:
            raise ValueError("Expected python_executable, request_id and/or version")
        validate_relaunch_options(body.get("python_executable"), body.get("request_id"))
        validate_upgrade(body.get("version"), body.get("python_executable"))
        with tracker.admit_relaunch() if tracker is not None else nullcontext():
            result = await host_request(command, **body)
        return JSONResponse(content=result, status_code=202)
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


def _operation_not_found(kind: str, operation_id: str) -> HTTPException:
    return HTTPException(
        status_code=404, detail=f"{kind} operation {operation_id} not found"
    )


def _is_cache_operation_not_found(
    error: BaseException, cache_uid: str, *, running: bool = False
) -> bool:
    """Match the Supervisor's built-in ``RuntimeError`` for a missing operation.

    The Supervisor keeps raising ``RuntimeError`` instead of a dedicated
    subclass so that a ``SupervisorGateway`` from an older release can still
    deserialize the error during a rolling upgrade. Only the message for the
    requested UID counts as "not found"; other ``RuntimeError``s are state
    conflicts. ``running`` selects the cancel variant ("is not running").
    """
    expected = f"Cache operation {cache_uid} "
    if running:
        expected += "is not running"
    else:
        expected += "does not exist"
    return isinstance(error, RuntimeError) and error.args == (expected,)


async def _get_service_relaunch(operation_id: str, command: str) -> JSONResponse:
    from ...deploy.api_host import host_request

    try:
        return JSONResponse(
            content=await host_request(command, operation_id=operation_id)
        )
    except KeyError:
        raise _operation_not_found(
            (
                "Supervisor relaunch"
                if command.startswith("supervisor")
                else "API relaunch"
            ),
            operation_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


async def _list_service_relaunches(command: str) -> JSONResponse:
    from ...deploy.api_host import host_request

    try:
        return JSONResponse(content=await host_request(command))
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


async def relaunch_api(
    request: Request, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    tracker = getattr(api, "_replica_drain_requests", None)
    return await _relaunch_service(request, "relaunch", tracker)


async def get_api_relaunch(
    operation_id: str, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    return await _get_service_relaunch(operation_id, "get")


async def list_api_relaunches(api: "RESTfulAPI" = Depends(get_api)) -> JSONResponse:
    return await _list_service_relaunches("list")


async def relaunch_supervisor(
    request: Request, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    return await _relaunch_service(request, "supervisor-relaunch")


async def get_supervisor_relaunch(
    operation_id: str, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    return await _get_service_relaunch(operation_id, "supervisor-get")


async def list_supervisor_relaunches(
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    return await _list_service_relaunches("supervisor-list")


async def get_api_updates(api: "RESTfulAPI" = Depends(get_api)) -> JSONResponse:
    return await _list_service_relaunches("updates")


async def get_supervisor_updates(api: "RESTfulAPI" = Depends(get_api)) -> JSONResponse:
    return await _list_service_relaunches("supervisor-updates")


async def get_worker_updates(
    worker_address: str, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    try:
        supervisor = await api._get_supervisor_ref()
        return JSONResponse(
            content=await supervisor.check_worker_update(worker_address)
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


async def relaunch_worker(
    worker_address: str, request: Request, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    try:
        raw = await request.body()
        body = _relaunch_body(raw)
        if not isinstance(body, dict) or set(body) - {
            "python_executable",
            "request_id",
            "version",
        }:
            raise ValueError("Expected python_executable, request_id and/or version")
        validate_relaunch_options(body.get("python_executable"), body.get("request_id"))
        validate_upgrade(body.get("version"), body.get("python_executable"))
        supervisor = await api._get_supervisor_ref()
        result = await supervisor.relaunch_worker(
            worker_address,
            body.get("python_executable"),
            body.get("request_id"),
            **({"version": body["version"]} if body.get("version") is not None else {}),
        )
        return JSONResponse(content=result, status_code=202)
    except WorkerJournalError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


class WorkerHandoffRecoveryRequest(BaseModel):
    ticket: str
    target_incarnation: str
    target_exit_verified: bool = False


async def get_pending_worker_handoff(
    worker_address: str, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    supervisor = await api._get_supervisor_ref()
    try:
        return JSONResponse(
            content=await supervisor.get_pending_worker_handoff(worker_address)
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="No pending Worker handoff")


async def recover_confirmed_worker_handoff(
    worker_address: str,
    body: WorkerHandoffRecoveryRequest,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    if not body.target_exit_verified:
        raise HTTPException(status_code=400, detail="Verify the target process exited")
    supervisor = await api._get_supervisor_ref()
    try:
        result = await supervisor.recover_confirmed_worker_handoff(
            worker_address, body.ticket, body.target_incarnation
        )
        return JSONResponse(content=result)
    except (WorkerJournalError, asyncio.TimeoutError) as error:
        raise HTTPException(status_code=503, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


async def get_worker_relaunch(
    operation_id: str, api: "RESTfulAPI" = Depends(get_api)
) -> JSONResponse:
    try:
        supervisor = await api._get_supervisor_ref()
        return JSONResponse(content=await supervisor.get_worker_relaunch(operation_id))
    except WorkerJournalError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except KeyError:
        raise _operation_not_found("Worker relaunch", operation_id)


async def list_worker_relaunches(api: "RESTfulAPI" = Depends(get_api)) -> JSONResponse:
    try:
        supervisor = await api._get_supervisor_ref()
        return JSONResponse(content=await supervisor.list_worker_relaunches())
    except WorkerJournalError as error:
        raise HTTPException(status_code=503, detail=str(error))


async def abort_cluster(
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        res = await supervisor_ref.abort_cluster()
        os.kill(os.getpid(), signal.SIGINT)
        return JSONResponse(content={"result": res})
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def list_cached_models(
    api: "RESTfulAPI" = Depends(get_api),
    model_name: str = Query(None),
    worker_ip: str = Query(None),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.list_cached_models(model_name, worker_ip)
        # Keep the additive fields stable while older workers reconnect.
        data = [
            {
                **item,
                "model_type": item.get("model_type"),
                "model_engine": item.get("model_engine"),
            }
            for item in data
        ]
        resp = {"list": data}
        return JSONResponse(content=resp)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def cache_model(
    request: Request,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    """Download model artifacts into one worker cache without deployment."""
    try:
        try:
            payload = await request.json()
        except RecursionError:
            # A body nested past the decoder's depth limit. RecursionError is a
            # RuntimeError, so the handler below would report it as a 503.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        if not isinstance(payload, dict):
            raise ValueError("Invalid input. Expected a JSON object.")
        internal_keys = sorted(key for key in payload if key.startswith("_"))
        if internal_keys:
            raise ValueError(
                "Invalid input. Internal fields are not allowed: "
                + ", ".join(internal_keys)
            )

        cache_uid = payload.get("cache_uid") or str(uuid.uuid4())
        model_name = payload.get("model_name")
        model_type = payload.get("model_type", "LLM")
        model_engine = payload.get("model_engine")
        if not isinstance(cache_uid, str):
            raise ValueError("Invalid input. `cache_uid` must be a string.")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("Invalid input. Please specify the `model_name` field.")
        if not isinstance(model_type, str) or not model_type:
            raise ValueError("Invalid input. `model_type` must be a string.")
        model_type = "LLM" if model_type.lower() == "llm" else model_type.lower()
        if not model_engine and model_type == "LLM":
            raise ValueError("Invalid input. Please specify the `model_engine` field.")

        peft_model_config = payload.get("peft_model_config")
        if peft_model_config is not None:
            peft_model_config = PeftModelConfig.from_dict(peft_model_config)

        explicit_keys = {
            "cache_uid",
            "model_name",
            "model_type",
            "model_engine",
            "model_size_in_billions",
            "model_format",
            "quantization",
            "peft_model_config",
            "worker_ip",
            "download_hub",
            "model_path",
            "enable_virtual_env",
            "virtual_env_packages",
        }
        # Keep deployment-only controls out of the model constructor while
        # forwarding model-specific artifact choices such as draft,
        # multimodal-projector, ControlNet, GGUF, and lightning options.
        deployment_only_keys = {
            "model_uid",
            "replica",
            "replica_config",
            "replica_placement_mode",
            "n_gpu",
            "gpu_idx",
            "n_gpu_layers",
            "n_worker",
            "request_limits",
            "enable_thinking",
            "reasoning_content",
            "cpu_offload",
            "quantization_config",
            "num_speculative_tokens",
            "envs",
            "virtual_env_find_links",
            "save_autostart",
        }
        kwargs = {
            key: value
            for key, value in payload.items()
            if key not in explicit_keys and key not in deployment_only_keys
        }
        # For Decision, a CPU launch can select a different checkpoint. Retain
        # that choice without sending GPU allocation settings to the downloader.
        if (
            model_type == "decision"
            and payload.get("n_gpu", "auto") is None
            and payload.get("gpu_idx") is None
        ):
            kwargs.setdefault("device", "cpu")

        supervisor_ref = await api._get_supervisor_ref()
        result = await supervisor_ref.cache_builtin_model(
            cache_uid=cache_uid,
            model_name=model_name,
            model_size_in_billions=payload.get("model_size_in_billions"),
            model_format=payload.get("model_format"),
            quantization=payload.get("quantization"),
            model_engine=model_engine,
            model_type=model_type,
            peft_model_config=peft_model_config,
            worker_ip=payload.get("worker_ip"),
            download_hub=payload.get("download_hub"),
            model_path=payload.get("model_path"),
            enable_virtual_env=payload.get("enable_virtual_env"),
            virtual_env_packages=payload.get("virtual_env_packages"),
            **kwargs,
        )
        return JSONResponse(content=result)
    except ValueError as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))
    except asyncio.CancelledError:
        logger.info("Cache operation was cancelled")
        raise HTTPException(status_code=499, detail="Download cancelled")
    except RuntimeError as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=503, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_cache_model_progress(
    cache_uid: str,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        result = await supervisor_ref.get_cache_builtin_model_progress_details(
            cache_uid
        )
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def cancel_cache_model(
    cache_uid: str,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        await supervisor_ref.cancel_cache_builtin_model(cache_uid)
        return JSONResponse(content=None)
    except RuntimeError as e:
        if _is_cache_operation_not_found(e, cache_uid, running=True):
            raise _operation_not_found("Cache", cache_uid) from e
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def delete_cache_download(
    cache_uid: str,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        result = await supervisor_ref.delete_cache_builtin_model(cache_uid)
        return JSONResponse(content=result)
    except RuntimeError as e:
        if _is_cache_operation_not_found(e, cache_uid):
            raise _operation_not_found("Cache", cache_uid) from e
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def pause_cache_model(
    cache_uid: str,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        result = await supervisor_ref.pause_cache_builtin_model(cache_uid)
        return JSONResponse(content=result)
    except RuntimeError as e:
        if _is_cache_operation_not_found(e, cache_uid):
            raise _operation_not_found("Cache", cache_uid) from e
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def resume_cache_model(
    cache_uid: str,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        result = await supervisor_ref.resume_cache_builtin_model(cache_uid)
        return JSONResponse(content=result)
    except RuntimeError as e:
        if _is_cache_operation_not_found(e, cache_uid):
            raise _operation_not_found("Cache", cache_uid) from e
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def list_model_downloads(
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.list_model_downloads()
        return JSONResponse(content={"list": data})
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def list_model_files(
    api: "RESTfulAPI" = Depends(get_api),
    model_version: str = Query(None),
    worker_ip: str = Query(None),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.list_deletable_models(model_version, worker_ip)
        response = {
            "model_version": model_version,
            "worker_ip": worker_ip,
            "paths": data,
        }
        return JSONResponse(content=response)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def confirm_and_remove_model(
    api: "RESTfulAPI" = Depends(get_api),
    model_version: str = Query(None),
    worker_ip: str = Query(None),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        res = await supervisor_ref.confirm_and_remove_model(
            model_version=model_version, worker_ip=worker_ip
        )
        return JSONResponse(content={"result": res})
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def list_virtual_envs(
    api: "RESTfulAPI" = Depends(get_api),
    model_name: str = Query(None),
    model_engine: str = Query(None),
    worker_ip: str = Query(None),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.list_virtual_envs(
            model_name, model_engine, worker_ip
        )
        resp = {"list": data}
        return JSONResponse(content=resp)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def list_virtual_env_packages(
    api: "RESTfulAPI" = Depends(get_api),
    model_name: str = Query(...),
    model_engine: str = Query(...),
    python_version: str = Query(...),
    worker_ip: str = Query(...),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        data = await supervisor_ref.list_virtual_env_packages(
            model_name, model_engine, python_version, worker_ip
        )
        return JSONResponse(content=data)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def remove_virtual_env(
    api: "RESTfulAPI" = Depends(get_api),
    model_name: str = Query(None),
    model_engine: str = Query(None),
    python_version: str = Query(None),
    worker_ip: str = Query(None),
) -> JSONResponse:
    if not model_name:
        raise HTTPException(status_code=400, detail="model_name parameter is required")
    try:
        supervisor_ref = await api._get_supervisor_ref()
        res = await supervisor_ref.remove_virtual_env(
            model_name=model_name,
            model_engine=model_engine,
            python_version=python_version,
            worker_ip=worker_ip,
        )
        return JSONResponse(content={"result": res})
    except VirtualEnvConflictError as e:
        logger.warning(e)
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_progress(
    request: Request,
    request_id: str,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        result = await actor_call(
            supervisor_ref,
            "get_progress_snapshot",
            request_id,
            _rpc_correlation_id=get_model_request_id(request),
            _rpc_operation_request_id=request_id,
        )
        return JSONResponse(content=result)
    except KeyError:
        raise _operation_not_found("Request", request_id)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _configured_dashboard_keys(store: MonitorConfigStore, bundled: bool) -> list[str]:
    tabs = store.get_configured_dashboard_keys()
    if bundled and not XINFERENCE_TOKEN_ROUTER_ENABLED:
        return [key for key in tabs if key != "token_router"]
    return tabs


async def get_ui_config(request: Request) -> JSONResponse:
    store = request.app.state.monitor_config_store
    mon = store.get_all()
    dashboards = store.get_dashboards()
    bundled = bundled_grafana_enabled(mon["grafana_url"])

    return JSONResponse(
        content={
            "grafana_url": mon["grafana_url"],
            "grafana_bundled": bundled,
            "grafana_dashboard_locales": BUNDLED_DASHBOARD_UIDS if bundled else {},
            # Preserve external settings in the store, but never override the
            # provisioned data source and cluster on the bundled dashboards.
            "grafana_datasource": "" if bundled else mon["grafana_datasource"],
            "grafana_alert_datasource": (
                "" if bundled else mon["grafana_alert_datasource"]
            ),
            "grafana_dashboard_uid": dashboards.get("overview", "xinference-overview"),
            "grafana_dashboards": dashboards,
            "grafana_dashboards_configured": _configured_dashboard_keys(store, bundled),
            "cluster_name": "" if bundled else mon["cluster_name"],
            "es_enabled": bool(os.environ.get("XINFERENCE_ES_URL", "")),
            "auth_advanced": os.environ.get("XINFERENCE_AUTH_ADVANCED", "true").lower()
            not in ("0", "false", "no"),
            "oidc_enabled": os.environ.get("XINFERENCE_OIDC_ENABLED", "").lower()
            in ("1", "true", "yes"),
            "token_router_enabled": XINFERENCE_TOKEN_ROUTER_ENABLED,
        }
    )


class MonitorConfigUpdate(BaseModel):
    grafana_url: Optional[str] = None
    grafana_datasource: Optional[str] = None
    grafana_alert_datasource: Optional[str] = None
    cluster_name: Optional[str] = None
    grafana_dashboards: Optional[Dict[str, str]] = None


class CheckGrafanaRequest(BaseModel):
    grafana_url: str


async def get_monitor_config(request: Request) -> JSONResponse:
    store = request.app.state.monitor_config_store
    all_cfg = store.get_all()
    sources = store.get_sources()
    dashboards = store.get_dashboards()

    return JSONResponse(
        content={
            "grafana_url": all_cfg["grafana_url"],
            "grafana_bundled_url": GRAFANA_PATH if bundled_grafana_enabled() else "",
            "grafana_datasource": all_cfg["grafana_datasource"],
            "grafana_alert_datasource": all_cfg["grafana_alert_datasource"],
            "cluster_name": all_cfg["cluster_name"],
            "grafana_dashboards": dashboards,
            "grafana_dashboards_configured": _configured_dashboard_keys(
                store, bundled_grafana_enabled(all_cfg["grafana_url"])
            ),
            "sources": sources,
        }
    )


async def update_monitor_config(
    request: Request,
    body: MonitorConfigUpdate = Body(...),
) -> JSONResponse:
    store = request.app.state.monitor_config_store

    username = ""
    advanced_auth = getattr(request.app.state, "advanced_auth", None)
    if advanced_auth:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            try:
                payload = advanced_auth.verify_access_token(auth_header[7:])
                username = payload.get("sub", "")
            except Exception:
                pass

    data = body.model_dump(exclude_none=True)
    updates = {}
    for field in (
        "grafana_url",
        "grafana_datasource",
        "grafana_alert_datasource",
        "cluster_name",
    ):
        if field in data:
            updates[field] = data[field]
    if "grafana_dashboards" in data:
        for dashboard_key, uid in data["grafana_dashboards"].items():
            updates[f"dashboard_{dashboard_key}"] = uid

    store.update(updates, username=username)
    return JSONResponse(content={"status": "ok"})


async def check_grafana(
    request: Request,
    body: CheckGrafanaRequest = Body(...),
) -> JSONResponse:
    from .grafana import GRAFANA_ORIGIN

    if bundled_grafana_enabled(body.grafana_url):
        grafana_url = GRAFANA_ORIGIN + GRAFANA_PATH
    else:
        grafana_url = body.grafana_url.rstrip("/")
    if not grafana_url:
        return JSONResponse(
            content={"ok": False, "error": "Grafana URL is empty"},
            status_code=400,
        )

    import httpx

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{grafana_url}/api/health")
            resp.raise_for_status()
            return JSONResponse(content={"ok": True, "body": resp.json()})
    except Exception as e:
        return JSONResponse(
            content={"ok": False, "error": str(e)},
            status_code=200,
        )


async def reset_monitor_config(request: Request) -> JSONResponse:
    store = request.app.state.monitor_config_store
    store.reset()
    return JSONResponse(content={"status": "ok"})


_FIELD_NAME_RE = re.compile(r"^[a-zA-Z0-9_.@]+$")
_TEXT_FIELDS = {"message", "error.message"}
_LOG_NODE_FIELDS = ("address", "address.keyword", "node", "node.keyword")
_LOG_SOURCE_EXCLUDES = ["@version", "request_body", "request_body_raw"]
_LOG_SEARCH_TEXT_FIELDS = ["message", "error.message"]
_LOG_SEARCH_PREFIX_FIELDS = ["request_id", "correlation_id"]
_LOG_SEARCH_KEYWORD_FIELDS = [
    "endpoint",
    "model_uid",
    "event_type",
]
_ES_PIT_KEEP_ALIVE = "1m"
_ES_SEARCH_AFTER_BATCH_SIZE = 5000
_ES_MAX_SEARCH_AFTER_REQUESTS = 10
_CORRELATED_LOG_MAX_TIME_RANGE = timedelta(days=7)
_CANONICAL_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _get_es_total(data: dict[str, Any]) -> int:
    total_value = data.get("hits", {}).get("total", 0)
    return (
        int(total_value.get("value", 0))
        if isinstance(total_value, dict)
        else int(total_value)
    )


async def _search_es_page(
    session: aiohttp.ClientSession,
    *,
    es_url: str,
    es_index: str,
    headers: dict[str, str],
    query: dict[str, Any],
    page_from: int,
    size: int,
    source: Optional[dict[str, Any]] = None,
    error_context: str = "ES",
) -> tuple[list[dict[str, Any]], int]:
    """Fetch an arbitrary page with PIT-backed ``search_after`` queries.

    Elasticsearch limits ``from + size`` pagination to 10,000 hits by
    default.  A PIT supplies the stable ``_shard_doc`` tiebreaker required to
    walk past that boundary safely.  For pages closer to the end of the result
    set, walking in ascending order bounds the work by the nearer edge.
    """
    base_url = es_url.rstrip("/")
    pit_id = ""

    async def _read_response(
        resp: aiohttp.ClientResponse, operation: str
    ) -> dict[str, Any]:
        if resp.status != 200:
            text = await resp.text()
            logger.error(
                "%s %s failed: status=%d body=%s",
                error_context,
                operation,
                resp.status,
                text[:500],
            )
            raise HTTPException(status_code=502, detail="Elasticsearch query failed")
        return await resp.json()

    async def _search(
        body: dict[str, Any], *, include_source: bool = True
    ) -> dict[str, Any]:
        nonlocal pit_id
        request_body = {
            **body,
            "pit": {"id": pit_id, "keep_alive": _ES_PIT_KEEP_ALIVE},
        }
        if include_source and source is not None:
            request_body["_source"] = source
        async with session.post(
            f"{base_url}/_search", json=request_body, headers=headers
        ) as resp:
            data = await _read_response(resp, "search")
        pit_id = data.get("pit_id") or pit_id
        return data

    try:
        async with session.post(
            f"{base_url}/{es_index}/_pit",
            params={"keep_alive": _ES_PIT_KEEP_ALIVE},
            headers=headers,
        ) as resp:
            pit_data = await _read_response(resp, "PIT open")
        pit_id = pit_data.get("id", "")
        if not pit_id:
            logger.error("%s PIT open returned no id", error_context)
            raise HTTPException(status_code=502, detail="Elasticsearch query failed")

        count_data = await _search(
            {"query": query, "size": 0, "track_total_hits": True, "_source": False},
            include_source=False,
        )
        total = _get_es_total(count_data)
        if page_from >= total:
            return [], total

        result_size = min(size, total - page_from)
        reverse_offset = total - (page_from + result_size)
        ascending = reverse_offset < page_from
        remaining = reverse_offset if ascending else page_from
        max_traversal_hits = _ES_SEARCH_AFTER_BATCH_SIZE * _ES_MAX_SEARCH_AFTER_REQUESTS
        if remaining > max_traversal_hits:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Requested page is too far from either end of the result set; "
                    "narrow the filters or time range"
                ),
            )
        order = "asc" if ascending else "desc"
        sort = [
            {
                "@timestamp": {
                    "order": order,
                    "format": "strict_date_optional_time_nanos",
                    "numeric_type": "date_nanos",
                }
            },
            {"_shard_doc": order},
        ]
        search_after: Optional[list[Any]] = None

        while remaining > 0:
            batch_size = min(remaining, _ES_SEARCH_AFTER_BATCH_SIZE)
            batch_body: dict[str, Any] = {
                "query": query,
                "size": batch_size,
                "sort": sort,
                "track_total_hits": False,
                "_source": False,
            }
            if search_after is not None:
                batch_body["search_after"] = search_after
            batch_data = await _search(batch_body, include_source=False)
            batch_hits = batch_data.get("hits", {}).get("hits", [])
            if not batch_hits:
                return [], total
            search_after = batch_hits[-1].get("sort")
            if not search_after:
                logger.error("%s search hit returned no sort values", error_context)
                raise HTTPException(
                    status_code=502, detail="Elasticsearch query failed"
                )
            remaining -= len(batch_hits)
            if len(batch_hits) < batch_size:
                return [], total

        page_body: dict[str, Any] = {
            "query": query,
            "size": result_size,
            "sort": sort,
            "track_total_hits": False,
        }
        if search_after is not None:
            page_body["search_after"] = search_after
        page_data = await _search(page_body)
        page_hits = page_data.get("hits", {}).get("hits", [])
        if ascending:
            page_hits.reverse()
        return [hit["_source"] for hit in page_hits], total
    finally:
        if pit_id:
            try:
                async with session.delete(
                    f"{base_url}/_pit", json={"id": pit_id}, headers=headers
                ) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        logger.warning(
                            "%s PIT close failed: status=%d body=%s",
                            error_context,
                            resp.status,
                            text[:500],
                        )
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                logger.warning("%s PIT close failed: %s", error_context, e)


def _build_log_search_clause(query: str) -> dict[str, Any]:
    """Build a broad log query without leading wildcards on ID fields."""

    keyword_pattern = f"*{_escape_es_wildcard(query)}*"
    return {
        "bool": {
            "should": [
                {
                    "simple_query_string": {
                        "query": query,
                        "fields": _LOG_SEARCH_TEXT_FIELDS,
                        "default_operator": "AND",
                    }
                },
                *[
                    {
                        "prefix": {
                            field: {
                                "value": query,
                                "case_insensitive": True,
                            }
                        }
                    }
                    for field in _LOG_SEARCH_PREFIX_FIELDS
                ],
                *[
                    {
                        "wildcard": {
                            field: {
                                "value": keyword_pattern,
                                "case_insensitive": True,
                            }
                        }
                    }
                    for field in _LOG_SEARCH_KEYWORD_FIELDS
                ],
            ],
            "minimum_should_match": 1,
        }
    }


def _build_log_exact_filter_clause(
    field_name: str, values: list[str], *, multiple: bool
) -> dict[str, Any]:
    # ``node`` is the physical hostname stored in the log record. It must stay
    # independent of the address-based field selected for node aggregation.
    # Query both mappings so this filter also works with legacy indices where
    # the exact value is exposed only through ``node.keyword``.
    fields = ("node", "node.keyword") if field_name == "node" else (field_name,)
    query_type = "terms" if multiple else "term"
    clauses = [
        {query_type: {field: values if multiple else values[0]}} for field in fields
    ]
    if len(clauses) == 1:
        return clauses[0]
    return {"bool": {"should": clauses, "minimum_should_match": 1}}


async def search_logs(
    q: str = "",
    level: str = "",
    module: str = "",
    node: str = "",
    log_type: str = "",
    filters: list[str] = Query(
        [], description="Field filters, e.g. filters=+node:val1&filters=-level:val2"
    ),
    time_from: str = "now-1h",
    time_to: str = "now",
    size: int = 200,
    page_from: int = 0,
    node_field: str = "node",
) -> JSONResponse:
    es_url = os.environ.get("XINFERENCE_ES_URL", "")
    if not es_url:
        raise HTTPException(status_code=503, detail="Elasticsearch is not configured")

    es_index = os.environ.get("XINFERENCE_ES_INDEX", "xinference-logs-*")
    es_auth = os.environ.get("XINFERENCE_ES_AUTH", "")

    size = max(1, min(size, 500))
    page_from = max(0, page_from)
    time_from, time_to = _freeze_es_time_bounds(time_from, time_to)
    node_field = _normalize_log_node_field(node_field)

    must = []
    filter_clauses: list[dict[str, Any]] = [
        {"range": {"@timestamp": {"gte": time_from, "lte": time_to}}}
    ]

    if q:
        must.append(_build_log_search_clause(q))

    for field, value in [
        ("level", level),
        ("module", module),
        (node_field, node),
        ("log_type", log_type),
    ]:
        if value:
            terms = [v.strip() for v in value.split(",") if v.strip()]
            if terms:
                filter_clauses.append({"terms": {field: terms}})

    must_not: list[dict[str, Any]] = []
    plus_filters: dict[str, list[str]] = {}
    for token in filters:
        token = token.strip()
        if len(token) < 3 or token[0] not in ("+", "-"):
            continue
        sep = token.find(":", 1)
        if sep < 0:
            continue
        op = token[0]
        field_name = token[1:sep]
        field_value = token[sep + 1 :]
        if not _FIELD_NAME_RE.match(field_name) or not field_value:
            continue
        if op == "+":
            plus_filters.setdefault(field_name, []).append(field_value)
        else:
            if field_name in _TEXT_FIELDS:
                must_not.append({"match_phrase": {field_name: field_value}})
            else:
                must_not.append(
                    _build_log_exact_filter_clause(
                        field_name, [field_value], multiple=False
                    )
                )

    for field_name, values in plus_filters.items():
        if field_name in _TEXT_FIELDS:
            filter_clauses.append(
                {
                    "bool": {
                        "should": [{"match_phrase": {field_name: v}} for v in values]
                    }
                }
            )
        else:
            filter_clauses.append(
                _build_log_exact_filter_clause(field_name, values, multiple=True)
            )

    query: dict[str, Any] = {
        "bool": {"must": must, "filter": filter_clauses, "must_not": must_not}
    }

    headers = {"Content-Type": "application/json"}
    auth = None
    if es_auth:
        if es_auth.startswith("ApiKey "):
            headers["Authorization"] = es_auth
        else:
            parts = es_auth.split(":", 1)
            if len(parts) == 2:
                auth = aiohttp.BasicAuth(parts[0], parts[1])

    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, auth=auth) as session:
            hits, total = await _search_es_page(
                session,
                es_url=es_url,
                es_index=es_index,
                headers=headers,
                query=query,
                page_from=page_from,
                size=size,
                source={"excludes": _LOG_SOURCE_EXCLUDES},
                error_context="ES log query",
            )
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error("ES connection error or timeout: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Failed to connect to Elasticsearch or query timed out",
        )

    return JSONResponse(content={"hits": hits, "total": total})


def _normalize_log_node_field(value: str) -> str:
    return value if value in _LOG_NODE_FIELDS else "node"


def _normalize_log_node_role(value: Any) -> Optional[str]:
    normalized = str(value or "").lower()
    for role in ("supervisor", "worker", "local", "unknown"):
        if role in normalized:
            return role
    return None


def _get_log_node_role(bucket: dict[str, Any]) -> Optional[str]:
    hits = bucket.get("latest_identity", {}).get("hits", {}).get("hits", [])
    for hit in hits:
        source = hit.get("_source", {})
        if not isinstance(source, dict):
            continue
        for field in ("node_role", "role", "log_type"):
            role = _normalize_log_node_role(source.get(field))
            if role:
                return role
    return None


async def list_log_nodes() -> JSONResponse:
    es_url = os.environ.get("XINFERENCE_ES_URL", "")
    if not es_url:
        raise HTTPException(status_code=503, detail="Elasticsearch is not configured")

    es_index = os.environ.get("XINFERENCE_ES_INDEX", "xinference-logs-*")
    es_auth = os.environ.get("XINFERENCE_ES_AUTH", "")

    headers = {"Content-Type": "application/json"}
    auth = None
    if es_auth:
        if es_auth.startswith("ApiKey "):
            headers["Authorization"] = es_auth
        else:
            parts = es_auth.split(":", 1)
            if len(parts) == 2:
                auth = aiohttp.BasicAuth(parts[0], parts[1])

    url = f"{es_url.rstrip('/')}/{es_index}/_search"

    async def _aggregate(field: str) -> Optional[list[dict[str, Any]]]:
        body = {
            "size": 0,
            "aggs": {
                "nodes": {
                    "terms": {"field": field, "size": 200},
                    "aggs": {
                        "latest_identity": {
                            "top_hits": {
                                "size": 5,
                                "sort": [{"@timestamp": {"order": "desc"}}],
                                "_source": {
                                    "includes": ["node_role", "role", "log_type"]
                                },
                            }
                        }
                    },
                }
            },
        }
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, auth=auth) as session:
            async with session.post(url, json=body, headers=headers) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
        return data.get("aggregations", {}).get("nodes", {}).get("buckets", [])

    try:
        # Prefer the Xinference role address used by cluster information and
        # runtime logs. Older indices may only contain the physical node name.
        first_success: Optional[tuple[str, list[dict[str, Any]]]] = None
        selected: Optional[tuple[str, list[dict[str, Any]]]] = None
        for field in _LOG_NODE_FIELDS:
            field_buckets = await _aggregate(field)
            if field_buckets is None:
                continue
            if first_success is None:
                first_success = (field, field_buckets)
            if field_buckets:
                selected = (field, field_buckets)
                break

        if selected is None:
            selected = first_success
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error("ES connection error or timeout: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Failed to connect to Elasticsearch or query timed out",
        )

    if selected is None:
        logger.error(
            "ES node aggregation failed for fields: %s", ", ".join(_LOG_NODE_FIELDS)
        )
        raise HTTPException(status_code=502, detail="Elasticsearch query failed")

    node_field, buckets = selected

    nodes = [bucket["key"] for bucket in buckets if bucket.get("key")]
    node_roles = {}
    for bucket in buckets:
        node = bucket.get("key")
        if not node:
            continue
        role = _get_log_node_role(bucket)
        if role:
            node_roles[node] = role

    return JSONResponse(
        content={
            "nodes": nodes,
            "node_field": node_field,
            "node_roles": node_roles,
        }
    )


async def search_logs_context(
    timestamp: str = "",
    size: int = 5,
    node: str = "",
    node_field: str = "node",
) -> JSONResponse:
    if not timestamp:
        raise HTTPException(status_code=400, detail="timestamp is required")

    es_url = os.environ.get("XINFERENCE_ES_URL", "")
    if not es_url:
        raise HTTPException(status_code=503, detail="Elasticsearch is not configured")

    es_index = os.environ.get("XINFERENCE_ES_INDEX", "xinference-logs-*")
    es_auth = os.environ.get("XINFERENCE_ES_AUTH", "")

    size = max(1, min(size, 50))
    node_field = _normalize_log_node_field(node_field)

    node_filter: list[dict[str, Any]] = []
    if node:
        node_filter = [{"term": {node_field: node}}]

    older_body: dict[str, Any] = {
        "query": {
            "bool": {
                "filter": [
                    {"range": {"@timestamp": {"lt": timestamp}}},
                    *node_filter,
                ]
            }
        },
        "sort": [{"@timestamp": "desc"}],
        "size": size + 1,
        "_source": {"excludes": _LOG_SOURCE_EXCLUDES},
    }

    newer_body: dict[str, Any] = {
        "query": {
            "bool": {
                "filter": [
                    {"range": {"@timestamp": {"gt": timestamp}}},
                    *node_filter,
                ]
            }
        },
        "sort": [{"@timestamp": "asc"}],
        "size": size + 1,
        "_source": {"excludes": _LOG_SOURCE_EXCLUDES},
    }

    headers = {"Content-Type": "application/json"}
    auth = None
    if es_auth:
        if es_auth.startswith("ApiKey "):
            headers["Authorization"] = es_auth
        else:
            parts = es_auth.split(":", 1)
            if len(parts) == 2:
                auth = aiohttp.BasicAuth(parts[0], parts[1])

    url = f"{es_url.rstrip('/')}/{es_index}/_search"

    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, auth=auth) as session:

            async def fetch(body: dict, name: str) -> dict:
                async with session.post(url, json=body, headers=headers) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        logger.error(
                            "ES context %s query failed: status=%d body=%s",
                            name,
                            resp.status,
                            text[:500],
                        )
                        raise HTTPException(
                            status_code=502,
                            detail="Elasticsearch query failed",
                        )
                    return await resp.json()

            older_data, newer_data = await asyncio.gather(
                fetch(older_body, "older"),
                fetch(newer_body, "newer"),
            )
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error("ES connection error or timeout: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Failed to connect to Elasticsearch or query timed out",
        )

    older_hits_raw = [
        hit["_source"] for hit in older_data.get("hits", {}).get("hits", [])
    ]
    newer_hits_raw = [
        hit["_source"] for hit in newer_data.get("hits", {}).get("hits", [])
    ]

    has_more_older = len(older_hits_raw) > size
    has_more_newer = len(newer_hits_raw) > size

    older_hits = older_hits_raw[:size]
    newer_hits = newer_hits_raw[:size]

    return JSONResponse(
        content={
            "older": older_hits,
            "newer": newer_hits,
            "anchor_timestamp": timestamp,
            "has_more_older": has_more_older,
            "has_more_newer": has_more_newer,
        }
    )


def _validate_request_id(request_id: str) -> str:
    request_id = request_id.strip()
    if (
        not request_id
        or len(request_id) > 256
        or any(ord(char) < 32 or ord(char) == 127 for char in request_id)
    ):
        raise HTTPException(status_code=400, detail="Invalid request_id")
    return request_id


def _correlated_request_id_candidates(request_id: str) -> list[str]:
    """Return current and legacy forms of a canonical UUID request ID."""

    candidates = [request_id]
    has_legacy_prefix = request_id.startswith("xinf-")
    uuid_text = request_id[5:] if has_legacy_prefix else request_id
    if not _CANONICAL_UUID_RE.fullmatch(uuid_text):
        return candidates

    canonical_uuid = str(uuid.UUID(uuid_text))
    compatible_values = (
        (canonical_uuid,)
        if has_legacy_prefix
        else (canonical_uuid, f"xinf-{canonical_uuid}")
    )
    for value in compatible_values:
        if value not in candidates:
            candidates.append(value)
    return candidates


def _correlated_log_should_clauses(request_ids: list[str]) -> list[dict[str, Any]]:
    clauses: list[dict[str, Any]] = []
    for candidate in request_ids:
        clauses.extend(
            [
                {"term": {"request_id": candidate}},
                {"term": {"correlation_id": candidate}},
                {
                    "wildcard": {
                        "message.keyword": {
                            "value": f"*[request {_escape_es_wildcard(candidate)}]*"
                        }
                    }
                },
            ]
        )
    return clauses


def _es_headers_and_auth(es_auth: str) -> tuple[dict[str, str], Any]:
    headers = {"Content-Type": "application/json"}
    auth = None
    if es_auth:
        if es_auth.startswith("ApiKey "):
            headers["Authorization"] = es_auth
        else:
            parts = es_auth.split(":", 1)
            if len(parts) == 2:
                auth = aiohttp.BasicAuth(parts[0], parts[1])
    return headers, auth


async def search_correlated_logs(
    request_id: str = Query(...),
    time_from: str = "now-24h",
    time_to: str = "now",
    size: int = 500,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    """Return a cross-node, cross-log-type timeline for one request."""

    request_id = _validate_request_id(request_id)
    es_url = os.environ.get("XINFERENCE_ES_URL", "")
    if not es_url:
        raise HTTPException(status_code=503, detail="Elasticsearch is not configured")
    es_index = os.environ.get("XINFERENCE_ES_INDEX", "xinference-logs-*")

    reference_time = datetime.now(timezone.utc)
    parsed_time_from = _parse_relative_time(time_from, now=reference_time)
    parsed_time_to = _parse_relative_time(time_to, now=reference_time)
    if parsed_time_from is None or parsed_time_to is None:
        raise HTTPException(status_code=400, detail="Invalid correlated log time range")
    if parsed_time_from.tzinfo is None:
        parsed_time_from = parsed_time_from.replace(tzinfo=timezone.utc)
    if parsed_time_to.tzinfo is None:
        parsed_time_to = parsed_time_to.replace(tzinfo=timezone.utc)
    parsed_time_from = parsed_time_from.astimezone(timezone.utc)
    parsed_time_to = parsed_time_to.astimezone(timezone.utc)
    if (
        parsed_time_to < parsed_time_from
        or parsed_time_to - parsed_time_from > _CORRELATED_LOG_MAX_TIME_RANGE
    ):
        raise HTTPException(
            status_code=400,
            detail="Correlated log time range must not exceed 7 days",
        )
    normalized_time_from = parsed_time_from.isoformat().replace("+00:00", "Z")
    normalized_time_to = parsed_time_to.isoformat().replace("+00:00", "Z")

    size = max(1, min(size, 1000))
    request_id_candidates = _correlated_request_id_candidates(request_id)
    body = {
        "query": {
            "bool": {
                "filter": [
                    {
                        "range": {
                            "@timestamp": {
                                "gte": normalized_time_from,
                                "lte": normalized_time_to,
                            }
                        }
                    },
                ],
                "should": _correlated_log_should_clauses(request_id_candidates),
                "minimum_should_match": 1,
                "must_not": [{"term": {"module": "uvicorn.access"}}],
            }
        },
        "sort": [{"@timestamp": "asc"}],
        "size": size + 1,
        "_source": {"excludes": _LOG_SOURCE_EXCLUDES},
    }
    headers, auth = _es_headers_and_auth(os.environ.get("XINFERENCE_ES_AUTH", ""))
    url = f"{es_url.rstrip('/')}/{es_index}/_search"
    try:
        session = api._get_elasticsearch_client()
        async with session.post(url, json=body, headers=headers, auth=auth) as resp:
            if resp.status != 200:
                text = await resp.text()
                logger.error(
                    "ES correlated log query failed: status=%d body=%s",
                    resp.status,
                    text[:500],
                )
                raise HTTPException(
                    status_code=502, detail="Elasticsearch query failed"
                )
            data = await resp.json()
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error("ES correlated log connection error or timeout: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Failed to connect to Elasticsearch or query timed out",
        )

    raw_hit_documents = data.get("hits", {}).get("hits", [])
    unique_hits: list[tuple[dict[str, Any], str, str]] = []
    seen_hits: set[tuple[str, ...]] = set()
    for document in raw_hit_documents:
        source = document.get("_source", {})
        index_name = str(document.get("_index", ""))
        document_id = str(document.get("_id", ""))
        fingerprint: tuple[str, ...]
        if index_name or document_id:
            fingerprint = ("document", index_name, document_id)
        else:
            fingerprint = (
                "source",
                json.dumps(source, sort_keys=True, ensure_ascii=False, default=str),
            )
        if fingerprint in seen_hits:
            continue
        seen_hits.add(fingerprint)
        unique_hits.append((source, index_name, document_id))
    unique_hits.sort(
        key=lambda item: (str(item[0].get("@timestamp", "")), item[1], item[2])
    )
    return JSONResponse(
        content={
            "hits": [item[0] for item in unique_hits[:size]],
            "total": _get_es_total(data),
            "truncated": len(raw_hit_documents) > size,
            "request_id": request_id,
        }
    )


async def get_model_request_body(
    request_id: str,
    api: "RESTfulAPI" = Depends(get_api),
) -> JSONResponse:
    """Return the protected request body for one request-start event."""

    # Without authentication there is no identity to which the sensitive-body
    # permission can be granted, so metadata stays available but body access is
    # denied by default.
    if not api.is_authenticated():
        raise HTTPException(status_code=403, detail="Request body access is disabled")

    request_id = _validate_request_id(request_id)
    es_url = os.environ.get("XINFERENCE_ES_URL", "")
    if not es_url:
        raise HTTPException(status_code=503, detail="Elasticsearch is not configured")
    es_index = os.environ.get(
        "XINFERENCE_MODEL_REQUEST_ES_INDEX", "xinference-model-request-*"
    )
    body = {
        "query": {
            "bool": {
                "filter": [{"term": {"request_id": request_id}}],
                "should": [
                    {"term": {"event_type": "model_request_started"}},
                    {"term": {"event": "model_request_started"}},
                    {"exists": {"field": "request_body"}},
                    {"exists": {"field": "request_body_raw"}},
                    {"exists": {"field": "request_body_omitted"}},
                ],
                "minimum_should_match": 1,
            }
        },
        "sort": [{"@timestamp": "asc"}],
        "size": 1,
        "_source": {
            "includes": [
                "request_id",
                "event_type",
                "event",
                "endpoint",
                "model_uid",
                "api_protocol",
                "request_body",
                "request_body_raw",
                "request_body_omitted",
            ]
        },
    }
    headers, auth = _es_headers_and_auth(os.environ.get("XINFERENCE_ES_AUTH", ""))
    url = f"{es_url.rstrip('/')}/{es_index}/_search"
    try:
        session = api._get_elasticsearch_client()
        async with session.post(url, json=body, headers=headers, auth=auth) as resp:
            if resp.status != 200:
                text = await resp.text()
                logger.error(
                    "ES model request body query failed: status=%d body=%s",
                    resp.status,
                    text[:500],
                )
                raise HTTPException(
                    status_code=502, detail="Elasticsearch query failed"
                )
            data = await resp.json()
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error("ES model request body connection error or timeout: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Failed to connect to Elasticsearch or query timed out",
        )

    hits = data.get("hits", {}).get("hits", [])
    if not hits:
        raise HTTPException(status_code=404, detail="Model request body not found")
    source = hits[0].get("_source", {})
    if not any(
        field in source
        for field in ("request_body", "request_body_raw", "request_body_omitted")
    ):
        raise HTTPException(status_code=404, detail="Model request body not found")
    return JSONResponse(content=source)


# --- Route registration ---


def _parse_relative_time(
    expr: str, *, now: Optional[datetime] = None
) -> Optional[datetime]:
    """Parse ES-style relative time, epoch milliseconds, or ISO timestamp."""
    reference_time = now or datetime.now(timezone.utc)

    if expr == "now":
        return reference_time
    m = re.fullmatch(r"now-(\d+)([mhdw])", expr)
    if m:
        try:
            val, unit = int(m.group(1)), m.group(2)
            delta = {
                "m": timedelta(minutes=val),
                "h": timedelta(hours=val),
                "d": timedelta(days=val),
                "w": timedelta(weeks=val),
            }.get(unit)
            if delta is None:
                return None
            return reference_time - delta
        except (ValueError, OverflowError):
            # The offset is too large for timedelta or reaches before year 1.
            return None
    # Epoch milliseconds (numeric string like "1716854400000")
    if expr.isdigit():
        try:
            return datetime.fromtimestamp(int(expr) / 1000, tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            # Not a representable timestamp, or a non-ASCII digit int() rejects.
            return None
    # ISO 8601 timestamp (e.g. "2026-05-28T03:00:00.000Z")
    try:
        parsed = datetime.fromisoformat(expr.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    # Without an offset the time is read as UTC, like the stored log times, so
    # it can be compared with them.
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _freeze_es_time_bounds(
    time_from: str,
    time_to: str,
    *,
    now: Optional[datetime] = None,
) -> tuple[str, str]:
    """Resolve supported relative date math against one shared instant."""
    reference_time = now or datetime.now(timezone.utc)

    def _freeze(value: str) -> str:
        if value != "now" and re.fullmatch(r"now-\d+[mhdw]", value) is None:
            return value
        parsed = _parse_relative_time(value, now=reference_time)
        return parsed.isoformat().replace("+00:00", "Z") if parsed else value

    return _freeze(time_from), _freeze(time_to)


def _escape_es_wildcard(value: str) -> str:
    """Escape characters that are special to an Elasticsearch wildcard query."""
    return value.replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?")


def _es_substring_clause(field_name: str, value: str) -> dict[str, Any]:
    """Build a substring query compatible with common ES string mappings."""
    pattern = f"*{_escape_es_wildcard(value)}*"
    return {
        "bool": {
            "should": [
                {"wildcard": {field: {"value": pattern, "case_insensitive": True}}}
                for field in (field_name, f"{field_name}.keyword")
            ],
            "minimum_should_match": 1,
        }
    }


def _es_exact_terms_clause(field_name: str, values: list[str]) -> dict[str, Any]:
    """Build an exact query compatible with direct and dynamic ES mappings."""
    return {
        "bool": {
            "should": [
                {"terms": {field: values}}
                for field in (field_name, f"{field_name}.keyword")
            ],
            "minimum_should_match": 1,
        }
    }


_AUDIT_TEXT_FILTER_FIELDS = (
    "user",
    "api_key_name",
    "model_id",
    "model_name",
    "client_ip",
)
_AUDIT_FILTER_OPTION_LIMIT = 500


def _add_bounded_audit_filter_option(
    options: list[tuple[str, str]], seen: set[str], value: Any
) -> None:
    if value is None:
        return
    text = str(value)
    if not text or text in seen:
        return

    item = (text.casefold(), text)
    position = bisect_left(options, item)
    if len(options) >= _AUDIT_FILTER_OPTION_LIMIT and position >= len(options):
        return

    options.insert(position, item)
    seen.add(text)
    if len(options) > _AUDIT_FILTER_OPTION_LIMIT:
        _, removed = options.pop()
        seen.remove(removed)


def _audit_filter_aggregation_body(
    time_from: str,
    time_to: str,
    fields: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    fields = fields or {
        field_name: field_name for field_name in _AUDIT_TEXT_FILTER_FIELDS
    }
    return {
        "size": 0,
        "query": {"range": {"@timestamp": {"gte": time_from, "lte": time_to}}},
        "aggs": {
            response_field: {
                "terms": {
                    "field": es_field,
                    "size": _AUDIT_FILTER_OPTION_LIMIT,
                }
            }
            for response_field, es_field in fields.items()
        },
    }


def _aggregatable_field_indices(
    field_caps: dict[str, Any], field_name: str, all_indices: set[str]
) -> set[str]:
    result: set[str] = set()
    capabilities = field_caps.get("fields", {}).get(field_name, {})
    for capability in capabilities.values():
        capability_indices = set(capability.get("indices") or all_indices)
        non_aggregatable = set(capability.get("non_aggregatable_indices") or [])
        if capability.get("aggregatable") or non_aggregatable:
            result.update(capability_indices - non_aggregatable)
    return result


def _audit_filter_field_groups(
    field_caps: dict[str, Any],
) -> list[tuple[list[str], dict[str, str]]]:
    all_indices = {str(index_name) for index_name in field_caps.get("indices", [])}
    index_fields: dict[str, dict[str, str]] = {
        index_name: {} for index_name in all_indices
    }

    for field_name in _AUDIT_TEXT_FILTER_FIELDS:
        direct_indices = _aggregatable_field_indices(
            field_caps, field_name, all_indices
        )
        keyword_field = f"{field_name}.keyword"
        keyword_indices = _aggregatable_field_indices(
            field_caps, keyword_field, all_indices
        )
        for index_name in all_indices:
            if index_name in direct_indices:
                index_fields[index_name][field_name] = field_name
            elif index_name in keyword_indices:
                index_fields[index_name][field_name] = keyword_field

    groups: dict[tuple[tuple[str, str], ...], list[str]] = {}
    for index_name, fields in index_fields.items():
        if not fields:
            continue
        signature = tuple(sorted(fields.items()))
        groups.setdefault(signature, []).append(index_name)

    return [
        (sorted(indices), dict(signature))
        for signature, indices in sorted(groups.items())
    ]


def _audit_entry_in_time_range(
    entry: dict[str, Any], t_from: Optional[datetime], t_to: Optional[datetime]
) -> bool:
    if not t_from and not t_to:
        return True
    try:
        timestamp = datetime.fromisoformat(
            str(entry.get("@timestamp", "")).replace("Z", "+00:00")
        )
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return not ((t_from and timestamp < t_from) or (t_to and timestamp > t_to))
    except (ValueError, TypeError):
        return False


def _match_substring(stored: Any, needle: str) -> bool:
    """Case-insensitive substring match used by audit free-text filters.

    An empty ``needle`` means the filter is not active and matches everything.
    """
    if not needle:
        return True
    if not isinstance(stored, str):
        return False
    return needle.lower() in stored.lower()


def _match_enum(stored: Any, allowed: set) -> bool:
    """Case-insensitive exact match against a set of allowed values.

    An empty ``allowed`` set means the filter is not active.
    """
    if not allowed:
        return True
    if not isinstance(stored, str):
        return False
    return stored.lower() in allowed


async def _search_audit_from_file(
    *,
    time_from: str,
    time_to: str,
    user: str,
    api_key_name: str,
    model_id: str,
    model_name: str,
    model_type: str,
    category: str,
    auth_type: str,
    status: str,
    client_ip: str,
    page_from: int,
    size: int,
    request_id: str = "",
) -> JSONResponse:
    """Fallback: search audit events from local audit.log file."""
    from ...constants import XINFERENCE_LOG_DIR

    audit_path = os.path.join(XINFERENCE_LOG_DIR, "audit.log")
    if not os.path.exists(audit_path):
        return JSONResponse(content={"hits": [], "total": 0})

    t_from = _parse_relative_time(time_from)
    t_to = _parse_relative_time(time_to)

    status_set = (
        {v.strip().lower() for v in status.split(",") if v.strip()} if status else set()
    )
    category_set = (
        {v.strip().lower() for v in category.split(",") if v.strip()}
        if category
        else set()
    )
    model_type_set = (
        {v.strip().lower() for v in model_type.split(",") if v.strip()}
        if model_type
        else set()
    )
    auth_type_set = (
        {v.strip().lower() for v in auth_type.split(",") if v.strip()}
        if auth_type
        else set()
    )
    request_id_candidates = (
        set(_correlated_request_id_candidates(_validate_request_id(request_id)))
        if request_id
        else set()
    )

    results: list[dict] = []
    try:
        with open(audit_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                # A line may be valid JSON yet not an object (e.g. `null`,
                # `[1,2]`); `entry.get(...)` below would raise AttributeError.
                if not isinstance(entry, dict):
                    continue

                if not _audit_entry_in_time_range(entry, t_from, t_to):
                    continue

                if not all(
                    _match_substring(entry.get(field), needle)
                    for field, needle in (
                        ("user", user),
                        ("api_key_name", api_key_name),
                        ("model_id", model_id),
                        ("model_name", model_name),
                        ("client_ip", client_ip),
                    )
                    if needle
                ):
                    continue
                if not all(
                    _match_enum(entry.get(field), allowed)
                    for field, allowed in (
                        ("status", status_set),
                        ("category", category_set),
                        ("model_type", model_type_set),
                        ("auth_type", auth_type_set),
                    )
                    if allowed
                ):
                    continue
                if (
                    request_id_candidates
                    and entry.get("request_id") not in request_id_candidates
                ):
                    continue

                results.append(entry)
    except OSError:
        return JSONResponse(content={"hits": [], "total": 0})

    results.sort(key=lambda x: x.get("@timestamp", ""), reverse=True)
    total = len(results)
    hits = results[page_from : page_from + size]
    return JSONResponse(content={"hits": hits, "total": total})


async def _list_audit_filter_options_from_file(
    *, time_from: str, time_to: str
) -> JSONResponse:
    from ...constants import XINFERENCE_LOG_DIR

    audit_path = os.path.join(XINFERENCE_LOG_DIR, "audit.log")
    t_from = _parse_relative_time(time_from)
    t_to = _parse_relative_time(time_to)

    def _read_options() -> dict[str, list[str]]:
        options: dict[str, list[tuple[str, str]]] = {
            field_name: [] for field_name in _AUDIT_TEXT_FILTER_FIELDS
        }
        seen: dict[str, set[str]] = {
            field_name: set() for field_name in _AUDIT_TEXT_FILTER_FIELDS
        }
        try:
            with open(audit_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if not isinstance(entry, dict):
                        continue
                    if not _audit_entry_in_time_range(entry, t_from, t_to):
                        continue
                    for field_name in _AUDIT_TEXT_FILTER_FIELDS:
                        _add_bounded_audit_filter_option(
                            options[field_name], seen[field_name], entry.get(field_name)
                        )
        except OSError:
            return {key: [] for key in options}

        return {key: [value for _, value in values] for key, values in options.items()}

    content = await asyncio.to_thread(_read_options)
    return JSONResponse(content=content)


async def list_audit_filter_options(
    time_from: str = "now-1h", time_to: str = "now"
) -> JSONResponse:
    es_url = os.environ.get("XINFERENCE_ES_URL", "")
    if not es_url:
        return await _list_audit_filter_options_from_file(
            time_from=time_from, time_to=time_to
        )

    from ...constants import XINFERENCE_AUDIT_ES_INDEX

    headers = {"Content-Type": "application/json"}
    auth = None
    es_auth = os.environ.get("XINFERENCE_ES_AUTH", "")
    if es_auth:
        if es_auth.startswith("ApiKey "):
            headers["Authorization"] = es_auth
        else:
            parts = es_auth.split(":", 1)
            if len(parts) == 2:
                auth = aiohttp.BasicAuth(parts[0], parts[1])

    es_base_url = es_url.rstrip("/")
    field_names = ",".join(
        field_name
        for response_field in _AUDIT_TEXT_FILTER_FIELDS
        for field_name in (response_field, f"{response_field}.keyword")
    )
    field_caps_url = (
        f"{es_base_url}/{XINFERENCE_AUDIT_ES_INDEX}/_field_caps"
        f"?fields={field_names}&include_unmapped=true"
    )
    option_values: dict[str, list[tuple[str, str]]] = {
        field_name: [] for field_name in _AUDIT_TEXT_FILTER_FIELDS
    }
    seen_values: dict[str, set[str]] = {
        field_name: set() for field_name in _AUDIT_TEXT_FILTER_FIELDS
    }
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, auth=auth) as session:

            async def fetch(
                url: str, request_body: Optional[dict[str, Any]] = None
            ) -> tuple[int, str, dict[str, Any]]:
                request_kwargs: dict[str, Any] = {"headers": headers}
                if request_body is not None:
                    request_kwargs["json"] = request_body
                async with session.post(url, **request_kwargs) as resp:
                    if resp.status != 200:
                        return resp.status, await resp.text(), {}
                    return resp.status, "", await resp.json()

            status, response_text, field_caps = await fetch(field_caps_url)
            if status != 200:
                logger.error(
                    "ES audit field capabilities query failed: status=%d body=%s",
                    status,
                    response_text[:500],
                )
                raise HTTPException(
                    status_code=502, detail="Elasticsearch query failed"
                )

            for indices, fields in _audit_filter_field_groups(field_caps):
                search_url = f"{es_base_url}/{','.join(indices)}/_search"
                body = _audit_filter_aggregation_body(time_from, time_to, fields=fields)
                status, response_text, data = await fetch(search_url, body)
                if status != 200:
                    logger.error(
                        "ES audit filter aggregation failed: status=%d body=%s",
                        status,
                        response_text[:500],
                    )
                    raise HTTPException(
                        status_code=502, detail="Elasticsearch query failed"
                    )

                aggregations = data.get("aggregations", {})
                for field_name in _AUDIT_TEXT_FILTER_FIELDS:
                    for bucket in aggregations.get(field_name, {}).get("buckets", []):
                        _add_bounded_audit_filter_option(
                            option_values[field_name],
                            seen_values[field_name],
                            bucket.get("key"),
                        )
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
        logger.error("ES connection error, timeout, or invalid response: %s", e)
        raise HTTPException(status_code=502, detail="Audit service unavailable")

    return JSONResponse(
        content={
            field_name: [value for _, value in option_values[field_name]]
            for field_name in option_values
        }
    )


async def search_audit_logs(
    time_from: str = "now-1h",
    time_to: str = "now",
    user: str = "",
    api_key_name: str = "",
    model_id: str = "",
    model_name: str = "",
    model_type: str = "",
    category: str = "",
    auth_type: str = "",
    status: str = "",
    client_ip: str = "",
    request_id: str = "",
    page_from: int = 0,
    size: int = 50,
) -> JSONResponse:
    request_id_candidates = (
        _correlated_request_id_candidates(_validate_request_id(request_id))
        if request_id
        else []
    )
    es_url = os.environ.get("XINFERENCE_ES_URL", "")
    if not es_url:
        return await _search_audit_from_file(
            time_from=time_from,
            time_to=time_to,
            user=user,
            api_key_name=api_key_name,
            model_id=model_id,
            model_name=model_name,
            model_type=model_type,
            category=category,
            auth_type=auth_type,
            status=status,
            client_ip=client_ip,
            page_from=page_from,
            size=size,
            request_id=request_id,
        )

    from ...constants import XINFERENCE_AUDIT_ES_INDEX

    es_index = XINFERENCE_AUDIT_ES_INDEX
    es_auth = os.environ.get("XINFERENCE_ES_AUTH", "")

    size = max(1, min(size, 500))
    page_from = max(0, page_from)
    time_from, time_to = _freeze_es_time_bounds(time_from, time_to)

    must: list[dict[str, Any]] = []
    filter_clauses: list[dict[str, Any]] = [
        {"range": {"@timestamp": {"gte": time_from, "lte": time_to}}}
    ]
    if request_id_candidates:
        filter_clauses.append(
            _es_exact_terms_clause("request_id", request_id_candidates)
        )

    for field_name, value in [
        ("user", user),
        ("api_key_name", api_key_name),
        ("model_id", model_id),
        ("model_name", model_name),
        ("client_ip", client_ip),
    ]:
        if value:
            # Substring, case-insensitive, to match the file-mode semantics.
            # Dynamic mapping commonly creates `text` + `.keyword`, while an
            # index template may map the field directly as `keyword` or
            # `wildcard`. Query both names so either mapping works. An unmapped
            # alternative simply contributes no match.
            #
            # NOTE: a leading wildcard cannot use the index and forces a scan of
            # all terms in the segment. That is acceptable for typical audit
            # volumes, but on a large index deployments should install an index
            # template mapping these fields directly to the `wildcard` type
            # (ES >= 7.9), which is covered by the first alternative.
            filter_clauses.append(_es_substring_clause(field_name, value))

    for field_name, value in [
        ("model_type", model_type),
        ("category", category),
        ("auth_type", auth_type),
        ("status", status),
    ]:
        if value:
            terms = [v.strip().lower() for v in value.split(",") if v.strip()]
            if len(terms) == 1:
                filter_clauses.append({"term": {field_name: terms[0]}})
            else:
                filter_clauses.append({"terms": {field_name: terms}})

    query: dict[str, Any] = {"bool": {"must": must, "filter": filter_clauses}}

    headers = {"Content-Type": "application/json"}
    auth = None
    if es_auth:
        if es_auth.startswith("ApiKey "):
            headers["Authorization"] = es_auth
        else:
            parts = es_auth.split(":", 1)
            if len(parts) == 2:
                auth = aiohttp.BasicAuth(parts[0], parts[1])

    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, auth=auth) as session:
            hits, total = await _search_es_page(
                session,
                es_url=es_url,
                es_index=es_index,
                headers=headers,
                query=query,
                page_from=page_from,
                size=size,
                error_context="ES audit query",
            )
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error("ES connection error or timeout: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Audit service unavailable",
        )

    return JSONResponse(content={"hits": hits, "total": total})


# --- Route registration (original) ---


def register_routes(api: "RESTfulAPI") -> None:
    router = api._router
    auth = api._auth_service
    is_auth = api.is_authenticated()

    router.add_api_route("/status", get_status, methods=["GET"])
    router.add_api_route("/v1/address", get_address, methods=["GET"])
    router.add_api_route("/v1/cluster/auth", is_cluster_authenticated, methods=["GET"])
    router.add_api_route("/v1/cluster/ui_config", get_ui_config, methods=["GET"])

    router.add_api_route(
        "/v1/cluster/monitor_config",
        get_monitor_config,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cluster/monitor_config",
        update_monitor_config,
        methods=["PUT"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cluster/monitor_config/check-grafana",
        check_grafana,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cluster/monitor_config/reset",
        reset_monitor_config,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/cluster/info",
        get_cluster_device_info,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cluster/version",
        get_cluster_version,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cluster/devices",
        get_devices_count,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["models:list"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/workers",
        get_workers_info,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/api/updates",
        get_api_updates,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/supervisor/updates",
        get_supervisor_updates,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/workers/{worker_address}/updates",
        get_worker_updates,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/workers/{worker_address}/relaunch",
        relaunch_worker,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/workers/{worker_address}/handoff",
        get_pending_worker_handoff,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/workers/{worker_address}/handoff/recover",
        recover_confirmed_worker_handoff,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/api/relaunch",
        relaunch_api,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/api-relaunches",
        list_api_relaunches,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/api-relaunches/{operation_id}",
        get_api_relaunch,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/supervisor/relaunch",
        relaunch_supervisor,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/supervisor-relaunches",
        list_supervisor_relaunches,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/supervisor-relaunches/{operation_id}",
        get_supervisor_relaunch,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/worker-relaunches",
        list_worker_relaunches,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/worker-relaunches/{operation_id}",
        get_worker_relaunch,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/supervisor",
        get_supervisor_info,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/clusters",
        abort_cluster,
        methods=["DELETE"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/cache/models",
        list_cached_models,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["cache:list"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cache/models",
        cache_model,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["models:write"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cache/models/files",
        list_model_files,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["cache:list"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cache/models",
        confirm_and_remove_model,
        methods=["DELETE"],
        dependencies=([Security(auth, scopes=["cache:delete"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cache/models/{cache_uid}/progress",
        get_cache_model_progress,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["models:read"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/cache/models/{cache_uid}/cancel",
        cancel_cache_model,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["models:write"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/downloads",
        list_model_downloads,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["models:read"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/downloads/{cache_uid}/pause",
        pause_cache_model,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["models:write"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/downloads/{cache_uid}/resume",
        resume_cache_model,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["models:write"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/downloads/{cache_uid}",
        delete_cache_download,
        methods=["DELETE"],
        dependencies=([Security(auth, scopes=["cache:delete"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/virtualenvs/packages",
        list_virtual_env_packages,
        methods=["GET"],
        dependencies=(
            [Security(auth, scopes=["virtualenv:list"])] if is_auth else None
        ),
    )
    router.add_api_route(
        "/v1/virtualenvs",
        list_virtual_envs,
        methods=["GET"],
        dependencies=(
            [Security(auth, scopes=["virtualenv:list"])] if is_auth else None
        ),
    )
    router.add_api_route(
        "/v1/virtualenvs",
        remove_virtual_env,
        methods=["DELETE"],
        dependencies=(
            [Security(auth, scopes=["virtualenv:delete"])] if is_auth else None
        ),
    )

    router.add_api_route(
        "/v1/requests/{request_id:path}/progress",
        get_progress,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["models:read"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/cluster/logs",
        search_logs,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["logs:list"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/cluster/logs/context",
        search_logs_context,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["logs:list"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/cluster/logs/correlated",
        search_correlated_logs,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["logs:list"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/cluster/model-requests/{request_id}/body",
        get_model_request_body,
        methods=["GET"],
        dependencies=(
            [Security(auth, scopes=["logs:list", "model_requests:read_body"])]
            if is_auth
            else None
        ),
    )

    router.add_api_route(
        "/v1/cluster/logs/nodes",
        list_log_nodes,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["logs:list"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/audit/filter-options",
        list_audit_filter_options,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )

    router.add_api_route(
        "/v1/audit/search",
        search_audit_logs,
        methods=["GET"],
        dependencies=([Security(auth, scopes=["admin"])] if is_auth else None),
    )
