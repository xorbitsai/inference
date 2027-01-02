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

"""Model discovery, launch, reload, autostart and termination."""

import asyncio
import logging
import re
from typing import Annotated, Any, Dict, List, Optional, Union

from fastapi import Header, HTTPException, Query, Request

from ...constants import XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION
from ...core.assistant_settings import ASSISTANT_ADMISSION_HEADER
from ...core.exceptions import ModelNotReadyError
from ...core.replica_config import ReplicaConfig
from ...core.rpc_context import actor_call
from ...core.supervisor import (
    InitialModelLaunchStopping,
    LaunchDeletePreconditionFailed,
    ModelAlreadyAbsent,
)
from ...types import PeftModelConfig
from ..dependencies import APIHost, _request_credential
from ..gateway import describe_gateway_model, list_visible_models
from ..model_request_logging import get_model_request_id
from ..responses import JSONResponse
from .common import _read_json, _read_json_object
from .llm import _cache_session_tag

logger = logging.getLogger("xinference.api.restful_api")


def _validate_launch_string_fields(payload: dict) -> None:
    """Answer 400 when a launch field that must be a string is something else.

    A non-string ``model_uid`` reached ``strip()`` or a dict lookup and failed
    with a 500 that repeated the Python error.
    """
    for name in ("model_uid", "model_name", "model_type", "model_engine"):
        value = payload.get(name)
        if value is not None and not isinstance(value, str):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid input. The `{name}` field must be a string.",
            )


def _validate_replica(value: Any) -> int:
    """Validate and convert the ``replica`` field from a JSON payload.

    Accepts:
      - ``int`` (but not ``bool``, which is an ``int`` subclass in Python)
      - ``str`` representing a valid integer

    Rejects:
      - ``bool`` (``True`` / ``False``)
      - ``float`` (fractional values, ``Infinity``, ``NaN``)
      - ``None``
      - any other non-integral type

    Returns an ``int >= 1``.
    Raises ``HTTPException(400)`` on invalid input.
    """
    if isinstance(value, bool):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be an integer, "
            "got a boolean.",
        )
    if isinstance(value, float):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be an integer, "
            "got a float.",
        )
    try:
        replica = int(value)
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be a valid integer.",
        )
    if replica < 1:
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be at least 1.",
        )
    return replica


def _validate_envs(value: Any) -> Optional[Dict[str, str]]:
    """Check the ``envs`` field of a launch payload."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `envs` field must be a JSON object "
            "mapping variable names to values.",
        )
    for key, val in value.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise HTTPException(
                status_code=400,
                detail="Invalid input. The `envs` field must map string "
                "variable names to string values.",
            )
    return value


def _validate_virtual_env_packages(value: Any) -> Optional[List[str]]:
    """Check the ``virtual_env_packages`` field of a launch payload."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `virtual_env_packages` field must be "
            "a list of strings.",
        )
    return value


def _validate_n_gpu(value: Any) -> Optional[Union[int, str]]:
    """Validate the ``n_gpu`` field from a JSON launch payload.

    Accepts ``None`` (CPU only), ``"auto"``, a non-negative ``int`` or a
    string holding one. Anything else is rejected with a 400: the worker only
    allocates GPUs for an ``int`` or ``"auto"``, so other values would launch
    the model without restricting its visible devices.
    """
    if value is None or value == "auto":
        return value
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            value = None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `n_gpu` field must be a non-negative "
            "integer, 'auto' or null.",
        )
    return value


def _parse_replica_config(payload: dict) -> Optional[List[ReplicaConfig]]:
    """Validate and parse per-replica placement from a launch payload."""
    replica_config_data = payload.get("replica_config")
    if replica_config_data is None:
        return None

    if (
        payload.get("worker_ip") is not None
        or payload.get("gpu_idx") is not None
        or payload.get("n_gpu", "auto") != "auto"
    ):
        raise HTTPException(
            status_code=400,
            detail="Cannot specify worker_ip / n_gpu / gpu_idx together with "
            "replica_config.",
        )

    try:
        return [ReplicaConfig.from_dict(item) for item in replica_config_data]
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid replica_config: {e}",
        )


def _validate_gpu_idx(value: Any, replica: int) -> Optional[List[int]]:
    """Validate the top-level ``gpu_idx`` field from a JSON launch payload.

    GPU indices must be distinct within each replica's slice. Different
    workers can use the same local indices.
    """
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, list) or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in value
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `gpu_idx` field must be a non-negative "
            "integer or a list of non-negative integers.",
        )
    if value:
        size, remainder = divmod(len(value), replica)
        if remainder:
            raise HTTPException(
                status_code=400,
                detail="Invalid input. Allocated gpu must be a multiple of replica.",
            )
        for start in range(0, len(value), size):
            if len(set(value[start : start + size])) != size:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid input. `gpu_idx` must be distinct within each replica.",
                )
    return value


async def list_models(api: APIHost) -> JSONResponse:
    from ..oauth2.advanced.audit import model_cache_revision, refresh_model_metadata

    revision = model_cache_revision()
    try:
        supervisor_ref = await api._get_supervisor_ref()
        models = await list_visible_models(api, supervisor_ref)

        model_list = []
        refresh_cache = revision == model_cache_revision()
        for model_id, model_info in models.items():
            if refresh_cache:
                name = model_info.get("model_name", model_id)
                api._uid_to_model_name[model_id] = name
                refresh_model_metadata(model_id, name, model_info.get("model_type", ""))
            model_list.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "xinference",
                    **model_info,
                }
            )
        response = {"object": "list", "data": model_list}

        return JSONResponse(content=response)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_model_runtime_info(
    api: APIHost,
    model_uid: str,
    require_assistant_admission: Annotated[
        bool, Header(alias=ASSISTANT_ADMISSION_HEADER, include_in_schema=False)
    ] = False,
) -> JSONResponse:
    """Xinference metadata; compatibility model and generation schemas stay unchanged."""
    try:
        supervisor = await api._get_supervisor_ref()
        if require_assistant_admission:
            data = await supervisor.get_model_runtime_info(
                model_uid, require_assistant_admission=True
            )
        else:
            # The unadorned call also works with a retained Supervisor.
            data = await supervisor.get_model_runtime_info(model_uid)
        return JSONResponse(content=data)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


async def describe_model(api: APIHost, model_uid: str) -> JSONResponse:
    virtual_model = await describe_gateway_model(api, model_uid)
    if virtual_model is not None:
        return JSONResponse(content=virtual_model)
    try:
        data = await (await api._get_supervisor_ref()).describe_running_model(model_uid)
        return JSONResponse(content=data)
    except ModelNotReadyError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model is loading, please retry later: {e}",
            headers={"Retry-After": "30"},
        )
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def update_cache_session(
    api: APIHost, model_uid: str, request: Request
) -> JSONResponse:
    api._check_model_access(request, model_uid, "LLM")
    try:
        raw_body = await request.json()
    except (ValueError, RecursionError):
        # A body nested past the decoder's depth limit raises RecursionError.
        raise HTTPException(400, "Request body must be valid JSON") from None
    session = _cache_session_tag(request, raw_body, control=True)
    supervisor = await api._get_supervisor_ref()
    try:
        accepted = await asyncio.wait_for(
            supervisor.update_cache_session(model_uid, session.to_dict()), timeout=1
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except asyncio.TimeoutError:
        raise HTTPException(
            503, "Cache lifecycle hints are temporarily unavailable"
        ) from None
    return JSONResponse({"accepted": accepted})


async def launch_model(
    api: APIHost, request: Request, wait_ready: bool = Query(True)
) -> JSONResponse:
    payload = await _read_json_object(request)
    _validate_launch_string_fields(payload)
    requested_uid = payload.get("model_uid")
    model_name = payload.get("model_name")
    model_engine = payload.get("model_engine")
    model_size_in_billions = payload.get("model_size_in_billions")
    model_format = payload.get("model_format")
    quantization = payload.get("quantization")
    model_type = payload.get("model_type", "LLM")
    replica = _validate_replica(payload.get("replica", 1))
    n_gpu = _validate_n_gpu(payload.get("n_gpu", "auto"))
    request_limits = payload.get("request_limits", None)
    peft_model_config = payload.get("peft_model_config", None)
    worker_ip = payload.get("worker_ip", None)
    gpu_idx = payload.get("gpu_idx", None)
    download_hub = payload.get("download_hub", None)
    model_path = payload.get("model_path", None)
    enable_virtual_env = payload.get("enable_virtual_env", None)
    virtual_env_packages = payload.get("virtual_env_packages", None)
    virtual_env_find_links = payload.get("virtual_env_find_links", None)
    virtual_env_index_url = payload.get("virtual_env_index_url", None)
    virtual_env_extra_index_urls = payload.get("virtual_env_extra_index_urls", None)
    envs = _validate_envs(payload.get("envs", None))
    virtual_env_packages = _validate_virtual_env_packages(virtual_env_packages)
    replica_config = _parse_replica_config(payload)

    exclude_keys = {
        "model_uid",
        "model_name",
        "model_engine",
        "model_size_in_billions",
        "model_format",
        "quantization",
        "model_type",
        "replica",
        "n_gpu",
        "request_limits",
        "peft_model_config",
        "worker_ip",
        "gpu_idx",
        "download_hub",
        "model_path",
        "enable_virtual_env",
        "virtual_env_packages",
        "model_python_executable",
        "virtual_env_find_links",
        "virtual_env_index_url",
        "virtual_env_extra_index_urls",
        "envs",
        "replica_config",
    }

    kwargs = {key: value for key, value in payload.items() if key not in exclude_keys}

    if not model_name:
        raise HTTPException(
            status_code=400,
            detail="Invalid input. Please specify the `model_name` field.",
        )
    if not model_engine and model_type == "LLM":
        raise HTTPException(
            status_code=400,
            detail="Invalid input. Please specify the `model_engine` field.",
        )

    gpu_idx = _validate_gpu_idx(gpu_idx, replica)

    if peft_model_config is not None:
        try:
            peft_model_config = PeftModelConfig.from_dict(peft_model_config)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
    else:
        peft_model_config = None

    from ..routers.providers import commit_local_claim

    async def launch() -> str:
        return await (await api._get_supervisor_ref()).launch_builtin_model(
            model_uid=requested_uid,
            model_name=model_name,
            model_engine=model_engine,
            model_size_in_billions=model_size_in_billions,
            model_format=model_format,
            quantization=quantization,
            model_type=model_type,
            replica=replica,
            n_gpu=n_gpu,
            request_limits=request_limits,
            wait_ready=wait_ready,
            peft_model_config=peft_model_config,
            worker_ip=worker_ip,
            gpu_idx=gpu_idx,
            download_hub=download_hub,
            model_path=model_path,
            enable_virtual_env=enable_virtual_env,
            virtual_env_packages=virtual_env_packages,
            virtual_env_find_links=virtual_env_find_links,
            virtual_env_index_url=virtual_env_index_url,
            virtual_env_extra_index_urls=virtual_env_extra_index_urls,
            envs=envs,
            replica_config=replica_config,
            **kwargs,
        )

    try:
        model_uid = await commit_local_claim(
            api, requested_uid if requested_uid is not None else model_name, launch
        )
    except HTTPException:
        raise
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        logger.error(str(re), exc_info=True)
        raise HTTPException(status_code=503, detail=str(re))
    except asyncio.CancelledError:
        # Cancelled by the user. str() on a CancelledError is empty, so
        # reporting it verbatim surfaces a blank error in the UI.
        logger.info("Launch of %s was cancelled", requested_uid)
        raise HTTPException(status_code=499, detail="Launch cancelled")
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    # Clear negative cache so that get_model for this uid is not blocked
    # by a stale "Model not found" entry.
    from xinference.api.utils import invalidate_model_not_found_cache

    invalidate_model_not_found_cache(model_uid)

    if model_name and model_uid:
        api._uid_to_model_name[model_uid] = model_name
        from ..oauth2.advanced.audit import update_model_cache

        update_model_cache(model_uid, model_name, model_type or "")

    return JSONResponse(content={"model_uid": model_uid})


async def get_instance_info(
    api: APIHost,
    model_name: Optional[str] = Query(None),
    model_uid: Optional[str] = Query(None),
) -> JSONResponse:
    try:
        infos = await (await api._get_supervisor_ref()).get_instance_info(
            model_name, model_uid
        )
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse(content=infos)


async def get_model_replicas(
    api: APIHost, model_uid: str, include_load: bool = False
) -> JSONResponse:
    """Set include_load=true to add runtime_load to each replica.

    in_flight includes actor reservations and forwarded work. request_limit
    is null when unlimited. native reports scheduler waiting/running counts
    or adapter-owned work, with the source, sample age in seconds and optional
    KV utilization (0 to 1). prefill reports local admission pressure.
    These observations overlap and must not be summed. Unavailable samples
    are null, including those from older workers.
    """
    try:
        supervisor = await api._get_supervisor_ref()
        if include_load:
            replicas = await supervisor.get_replica_statuses(
                model_uid, include_load=True
            )
        else:
            replicas = await supervisor.get_replica_statuses(model_uid)
        return JSONResponse(content=replicas)
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_model_reload_config(
    api: APIHost, model_uid: str, request: Request
) -> JSONResponse:
    try:
        result = await (await api._get_supervisor_ref()).get_model_reload_config(
            model_uid
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    auth = api.__dict__.get("_advanced_auth_service")
    allowed = True
    if auth is not None:
        from fastapi.security import SecurityScopes

        user = await auth(
            request,
            SecurityScopes(scopes=["models:list"]),
            _request_credential(request),
        )
        allowed = "admin" in user.get("permissions", []) and not getattr(
            request.state, "authenticated_api_key", None
        )
    result = dict(result)
    result.pop("supports_reload_operation_id", None)
    result.pop("reload_operation_id", None)
    result["can_upgrade_environment"] = allowed
    if not allowed:
        result.pop("python_executable", None)
    return JSONResponse(content=result)


async def get_model_reload_status(api: APIHost, model_uid: str) -> JSONResponse:
    try:
        result = await (await api._get_supervisor_ref()).get_model_reload_status(
            model_uid
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content=result)


async def reload_model(api: APIHost, model_uid: str, request: Request) -> JSONResponse:
    import math

    from ...model.llm.weight_cache import validate_reload_patch

    try:
        payload = await _read_json(request)
        if not isinstance(payload, dict) or set(payload) - {
            "model_config",
            "drain_timeout",
            "python_executable",
        }:
            raise ValueError(
                "Expected model_config and optional drain_timeout or python_executable"
            )
        from ...core.worker_relaunch import validate_relaunch_options

        python_executable = payload.get("python_executable")
        validate_relaunch_options(python_executable)
        auth = api.__dict__.get("_advanced_auth_service")
        if python_executable is not None and auth is not None:
            from fastapi.security import SecurityScopes

            await auth(
                request,
                SecurityScopes(scopes=["admin"]),
                _request_credential(request),
            )
        config = payload.get("model_config", {} if python_executable else None)
        metadata = await (await api._get_supervisor_ref()).get_model_reload_config(
            model_uid
        )
        # Validate the request's shape and types before crossing the actor boundary.
        if not isinstance(config, dict) or (not config and not python_executable):
            raise ValueError("model_config must be a non-empty object")
        if set(config) - set(metadata["parameters"]):
            raise ValueError("Unsupported reload parameters")
        engine = metadata["engine"]
        if config:
            validate_reload_patch(engine, config)
        timeout = payload.get("drain_timeout", 300)
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or not 0 < timeout <= 3600
        ):
            raise ValueError("drain_timeout must be between 0 and 3600 seconds")
        result = await (await api._get_supervisor_ref()).reload_model(
            model_uid, config, timeout, python_executable=python_executable
        )
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return JSONResponse(content=result, status_code=202)


async def get_launch_model_progress(
    api: APIHost,
    model_uid: str,
    assistant_setup_id: Annotated[
        Optional[str],
        Header(alias="X-Xinference-Assistant-Setup", include_in_schema=False),
    ] = None,
) -> JSONResponse:
    from ...core.launch_history_store import AssistantAutostartConflict

    try:
        supervisor = await api._get_supervisor_ref()
        if assistant_setup_id is None:
            progress_details = (
                await supervisor.get_launch_builtin_model_progress_details(model_uid)
            )
        else:
            progress_details = (
                await supervisor.get_launch_builtin_model_progress_details(
                    model_uid, assistant_setup_id
                )
            )
    except AssistantAutostartConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse(content=progress_details)


async def cancel_launch_model(api: APIHost, model_uid: str) -> JSONResponse:
    try:
        await (await api._get_supervisor_ref()).cancel_launch_builtin_model(model_uid)
    except InitialModelLaunchStopping as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as e:
        # Match the original RPC arguments, which exclude xoscar's prefix.
        if isinstance(e, ValueError) and e.args == (
            f"No initial launch in progress for model {model_uid}",
        ):
            raise HTTPException(status_code=409, detail=str(e)) from e
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse(content=None)


async def get_autostart_config(
    api: APIHost, user: Optional[Any] = None
) -> JSONResponse:
    try:
        if isinstance(user, dict):
            username = user.get("username", "")
        else:
            username = getattr(user, "username", "") if user else ""
        config = await (await api._get_supervisor_ref()).get_autostart_config(
            username=username
        )
        return JSONResponse(content=config)
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def get_autostart_model_summary(api: APIHost) -> JSONResponse:
    try:
        summary = await (await api._get_supervisor_ref()).get_autostart_model_summary()
        return JSONResponse(content=summary)
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def upsert_autostart_model(
    api: APIHost,
    request: Request,
    user: Optional[Any] = None,
    *,
    assistant_claim: bool = False,
) -> JSONResponse:
    from ...core.autostart import normalize_autostart_model_entry
    from ...core.launch_history_store import AssistantAutostartConflict
    from ..routers.providers import commit_local_claim

    try:
        if isinstance(user, dict):
            username = user.get("username", "")
        else:
            username = getattr(user, "username", "") if user else ""
        entry = await _read_json(request)
        if isinstance(entry, dict):
            if assistant_claim:
                entry["_assistant_setup_id"] = entry.get("setup_id") or ""
                entry["_assistant_previous_launch"] = entry.get("previous_launch")
                entry["_assistant_previous_setup_id"] = entry.get("previous_setup_id")
                entry["_assistant_keep_paused"] = entry.get("keep_paused")
            else:
                entry.pop("_assistant_setup_id", None)
        normalized = normalize_autostart_model_entry(entry)
        uid = normalized["launch"]["model_uid"] if normalized["enabled"] else None

        async def save() -> dict:
            return await (await api._get_supervisor_ref()).upsert_autostart_model(
                entry, username=username
            )

        config = await commit_local_claim(api, uid, save)
        return JSONResponse(content=config)
    except HTTPException:
        raise
    except AssistantAutostartConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def release_assistant_autostart_model(
    api: APIHost, request: Request
) -> JSONResponse:
    try:
        payload = await _read_json(request)
        owner = payload.get("owner") if isinstance(payload, dict) else None
        if not isinstance(owner, str) or not re.fullmatch(
            r"(?:setup:[a-f0-9]{32}|launch:[a-f0-9]{64})", owner
        ):
            raise ValueError("Invalid assistant autostart owner.")
        config = await (await api._get_supervisor_ref()).remove_autostart_model(
            payload.get("model_uid"), assistant_owner=owner
        )
        return JSONResponse(content=config)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve


async def remove_autostart_model(api: APIHost, model_uid: str) -> JSONResponse:
    try:
        config = await (await api._get_supervisor_ref()).remove_autostart_model(
            model_uid
        )
        return JSONResponse(content=config)
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def launch_model_by_version(
    api: APIHost, request: Request, wait_ready: bool = Query(True)
) -> JSONResponse:
    payload = await _read_json_object(request)
    _validate_launch_string_fields(payload)
    requested_uid = payload.get("model_uid")
    model_engine = payload.get("model_engine")
    model_type = payload.get("model_type")
    model_version = payload.get("model_version")
    if not model_version or not isinstance(model_version, str):
        raise HTTPException(
            status_code=400,
            detail=(
                "Please specify a Decision model version."
                if model_type == "decision"
                else "Invalid input. Please specify the `model_version` field."
            ),
        )
    replica = _validate_replica(payload.get("replica", 1))
    n_gpu = _validate_n_gpu(payload.get("n_gpu", "auto"))
    replica_config = _parse_replica_config(payload)
    autoscaling = payload.get("autoscaling")

    from ..routers.providers import commit_local_claim

    async def launch() -> str:
        return await (await api._get_supervisor_ref()).launch_model_by_version(
            model_uid=requested_uid,
            model_engine=model_engine,
            model_type=model_type,
            model_version=model_version,
            replica=replica,
            n_gpu=n_gpu,
            wait_ready=wait_ready,
            replica_config=replica_config,
            **({"autoscaling": autoscaling} if autoscaling is not None else {}),
        )

    uid = (
        requested_uid if requested_uid is not None else model_version.partition("--")[0]
    )
    try:
        model_uid = await commit_local_claim(api, uid, launch)
    except HTTPException:
        raise
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as e:
        if autoscaling is not None:
            raise HTTPException(status_code=503, detail=str(e)) from None
        raise HTTPException(status_code=500, detail=str(e)) from None
    except Exception as e:
        logger.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    # Same as launch_model: a "Model not found" entry cached before the
    # launch would keep answering 404 for the new uid until it expires.
    from xinference.api.utils import invalidate_model_not_found_cache

    invalidate_model_not_found_cache(model_uid)

    return JSONResponse(content={"model_uid": model_uid})


def _evict_deleted_model(api: APIHost, model_uid, launch_revision):
    from ..oauth2.advanced.audit import evict_model_cache, model_launch_revision

    if model_launch_revision(model_uid) == launch_revision:
        api._uid_to_model_name.pop(model_uid, None)
        evict_model_cache(model_uid)


async def terminate_model(
    api: APIHost, model_uid: str, launch_id: Optional[str] = None
) -> JSONResponse:
    from ..oauth2.advanced.audit import model_launch_revision

    launch_revision = model_launch_revision(model_uid)
    try:
        assert api._app is not None
        supervisor = await api._get_supervisor_ref()
        try:
            await supervisor.terminate_model(
                model_uid, launch_id=launch_id, require_launch_id=True
            )
        except TypeError as exc:
            if (
                "SupervisorActor.terminate_model() got an unexpected keyword argument"
                not in str(exc)
                or not str(exc).endswith(("'launch_id'", "'require_launch_id'"))
            ):
                raise
            if launch_id is not None:
                raise LaunchDeletePreconditionFailed(
                    "The connected supervisor does not support launch_id"
                ) from exc
            await supervisor.terminate_model(model_uid)
    except LaunchDeletePreconditionFailed as exc:
        raise HTTPException(status_code=412, detail=str(exc)) from exc
    except ModelAlreadyAbsent as exc:
        if launch_id is None:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # A tagged DELETE may have timed out before background cleanup finished.
    except InitialModelLaunchStopping as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    _evict_deleted_model(api, model_uid, launch_revision)
    return JSONResponse(content=None)


async def get_model_events(api: APIHost, model_uid: str) -> JSONResponse:
    try:
        event_collector_ref = await api._get_event_collector_ref()
        events = await event_collector_ref.get_model_events(model_uid)
        return JSONResponse(content=events)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def abort_request(
    api: APIHost, request: Request, model_uid: str, request_id: str
) -> JSONResponse:
    try:
        payload = await request.json()
    except (ValueError, RecursionError) as exc:
        # The body is optional; without one, block_duration keeps its default.
        # A body nested past the decoder's depth limit raises RecursionError.
        if (await request.body()).strip():
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from exc
        payload = {}
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object"
        )
    block_duration = payload.get(
        "block_duration", XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION
    )
    # Checked before the abort is forwarded: the model compares it with 0
    # after cancelling the running task, so a non-number failed part-way.
    # A JSON true/false is a bool, which Python counts as an int.
    if isinstance(block_duration, bool) or not isinstance(block_duration, (int, float)):
        raise HTTPException(status_code=400, detail="block_duration must be a number")
    # A detached generation owns its local invocation until its own Stop, or
    # the engine, settles it. Probe ownership *before* forwarding the abort:
    # the engine abort cancels the worker-side RPC task, so a public abort of
    # a task-owned request id would drop the task's waiter and settle a
    # running text-to-image task as interrupted with no artifacts.
    aborting_task = getattr(request.state, "generation_abort", False)
    # Tests build RESTfulAPI instances with object.__new__, so neither `_app`
    # nor its state can be assumed to exist here.
    generations = getattr(
        getattr(getattr(api, "_app", None), "state", None),
        "generation_tasks",
        None,
    )
    owned = False
    if not aborting_task and generations is not None:
        # An in-memory lookup: no database connection, so an abort of an
        # LLM/audio/embedding request can neither wait on nor fail because of
        # the generation history store.
        owned = generations.owns_request(request_id, model_uid)
    if owned:
        raise HTTPException(
            status_code=409,
            detail=(
                "The request belongs to a generation task; stop the task "
                "instead of aborting its request id"
            ),
        )
    try:
        logger.info(
            "Abort request with model uid: %s, request id: %s, block duration: %s",
            model_uid,
            request_id,
            block_duration,
        )
        supervisor_ref = await api._get_supervisor_ref()
        res = await actor_call(
            supervisor_ref,
            "abort_request",
            model_uid,
            request_id,
            block_duration,
            _rpc_correlation_id=get_model_request_id(request),
            _rpc_operation_request_id=request_id,
        )
        # Other callers keep the existing API behavior.
        if (not aborting_task and not owned) or (
            aborting_task and res.get("msg") == "DONE"
        ):
            api._cancel_running_task(request_id, block_duration)
        return JSONResponse(content=res)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
