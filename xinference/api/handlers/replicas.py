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

"""Model replica scaling and drain requests."""

import asyncio
import logging
import os
import time
from typing import Any, List, Optional

import anyio
from fastapi import HTTPException, Query

from ...core.exceptions import ModelReloadInProgress
from ...core.replica_config import ReplicaConfig
from ..dependencies import APIHost
from ..responses import JSONResponse
from .models import _evict_deleted_model

logger = logging.getLogger("xinference.api.restful_api")


async def add_model_replica(
    api: APIHost, model_uid: str, payload: Optional[dict[str, Any]] = None
) -> JSONResponse:
    """Add one or more replicas to a running model (scale-up).

    ``replica`` controls how many replicas are added. ``model_engine`` and
    ``n_gpu`` may override those launch settings for the new replicas only.
    An optional ``replica_config`` dict applies to every new replica, while
    a list can provide individual placement for each one.
    """
    try:
        payload = payload or {}
        replica = payload.get("replica", 1)
        if isinstance(replica, bool) or not isinstance(replica, int) or replica < 1:
            raise HTTPException(
                status_code=400,
                detail="Invalid replica: expected a positive integer.",
            )

        model_engine = payload.get("model_engine")
        if model_engine is not None:
            if not isinstance(model_engine, str) or not model_engine.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Invalid model_engine: expected a non-empty string.",
                )
            model_engine = model_engine.strip()

        n_gpu = payload.get("n_gpu")
        if (
            n_gpu is not None
            and n_gpu != "auto"
            and (isinstance(n_gpu, bool) or not isinstance(n_gpu, int) or n_gpu < 0)
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid n_gpu: expected a non-negative integer or 'auto'.",
            )

        replica_config_raw = payload.get("replica_config", None)
        replica_configs: Optional[List[ReplicaConfig]] = None
        if replica_config_raw is not None:
            raw_configs = (
                replica_config_raw
                if isinstance(replica_config_raw, list)
                else [replica_config_raw] * replica
            )
            if len(raw_configs) != replica or any(
                not isinstance(config, dict) for config in raw_configs
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Invalid replica_config: expected a dict or a list "
                        "with one entry per requested replica."
                    ),
                )
            try:
                replica_configs = [
                    ReplicaConfig.from_dict(config) for config in raw_configs
                ]
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid replica_config: {e}",
                )
            if any(len(config.devices) != 1 for config in replica_configs):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Each replica_config must contain exactly one device "
                        "entry for scale-up."
                    ),
                )
            if n_gpu is not None and n_gpu != "auto":
                # The placement in replica_config decides the GPU count, so
                # a separate n_gpu would be ignored without notice.
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "n_gpu cannot be used together with replica_config; "
                        "set n_gpu in replica_config.devices instead."
                    ),
                )

        results = await (await api._get_supervisor_ref()).add_model_replicas(
            model_uid=model_uid,
            replica=replica,
            replica_configs=replica_configs,
            model_engine=model_engine,
            n_gpu=n_gpu,
        )
        if replica == 1:
            # Preserve the existing response shape for older callers.
            return JSONResponse(content=results[0])
        return JSONResponse(content={"replica": replica, "replicas": results})
    except HTTPException:
        raise
    except ModelReloadInProgress as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        logger.error(str(re), exc_info=True)
        raise HTTPException(status_code=503, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def terminate_model_replica(
    api: APIHost,
    model_uid: str,
    replica_id: int,
    drain_id: Optional[str] = None,
) -> JSONResponse:
    from ..oauth2.advanced.audit import model_launch_revision

    launch_revision = model_launch_revision(model_uid)
    try:
        assert api._app is not None
        supervisor = await api._get_supervisor_ref()
        if drain_id is None:
            remaining_replicas = await supervisor.terminate_model_replica(
                model_uid, replica_id
            )
        else:
            remaining_replicas = await supervisor.terminate_drained_model_replica(
                model_uid, replica_id, drain_id
            )
        if remaining_replicas == 0:
            _evict_deleted_model(api, model_uid, launch_revision)
        return JSONResponse(content={"remaining_replicas": remaining_replicas})
    except ModelReloadInProgress as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def begin_model_replica_drain(
    api: APIHost,
    model_uid: str,
    replica_id: int,
    request_id: str = Query(..., min_length=1, max_length=128),
    timeout: float = Query(300, gt=0, le=3600),
) -> JSONResponse:
    from ...core.utils import build_replica_model_uid
    from ...deploy.api_host import API_HOST_ENV, host_request

    supervisor = await api._get_supervisor_ref()
    tracker = api._replica_drain_requests
    try:
        window = tracker.start(model_uid)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    completed = False
    started = False
    try:
        target = build_replica_model_uid(model_uid, replica_id).encode()
        with anyio.fail_after(timeout):
            if os.environ.get(API_HOST_ENV):
                host_state = await host_request("list", require_single_api=True)
                # Older hosts ignore the option and return their operation
                # list. Starting the last relaunch ruled out older live
                # processes, and success means it waited for its source.
                if host_state is not True and (
                    not isinstance(host_state, list)
                    or (host_state and host_state[-1]["status"] != "succeeded")
                ):
                    raise RuntimeError(
                        "Wait for a successful API relaunch before starting a drain"
                    )
            started = True
            result = await supervisor.begin_manual_replica_drain(
                model_uid, replica_id, request_id
            )
            if result["status"] != "draining":
                completed = True
                return JSONResponse(content=result)
            # Requests starting lookups after this acknowledgement can only
            # be assigned to the survivor. Keep the preceding window.
            window.collecting = False
            renewed = time.monotonic()
            while True:
                if tracker.drained(window, model_uid, target):
                    # Each confirmation also renews the Supervisor lease.
                    if await supervisor.confirm_manual_replica_drain(
                        model_uid, replica_id, request_id
                    ):
                        break
                    renewed = time.monotonic()
                elif time.monotonic() - renewed >= 1:
                    # Long requests on this API process still hold the
                    # target; keep the drain from expiring meanwhile.
                    await supervisor.renew_manual_replica_drain(
                        model_uid, replica_id, request_id
                    )
                    renewed = time.monotonic()
                await asyncio.sleep(0.1)
            completed = True
            return JSONResponse(content={**result, "status": "drained"})
    except (ValueError, ModelReloadInProgress) as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except TimeoutError as e:
        raise HTTPException(status_code=408, detail="Replica drain timed out") from e
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    finally:
        tracker.stop(model_uid)
        if started and not completed:
            with anyio.move_on_after(5, shield=True):
                try:
                    await supervisor.cancel_manual_replica_drain(
                        model_uid, replica_id, request_id
                    )
                except Exception:
                    logger.info("Could not cancel manual replica drain", exc_info=True)


async def get_model_replica_drain(
    api: APIHost, model_uid: str, replica_id: int, request_id: str
) -> JSONResponse:
    supervisor = await api._get_supervisor_ref()
    try:
        result = await supervisor.get_manual_replica_drain(
            model_uid, replica_id, request_id
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return JSONResponse(content=result)


async def cancel_model_replica_drain(
    api: APIHost, model_uid: str, replica_id: int, request_id: str
) -> JSONResponse:
    supervisor = await api._get_supervisor_ref()
    try:
        result = await supervisor.cancel_manual_replica_drain(
            model_uid, replica_id, request_id
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return JSONResponse(content=result)
