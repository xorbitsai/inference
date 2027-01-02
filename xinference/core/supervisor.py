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

import asyncio
import copy
import functools
import inspect
import itertools
import json
import os
import re
import signal
import time
import typing
import uuid
import weakref
from collections import Counter, OrderedDict, defaultdict
from contextlib import (
    aclosing,
    asynccontextmanager,
    contextmanager,
    nullcontext,
    suppress,
)
from dataclasses import dataclass, field
from datetime import datetime, timezone
from logging import getLogger
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    DefaultDict,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    NoReturn,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
)

import xoscar as xo

from .. import inference_diagnostics
from ..constants import (
    XINFERENCE_CANCEL_LAUNCH_TIMEOUT,
    XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
    XINFERENCE_DISABLE_HEALTH_CHECK,
    XINFERENCE_DOWNLOAD_TASK_DB_PATH,
    XINFERENCE_GET_MODEL_RPC_TIMEOUT,
    XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD,
    XINFERENCE_HEALTH_CHECK_INTERVAL,
    XINFERENCE_HEALTH_CHECK_TIMEOUT,
    XINFERENCE_LAUNCH_HISTORY_DB_PATH,
    XINFERENCE_LAUNCH_STRATEGY,
    XINFERENCE_LIST_MODELS_DEBOUNCE_SECONDS,
    XINFERENCE_LIST_MODELS_PER_WORKER_TIMEOUT,
    XINFERENCE_MODEL_GPU_MEMORY_CACHE_TTL,
    XINFERENCE_PREFILL_ROUTING,
    XINFERENCE_SYSTEM_SETTINGS_PATH,
    XINFERENCE_TOKEN_ROUTER_AGENT_MONITOR_SECONDS,
    XINFERENCE_TOKEN_ROUTER_AGENT_OFFLINE_SECONDS,
    XINFERENCE_TOKEN_ROUTER_AGENT_SUSPECT_SECONDS,
    XINFERENCE_TOKEN_ROUTER_DB_PATH,
    XINFERENCE_TOKEN_ROUTER_ENABLED,
    XINFERENCE_TOKEN_ROUTER_HEARTBEAT_TIMEOUT_SECONDS,
    XINFERENCE_TOKEN_ROUTER_STALE_RETENTION_SECONDS,
    xl_prefill_reselect_enabled,
    xl_prefill_routing_enabled,
)
from ..core.model import ModelActor
from ..core.status_guard import InstanceInfo, LaunchStatus
from ..extensions import resolve_replica_policy_provider
from ..model.llm.xavier.backends.config import uses_replica_handoff
from ..model.llm.xavier.prefill import PrefillFlights
from ..model.utils import (
    get_engine_params_by_name,
    get_engine_params_by_name_with_virtual_env,
)
from ..types import PeftModelConfig
from .autostart import ASSISTANT_AUTOSTART_HOLD_ENV, assistant_autostart_owner
from .cache_metadata import (
    cache_operation_lock,
    call_typed_cache_tracker,
    get_model_version_infos,
    publish_registered_cache,
    unregister_registered_cache,
)
from .cache_tracker import CacheDeletionTarget
from .download_task_store import (
    ACTIVE_DOWNLOAD_STATUSES,
    RESUMABLE_DOWNLOAD_STATUSES,
    DownloadTaskStore,
)
from .exceptions import (
    DrainReplicaChanged,
    InvalidModelRequestError,
    ModelNotReadyError,
    ScaleInNotStarted,
)
from .large_prefill import LargePrefillGroup, PrefillRoute
from .launch_strategy import (
    IdleFirstLaunchStrategy,
    reserve_free_gpu_slots,
    unreserved_gpu_indices,
)
from .lifecycle import finish_before_cancelling
from .metrics import record_metrics
from .model_reload import ModelReloadMixin
from .numa import GPU_RESERVATION_VERSION, can_use_numa_topology
from .realtime.protocol import RealtimeError
from .replica_capabilities import (
    ReplicaCapabilities,
    eligible_replicas,
    retained_capabilities,
    supports_thinking_budget,
)
from .replica_config import (
    ReplicaConfig,
    normalize_replica_configs,
    resolve_pd_block_size,
    validate_pd_replica_configs,
)
from .resource import GPUStatus, ResourceStatus
from .rpc_context import actor_call
from .utils import (
    assign_replica_gpu,
    build_replica_model_uid,
    gen_random_string,
    is_cpu_only_model,
    is_valid_model_uid,
    iter_replica_model_uid,
    list_model_registrations_compat,
    log_async,
    log_sync,
    normalize_n_worker,
    parse_model_version,
    parse_replica_model_uid,
    prefill_routing_enabled,
    validate_cpu_only_placement,
)
from .virtual_env_manager import VirtualEnvConflictError
from .worker_registry import (
    SupervisorHandoffMixin,
    call_worker_route,
    shared_registry_operation,
    worker_message,
)

if TYPE_CHECKING:
    from ..model.audio import AudioModelFamilyV2
    from ..model.embedding import EmbeddingModelFamilyV2
    from ..model.flexible import FlexibleModelSpec
    from ..model.image import ImageModelFamilyV2
    from ..model.llm import LLMFamilyV2
    from ..model.rerank import RerankModelFamilyV2
    from ..model.video import VideoModelFamilyV2
    from .worker import WorkerActor


logger = getLogger(__name__)


_WORKER_METADATA_RPC_TIMEOUT = 3
_WORKER_METADATA_RETRY_DELAYS = (5, 15, 30)


async def _actor_supports_execution_handle(model_ref) -> bool:
    try:
        supports = getattr(model_ref, "supports_execution_handle", None)
        if not callable(supports):
            logger.debug(
                "Execution handle capability probe unavailable; failing closed"
            )
            return False
        result = await xo.wait_for(supports(), timeout=1.0)
        if result is True:
            return True
        logger.warning(
            "Execution handle capability probe returned non-True; failing closed"
        )
        return False
    except Exception as exc:
        logger.warning(
            "Execution handle capability probe failed (%s); failing closed",
            type(exc).__name__,
        )
        return False


def _merge_model_registrations(
    registrations: List[Dict[str, Any]], detailed: bool
) -> List[Dict[str, Any]]:
    """Merge platform-local catalogs without losing engine variants."""
    merged: Dict[Tuple[str, bool], Dict[str, Any]] = {}
    for registration in registrations:
        key = (
            registration["model_name"],
            bool(registration.get("is_builtin", False)),
        )
        current = merged.get(key)
        if current is None:
            current = dict(registration)
            if detailed:
                current["model_specs"] = [
                    dict(spec) for spec in registration.get("model_specs", [])
                ]
                current["download_hubs"] = list(registration.get("download_hubs", []))
            merged[key] = current
            continue
        if not detailed:
            continue

        current_specs = current.setdefault("model_specs", [])
        specs_by_identity = {
            (
                spec.get("model_engine"),
                spec.get("model_format"),
                spec.get("quantization"),
                spec.get("cache_name"),
                spec.get("model_hub"),
                spec.get("model_id"),
            ): spec
            for spec in current_specs
        }
        for spec in registration.get("model_specs", []):
            identity = (
                spec.get("model_engine"),
                spec.get("model_format"),
                spec.get("quantization"),
                spec.get("cache_name"),
                spec.get("model_hub"),
                spec.get("model_id"),
            )
            existing_spec = specs_by_identity.get(identity)
            if existing_spec is None:
                copied_spec = dict(spec)
                current_specs.append(copied_spec)
                specs_by_identity[identity] = copied_spec
            elif spec.get("cache_status"):
                existing_spec["cache_status"] = True

        current_hubs = current.setdefault("download_hubs", [])
        for hub in registration.get("download_hubs", []):
            if hub not in current_hubs:
                current_hubs.append(hub)
    return list(merged.values())


def _merge_worker_engine_params(
    worker_results: List[Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Union engine discovery results, preferring a usable worker result."""
    merged: Dict[str, Any] = {}
    for result in worker_results:
        if not result:
            continue
        for engine, params in result.items():
            current = merged.get(engine)
            if current is None or (
                isinstance(current, str) and isinstance(params, list)
            ):
                merged[engine] = params
            elif isinstance(current, list) and isinstance(params, list):
                current.extend(param for param in params if param not in current)
    return merged or None


def _reservation_version(allocation: Any) -> int:
    topology = (
        allocation.get("scheduler_topology") if isinstance(allocation, dict) else None
    )
    if not isinstance(topology, dict) or not topology:
        return 0
    version = topology.get("reservation_version", 1)
    return (
        version
        if type(version) is int and version in (1, GPU_RESERVATION_VERSION)
        else 0
    )


def _set_gpu_reservations(
    options: Dict, version: int, pins: Dict[str, List[int]]
) -> None:
    """Use only the protocol advertised by the destination of this launch."""
    if version == GPU_RESERVATION_VERSION:
        # An empty map explicitly confirms that the Supervisor checked for pins.
        options["_scheduler_reserved_gpus"] = pins
    elif version == 1 and pins:
        options["_scheduler_reserved_gpus"] = [
            dev for group in pins.values() for dev in group
        ]


def _placement_snapshot(
    allocation: Dict, options: Dict, envs: Optional[Dict[str, str]]
) -> Dict:
    """Keep reservations local and use only topology valid for this launch."""
    snapshot = copy.deepcopy(allocation)
    topology = snapshot.get("scheduler_topology")
    if topology and not can_use_numa_topology(
        options, envs, topology.get("cuda_device_order")
    ):
        snapshot.pop("scheduler_topology")
    return snapshot


def callback_for_async_launch(
    tasks: Set[asyncio.Task], model_uid: str, task: asyncio.Task
):
    tasks.discard(task)
    logger.debug(f"Model uid: {model_uid} async launch completes.")


def _is_expected_lookup_error(
    exc: BaseException,
    supervisor: Any,
    model_uid: str,
    routing_key: Optional[str] = None,
    reservation_id: Optional[str] = None,
    routing_request: Optional[dict] = None,
    **_kwargs: Any,
) -> bool:
    """Option mismatches and expected local-first misses are client outcomes."""
    if isinstance(exc, InvalidModelRequestError):
        return True
    if not routing_request or not routing_request.get("allow_missing"):
        return False
    if isinstance(exc, ModelNotReadyError):
        return True
    info = supervisor._model_uid_to_replica_info.get(model_uid)
    return isinstance(exc, ValueError) and (info is None or not info.active_replica_ids)


def _is_progress_lookup_miss(
    exc: BaseException, _self: Any, request_id: str, **_kwargs: Any
) -> bool:
    """Whether ``exc`` is the progress tracker's lookup miss for ``request_id``.

    ``log_async`` logs such a miss at DEBUG instead of ERROR with a
    traceback. The ``KeyError`` itself is re-raised unchanged: a dedicated
    exception class could not be deserialized by a ``SupervisorGateway``
    from an older release during a rolling upgrade.
    """
    return isinstance(exc, KeyError) and exc.args == (request_id,)


class WorkerNotRegisteredError(Exception):
    """Raised when a worker reports status but is absent from the supervisor
    registry (``_worker_address_to_worker``). Most commonly happens after a
    supervisor restart clears the in-memory registry while workers keep their
    cached refs. Raising forces the worker into ``report_status``'s reconnect
    branch, which re-runs ``add_worker`` and self-heals the registry (and thus
    ``workers_total``). Subclasses ``Exception`` (not ``RuntimeError``) on
    purpose: the worker report loop treats some ``RuntimeError``s as fatal and
    breaks, which must never happen here.
    """


@dataclass
class WorkerStatus:
    update_time: float
    failure_remaining_count: int
    status: Dict[str, Union[ResourceStatus, GPUStatus]]


@dataclass
class _CacheLifecycleProbe:
    block_tracker: Any
    storage: Any
    reload_id: Optional[str]
    pending: Optional[asyncio.Task[bool]] = None
    refresh_at: float = 0.0
    valid_until: float = 0.0


@dataclass
class _ReplicaCapabilityProbe:
    reload_id: Optional[str]
    pending: Optional[asyncio.Task[None]] = None
    supported: bool = False
    refresh_at: float = 0.0
    valid_until: float = 0.0


@dataclass
class ReplicaInfo:
    replica: int
    scheduler: Iterator[int]
    replica_to_worker_refs: DefaultDict[int, List[xo.ActorRefType["WorkerActor"]]] = (
        field(default_factory=lambda: defaultdict(list))
    )
    active_replica_ids: List[int] = field(default_factory=list)
    routing_keys: OrderedDict[str, int] = field(default_factory=OrderedDict)
    prefix_probes: Optional["_PrefixBatch"] = field(
        default=None, repr=False, compare=False
    )
    flights: PrefillFlights = field(
        default_factory=PrefillFlights, repr=False, compare=False
    )
    prefill_routing: bool = False
    cache_lifecycle: Optional[_CacheLifecycleProbe] = field(
        default=None, repr=False, compare=False
    )
    thinking_budget: Optional[_ReplicaCapabilityProbe] = field(
        default=None, repr=False, compare=False
    )
    chat_priority: Optional[_ReplicaCapabilityProbe] = field(
        default=None, repr=False, compare=False
    )
    pending_xavier_ready: bool = False
    unconfirmed_xavier: Dict[int, Tuple[str, Optional[str]]] = field(
        default_factory=dict
    )
    pending_service_notification: bool = False
    large_prefill: Optional[LargePrefillGroup] = field(
        default=None, repr=False, compare=False
    )
    # Keep cumulative routing decisions across lease expiry and pair changes.
    large_prefill_events: Counter[str] = field(
        default_factory=Counter, repr=False, compare=False
    )
    # Populated only for ordinary cross-engine deployments, including offline ranks.
    replica_capabilities: ReplicaCapabilities = field(default_factory=dict)
    capability_refresh_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, repr=False, compare=False
    )

    def supports_request(self, replica: int, request: Optional[dict]) -> bool:
        if (
            not self.replica_capabilities
            or not request
            or not request.get("required_features")
        ):
            return True
        supported = self.replica_capabilities.get(replica)
        return supported is not None and supported.issuperset(
            request["required_features"]
        )

    def next_eligible(self, eligible: Optional[set[int]]) -> int:
        if eligible is None:
            return next(self.scheduler)
        for replica in itertools.islice(self.scheduler, len(self.active_replica_ids)):
            if replica in eligible:
                return replica
        raise ModelNotReadyError("No compatible replica is currently ready")


def _invalidate_replica_capabilities(info: ReplicaInfo) -> None:
    info.cache_lifecycle = None
    info.thinking_budget = None
    info.chat_priority = None


@dataclass(eq=False)
class _PrefixProbe:
    prefix: str
    replica: int


@dataclass
class _PrefixBatch:
    probe: asyncio.Task
    slots: List[_PrefixProbe] = field(default_factory=list)
    owners: Dict[str, Tuple[int, str]] = field(default_factory=dict)
    spread: bool = False

    def plan(self, flights: PrefillFlights, loads: Dict[int, int]) -> None:
        if len(self.slots) < 2:
            return
        self.owners = flights.match_burst(
            [(slot.prefix, slot.replica) for slot in self.slots], loads
        )
        if not self.owners:
            _group_chat_prefixes(self.slots)
        # A shared snapshot can send an entire wave to the replica with
        # one fewer request. Keep a balanced split for one large document
        # when every replica is busy and sees at least two more requests.
        counts = Counter(p.replica for p in self.slots)
        self.spread = (
            min(loads.values()) > 0
            and max(loads.values()) - min(loads.values()) <= 1
            and all(p.prefix == self.slots[0].prefix for p in self.slots)
            and counts.keys() == loads.keys()
            and min(counts.values()) >= 2
            and max(counts.values()) - min(counts.values()) <= 1
        )


def _group_chat_prefixes(probes: List[_PrefixProbe]) -> None:
    """Permute existing round-robin slots only when fewer copies are needed."""
    # Refine each common 8 KiB bucket independently, preserving the parent
    # bucket's replica counts. A long common tool schema can hide the document.
    buckets = [probes]
    for end in (64, 128, 192):
        children = []
        for bucket in buckets:
            groups: DefaultDict[str, List[_PrefixProbe]] = defaultdict(list)
            for probe in bucket:
                if end == 64 or len(probe.prefix) >= end:
                    groups[probe.prefix[:end]].append(probe)
            repeated = [group for group in groups.values() if len(group) > 1]
            if len(repeated) > 1:
                _pack_repeated_prefixes(repeated)
            children.extend(repeated)
        buckets = children


def _pack_repeated_prefixes(repeated: List[List[_PrefixProbe]]) -> None:
    # Leave unrelated requests alone. Keep the original per-replica counts
    # and reject a plan that would scatter any one prefix more widely.
    slots = sorted(probe.replica for group in repeated for probe in group)
    offset = 0
    improved = False
    for group in repeated:
        before = len({probe.replica for probe in group})
        after = len(set(slots[offset : offset + len(group)]))
        if after > before:
            return
        improved |= after < before
        offset += len(group)
    if improved:
        for probe, replica in zip(itertools.chain.from_iterable(repeated), slots):
            probe.replica = replica


_MAX_ROUTING_KEYS_PER_MODEL = 4096
_MAX_CHAT_PREFIX_PROBES = 128
_AFFINITY_CAPACITY_TIMEOUT = 1
_CHAT_ROUTING_PROBE_TIMEOUT = 0.1
# A cold optional probe may take longer than the whole model discovery request.
_CAPABILITY_DISCOVERY_WAIT = 0.25
_CAPABILITY_REFRESH_INTERVAL = 60.0
_CAPABILITY_RETRY_INTERVAL = 5.0
_CAPABILITY_MAX_AGE = 120.0
_CACHE_LIFECYCLE_REFRESH_INTERVAL = 60.0
_CACHE_LIFECYCLE_RETRY_INTERVAL = 5.0
# Bound staleness if a worker recovers a model locally without replaying routes.
_CACHE_LIFECYCLE_MAX_AGE = 300.0


class LaunchDeletePreconditionFailed(ValueError):
    """The DELETE does not identify the current initial launch."""


class ModelAlreadyAbsent(ValueError):
    """The model has neither active replicas nor a failed record to delete."""


class InitialModelLaunchStopping(RuntimeError):
    """The initial launch cleanup continues after the request deadline."""


@dataclass
class InitialModelLaunch:
    task: asyncio.Task
    workers: Dict[str, List[xo.ActorRefType["WorkerActor"]]] = field(
        default_factory=dict
    )
    cancelling: bool = False
    cleanup_pending: bool = False
    cleanup_task: Optional[asyncio.Task] = None
    delete_requested: bool = False
    launch_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    services: Dict[str, List[xo.ActorRefType]] = field(default_factory=dict)
    # The claims that it cancelled. They hold again if it fails.
    former_claims: Dict[Tuple[str, int], Set[str]] = field(default_factory=dict)


# A drain holds a replica out of routing and blocks Supervisor maintenance, so
# it must not outlive its operator. The API renews a ``draining`` lease on each
# poll; a ``drained`` replica must be deleted within the second lease.
MANUAL_DRAIN_POLL_LEASE = 30.0
MANUAL_DRAIN_DELETE_LEASE = 300.0
# Each drain check renews the target's KV lease fence. It must outlast the
# delete lease, so that peers cannot lease the target between drained and
# its termination.
MANUAL_DRAIN_CACHE_FENCE = MANUAL_DRAIN_DELETE_LEASE + MANUAL_DRAIN_POLL_LEASE
_SCALE_IN_TERMINATION_TIMEOUT = 75.0


@dataclass
class ReplicaCacheHandoff:
    cache: xo.ActorRefType
    lease: str
    worker: xo.ActorRefType["WorkerActor"]
    token: str
    termination_dispatched: bool = False
    drain_ticket: Optional[Tuple[str, int]] = None


@dataclass
class ManualReplicaDrain:
    request_id: str
    replica_id: int
    topology: ReplicaInfo
    replicas: Dict[int, xo.ActorRefType]
    worker: xo.ActorRefType["WorkerActor"]
    status: str = "draining"
    expiry: Optional[asyncio.TimerHandle] = field(default=None, repr=False)
    # Retain evictions until both their rows and the model state are published.
    # Pending work keeps the UID and maintenance hold even after cancellation.
    cleanup_replica_ids: List[int] = field(default_factory=list, repr=False)
    cleanup_task: Optional["asyncio.Future[None]"] = field(default=None, repr=False)
    cancel_cleanup_pending: bool = False
    delete_confirmed: bool = False
    worker_updates: int = 0
    holds_maintenance: bool = True
    # Xavier replicas share KV caches; peers may read from the target.
    peer_cache: bool = False
    worker_replica_tokens: Optional[Dict[str, str]] = field(default=None, repr=False)
    # Set before the retirement RPC, whose reply may be lost. An abandoned
    # deletion reconciles only the collective manager of this deployment.
    retirement_manager: Optional[xo.ActorRefType] = field(default=None, repr=False)
    # Owns the target's KV fence. A later drain of the same target installs
    # its own, which an unlock from this drain must not lift.
    fence_owner: str = field(default_factory=lambda: uuid.uuid4().hex, repr=False)

    @property
    def cleanup_pending(self) -> bool:
        return self.cancel_cleanup_pending or bool(self.cleanup_replica_ids)

    @property
    def reserves_uid(self) -> bool:
        return (
            self.status not in ("cancelled", "succeeded")
            or self.cleanup_pending
            or self.worker_updates > 0
        )

    def public(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "replica_id": self.replica_id,
            "status": self.status,
        }


def model_service_address(owner):
    from .supervisor_control import model_service_address as selected_address

    return selected_address(owner)


async def _await_handoff_status_update(update: Awaitable[Any]) -> None:
    task = asyncio.ensure_future(update)
    task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    try:
        done, _ = await asyncio.wait({task}, timeout=XINFERENCE_HEALTH_CHECK_TIMEOUT)
        if not done:
            raise asyncio.TimeoutError
        task.result()
    finally:
        if not task.done():
            # Cancel on either the RPC deadline or cancellation of the scan.
            # Do not wait for an unresponsive actor's cancellation reply.
            task.cancel()


class SupervisorActor(ModelReloadMixin, SupervisorHandoffMixin, xo.StatelessActor):
    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if not name.startswith("_") and callable(value):
            control = getattr(self, "_controller_control", None)
            if control is not None:
                from .supervisor_control import (
                    READS,
                    SERVICE_CALLS,
                    bind_supervisor_control,
                )
                from .supervisor_upgrade import INFERENCE_READS

                if name not in SERVICE_CALLS and (
                    name not in READS
                    or (name in INFERENCE_READS and not control.has_served)
                ):
                    return bind_supervisor_control(self, name, value)
        return value

    async def __on_receive__(self, message):
        if getattr(self, "_controller_control", None) is not None and message[1] != 0:
            from .control_session import ControlSessionRejected

            raise ControlSessionRejected("unsupported_batch")
        from .control_session import (
            CONTROL_CONTEXT_KEY,
            ControlContext,
            ControlSessionRejected,
        )

        method, call_method, args, kwargs = message
        if kwargs and CONTROL_CONTEXT_KEY in kwargs:
            control = getattr(self, "_controller_control", None)
            if control is None:
                raise ControlSessionRejected("authority_not_configured")
            kwargs = dict(kwargs)
            try:
                command = ControlContext.from_dict(kwargs.pop(CONTROL_CONTEXT_KEY))
            except (TypeError, ValueError):
                raise ControlSessionRejected("invalid_context") from None
            async with control.fence.command(command):
                return await super().__on_receive__((method, call_method, args, kwargs))
        return await super().__on_receive__(message)

    def __init__(
        self,
        service_address=None,
        standby=False,
        local_deployment=None,
        shared_worker_address=None,
        *,
        observability_snapshot_revision=None,
    ):
        from .supervisor_upgrade import SupervisorUpgradeState

        self._service_address = service_address
        self._local_deployment = local_deployment
        self._shared_worker_address = shared_worker_address
        self._local_worker_address = shared_worker_address if local_deployment else None
        self._standby = standby
        self._observability_snapshot_revision: Optional[str] = (
            observability_snapshot_revision
        )
        self._supervisor_prepared = False
        self._supervisor_restored = False
        self._supervisor_activation_prepared = False
        self._upgrade_state = SupervisorUpgradeState(self)
        self._pd_model_mapping: Dict[str, Any] = {}
        self._xavier_cache_mapping: Dict[str, xo.ActorRefType] = {}
        self._xavier_source_mapping: Dict[str, List[xo.ActorRefType]] = {}
        self._xavier_history_mapping: Dict[str, List[xo.ActorRefType]] = {}
        self._pd_roles: Dict[str, Dict[int, str]] = {}
        super().__init__()
        self._controller_control = None
        self._worker_address_to_worker: Dict[str, xo.ActorRefType["WorkerActor"]] = {}  # type: ignore
        self._worker_status: Dict[str, WorkerStatus] = {}  # type: ignore
        self._extension_worker_resources: Dict[str, Dict[str, Any]] = {}
        self._pending_worker_names: Dict[str, str] = {}
        self._worker_metadata: Dict[str, Dict[str, Any]] = {}
        self._worker_metadata_generation: Dict[str, int] = {}
        self._worker_metadata_next_generation = 0
        self._worker_metadata_refresh_tasks: Dict[str, asyncio.Task] = {}
        self._replica_model_uid_to_worker_shards: Dict[
            str, Dict[int, xo.ActorRefType["WorkerActor"]]
        ] = {}  # type: ignore
        self._replica_model_uid_to_worker: Dict[  # type: ignore
            str,
            Union[
                xo.ActorRefType["WorkerActor"],
                Tuple[xo.ActorRefType["WorkerActor"], ...],
            ],
        ] = {}
        self._model_uid_to_replica_info: Dict[str, ReplicaInfo] = {}  # type: ignore
        self._model_reload_status: Dict[str, Dict[str, Any]] = {}
        self._model_reload_tasks: Dict[str, asyncio.Task] = {}
        self._uptime = None
        self._lock = asyncio.Lock()
        # Scale operations may interleave because SupervisorActor is stateless.
        # Weak values keep per-model locks from accumulating after callers finish.
        self._model_replica_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._replica_gpu_cache: Dict[str, list] = {}
        # list_models cache for graceful degradation when a worker is unreachable
        self._list_models_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # Whole-result cache for list_models debounce during rapid UI refresh.
        # Invalidated on model launch / termination; also self-heals via TTL.
        self._list_models_result_cache: Dict[str, Dict[str, Any]] = {}
        self._list_models_result_cache_time: float = 0.0
        self._list_models_cache_version: int = 0
        # Single-flight lock: prevents concurrent list_models() cache-miss
        # sweeps so that only one RPC scan is in-flight at a time.
        self._list_models_sweep_lock = asyncio.Lock()
        self._model_catalog_update_lock = asyncio.Lock()
        # Reverse-ping failure counter per worker
        self._reverse_ping_failures: Dict[str, int] = {}
        # Track workers currently launching models — when a worker has active
        # launches, reverse-channel dead detection is exempted because
        # long-running model downloads can starve the actor event loop.
        self._workers_launching: Dict[str, int] = {}  # address -> active launch count
        # Scale-up replicas (base_model_uid, replica_index) still in
        # launch/wait_for_load; inventory replay must not clear their markers.
        self._replicas_loading: Set[Tuple[str, int]] = set()
        # Bumped by scale-up and Worker inventory replay. With the model's
        # ReplicaInfo (new on every launch), it names the replica instance a
        # lookup reached, so a reply from a replaced one is not used.
        self._replica_instances: Dict[Tuple[str, int], int] = {}
        self._async_launch_tasks: Set[asyncio.Task] = set()
        self._scale_in_terminations: Dict[asyncio.Future, str] = {}
        self._initial_model_launches: Dict[str, InitialModelLaunch] = {}
        # Active download-only operations, used only for dispatch cancellation.
        # Progress itself is retained by ProgressTrackerActor after completion.
        self._cache_uid_to_worker: Dict[str, xo.ActorRefType["WorkerActor"]] = {}
        self._cache_uid_to_task: Dict[str, asyncio.Task] = {}
        self._cache_pause_requested: Set[str] = set()
        self._cache_cancel_requested: Set[str] = set()
        self._download_task_store = DownloadTaskStore(XINFERENCE_DOWNLOAD_TASK_DB_PATH)
        interrupted_count = (
            0 if standby else self._download_task_store.mark_active_interrupted()
        )
        if interrupted_count:
            logger.warning(
                "Marked %d unfinished model download(s) as interrupted",
                interrupted_count,
            )
        self._worker_model_gpu_memory: Dict[str, Dict[str, Dict[int, int]]] = (
            {}
        )  # worker_address -> {model_uid -> {gpu_idx -> bytes}}
        self._worker_model_gpu_memory_update_time: Dict[str, float] = {}
        # Replicas currently down due to worker failure. Key is
        # (base_model_uid, replica_index), value is model_name. Populated on the
        # death-detection paths, cleared on redeploy. Serialized in
        # get_cluster_metrics_data() and translated into the
        # xinference:model_unexpected_termination gauge in the API process.
        self._unexpected_down_replicas: Dict[Tuple[str, int], str] = {}
        # The Workers that lost a replica (none once it was deleted or launched
        # again), and the restarted Worker that is loading it again.
        self._lost_replica_workers: Dict[Tuple[str, int], Set[str]] = {}
        self._recovering_replicas: Dict[Tuple[str, int], str] = {}
        # Models and replicas that are being deleted.
        self._deleting_uids: Set[str] = set()
        self._replica_autoscalers: Dict[str, Any] = {}
        self._retired_xavier_models: Set[str] = set()
        # None withholds a full service graph. A replica ID marks a staged
        # donor whose rollback must preserve the other live routes.
        self._unpublished_model_status: Dict[str, Optional[int]] = {}
        self._publishing_replicas: Set[Tuple[str, int]] = set()
        self._manual_replica_drains: Dict[str, ManualReplicaDrain] = {}
        self._autostart_task: Optional[asyncio.Task] = None
        self._autostart_requested = False
        # Entries that finished without a retry in the current autostart pass.
        self._autostart_completed_uids: Set[str] = set()
        self._autostart_retry_delays: List[float] = []
        self._autostart_lock = asyncio.Lock()
        self._autostart_store_lock = asyncio.Lock()
        self._autostart_wakeup_event = asyncio.Event()
        self._autostart_model_states: Dict[str, Dict[str, Any]] = {}
        self._assistant_autostart_replacement: Optional[Tuple[str, str]] = None
        if hold := os.environ.get(ASSISTANT_AUTOSTART_HOLD_ENV):
            uid, owner = json.loads(hold)
            self._assistant_autostart_replacement = (uid, owner)
        from .launch_history_store import create_launch_history_store

        self._launch_history_store = create_launch_history_store(
            XINFERENCE_LAUNCH_HISTORY_DB_PATH, service="supervisor"
        )

        from .router_config_store import RouterConfigStore
        from .router_orchestration import RouterOrchestrationController
        from .router_registry import RouterRuntimeRegistry
        from .tokenizer_asset_registry import TokenizerAssetRegistry

        self._token_router_store = RouterConfigStore(XINFERENCE_TOKEN_ROUTER_DB_PATH)
        self._tokenizer_asset_registry = TokenizerAssetRegistry()
        self._token_router_registry = RouterRuntimeRegistry(
            XINFERENCE_TOKEN_ROUTER_HEARTBEAT_TIMEOUT_SECONDS,
            XINFERENCE_TOKEN_ROUTER_STALE_RETENTION_SECONDS,
        )
        self._token_router_orchestration = RouterOrchestrationController(
            XINFERENCE_TOKEN_ROUTER_DB_PATH,
            self._token_router_store,
            node_suspect_seconds=XINFERENCE_TOKEN_ROUTER_AGENT_SUSPECT_SECONDS,
            node_offline_seconds=XINFERENCE_TOKEN_ROUTER_AGENT_OFFLINE_SECONDS,
        )
        self._sync_tokenizer_asset_catalog()
        self._token_router_runtime_cursors: Dict[str, int] = {}

        from .system_settings_store import get_system_settings_from_environment

        self._system_settings = get_system_settings_from_environment().to_dict()

    @classmethod
    def default_uid(cls) -> str:
        return "supervisor"

    def _get_worker_ref_by_ip(
        self, ip: str
    ) -> Optional[xo.ActorRefType["WorkerActor"]]:
        for addr, ref in self._worker_address_to_worker.items():
            if addr == ip or self._get_worker_host(addr) == ip:
                return ref
        return None

    @staticmethod
    def _build_replica_info(replica: int) -> ReplicaInfo:
        active_replica_ids = list(range(replica))
        return ReplicaInfo(
            replica=replica,
            scheduler=itertools.cycle(active_replica_ids),
            active_replica_ids=active_replica_ids,
        )

    @staticmethod
    def _refresh_replica_scheduler(replica_info: ReplicaInfo) -> None:
        replica_info.active_replica_ids = sorted(replica_info.active_replica_ids)
        replica_info.replica = len(replica_info.active_replica_ids)
        replica_info.scheduler = itertools.cycle(replica_info.active_replica_ids)
        replica_info.prefix_probes = None
        _invalidate_replica_capabilities(replica_info)
        replica_info.flights = PrefillFlights()

    def _get_model_replica_lock(self, model_uid: str) -> asyncio.Lock:
        lock = self._model_replica_locks.get(model_uid)
        if lock is None:
            lock = asyncio.Lock()
            self._model_replica_locks[model_uid] = lock
        return lock

    async def _run_initial_model_launch(
        self,
        model_uid: str,
        launch: Coroutine[Any, Any, None],
        wait_ready: bool,
        former_claims: Dict[Tuple[str, int], Set[str]],
    ) -> None:
        task = asyncio.create_task(launch)
        operation = InitialModelLaunch(task, former_claims=former_claims)
        self._initial_model_launches[model_uid] = operation
        if model_uid in getattr(self, "_retired_xavier_models", ()):
            self._retired_xavier_models.remove(model_uid)
            for superseded in self._ownership_registry().registrations.values():
                superseded.add(model_uid)

        def done(completed: asyncio.Task) -> None:
            if (
                not operation.cancelling
                and not operation.cleanup_pending
                and self._initial_model_launches.get(model_uid) is operation
            ):
                self._initial_model_launches.pop(model_uid)
            self._invalidate_list_models_debounce_cache()

        task.add_done_callback(done)
        if wait_ready:
            try:
                await task
            except asyncio.CancelledError:
                if operation.cancelling:
                    raise RuntimeError(f"Model launch cancelled: {model_uid}") from None
                raise
        else:
            self._async_launch_tasks.add(task)
            task.add_done_callback(
                functools.partial(
                    callback_for_async_launch, self._async_launch_tasks, model_uid
                )
            )

    async def _fail_initial_model_launch(self, model_uid: str) -> None:
        operation = self._initial_model_launches[model_uid]
        # Record ownership before status reporting or remote admission can yield.
        operation.cleanup_pending = True
        from .supervisor_control import MODEL_SERVICE_FIELDS

        for name in MODEL_SERVICE_FIELDS:
            if name == "_pd_roles":
                continue
            refs = getattr(self, name, {}).get(model_uid)
            if refs is not None:
                operation.services[name] = (
                    list(refs) if isinstance(refs, list) else [refs]
                )
        try:
            await self._status_guard_ref.update_instance_info(
                model_uid, {"status": LaunchStatus.ERROR.name}
            )
        except (Exception, asyncio.CancelledError):
            logger.warning(
                "Failed to report launch error for %s", model_uid, exc_info=True
            )
        try:
            await self.terminate_model(model_uid, suppress_exception=True)
        except (Exception, asyncio.CancelledError):
            # Rollback must not replace the original launch exception.
            logger.warning(
                "Initial launch cleanup pending for %s", model_uid, exc_info=True
            )
        finally:
            if not operation.cancelling:
                SupervisorActor._restore_claims(self, operation)
            if self._initial_model_launches.get(model_uid) is operation:
                try:
                    await self._status_guard_ref.update_instance_info(
                        model_uid, {"status": LaunchStatus.ERROR.name}
                    )
                except (Exception, asyncio.CancelledError):
                    logger.warning(
                        "Failed to report launch error for %s", model_uid, exc_info=True
                    )

    async def _recover_failed_initial_model_launch(self, model_uid: str) -> None:
        operation = self._initial_model_launches.get(model_uid)
        if operation is None or not operation.cleanup_pending or operation.cancelling:
            return
        async with self._get_model_replica_lock(model_uid):
            if self._initial_model_launches.get(model_uid) is not operation:
                raise ValueError(f"Model launch ownership changed, uid: {model_uid}")
            if operation.task.done():
                await self._cleanup_failed_initial_model_launch(model_uid, operation)
                SupervisorActor._restore_claims(self, operation)
                await self._status_guard_ref.remove_failed_instance_info(model_uid)

    async def _cleanup_failed_initial_model_launch(
        self, model_uid: str, operation: InitialModelLaunch
    ) -> None:
        async def stop(uid: str, worker: xo.ActorRefType["WorkerActor"]) -> None:
            targets = operation.workers[uid]
            if worker not in targets:
                return
            address = worker.address
            registered = self._worker_address_to_worker.get(address)
            generation = self._worker_metadata_generation.get(address)
            try:
                await worker.terminate_model(model_uid=uid)
            except Exception as error:
                # The removal path may have resolved this registration while
                # termination was pending. An RPC error alone is not evidence.
                if worker not in targets:
                    return
                if registered is None or registered != worker:
                    raise
                try:
                    inventory = await worker.list_models()
                    # The catalog omits rank zero and in-progress launches.
                    launch_status = await worker.get_model_launch_status(uid)
                except Exception:
                    if worker not in targets:
                        return
                    raise error from None
                if worker not in targets:
                    return
                # Use a fresh inventory from the retained reference, with no
                # re-registration while either RPC was pending.
                if (
                    not isinstance(inventory, dict)
                    or uid in inventory
                    or launch_status is not None
                    or self._worker_address_to_worker.get(address) is not registered
                    or self._worker_metadata_generation.get(address) != generation
                ):
                    raise
            # Only acknowledged cleanup or confirmed absence resolves a target.
            if worker in targets:
                targets.remove(worker)

        try:
            results = await asyncio.gather(
                *(
                    stop(uid, worker)
                    for uid, workers in operation.workers.items()
                    if not uid.endswith("-rank0")
                    for worker in list(workers)
                ),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            # Preserve the service teardown order, including rank zero before
            # the collective manager. Keep actual refs independently of routes.
            for name in (
                "_pd_model_mapping",
                "_xavier_source_mapping",
                "_xavier_history_mapping",
                "_xavier_cache_mapping",
                "rank0",
                "_collective_manager_mapping",
                "_block_tracker_mapping",
            ):
                if name == "rank0":
                    uid = model_uid + "-rank0"
                    for worker in list(operation.workers.get(uid, [])):
                        await stop(uid, worker)
                    self._replica_model_uid_to_worker.pop(uid, None)
                    continue
                refs = operation.services.get(name, [])
                for ref in (
                    list(reversed(refs))
                    if name == "_xavier_history_mapping"
                    else list(refs)
                ):
                    control = getattr(self, "_controller_control", None)
                    if control is not None:
                        await control.check()
                    try:
                        await xo.wait_for(
                            SupervisorActor._destroy_model_service_actor(
                                self, ref, xavier_cache=name == "_xavier_cache_mapping"
                            ),
                            timeout=5,
                        )
                    except xo.ActorNotExist:
                        # A previous destruction may have lost its response.
                        # An absent dependency during teardown is not success.
                        if await xo.has_actor(ref):
                            raise
                    refs.remove(ref)
                    mapping = getattr(self, name, {})
                    current = mapping.get(model_uid)
                    if isinstance(current, list):
                        if ref in current:
                            current.remove(ref)
                        if not current:
                            mapping.pop(model_uid, None)
                    elif current is ref:
                        mapping.pop(model_uid, None)
            await self._clear_model_routing(
                model_uid,
                [uid for uid in operation.workers if not uid.endswith("-rank0")],
            )
        finally:
            # Worker callbacks can report TERMINATING during a failed rollback.
            if self._initial_model_launches.get(model_uid) is operation:
                try:
                    await self._status_guard_ref.update_instance_info(
                        model_uid, {"status": LaunchStatus.ERROR.name}
                    )
                except (Exception, asyncio.CancelledError):
                    logger.warning(
                        "Failed to report launch error for %s", model_uid, exc_info=True
                    )
        operation.cleanup_pending = False
        self._initial_model_launches.pop(model_uid)

    def _iter_active_replica_model_uids(self, model_uid: str) -> List[str]:
        replica_info = self._model_uid_to_replica_info.get(model_uid, None)
        if replica_info is None:
            raise ValueError(f"Model not found in the model list, uid: {model_uid}")
        return [
            build_replica_model_uid(model_uid, replica_id)
            for replica_id in replica_info.active_replica_ids
        ]

    @staticmethod
    def _get_model_uid_and_replica_index(
        replica_model_uid: str,
    ) -> Optional[Tuple[str, int]]:
        if replica_model_uid.endswith("-rank0"):
            return None
        try:
            model_uid, replica_idx = parse_replica_model_uid(replica_model_uid)
        except (TypeError, ValueError):
            logger.warning(
                "Skip rebuilding unsupported replica model uid: %s",
                replica_model_uid,
            )
            return None
        if replica_idx < 0:
            logger.warning(
                "Skip rebuilding unsupported replica model uid: %s",
                replica_model_uid,
            )
            return None
        return model_uid, replica_idx

    @staticmethod
    def _normalize_replica_states(
        replica_states: Optional[List[Dict[str, Any]]] = None,
        replica_model_uids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if replica_states is not None:
            return replica_states
        return [
            {"replica_model_uid": replica_model_uid, "n_worker": 1, "shard": 0}
            for replica_model_uid in (replica_model_uids or [])
        ]

    def _remove_worker_from_replica_mappings(
        self, worker_address: str, *, preserve: Optional[Set[str]] = None
    ):
        model_uids_to_prune = set()
        replica_model_uids = list(self._replica_model_uid_to_worker)
        for replica_model_uid in replica_model_uids:
            worker_refs = self._replica_model_uid_to_worker[replica_model_uid]
            if not isinstance(worker_refs, (list, tuple)):
                worker_refs = [worker_refs]
            remaining_worker_refs = [
                worker_ref
                for worker_ref in worker_refs
                if worker_ref.address != worker_address
            ]
            if len(remaining_worker_refs) == len(worker_refs):
                continue

            parsed = self._get_model_uid_and_replica_index(replica_model_uid)
            if parsed is not None:
                model_uid, replica_idx = parsed
                if preserve and model_uid in preserve:
                    continue
                replica_info = self._model_uid_to_replica_info.get(model_uid)
                if replica_info is not None:
                    # Removing one shard can change the route without pruning a replica.
                    _invalidate_replica_capabilities(replica_info)
                    replica_info.replica_to_worker_refs[replica_idx] = [
                        worker_ref
                        for worker_ref in replica_info.replica_to_worker_refs[
                            replica_idx
                        ]
                        if worker_ref.address != worker_address
                    ]

                shard_mapping = self._replica_model_uid_to_worker_shards.get(
                    replica_model_uid
                )
                if shard_mapping is not None:
                    self._replica_model_uid_to_worker_shards[replica_model_uid] = {
                        shard: worker_ref
                        for shard, worker_ref in shard_mapping.items()
                        if worker_ref.address != worker_address
                    }

            if remaining_worker_refs:
                if len(remaining_worker_refs) == 1:
                    self._replica_model_uid_to_worker[replica_model_uid] = (
                        remaining_worker_refs[0]
                    )
                else:
                    self._replica_model_uid_to_worker[replica_model_uid] = tuple(
                        remaining_worker_refs
                    )
            else:
                self._replica_model_uid_to_worker.pop(replica_model_uid, None)
                self._replica_model_uid_to_worker_shards.pop(replica_model_uid, None)
                if parsed is not None:
                    model_uids_to_prune.add(parsed[0])
                    # The policy owns the donor ticket. A lost sibling route
                    # during that handoff says nothing about its resources.
                    if (
                        replica_info is not None
                        and SupervisorActor._has_xavier_drain(self, model_uid)
                        and replica_idx
                        not in self._replica_autoscalers[model_uid].draining
                    ):
                        replica_info.unconfirmed_xavier[replica_idx] = (
                            worker_address,
                            self._ownership_registry().incarnations.get(worker_address),
                        )

        for model_uid in model_uids_to_prune:
            replica_info = self._model_uid_to_replica_info.get(model_uid)
            if replica_info is None:
                continue

            active_replica_ids = replica_info.active_replica_ids or list(
                range(replica_info.replica)
            )
            replica_info.active_replica_ids = [
                replica_idx
                for replica_idx in active_replica_ids
                if build_replica_model_uid(model_uid, replica_idx)
                in self._replica_model_uid_to_worker
            ]
            if (
                not replica_info.active_replica_ids
                and SupervisorActor._has_xavier_drain(self, model_uid)
            ):
                replica_info.pending_xavier_ready = True
            if (
                replica_info.active_replica_ids
                or replica_info.pending_xavier_ready
                # A full report removes then re-adds even healthy routes.
                or (preserve is not None and replica_info.pending_service_notification)
            ):
                self._refresh_replica_scheduler(replica_info)
                continue

            self._model_uid_to_replica_info.pop(model_uid, None)

    async def _record_unexpected_down_replicas(
        self,
        worker_address: str,
        skip_replica_uids: Optional[Set[str]] = None,
        *,
        superseded: Collection[str] = (),
    ) -> List[str]:
        """Record replicas on a now-dead worker into the unexpected-termination
        tracking dict.

        model_name is read from the status guard *before* any TERMINATED
        transition, because get_instance_info filters out TERMINATED entries
        (status_guard.py). Returns the affected replica_model_uids for logging.

        skip_replica_uids lets the re-registration path (add_worker) pass the
        replicas the worker still reports this round, so only the replicas that
        silently disappeared (set difference) are treated as down. The death
        paths pass nothing and treat every replica on the worker as down.
        """
        skip = skip_replica_uids or set()
        affected_replica_uids: List[str] = []
        collected: List[Tuple[str, int, str]] = []
        for replica_model_uid in list(self._replica_model_uid_to_worker):
            if replica_model_uid in skip:
                continue
            worker_refs = self._replica_model_uid_to_worker.get(replica_model_uid)
            if worker_refs is None:
                continue
            if not isinstance(worker_refs, (list, tuple)):
                worker_refs = [worker_refs]
            if not any(wr.address == worker_address for wr in worker_refs):
                continue
            affected_replica_uids.append(replica_model_uid)
            parsed = self._get_model_uid_and_replica_index(replica_model_uid)
            if parsed is None:
                continue
            base_uid, replica_idx = parsed
            if base_uid in superseded:
                continue
            m_name = "unknown"
            if self._status_guard_ref is not None:
                try:
                    info_list = await self._status_guard_ref.get_instance_info(
                        model_uid=base_uid
                    )
                    m_name = info_list[0].model_name if info_list else "unknown"
                except Exception:
                    pass
            collected.append((base_uid, replica_idx, m_name))
        # Mutate the shared dict without awaiting in between. Re-check that
        # each replica is still mapped to this dead worker before writing:
        # during the awaits above, a concurrent redeploy could have called
        # _clear_unexpected_down_replicas and removed stale entries — blindly
        # writing collected items back would resurrect them.
        for base_uid, replica_idx, m_name in collected:
            if base_uid in superseded:
                continue
            rep_uid = build_replica_model_uid(base_uid, replica_idx)
            worker_refs = self._replica_model_uid_to_worker.get(rep_uid)
            if worker_refs is not None:
                if not isinstance(worker_refs, (list, tuple)):
                    worker_refs = [worker_refs]
                if any(wr.address == worker_address for wr in worker_refs):
                    key = (base_uid, replica_idx)
                    self._unexpected_down_replicas[key] = m_name
                    self._lost_replica_workers.setdefault(key, set()).add(
                        worker_address
                    )
        if collected:
            logger.warning(
                "Replicas down due to worker failure. worker: %s, replicas: %s",
                worker_address,
                [
                    {
                        "model_uid": base_uid,
                        "model_name": m_name,
                        "replica_index": replica_idx,
                    }
                    for base_uid, replica_idx, m_name in collected
                ],
            )
        return affected_replica_uids

    async def _mark_affected_replicas_terminated(
        self,
        affected_replica_uids: List[str],
        *,
        strict: bool = False,
        superseded: Collection[str] = (),
    ) -> Set[str]:
        base_uids_affected: Set[str] = set()
        for replica_model_uid in affected_replica_uids:
            parsed = self._get_model_uid_and_replica_index(replica_model_uid)
            if parsed is None:
                continue
            base_uid, replica_id = parsed
            if base_uid in superseded:
                continue
            base_uids_affected.add(base_uid)
            if self._status_guard_ref is not None:
                try:
                    update = self._status_guard_ref.update_replica_status(
                        base_uid,
                        replica_id,
                        {"status": LaunchStatus.TERMINATED.name},
                    )
                    if strict:
                        await _await_handoff_status_update(update)
                    else:
                        await update
                except Exception:
                    if strict:
                        raise
        return base_uids_affected

    async def _reconcile_affected_model_statuses(
        self,
        base_uids_affected: Set[str],
        *,
        strict: bool = False,
        superseded: Collection[str] = (),
    ) -> None:
        if self._status_guard_ref is None:
            return
        for base_uid in base_uids_affected:
            if base_uid in superseded:
                continue
            replica_info = self._model_uid_to_replica_info.get(base_uid)
            updates: Dict[str, Any] = (
                {"replica": replica_info.replica}
                if replica_info is not None
                else {"replica": 0, "status": LaunchStatus.TERMINATED.name}
            )
            if replica_info is not None and not replica_info.replica:
                updates["status"] = LaunchStatus.UPDATING.name
            try:
                update = self._status_guard_ref.update_instance_info(base_uid, updates)
                if strict:
                    await _await_handoff_status_update(update)
                else:
                    await update
            except Exception:
                if strict:
                    raise
                logger.warning(
                    "Failed to reconcile %s in status guard", base_uid, exc_info=True
                )

    async def _handle_dead_worker(
        self, worker_address: str, *, reconcile_models: Optional[Iterable[str]] = None
    ) -> List[str]:
        with SupervisorActor._reserve_drain_worker_updates(self, worker_address):
            return await SupervisorActor._evict_dead_worker_replicas(
                self, worker_address, reconcile_models=reconcile_models
            )

    async def _evict_dead_worker_replicas(
        self, worker_address: str, *, reconcile_models: Optional[Iterable[str]] = None
    ) -> List[str]:
        """Shared cleanup for a worker that has gone away — heartbeat-dead,
        reverse-channel-dead, or graceful remove_worker.

        Liveness timeouts do not prove resource absence. Retained failed-launch
        cleanup targets are resolved separately.

        1. Record each downed replica into _unexpected_down_replicas (per-replica;
           degraded models keep their healthy replicas).
        2. Remove only this worker's replicas via
           _remove_worker_from_replica_mappings, which preserves healthy replicas
           of multi-replica models on other workers and drops a model only when
           *all* its replicas are gone.
        3. Reconcile replica statuses/counts, and advance fully-gone models to
           TERMINATED so model_status disappears; degraded models stay READY.
        """
        worker = self._worker_address_to_worker.get(worker_address)
        affected_replica_uids = await self._record_unexpected_down_replicas(
            worker_address
        )
        if reconcile_models is None:
            base_uids_affected = await self._mark_affected_replicas_terminated(
                affected_replica_uids
            )
        else:
            base_uids_affected = await self._mark_affected_replicas_terminated(
                affected_replica_uids, strict=True
            )

        for replica_uid in affected_replica_uids:
            base_uid, _ = parse_replica_model_uid(replica_uid)
            if base_uid in getattr(self, "_pd_model_mapping", {}):
                await self.unregister_pd_replica(base_uid, replica_uid)
        self._remove_worker_from_replica_mappings(worker_address)
        for base_uid in base_uids_affected:
            if (
                base_uid in getattr(self, "_pd_model_mapping", {})
                and base_uid not in self._model_uid_to_replica_info
            ):
                await self._cleanup_distributed_actors(base_uid)
        base_uids_affected |= self._finish_worker_recovery(worker_address)
        if reconcile_models is None:
            await self._reconcile_affected_model_statuses(base_uids_affected)
        else:
            await self._reconcile_affected_model_statuses(
                base_uids_affected.union(reconcile_models), strict=True
            )
        # A pending DELETE may still be awaiting this Worker. Its finalizer
        # revalidates the drain after the RPC settles.
        for drain in getattr(self, "_manual_replica_drains", {}).values():
            if drain.worker == worker:
                self._finish_manual_replica_drain(drain, "cancelled")
        return affected_replica_uids

    def _clear_unexpected_down_replicas(self, model_uid: str) -> None:
        """Drop all replica entries of a model_uid from the unexpected-termination
        tracking dict (called on redeploy). The API process clears the matching
        gauge series on its next refresh via stale-pop."""
        self._unexpected_down_replicas = {
            key: name
            for key, name in self._unexpected_down_replicas.items()
            if key[0] != model_uid
        }
        SupervisorActor._cancel_claims(self, model_uid)

    def claim_lost_replica(self, worker_address: str, replica_model_uid: str) -> bool:
        """Let a restarted Worker load a replica again that it lost.

        The model UID stays reserved until the Worker registers the replica or
        registers without it, or is gone. Every registration of the replica checks
        the claim again, because it may have been deleted or replaced meanwhile.
        """
        key = self._get_model_uid_and_replica_index(replica_model_uid)
        if key is None or not self._claim_is_valid(worker_address, replica_model_uid):
            return False
        if key[0] not in self._model_uid_to_replica_info and (
            key not in self._lost_replica_workers
            # Autostart relaunches its own models, and a first launch that
            # never finished was already reported as failed.
            or key[0] in self._autostart_model_states
            or key[0] in self._initial_model_launches
        ):
            return False
        self._reserve_lost_replica(worker_address, key)
        return True

    def _reserve_lost_replica(self, worker_address: str, key: Tuple[str, int]) -> None:
        self._lost_replica_workers.setdefault(key, set()).add(worker_address)
        self._recovering_replicas[key] = worker_address

    def _claim_is_valid(self, worker_address: str, replica_model_uid: str) -> bool:
        """Whether a lost replica was neither deleted nor replaced since."""
        key = parse_replica_model_uid(replica_model_uid)
        launch = self._initial_model_launches.get(key[0])
        info = self._model_uid_to_replica_info.get(key[0])
        worker_ref = self._replica_model_uid_to_worker.get(replica_model_uid)
        if (
            launch is not None
            and (launch.cleanup_pending or launch.cancelling)
            and not launch.delete_requested
        ):
            # It failed. What its rollback could not remove yet replaces nothing.
            if worker_ref in launch.workers.get(replica_model_uid, ()):
                worker_ref = None
            launch = info = None
        if worker_ref is not None:
            # It is back already, or runs on another Worker now.
            return self.can_recover_model(worker_address, replica_model_uid)
        return (
            # Nothing is known about it if the Supervisor was restarted too.
            worker_address in self._lost_replica_workers.get(key, {worker_address})
            and self._deleting_uids.isdisjoint((key[0], replica_model_uid))
            # It is being added or launched again.
            and key not in self._replicas_loading
            and (info is None or key[1] not in info.active_replica_ids)
            # Reports of other replicas drop the IDs of a launch under way.
            and (launch is None or key in self._lost_replica_workers)
        )

    def _cancel_claims(self, model_uid: str, replica_id: Optional[int] = None) -> None:
        """Keep restarted Workers from bringing back what was lost until now."""
        lost = self.__dict__.setdefault("_lost_replica_workers", {})
        if replica_id is not None:
            # Its Worker may have restarted without having registered yet.
            lost[(model_uid, replica_id)] = set()
            return
        for key in SupervisorActor._get_claims(self, model_uid):
            lost[key] = set()
            # A new launch does not have to wait for the Worker.
            self._recovering_replicas.pop(key, None)

    def _get_claims(self, model_uid: str) -> Dict[Tuple[str, int], Set[str]]:
        lost = getattr(self, "_lost_replica_workers", {})
        return {key: workers for key, workers in lost.items() if key[0] == model_uid}

    def _restore_claims(self, operation: InitialModelLaunch) -> None:
        """Let Workers bring back what a failed launch did not replace."""
        if operation.former_claims and not operation.delete_requested:
            self._lost_replica_workers.update(operation.former_claims)

    @contextmanager
    def _refuse_claims(self, uid: str) -> Iterator[None]:
        """Keep restarted Workers from adding what is being deleted."""
        deleting = self.__dict__.setdefault("_deleting_uids", set())
        deleting.add(uid)
        try:
            yield
        finally:
            deleting.discard(uid)

    def _check_model_not_recovering(self, model_uid: str) -> None:
        for (uid, _), address in getattr(self, "_recovering_replicas", {}).items():
            if uid == model_uid and address in self._worker_address_to_worker:
                raise ValueError(
                    f"Model is being recovered on worker {address}, uid: {model_uid}"
                )

    def _finish_worker_recovery(
        self,
        worker_address: str,
        rejected: Collection[str] = (),
        recovering: Collection[str] = (),
    ) -> Set[str]:
        """Release the claims of a Worker and return the models it affects.

        A replica that is still loading stays claimed, and a rejected one until
        the Worker has stopped it.
        """
        kept = {parse_replica_model_uid(uid) for uid in rejected}
        loading = {parse_replica_model_uid(uid) for uid in recovering}
        claims = {
            key
            for key, address in self._recovering_replicas.items()
            if address == worker_address
        }
        for key in claims - kept - loading:
            del self._recovering_replicas[key]
        for key in loading - claims:
            # The Worker was dropped meanwhile, or the Supervisor restarted.
            if self._claim_is_valid(worker_address, build_replica_model_uid(*key)):
                self._reserve_lost_replica(worker_address, key)
        for key in kept | loading:
            # A restarted Supervisor knows them from now on. What it refuses stays
            # refused, also once the model that runs elsewhere is deleted.
            self._lost_replica_workers.setdefault(key, set())
        return {model_uid for model_uid, _ in claims}

    def _rebuild_worker_replica_state(
        self,
        worker_ref: xo.ActorRefType["WorkerActor"],
        replica_states: List[Dict[str, Any]],
        *,
        preserve: Optional[Set[str]] = None,
    ):
        self._remove_worker_from_replica_mappings(worker_ref.address, preserve=preserve)
        SupervisorActor._add_worker_replica_state(self, worker_ref, replica_states)

    def _add_worker_replica_state(self, worker_ref, replica_states):
        if not replica_states:
            return

        replica_groups: DefaultDict[str, Dict[int, Dict[str, int]]] = defaultdict(dict)
        capabilities: DefaultDict[str, ReplicaCapabilities] = defaultdict(dict)
        for replica_state in replica_states:
            replica_model_uid = replica_state.get("replica_model_uid")
            if not isinstance(replica_model_uid, str):
                continue
            parsed = self._get_model_uid_and_replica_index(replica_model_uid)
            if parsed is None:
                continue
            model_uid, replica_idx = parsed
            n_worker = replica_state.get("n_worker", 1)
            shard = replica_state.get("shard", 0)
            if not isinstance(n_worker, int) or n_worker <= 0:
                n_worker = 1
            if not isinstance(shard, int) or shard < 0:
                shard = 0
            if n_worker > 1 and shard >= n_worker:
                logger.warning(
                    "Skip rebuilding replica %s with invalid shard metadata n_worker=%s shard=%s",
                    replica_model_uid,
                    n_worker,
                    shard,
                )
                continue

            if "inference_capabilities" in replica_state:
                reported = replica_state["inference_capabilities"]
                capabilities[model_uid][replica_idx] = (
                    frozenset(reported) if reported is not None else None
                )
            replica_groups[model_uid][replica_idx] = {
                "n_worker": n_worker,
                "shard": shard,
                "prefill_routing": replica_state.get("prefill_routing") is True,
            }

            existing_worker_refs = self._replica_model_uid_to_worker.get(
                replica_model_uid
            )
            if n_worker <= 1:
                self._replica_model_uid_to_worker_shards.pop(replica_model_uid, None)
                self._replica_model_uid_to_worker[replica_model_uid] = worker_ref
            else:
                shard_mapping = dict(
                    self._replica_model_uid_to_worker_shards.get(replica_model_uid, {})
                )
                if not shard_mapping and existing_worker_refs is not None:
                    if isinstance(existing_worker_refs, tuple):
                        shard_mapping = {
                            idx: existing_worker_ref
                            for idx, existing_worker_ref in enumerate(
                                existing_worker_refs
                            )
                        }
                    elif isinstance(existing_worker_refs, list):
                        shard_mapping = {
                            idx: existing_worker_ref
                            for idx, existing_worker_ref in enumerate(
                                existing_worker_refs
                            )
                        }
                    else:
                        shard_mapping = {0: existing_worker_refs}
                shard_mapping[shard] = worker_ref
                self._replica_model_uid_to_worker_shards[replica_model_uid] = (
                    shard_mapping
                )

                ordered_refs = [
                    worker_ref
                    for _, worker_ref in sorted(
                        shard_mapping.items(), key=lambda item: item[0]
                    )
                ]
                self._replica_model_uid_to_worker[replica_model_uid] = tuple(
                    ordered_refs
                )

        for model_uid, replica_metadata in replica_groups.items():
            replica_indexes = sorted(replica_metadata)
            replica_info = self._model_uid_to_replica_info.get(model_uid)
            if replica_info is None:
                replica_info = ReplicaInfo(
                    replica=len(replica_indexes),
                    scheduler=itertools.cycle(replica_indexes),
                    active_replica_ids=list(replica_indexes),
                )
                self._model_uid_to_replica_info[model_uid] = replica_info
            else:
                replica_info.active_replica_ids = sorted(
                    set(replica_info.active_replica_ids) | set(replica_indexes)
                )
            if capabilities[model_uid] or replica_info.replica_capabilities:
                for idx in replica_indexes:
                    replica_info.replica_capabilities[idx] = capabilities[
                        model_uid
                    ].get(idx)
            if any(state["prefill_routing"] for state in replica_metadata.values()):
                replica_info.prefill_routing = True
            self._refresh_replica_scheduler(replica_info)

            for replica_idx in replica_indexes:
                n_worker = replica_metadata[replica_idx]["n_worker"]
                shard = replica_metadata[replica_idx]["shard"]
                if n_worker <= 1:
                    placement = replica_info.unconfirmed_xavier.get(replica_idx)
                    if placement and placement[0] == worker_ref.address:
                        del replica_info.unconfirmed_xavier[replica_idx]
                    replica_info.replica_to_worker_refs[replica_idx] = [worker_ref]
                    continue

                shard_mapping = self._replica_model_uid_to_worker_shards.get(
                    build_replica_model_uid(model_uid, replica_idx), {}
                )
                replica_info.replica_to_worker_refs[replica_idx] = [
                    ref
                    for _, ref in sorted(
                        shard_mapping.items(), key=lambda item: item[0]
                    )
                ]

    async def _rebuild_worker_status_guard_state(
        self,
        worker_address: str,
        replica_states: List[Dict[str, Any]],
        *,
        replica_count: Optional[int] = None,
        superseded: Collection[str] = (),
    ):
        if self._status_guard_ref is None or not replica_states:
            return

        grouped_states: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
        for replica_state in replica_states:
            n_worker = replica_state.get("n_worker", 1)
            if not isinstance(n_worker, int) or n_worker > 1:
                continue
            replica_model_uid = replica_state.get("replica_model_uid")
            if not isinstance(replica_model_uid, str):
                continue
            parsed = self._get_model_uid_and_replica_index(replica_model_uid)
            if parsed is None:
                continue
            model_uid, _ = parsed
            grouped_states[model_uid].append(replica_state)

        for model_uid, states in grouped_states.items():
            replica_indexes = []
            created_ts_candidates = []
            for state in states:
                parsed = self._get_model_uid_and_replica_index(
                    state.get("replica_model_uid", "")
                )
                if parsed is None:
                    continue
                replica_indexes.append(parsed[1])
                created_ts = state.get("instance_created_ts")
                if isinstance(created_ts, int):
                    created_ts_candidates.append(created_ts)

            replica_info = self._model_uid_to_replica_info.get(model_uid)
            inferred_replica_count = replica_count or (
                replica_info.replica
                if replica_info is not None
                else len(set(replica_indexes))
            )
            # Identity fields are None when no replica reported a usable value.
            # The worker fills gaps with defaults (None version, empty ability
            # list), so those are treated as "not reported" rather than as facts.
            model_name: Optional[str] = next(
                (
                    state.get("model_name")
                    for state in states
                    if isinstance(state.get("model_name"), str)
                    and state.get("model_name")
                ),
                None,
            )
            model_version: Optional[str] = next(
                (
                    state.get("model_version")
                    for state in states
                    if state.get("model_version") is not None
                ),
                None,
            )
            model_ability: Optional[List[str]] = None
            for state in states:
                candidate_ability = state.get("model_ability")
                if (
                    isinstance(candidate_ability, list)
                    and candidate_ability
                    and all(isinstance(item, str) for item in candidate_ability)
                ):
                    model_ability = candidate_ability
                    break
            n_worker = max(
                (
                    state.get("n_worker", 1)
                    for state in states
                    if isinstance(state.get("n_worker"), int)
                ),
                default=1,
            )
            if n_worker > 1:
                continue
            instance_created_ts = (
                min(created_ts_candidates)
                if created_ts_candidates
                else int(time.time())
            )

            if model_uid not in superseded and any(
                state.get("claimed") for state in states
            ):
                # Its record is hidden since the last replica was lost.
                with suppress(KeyError):
                    await self._status_guard_ref.update_instance_info(
                        model_uid, {"status": LaunchStatus.READY.name}
                    )
            existing_infos = await self._status_guard_ref.get_instance_info(
                model_uid=model_uid
            )
            if model_uid in superseded:
                continue
            if existing_infos:
                existing_info = existing_infos[0]
                updates: Dict[str, Any] = {
                    "replica": inferred_replica_count,
                    "status": LaunchStatus.READY.name,
                    "instance_created_ts": min(
                        existing_info.instance_created_ts, instance_created_ts
                    ),
                    "n_worker": max(existing_info.n_worker or 1, n_worker),
                }
                # Re-registration replays what the worker knows, which is a
                # subset of what the launch recorded. Merge instead of replace:
                # an identity field the worker did not report keeps its stored
                # value, so a transient reconnect cannot erase it.
                preserved_fields = []
                for field, reported in (
                    ("model_name", model_name),
                    ("model_version", model_version),
                    ("model_ability", model_ability),
                ):
                    if reported is not None:
                        updates[field] = reported
                    elif getattr(existing_info, field, None) not in (None, []):
                        preserved_fields.append(field)
                if preserved_fields:
                    logger.warning(
                        "Worker %s re-registered model %s without reporting %s; "
                        "keeping the stored value(s)",
                        worker_address,
                        model_uid,
                        ", ".join(preserved_fields),
                    )
                await self._status_guard_ref.update_instance_info(model_uid, updates)
            else:
                await self._status_guard_ref.set_instance_info(
                    model_uid,
                    InstanceInfo(
                        model_name=model_name or model_uid,
                        model_uid=model_uid,
                        model_version=model_version,
                        model_ability=model_ability or [],
                        replica=inferred_replica_count,
                        status=LaunchStatus.READY.name,
                        instance_created_ts=instance_created_ts,
                        n_worker=n_worker,
                    ),
                )

            for state in states:
                if model_uid in superseded:
                    break
                replica_model_uid = state.get("replica_model_uid")
                if not isinstance(replica_model_uid, str):
                    continue
                parsed = self._get_model_uid_and_replica_index(replica_model_uid)
                if parsed is None:
                    continue
                _, replica_id = parsed
                created_ts = state.get("created_ts")
                await self._status_guard_ref.update_replica_status(
                    model_uid,
                    replica_id,
                    {
                        "replica_model_uid": replica_model_uid,
                        "worker_address": worker_address,
                        "status": LaunchStatus.READY.name,
                        "created_ts": (
                            created_ts
                            if isinstance(created_ts, int)
                            else instance_created_ts
                        ),
                    },
                )

    async def __post_create__(self):
        from ..extensions import get_extensions
        from .observability_settings_store import ObservabilitySettingsStore

        self._observability_runtime = (
            ObservabilitySettingsStore._settings_from_environment(dict(os.environ))
        )

        get_extensions()
        self._actor_loop = asyncio.get_running_loop()
        self._uptime = time.time()
        from .. import constants as xinference_constants

        if xinference_constants.XINFERENCE_ENABLE_OTEL:
            try:
                from .otel import setup_otel

                setup_otel(instrument_app=False, register_worker_metrics=True)
            except Exception:
                logger.exception(
                    "Failed to initialise supervisor OpenTelemetry worker metrics. Continuing without supervisor OTEL metrics."
                )
        logger.info(f"Xinference supervisor {self.control_address} started")
        from ..extensions import (
            SupervisorControlAuthorityContext,
            resolve_supervisor_control_authority,
        )
        from .supervisor_control import SupervisorControl, SupervisorControlPort

        authority = resolve_supervisor_control_authority(
            SupervisorControlAuthorityContext(
                self.control_address, SupervisorControlPort(self)
            )
        )
        if authority is not None:
            self._controller_control = SupervisorControl(self, authority)
            self._control_fence = self._controller_control.fence
            self._standby = True
        try:
            self._initialize_worker_ownership()
        except BaseException:
            if self._controller_control is not None:
                try:
                    await self._controller_control.invoke("close")
                except Exception:
                    logger.error("Supervisor journal startup cleanup failed")
            raise

        from .cache_tracker import CacheTrackerActor
        from .event import EventCollectorActor
        from .progress_tracker import ProgressTrackerActor
        from .status_guard import StatusGuardActor

        async def support_actor(actor_class):
            if self._service_address is not None:
                return await xo.actor_ref(
                    address=self.control_address, uid=actor_class.default_uid()
                )
            return await xo.create_actor(
                actor_class, address=self.control_address, uid=actor_class.default_uid()
            )

        self._status_guard_ref = await support_actor(StatusGuardActor)
        self._cache_tracker_ref = await support_actor(CacheTrackerActor)
        self._progress_tracker = await support_actor(ProgressTrackerActor)
        self._event_collector_ref = await support_actor(EventCollectorActor)

        from ..model.audio import (
            CustomAudioModelFamilyV2,
            generate_audio_description,
            register_audio,
            unregister_audio,
        )
        from ..model.decision.custom import (
            CustomDecisionFamily,
            generate_decision_description,
            register_decision,
            unregister_decision,
        )
        from ..model.embedding import (
            CustomEmbeddingModelFamilyV2,
            generate_embedding_description,
            register_embedding,
            unregister_embedding,
        )
        from ..model.flexible import (
            FlexibleModelSpec,
            generate_flexible_model_description,
            register_flexible_model,
            unregister_flexible_model,
        )
        from ..model.image import (
            CustomImageModelFamilyV2,
            generate_image_description,
            register_image,
            unregister_image,
        )
        from ..model.llm import (
            CustomLLMFamilyV2,
            generate_llm_version_info,
            register_llm,
            unregister_llm,
        )
        from ..model.rerank import (
            CustomRerankModelFamilyV2,
            generate_rerank_description,
            register_rerank,
            unregister_rerank,
        )

        self._custom_register_type_to_cls: Dict[str, Tuple] = {  # type: ignore
            "decision": (
                CustomDecisionFamily,
                register_decision,
                unregister_decision,
                generate_decision_description,
            ),
            "LLM": (
                CustomLLMFamilyV2,
                register_llm,
                unregister_llm,
                generate_llm_version_info,
            ),
            "embedding": (
                CustomEmbeddingModelFamilyV2,
                register_embedding,
                unregister_embedding,
                generate_embedding_description,
            ),
            "rerank": (
                CustomRerankModelFamilyV2,
                register_rerank,
                unregister_rerank,
                generate_rerank_description,
            ),
            "image": (
                CustomImageModelFamilyV2,
                register_image,
                unregister_image,
                generate_image_description,
            ),
            "audio": (
                CustomAudioModelFamilyV2,
                register_audio,
                unregister_audio,
                generate_audio_description,
            ),
            "flexible": (
                FlexibleModelSpec,
                register_flexible_model,
                unregister_flexible_model,
                generate_flexible_model_description,
            ),
        }

        # Windows does not have signal handler
        if os.name != "nt":

            async def signal_handler():
                os._exit(0)

            loop = asyncio.get_running_loop()
            loop.add_signal_handler(
                signal.SIGTERM, lambda: asyncio.create_task(signal_handler())
            )

        from ..model.llm.xavier.block_tracker import BlockTracker
        from ..model.llm.xavier.collective_manager import CollectiveManager

        self._block_tracker_mapping: Dict[str, xo.ActorRefType[BlockTracker]] = {}  # type: ignore
        self._collective_manager_mapping: Dict[  # type: ignore
            str, xo.ActorRefType[CollectiveManager]
        ] = {}
        if not self._standby:
            await self.activate_supervisor()
        self._supervisor_prepared = True

    @property
    def control_address(self) -> str:
        return getattr(self, "_service_address", None) or self.address

    def controller_session_status(self):
        control = getattr(self, "_controller_control", None)
        if control is None:
            return {"configured": False}
        status = {"configured": True, **control.fence.status()}
        registration_timeout = control.worker_registration_timeout
        if registration_timeout > 60:
            status["worker_registration_timeout"] = registration_timeout
        return status

    async def supervisor_extension_operation(self, operation, payload):
        """Dispatch an optional provider operation without prescribing its workflow."""
        control = getattr(self, "_controller_control", None)
        if control is None:
            from .control_session import ControlSessionRejected

            raise ControlSessionRejected("authority_not_configured")
        return await control.operation(operation, payload)

    def supervisor_upgrade_info(self):
        from .. import __version__
        from .observability_settings_store import observability_runtime_state
        from .supervisor_upgrade import PROTOCOL_VERSION

        observability = observability_runtime_state(self._observability_runtime)
        if self._observability_snapshot_revision is not None:
            # The Host compares this with the saved snapshot it sent.
            observability["revision"] = self._observability_snapshot_revision
        return {
            "protocol": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "version": __version__,
            "ready": self._supervisor_prepared,
            "observability": observability,
        }

    async def pause_supervisor(self):
        return await self._upgrade_state.pause()

    def get_supervisor_snapshot(self):
        return self._upgrade_state.snapshot()

    async def restore_supervisor(self, snapshot):
        if not self._standby:
            raise RuntimeError("Only a standby Supervisor can restore state")
        await self._upgrade_state.restore(snapshot)

    def resume_supervisor(self):
        self._upgrade_state.resume()

    async def prepare_supervisor_activation(self):
        if self._supervisor_activation_prepared:
            return
        address = getattr(self, "_shared_worker_address", None) or self.control_address
        async with cache_operation_lock(address):
            await self._cache_tracker_ref.record_model_version(
                get_model_version_infos(), address
            )
        if getattr(self, "_supervisor_restored", False):
            self._upgrade_state.refresh_liveness()

        self._supervisor_activation_prepared = True

    async def activate_supervisor(self):
        control = getattr(self, "_controller_control", None)
        if control is not None and not control.ready:
            return  # Service process can start; management stays fenced.
        await self._activate_supervisor()

    async def _activate_supervisor(self):
        if getattr(self, "_supervisor_tasks_started", False):
            return
        await self.prepare_supervisor_activation()
        if self._standby and not self._supervisor_restored:
            self._download_task_store.mark_active_interrupted()
        if self._supervisor_restored:
            for address, worker in self._worker_address_to_worker.items():
                if not self._worker_metadata.get(address):
                    generation = self._start_worker_metadata_generation(address)
                    self._schedule_worker_metadata_retry(address, worker, generation)
        self._standby = False
        self._upgrade_state.maintenance.resume()
        self._supervisor_tasks_started = True
        if not XINFERENCE_DISABLE_HEALTH_CHECK:
            # Run _check_dead_nodes() in a dedicated thread.
            from ..isolation import Isolation

            self._isolation = Isolation(asyncio.new_event_loop(), threaded=True)
            self._isolation.start()
            asyncio.run_coroutine_threadsafe(
                self._check_dead_nodes(), loop=self._isolation.loop
            )
            if XINFERENCE_TOKEN_ROUTER_ENABLED:
                asyncio.run_coroutine_threadsafe(
                    self._monitor_token_router_nodes(), loop=self._isolation.loop
                )
        self._schedule_autostart()
        from .worker_state import WorkerJournalError

        try:
            self._relaunch_manager()
        except WorkerJournalError:
            logger.exception(
                "Worker relaunch journal is unavailable; relaunch API disabled"
            )

    def _schedule_autostart(self, delay: float = 0.0):
        control = getattr(self, "_controller_control", None)
        if control is not None and not control.ready:
            return
        actor_loop = getattr(self, "_actor_loop", None)
        if actor_loop is not None and actor_loop is not asyncio.get_running_loop():
            actor_loop.call_soon_threadsafe(self._schedule_autostart, delay)
            return
        state = getattr(self, "_upgrade_state", None)
        if getattr(self, "_standby", False) or (state and state.maintenance.paused):
            return
        if self._autostart_task is not None and not self._autostart_task.done():
            if delay <= 0:
                self._autostart_requested = True
                self._autostart_wakeup_event.set()
            return
        self._autostart_task = asyncio.create_task(
            self._run_autostart_with_retries(delay)
        )

    async def _run_in_executor(self, func, *args: Any):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, func, *args)

    async def _wait_for_autostart_wakeup(self, delay: float):
        try:
            await asyncio.wait_for(self._autostart_wakeup_event.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass
        finally:
            self._autostart_wakeup_event.clear()

    async def _run_autostart_with_retries(self, delay: float):
        try:
            next_delay: Optional[float] = max(delay, 0.0)
            while True:
                if next_delay:
                    await self._wait_for_autostart_wakeup(next_delay)
                try:
                    next_delay = await self._run_autostart_once()
                finally:
                    self._autostart_completed_uids = set()
                    self._autostart_retry_delays = []
                if self._autostart_requested:
                    self._autostart_requested = False
                    next_delay = 0.0
                if next_delay is None:
                    break
        finally:
            self._autostart_task = None

    async def _run_autostart_once(self) -> Optional[float]:
        async with self._autostart_lock:
            try:
                entries = await self._load_autostart_entries(for_launch=True)
            except Exception:
                logger.exception("Failed to load autostart entries.")
                return None

            entries = [entry for entry in entries if entry.get("enabled", True)]
            if not entries:
                return None
            semaphore = asyncio.Semaphore(1)
            retry_delays = self._autostart_retry_delays
            completed = self._autostart_completed_uids

            async def _run_entry(entry: Dict[str, Any]):
                async with semaphore:
                    retry_delay = await self._autostart_one_model(entry)
                    if retry_delay is not None:
                        retry_delays.append(retry_delay)
                    else:
                        completed.add(entry["launch"]["model_uid"])

            await asyncio.gather(
                *[
                    _run_entry(entry)
                    for entry in sorted(
                        entries,
                        key=lambda item: (
                            int(item.get("priority", 100)),
                            item["launch"]["model_uid"],
                        ),
                    )
                ]
            )
            return min(retry_delays) if retry_delays else None

    async def _load_autostart_entries(
        self,
        username: Optional[str] = None,
        *,
        for_launch: bool = False,
        include_suspended: bool = False,
    ) -> List[Dict[str, Any]]:
        from .assistant_settings import (
            assistant_default_reservations,
            assistant_preferences,
        )
        from .autostart import normalize_autostart_model_entry

        async with self._autostart_store_lock:
            raw_entries = await self._run_in_executor(
                self._launch_history_store.list_autostart, username
            )
            replacement = self._assistant_autostart_replacement if for_launch else None
            preferences = (
                assistant_preferences(Path(XINFERENCE_SYSTEM_SETTINGS_PATH))
                if for_launch
                else {}
            )
        suspended = (
            assistant_default_reservations(preferences)
            if preferences.get("reuse_model_uid")
            else ()
        )
        entries = []
        for raw_entry in raw_entries:
            try:
                entry = normalize_autostart_model_entry(raw_entry, allow_internal=True)
                setup_id = raw_entry.get("_assistant_setup_id")
                launch = entry["launch"]
                if (
                    setup_id is not None
                    and (launch["model_uid"], setup_id) in suspended
                ) or (
                    replacement is not None
                    and launch["model_uid"] == replacement[0]
                    and assistant_autostart_owner(launch, setup_id) == replacement[1]
                ):
                    if not include_suspended:
                        continue
                    entry["enabled"] = False
                if for_launch and setup_id is not None:
                    entry["_assistant_setup_id"] = setup_id
                entries.append(entry)
            except ValueError:
                logger.exception("Skip invalid autostart entry: %s", raw_entry)
        return entries

    async def _autostart_model_is_active(self, model_uid: str) -> bool:
        if model_uid in self._model_uid_to_replica_info:
            return True
        infos = await self._status_guard_ref.get_instance_info(model_uid=model_uid)
        active_statuses = {
            LaunchStatus.CREATING.name,
            LaunchStatus.UPDATING.name,
            LaunchStatus.TERMINATING.name,
            LaunchStatus.READY.name,
        }
        return any(info.status in active_statuses for info in infos)

    async def _discard_unpublished_status(self, model_uid: str) -> None:
        """Under the model lock, undo a failed publication unless superseded."""
        if model_uid not in self._unpublished_model_status:
            return
        replica_id = self._unpublished_model_status[model_uid]
        guard = self._status_guard_ref
        if guard is not None and model_uid not in self._initial_model_launches:
            if model_uid not in self._model_uid_to_replica_info:
                with suppress(KeyError):
                    await finish_before_cancelling(
                        guard.update_instance_info(
                            model_uid,
                            {
                                "status": LaunchStatus.TERMINATED.name,
                                "replica_statuses": [],
                            },
                        )
                    )
            elif (
                replica_id is not None
                and (model_uid, replica_id) not in self._replicas_loading
                and build_replica_model_uid(model_uid, replica_id)
                not in self._replica_model_uid_to_worker
            ):
                await _await_handoff_status_update(
                    guard.remove_replica_status(model_uid, replica_id)
                )
                await self._reconcile_affected_model_statuses({model_uid}, strict=True)
        del self._unpublished_model_status[model_uid]

    async def _status_publication_pending(self, model_uid: str) -> bool:
        # Actor cleanup still addresses the old deployment by UID.
        if (
            model_uid in getattr(self, "_retired_xavier_models", ())
            and self._get_model_replica_lock(model_uid).locked()
        ):
            return True
        if model_uid not in getattr(self, "_unpublished_model_status", ()):
            return False
        if any(uid == model_uid for uid, _ in self._publishing_replicas):
            return True
        lock = self._get_model_replica_lock(model_uid)
        if lock.locked():
            return True
        # The provider may never replay this graph again. A new claim can
        # retry a lost compensation without racing the original publisher.
        async with lock:
            try:
                if self._controller_control is not None:
                    await self._controller_control.check()
                await self._discard_unpublished_status(model_uid)
            except Exception:
                logger.warning(
                    "Status cleanup pending for %s", model_uid, exc_info=True
                )
                return True
        return False

    async def _get_autostart_model_status(self, model_uid: str) -> Optional[str]:
        if await SupervisorActor._status_publication_pending(self, model_uid):
            return LaunchStatus.UPDATING.name
        status_guard_ref = self._status_guard_ref
        if status_guard_ref is not None:
            infos = await status_guard_ref.get_instance_info(model_uid=model_uid)
            if model_uid in getattr(self, "_unpublished_model_status", ()):
                return LaunchStatus.UPDATING.name
            statuses = {info.status for info in infos}
            for status in (
                LaunchStatus.READY.name,
                LaunchStatus.CREATING.name,
                LaunchStatus.LOADING.name,
                LaunchStatus.UPDATING.name,
                LaunchStatus.TERMINATING.name,
            ):
                if status in statuses:
                    return status
        else:
            infos = []

        # Backward-compatible fallback for model mappings created before status
        # tracking was available. Do not override an explicit non-active status.
        if not infos and model_uid in self._model_uid_to_replica_info:
            return LaunchStatus.READY.name
        return None

    def _autostart_waiting_for_worker(self, launch: Dict[str, Any]) -> bool:
        registry = getattr(self, "_worker_ownership", None)
        if registry is not None and any(
            registry.protected(source)
            and launch["model_uid"] in state.get("models", [])
            for source, state in registry.pending.items()
        ):
            return True
        worker_ip = launch.get("worker_ip")
        if worker_ip is None or self.is_local_deployment():
            return False
        requested_ips = [item.strip() for item in str(worker_ip).split(",")]
        requested_ips = [item for item in requested_ips if item]
        if not requested_ips:
            return False
        # Accept both a bare host and a full worker address, the same as
        # _resolve_worker_addresses does for regular launches. Keep waiting
        # until every entry resolves, since the launch fails if one is missing.
        addresses = set(self._worker_address_to_worker)
        hosts = {SupervisorActor._get_worker_host(address) for address in addresses}
        return not all(item in addresses or item in hosts for item in requested_ips)

    async def _launch_autostart_model(self, launch: Dict[str, Any]) -> str:
        payload = dict(launch)
        payload.pop("wait_ready", None)
        peft_model_config = payload.pop("peft_model_config", None)
        if peft_model_config is not None:
            peft_model_config = PeftModelConfig.from_dict(peft_model_config)

        gpu_idx = payload.pop("gpu_idx", None)
        if isinstance(gpu_idx, int):
            gpu_idx = [gpu_idx]

        return await self._launch_builtin_model(
            model_uid=payload.pop("model_uid", None),
            model_name=payload.pop("model_name"),
            model_engine=payload.pop("model_engine", None),
            model_size_in_billions=payload.pop("model_size_in_billions", None),
            model_format=payload.pop("model_format", None),
            quantization=payload.pop("quantization", None),
            model_type=payload.pop("model_type", "LLM"),
            replica=payload.pop("replica", 1),
            n_gpu=payload.pop("n_gpu", "auto"),
            n_worker=payload.pop("n_worker", 1),
            request_limits=payload.pop("request_limits", None),
            wait_ready=True,
            peft_model_config=peft_model_config,
            worker_ip=payload.pop("worker_ip", None),
            gpu_idx=gpu_idx,
            download_hub=payload.pop("download_hub", None),
            model_path=payload.pop("model_path", None),
            enable_virtual_env=payload.pop("enable_virtual_env", None),
            virtual_env_packages=payload.pop("virtual_env_packages", None),
            virtual_env_find_links=payload.pop("virtual_env_find_links", None),
            virtual_env_index_url=payload.pop("virtual_env_index_url", None),
            virtual_env_extra_index_urls=payload.pop(
                "virtual_env_extra_index_urls", None
            ),
            envs=payload.pop("envs", None),
            **payload,
        )

    async def _autostart_one_model(self, entry: Dict[str, Any]) -> Optional[float]:
        launch = entry["launch"]
        model_uid = launch["model_uid"]
        state = self._autostart_model_states.setdefault(model_uid, {"attempts": 0})
        retry_interval = float(entry.get("retry_interval_seconds", 30))

        if await SupervisorHandoffMixin._wait_for_worker_handoffs(self, model_uid):
            state.update(
                status="waiting_worker",
                message="Waiting for worker handoff.",
            )
            return retry_interval

        model_status = (
            await self._get_autostart_model_status(model_uid)
            if self._worker_address_to_worker
            else None
        )
        if model_status == LaunchStatus.READY.name:
            state.update(
                {
                    "status": "active",
                    "attempts": 0,
                    "message": "Model is already active.",
                    "last_error": None,
                }
            )
            return None
        if model_status is not None:
            # CREATING/LOADING/UPDATING/TERMINATING suppress duplicate launches
            # but do not prove a successful recovery. Preserve the retry budget
            # and revisit the entry after the normal retry interval.
            state.update(
                {
                    "status": "waiting_model",
                    "message": f"Model is {model_status.lower()}.",
                }
            )
            return retry_interval

        if not self._worker_address_to_worker:
            state.update(
                status="waiting_worker",
                message="Waiting for worker registration.",
            )
            return None

        if self._autostart_waiting_for_worker(launch):
            state.update(
                {
                    "status": "waiting_worker",
                    "message": "Waiting for configured worker_ip.",
                }
            )
            return None

        try:
            SupervisorActor._check_manual_drain_released(self, model_uid)
            SupervisorActor._check_model_not_recovering(self, model_uid)
        except ValueError as error:
            # Wait without spending the retry budget; the drain's cleanup
            # schedules Autostart again once it finishes.
            state.update({"status": "waiting_model", "message": str(error)})
            return retry_interval

        max_retries = int(entry.get("max_retries", 3))
        attempts = int(state.get("attempts", 0))
        if attempts >= max_retries:
            state.update(
                {
                    "status": "error",
                    "message": "Autostart retry limit reached.",
                }
            )
            return None

        last_attempt_ts = state.get("last_attempt_ts")
        now = time.time()
        if isinstance(last_attempt_ts, (int, float)):
            remaining = retry_interval - (now - last_attempt_ts)
            if remaining > 0:
                return remaining

        state.update(
            {
                "status": "launching",
                "attempts": attempts + 1,
                "last_attempt_ts": int(now),
                "message": "Launching from autostart history.",
            }
        )
        try:
            setup_id = entry.get("_assistant_setup_id")
            if setup_id is not None:
                launch = {**launch, "_assistant_setup_id": setup_id}
            launched_uid = await self._launch_autostart_model(launch)
            state.update(
                {
                    "status": "active",
                    "attempts": 0,
                    "model_uid": launched_uid,
                    "last_started_ts": int(time.time()),
                    "last_error": None,
                    "message": "Model is ready.",
                }
            )
            logger.info("Autostart launched model: %s", launched_uid)
            return None
        except Exception as e:
            state.update(
                {
                    "status": "error",
                    "last_error": str(e),
                    "message": "Launch failed.",
                }
            )
            logger.error(
                "Autostart failed for model %s: %s", model_uid, e, exc_info=True
            )
            if state["attempts"] < max_retries:
                return retry_interval
            return None

    async def _build_autostart_response(
        self, entries: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        from .autostart import redact_autostart_model_entries

        models = redact_autostart_model_entries(entries)
        for entry in models:
            launch = entry.get("launch", {})
            model_uid = launch.get("model_uid")
            if not model_uid:
                continue
            state = dict(self._autostart_model_states.get(model_uid, {}))
            unpublished = getattr(self, "_unpublished_model_status", ())
            staged = model_uid in unpublished
            infos = await self._status_guard_ref.get_instance_info(model_uid=model_uid)
            if staged or model_uid in unpublished:
                state.update(
                    status="waiting_model", instance_status=LaunchStatus.UPDATING.name
                )
            elif infos:
                state["instance_status"] = infos[0].status
            entry["state"] = state
        return {"models": models}

    async def get_autostart_config(
        self, username: Optional[str] = None
    ) -> Dict[str, Any]:
        entries = await self._load_autostart_entries(username)
        return await self._build_autostart_response(entries)

    async def get_autostart_model_summary(self) -> Dict[str, Any]:
        models = []
        for entry in await self._load_autostart_entries():
            launch = entry.get("launch", {})
            model_uid = launch.get("model_uid")
            if not model_uid:
                continue
            models.append(
                {
                    "enabled": entry.get("enabled", True),
                    "model_uid": model_uid,
                }
            )
        return {"models": models}

    async def get_assistant_model_settings(self, model_uid: str) -> Dict[str, Any]:
        entry = next(
            (
                entry
                for entry in await self._load_autostart_entries(
                    for_launch=True, include_suspended=True
                )
                if entry["launch"]["model_uid"] == model_uid
            ),
            None,
        )
        if entry is None:
            return {"status": "unmanaged"}
        launch = entry["launch"]
        instance_status = await self._get_autostart_model_status(model_uid)
        state = self._autostart_model_states.get(model_uid, {})
        phase = state.get("status")
        task = self._autostart_task
        checked = model_uid in self._autostart_completed_uids
        pending = (
            task is not None
            and not task.done()
            and (
                self._autostart_requested
                or bool(self._autostart_retry_delays)
                or not checked
            )
        )
        operation = self._initial_model_launches.get(model_uid)
        if phase == "launching" and pending and entry["enabled"]:
            status = "starting"
        elif instance_status == LaunchStatus.READY.name:
            status = "ready"
        elif instance_status is not None or (
            model_uid in self._model_uid_to_replica_info
            and not (operation and operation.cleanup_pending)
        ):
            # An ERROR route can belong to worker recovery or to failed launch cleanup.
            status = "starting"
        elif not entry["enabled"]:
            status = "unavailable"
        elif phase == "error" and (
            not pending or state["attempts"] >= entry["max_retries"]
        ):
            status = "error"
        elif pending or phase == "waiting_worker":
            status = "starting"
        else:
            status = "unavailable"
        detail = state.get("last_error") or state.get("message")
        if status == "unavailable" or (status == "starting" and phase == "active"):
            detail = None
        return {
            "model_name": launch["model_name"],
            "size": launch.get("model_size_in_billions"),
            "context_window": launch.get("n_ctx"),
            "status": status,
            "detail": detail,
        }

    async def list_assistant_reusable_models(
        self, dedicated_uid: str
    ) -> Dict[str, Dict]:
        candidates = {
            uid: model
            for uid, model in (await self.list_models()).items()
            if uid != dedicated_uid
            and model.get("model_type") == "LLM"
            and {"chat", "tools"}.issubset(model.get("model_ability") or [])
        }
        statuses = await asyncio.gather(
            *(self._get_autostart_model_status(uid) for uid in candidates)
        )
        return {
            uid: {
                "model_name": candidates[uid].get("model_name", uid),
                "model_uid": uid,
            }
            for uid, status in zip(candidates, statuses)
            if status == LaunchStatus.READY.name
        }

    async def can_launch_model_uid(self, model_uid: str) -> bool:
        """Check if a fresh launch can claim the UID without recovering old routes."""
        if await SupervisorActor._status_publication_pending(self, model_uid):
            return False
        infos = await self._status_guard_ref.get_instance_info(model_uid=model_uid)
        lock = self._model_replica_locks.get(model_uid)
        drain = self._manual_replica_drains.get(model_uid)
        return (
            model_uid not in self._model_uid_to_replica_info
            and model_uid not in self._initial_model_launches
            and (lock is None or not lock.locked())
            and (drain is None or not drain.reserves_uid)
            and all(info.status == LaunchStatus.ERROR.name for info in infos)
        )

    async def reconcile_assistant_default(
        self, model_uid: str, reuse_uid: Optional[str], setup_id: Optional[str]
    ) -> None:
        from .assistant_settings import (
            assistant_default_reservations,
            assistant_preferences,
            update_assistant_preferences,
        )
        from .autostart import DEFAULT_MAX_RETRIES

        path = Path(XINFERENCE_SYSTEM_SETTINGS_PATH)
        async with self._autostart_lock:
            async with self._autostart_store_lock:
                preferences = assistant_preferences(path)
                current, pending = assistant_default_reservations(preferences)
                if pending[1] is not None or (
                    current[1] is not None and current != (model_uid, setup_id)
                ):
                    raise ValueError(
                        "Assistant setup changed. Refresh its settings and try again."
                    )
                rearm_default = False
                if reuse_uid is None and setup_id is not None:
                    state = self._autostart_model_states.get(model_uid, {})
                    attempts = state.get("attempts", 0)
                    if attempts:
                        entries = await self._run_in_executor(
                            self._launch_history_store.list_autostart, None
                        )
                        # An ordinary autostart entry may have taken over this UID.
                        rearm_default = any(
                            entry.get("_assistant_setup_id") == setup_id
                            and entry["launch"]["model_uid"] == model_uid
                            and attempts
                            >= entry.get("max_retries", DEFAULT_MAX_RETRIES)
                            for entry in entries
                        )
                await asyncio.to_thread(
                    update_assistant_preferences,
                    path,
                    dedicated_model_uid=model_uid,
                    dedicated_setup_id=setup_id,
                    pending_dedicated_model_uid=None,
                    pending_dedicated_setup_id=None,
                    reuse_model_uid=reuse_uid,
                )
                if rearm_default:
                    self._autostart_model_states.pop(model_uid, None)
            if (
                reuse_uid
                and setup_id
                and await self.terminate_model(model_uid, assistant_setup_id=setup_id)
            ):
                self._autostart_model_states.pop(model_uid, None)
        self._schedule_autostart()

    async def upsert_autostart_model(
        self, entry: Dict[str, Any], username: str = ""
    ) -> Dict[str, Any]:
        from .assistant_settings import (
            assistant_default_reservations,
            assistant_preferences,
            update_assistant_preferences,
        )
        from .autostart import normalize_autostart_model_entry, normalize_launch_payload
        from .launch_history_store import AssistantAutostartConflict

        normalized_entry = normalize_autostart_model_entry(entry)
        model_uid = normalized_entry["launch"]["model_uid"]
        setup_id = entry.get("_assistant_setup_id")
        async with self._autostart_store_lock:
            if setup_id is None:
                await self._run_in_executor(
                    self._launch_history_store.upsert_autostart,
                    normalized_entry,
                    username,
                )
            else:
                if (
                    not isinstance(setup_id, str)
                    or not re.fullmatch(r"[a-f0-9]{32}", setup_id)
                    or not normalized_entry["enabled"]
                ):
                    raise ValueError("Invalid assistant autostart reservation.")
                claim = getattr(
                    self._launch_history_store, "claim_assistant_autostart", None
                )
                if claim is None:
                    raise ValueError(
                        "This launch history store does not support assistant autostart reservation."
                    )
                previous_launch = entry.get("_assistant_previous_launch")
                previous_setup_id = entry.get("_assistant_previous_setup_id")
                previous_uid = model_uid
                if previous_launch is not None:
                    previous_launch = normalize_launch_payload(previous_launch)
                    previous_uid = previous_launch["model_uid"]
                    if previous_uid != model_uid:
                        # The prior reservation identifies the source of a
                        # pause, not an entry this claim may replace.
                        previous_launch = None
                path = Path(XINFERENCE_SYSTEM_SETTINGS_PATH)
                preferences = assistant_preferences(path)
                current, pending = assistant_default_reservations(preferences)
                source = (previous_uid, previous_setup_id)
                target = (model_uid, setup_id)
                reused_uid = preferences.get("reuse_model_uid")
                keep_paused = entry.get("_assistant_keep_paused")
                paused = bool(reused_uid and current in (source, target))
                if keep_paused is not None and keep_paused is not paused:
                    raise AssistantAutostartConflict(
                        "The assistant selection changed during setup. Run setup again."
                    )
                advance_reservation = (
                    previous_setup_id is not None
                    and source != target
                    and current != target
                    and (not reused_uid or paused)
                )
                if advance_reservation:
                    if model_uid == reused_uid or (
                        pending[1] is not None and pending != target
                    ):
                        raise AssistantAutostartConflict(
                            "The assistant model conflicts with the current selection or pending setup."
                        )
                    # Fence settings changes even if the registry commit
                    # succeeds before the preference update or HTTP response.
                    await asyncio.to_thread(
                        update_assistant_preferences,
                        path,
                        pending_dedicated_model_uid=model_uid,
                        pending_dedicated_setup_id=setup_id,
                    )
                try:
                    await self._run_in_executor(
                        claim,
                        normalized_entry,
                        username,
                        setup_id,
                        await self._autostart_model_is_active(model_uid),
                        previous_launch,
                        previous_setup_id,
                    )
                except AssistantAutostartConflict:
                    if advance_reservation:
                        await asyncio.to_thread(
                            update_assistant_preferences,
                            path,
                            pending_dedicated_model_uid=None,
                            pending_dedicated_setup_id=None,
                        )
                    raise
                # When reusing a model, a UID change keeps both reservations
                # paused until the provisioning client releases the old one.
                if advance_reservation and (not paused or previous_uid == model_uid):
                    await asyncio.to_thread(
                        update_assistant_preferences,
                        path,
                        dedicated_model_uid=model_uid,
                        dedicated_setup_id=setup_id,
                        pending_dedicated_model_uid=None,
                        pending_dedicated_setup_id=None,
                    )
            hold = self._assistant_autostart_replacement
            if hold is not None and hold[0] == model_uid:
                self._assistant_autostart_replacement = None
            self._autostart_model_states.pop(model_uid, None)
        self._schedule_autostart()
        return await self.get_autostart_config(username)

    async def remove_autostart_model(
        self, model_uid: str, *, assistant_owner: Optional[str] = None
    ) -> Dict[str, Any]:
        from .assistant_settings import (
            assistant_default_reservations,
            assistant_preferences,
            update_assistant_preferences,
        )

        # Look up the stored UID verbatim so legacy entries can be removed.
        if not isinstance(model_uid, str) or not model_uid.strip():
            raise ValueError("The model UID must be a non-empty string.")

        async with self._autostart_store_lock:
            if assistant_owner is None:
                removed = await self._run_in_executor(
                    self._launch_history_store.remove_autostart, model_uid
                )
            else:
                release = getattr(
                    self._launch_history_store, "release_assistant_autostart", None
                )
                if release is None:
                    raise ValueError(
                        "This launch history store does not support assistant autostart release."
                    )
                path = Path(XINFERENCE_SYSTEM_SETTINGS_PATH)
                preferences = assistant_preferences(path)
                current, pending = assistant_default_reservations(preferences)
                transfer_pause = (
                    preferences.get("reuse_model_uid")
                    and current[0] == model_uid
                    and current[1] is not None
                    and assistant_owner == f"setup:{current[1]}"
                    and pending[0] != model_uid
                    and pending[1] is not None
                )
                if transfer_pause:
                    entries = await self._run_in_executor(
                        self._launch_history_store.list_autostart, None
                    )
                    if not any(
                        (entry["launch"]["model_uid"], entry.get("_assistant_setup_id"))
                        == pending
                        for entry in entries
                    ):
                        raise ValueError(
                            "The replacement assistant reservation changed."
                        )
                removed = await self._run_in_executor(
                    release, model_uid, assistant_owner
                )
                if transfer_pause:
                    await asyncio.to_thread(
                        update_assistant_preferences,
                        path,
                        dedicated_model_uid=pending[0],
                        dedicated_setup_id=pending[1],
                        pending_dedicated_model_uid=None,
                        pending_dedicated_setup_id=None,
                    )
            hold = self._assistant_autostart_replacement
            released_hold = (
                hold is not None
                and hold[0] == model_uid
                and (assistant_owner is None or hold[1] == assistant_owner)
            )
            if released_hold:
                self._assistant_autostart_replacement = None
            if assistant_owner is None or removed:
                self._autostart_model_states.pop(model_uid, None)
        if released_hold and assistant_owner is not None:
            self._schedule_autostart()
        return await self.get_autostart_model_summary()

    def _iter_worker_devices(
        self,
    ) -> Iterator[Tuple[str, Dict[str, Union[ResourceStatus, GPUStatus]], int]]:
        # Registration is independent of heartbeats. With health checks disabled
        # a registered worker may never send a resource report.
        for address in self._worker_address_to_worker:
            report = self._worker_status.get(address)
            status = report.status if report is not None else {}
            if status:
                count = sum(isinstance(v, GPUStatus) for v in status.values())
            else:
                resources = self._extension_worker_resources.get(address, {})
                count = len(resources.get("gpu_devices") or [])
            yield address, status, count

    @typing.no_type_check
    async def get_cluster_device_info(
        self, detailed: bool = False, include_routers: bool = False
    ) -> List:
        import psutil

        supervisor_device_info = {
            "ip_address": self.control_address,
            "gpu_count": 0,
            "gpu_vram_total": 0,
        }
        if detailed:
            supervisor_device_info["gpu_vram_total"] = 0
            supervisor_device_info["gpu_vram_available"] = 0
            supervisor_device_info["gpu_utilization"] = None
            supervisor_device_info["cpu_available"] = psutil.cpu_count() * (
                1 - psutil.cpu_percent() / 100.0
            )
            supervisor_device_info["cpu_count"] = psutil.cpu_count()
            mem_info = psutil.virtual_memory()
            supervisor_device_info["mem_used"] = mem_info.used
            supervisor_device_info["mem_available"] = mem_info.available
            supervisor_device_info["mem_total"] = mem_info.total
        res = [{"node_type": "Supervisor", **supervisor_device_info}]
        for worker_addr, status, gpu_count in self._iter_worker_devices():
            gpus = {
                index: value
                for index, value in status.items()
                if isinstance(value, GPUStatus)
            }
            vram_total = sum(gpu.mem_total for gpu in gpus.values())
            total = (
                vram_total if vram_total == 0 else f"{int(vram_total / 1024 / 1024)}MiB"
            )
            info = {
                "node_type": "Worker",
                "ip_address": worker_addr,
                "gpu_count": gpu_count,
                "gpu_vram_total": total,
            }
            if detailed:
                cpu_raw = status.get("cpu")
                if isinstance(cpu_raw, ResourceStatus):
                    info["cpu_available"] = cpu_raw.total * (1 - cpu_raw.usage)
                    info["cpu_count"] = cpu_raw.total
                    info["mem_used"] = cpu_raw.memory_used
                    info["mem_available"] = cpu_raw.memory_available
                    info["mem_total"] = cpu_raw.memory_total
                else:
                    if cpu_raw is not None:
                        logger.warning(
                            "Worker %s status['cpu'] has unexpected type %s; "
                            "omitting cpu/mem fields in cluster device info",
                            worker_addr,
                            type(cpu_raw).__name__,
                        )
                    else:
                        logger.debug(
                            "Worker %s status missing 'cpu' key; "
                            "omitting cpu/mem fields in cluster device info",
                            worker_addr,
                        )
                    info["cpu_available"] = None
                    info["cpu_count"] = None
                    info["mem_used"] = None
                    info["mem_available"] = None
                    info["mem_total"] = None
                info["gpus"] = [
                    {
                        "index": str(index),
                        "name": gpu.name,
                        "utilization": gpu.gpu_util,
                        "memory_used": gpu.mem_used_bytes,
                        "memory_total": gpu.mem_total_bytes,
                        "memory_available": gpu.mem_free_bytes,
                    }
                    for index, gpu in gpus.items()
                ]
                info["gpu_vram_total"] = vram_total
                info["gpu_utilization"] = (
                    sum(gpu.gpu_util for gpu in gpus.values()) / len(gpus)
                    if gpus
                    else None
                )
                info["gpu_vram_available"] = sum(gpu.mem_free for gpu in gpus.values())
                info["software_version"] = (
                    self._worker_metadata.get(worker_addr) or {}
                ).get("software_version")
            res.append(info)
        if include_routers and XINFERENCE_TOKEN_ROUTER_ENABLED:
            res.extend(self._list_token_router_cluster_info(detailed=detailed))
        return res

    def _list_token_router_cluster_info(
        self, *, detailed: bool = False
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for node in self._token_router_orchestration.list_nodes(include_offline=True):
            # Cluster Information is a current IAAS host view.  Suspected and
            # offline Agent records remain available from the Token Router
            # management API, but their last resource sample must not be shown
            # as current cluster capacity.
            if node.get("connectivity_status") != "online":
                continue

            info: Dict[str, Any] = {
                "node_type": "Router",
                "node_id": node.get("node_id"),
                "ip_address": node.get("advertise_host") or node.get("node_id") or "",
                "gpu_count": 0,
                "gpu_vram_total": 0,
                "online": True,
                "connectivity_status": "online",
                "software_version": node.get("software_version") or "",
                "software_revision": node.get("software_revision"),
            }
            if detailed:
                resources = node.get("resources")
                resources = resources if isinstance(resources, dict) else {}
                cpu = resources.get("cpu")
                cpu = cpu if isinstance(cpu, dict) else {}
                memory = resources.get("memory")
                memory = memory if isinstance(memory, dict) else {}

                cpu_usage = cpu.get("usage")
                cpu_total = cpu.get("total")
                if isinstance(cpu_usage, (int, float)) and isinstance(
                    cpu_total, (int, float)
                ):
                    cpu_available: Optional[float] = max(
                        0.0, float(cpu_total) * (1.0 - float(cpu_usage))
                    )
                else:
                    cpu_available = None

                info.update(
                    {
                        "cpu_available": cpu_available,
                        "cpu_count": (
                            float(cpu_total)
                            if isinstance(cpu_total, (int, float))
                            else None
                        ),
                        "mem_used": (
                            memory.get("used")
                            if isinstance(memory.get("used"), (int, float))
                            else None
                        ),
                        "mem_available": (
                            memory.get("available")
                            if isinstance(memory.get("available"), (int, float))
                            else None
                        ),
                        "mem_total": (
                            memory.get("total")
                            if isinstance(memory.get("total"), (int, float))
                            else None
                        ),
                    }
                )
            records.append(info)
        return records

    @staticmethod
    async def get_builtin_prompts() -> Dict[str, Any]:
        from ..model.llm.llm_family import BUILTIN_LLM_PROMPT_STYLE

        return {k: v for k, v in BUILTIN_LLM_PROMPT_STYLE.items()}

    @staticmethod
    async def get_builtin_families() -> Dict[str, List[str]]:
        from ..model.llm.llm_family import (
            BUILTIN_LLM_FAMILIES,
            BUILTIN_LLM_MODEL_CHAT_FAMILIES,
            BUILTIN_LLM_MODEL_GENERATE_FAMILIES,
            BUILTIN_LLM_MODEL_TOOL_CALL_FAMILIES,
        )

        to_filter_abilities = [
            "vision",
            "reasoning",
            "audio",
            "omni",
            "hybrid",
            "full_duplex",
        ]
        ability_to_names: Dict[str, List[str]] = {
            ability: [] for ability in to_filter_abilities
        }
        for family in BUILTIN_LLM_FAMILIES:
            for ability in to_filter_abilities:
                if ability in family.model_ability:
                    ability_to_names[ability].append(family.model_name)

        return {
            "chat": list(BUILTIN_LLM_MODEL_CHAT_FAMILIES),
            "generate": list(BUILTIN_LLM_MODEL_GENERATE_FAMILIES),
            "tools": list(BUILTIN_LLM_MODEL_TOOL_CALL_FAMILIES),
            **ability_to_names,
        }

    async def get_devices_count(self) -> int:
        from ..device_utils import gpu_count

        if self._has_inprocess_worker() or not self._worker_address_to_worker:
            return gpu_count()
        # The launch form needs the maximum per worker, not the cluster total.
        return max(count for _, _, count in self._iter_worker_devices())

    async def _choose_worker(
        self,
        available_workers: Optional[List[str]] = None,
        *,
        require_resource_admission: bool = False,
    ) -> xo.ActorRefType["WorkerActor"]:
        from ..extensions import get_extensions

        # TODO: better allocation strategy.
        min_running_model_count = None
        target_worker = None

        for worker_addr, worker in self._worker_address_to_worker.items():
            if available_workers and worker_addr not in available_workers:
                continue
            if require_resource_admission and get_extensions():
                try:
                    self.get_worker_resource_policy(worker_addr)
                except Exception as error:
                    logger.warning(
                        "Worker %s rejected during launch placement: %s",
                        worker_addr,
                        error,
                    )
                    continue
            running_model_count = await worker.get_model_count()
            if (
                min_running_model_count is None
                or running_model_count < min_running_model_count
            ):
                min_running_model_count = running_model_count
                target_worker = worker

        if target_worker:
            return target_worker

        raise RuntimeError("No available worker found")

    @log_sync(logger=logger)
    def get_status(self) -> Dict:
        return {
            "uptime": int(time.time() - self._uptime),
            "workers": self._worker_status,
        }

    async def get_cluster_metrics_data(self) -> Dict:
        """Return all data needed to refresh Supervisor-side Prometheus gauges."""
        self._expire_worker_model_gpu_memory()
        workers: Dict[str, Any] = {}
        for addr, ws in self._worker_status.items():
            workers[addr] = ws.status

        # Model lifecycle statuses (CREATING/READY/ERROR)
        instance_infos: list = []
        try:
            from .status_guard import StatusGuardActor

            status_guard_ref = await xo.actor_ref(
                address=self.control_address, uid=StatusGuardActor.default_uid()
            )
            infos = await SupervisorActor._published_instances(self, status_guard_ref)
            instance_infos = [
                {
                    "model_uid": i.model_uid,
                    "model_name": i.model_name,
                    "status": i.status,
                }
                for i in infos
            ]
        except Exception:
            logger.warning("Failed to get instance info for metrics", exc_info=True)

        # Model replica distribution across workers
        model_replica_distribution: Dict[str, Dict[str, Any]] = {}
        for model_uid, replica_info in self._model_uid_to_replica_info.items():
            worker_replica_count: Dict[str, int] = defaultdict(int)
            replica_gpu_details: list = []
            for _rep_idx, ref_list in replica_info.replica_to_worker_refs.items():
                replica_uid = build_replica_model_uid(model_uid, _rep_idx)
                gpu_indices = self._replica_gpu_cache.get(replica_uid, [])
                for ref in ref_list:
                    worker_replica_count[ref.address] += 1
                    replica_gpu_details.append(
                        (str(_rep_idx), ref.address, gpu_indices)
                    )
            model_replica_distribution[model_uid] = {
                "replica_total": replica_info.replica,
                "worker_distribution": dict(worker_replica_count),
                "replica_gpu_details": replica_gpu_details,
            }
            if len(getattr(replica_info, "active_replica_ids", ())) == 2:
                model_replica_distribution[model_uid]["xl_prefill_events"] = dict(
                    getattr(replica_info, "large_prefill_events", {})
                )

        token_router_agents: List[Dict[str, Any]] = []
        token_router_assignments: List[Dict[str, Any]] = []
        tokenizer_asset_bindings: List[Dict[str, Any]] = []
        token_router_runtimes: List[Dict[str, Any]] = []
        token_router_summaries: List[Dict[str, Any]] = []
        try:
            token_router_agents = self._token_router_orchestration.list_nodes(
                include_offline=True
            )
            token_router_assignments = (
                self._token_router_orchestration.list_assignments()
            )
            tokenizer_asset_bindings = (
                self._token_router_orchestration.list_tokenizer_asset_bindings()
            )
            assignments_by_id = {
                str(item.get("assignment_id") or ""): item
                for item in token_router_assignments
            }
            configs = self._token_router_store.list()
            configs_by_uid = {str(item["router_uid"]): item for item in configs}
            all_runtimes = self._token_router_registry.list()
            health_by_uid: Dict[str, Tuple[Set[str], Set[str]]] = {}
            for config in configs:
                _, effective, controllable = self._token_router_runtime_health(config)
                health_by_uid[str(config["router_uid"])] = (
                    {str(item["instance_id"]) for item in effective},
                    {str(item["instance_id"]) for item in controllable},
                )

            for runtime in all_runtimes:
                item = dict(runtime)
                router_uid = str(item.get("router_uid") or "")
                config = configs_by_uid.get(router_uid, {})
                assignment = assignments_by_id.get(
                    str(item.get("assignment_id") or ""), {}
                )
                effective_ids, controllable_ids = health_by_uid.get(
                    router_uid, (set(), set())
                )
                instance_id = str(item.get("instance_id") or "")
                try:
                    current = self._token_router_orchestration.runtime_is_current(item)
                except (KeyError, TypeError, ValueError):
                    current = False
                expected_revision = int(config.get("revision") or 0)
                acked_revision = int(item.get("acked_revision") or 0)
                item.update(
                    {
                        "replica_index": assignment.get(
                            "replica_index", item.get("replica_index", "")
                        ),
                        "effective_ready": instance_id in effective_ids,
                        "controllable": instance_id in controllable_ids,
                        "current": current,
                        "expected_revision": expected_revision,
                        "config_synced": (
                            current
                            and item.get("online")
                            and str(item.get("status") or "") == "ready"
                            and not item.get("config_error")
                            and acked_revision == expected_revision
                        ),
                    }
                )
                token_router_runtimes.append(item)

            for binding in tokenizer_asset_bindings:
                desired_revision = str(binding.get("desired_revision") or "")
                desired_fingerprint = str(binding.get("desired_fingerprint") or "")
                observed_revision = str(binding.get("observed_revision") or "")
                observed_fingerprint = str(binding.get("observed_fingerprint") or "")
                binding["synced"] = (
                    desired_revision == observed_revision
                    and desired_fingerprint == observed_fingerprint
                )
                binding["ready"] = (
                    binding.get("desired_state") == "present"
                    and binding.get("observed_state") == "ready"
                    and binding["synced"]
                )

            runtimes_by_uid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for runtime in token_router_runtimes:
                runtimes_by_uid[str(runtime.get("router_uid") or "")].append(runtime)
            for config in configs:
                router_uid = str(config["router_uid"])
                status_item = self._with_token_router_status(config)
                deployment = status_item["deployment"]
                runtimes = runtimes_by_uid.get(router_uid, [])
                token_router_summaries.append(
                    {
                        "router_uid": router_uid,
                        "desired_replicas": int(
                            deployment.get("desired_replicas") or 0
                        ),
                        "effective_ready_replicas": int(
                            deployment.get("effective_ready_runtimes") or 0
                        ),
                        "controllable_ready_replicas": int(
                            deployment.get("controllable_ready_runtimes") or 0
                        ),
                        "status": status_item["status"],
                        "expected_revision": int(config.get("revision") or 0),
                        "config_synced_replicas": sum(
                            bool(item.get("config_synced")) for item in runtimes
                        ),
                    }
                )
        except Exception:
            logger.warning(
                "Failed to build Token Router metrics snapshot", exc_info=True
            )

        return {
            "uptime": int(time.time() - self._uptime) if self._uptime else 0,
            "worker_count": len(self._worker_address_to_worker),
            "workers": workers,
            "instance_infos": instance_infos,
            "model_replica_distribution": model_replica_distribution,
            "model_gpu_memory": dict(self._worker_model_gpu_memory),
            "unexpected_down_replicas": [
                {
                    "model_uid": base_uid,
                    "replica_index": replica_idx,
                    "model_name": model_name,
                }
                for (base_uid, replica_idx), model_name in (
                    self._unexpected_down_replicas.items()
                )
            ],
            "token_router_agents": token_router_agents,
            "token_router_assignments": token_router_assignments,
            "token_router_runtimes": token_router_runtimes,
            "tokenizer_asset_bindings": tokenizer_asset_bindings,
            "token_router_summaries": token_router_summaries,
        }

    def _get_spec_dicts(
        self, model_family: Any, cache_manager_cls: Type
    ) -> Tuple[List[dict], List[str]]:
        specs = []
        download_hubs: Dict[str, None] = dict()
        for spec in model_family.model_specs:
            model_hub = spec.model_hub
            if model_hub not in download_hubs:
                download_hubs[model_hub] = None
            if (
                model_hub != "huggingface"
                and getattr(spec, "model_format", None) != "strata"
            ):
                # Hugging Face describes downloadable specs. Strata profiles are local.
                continue
            model_family.model_specs = [spec]
            cache_manager = cache_manager_cls(model_family)
            spec_dict = {
                **spec.dict(),
                "cache_status": cache_manager.get_cache_status(),
            }
            if getattr(spec, "draft_model_id", None) or getattr(
                spec, "draft_model_file_name_template", None
            ):
                # see WorkerActor._get_spec_dicts_with_cache_status
                try:
                    spec_dict["draft_cache_status"] = [
                        cache_manager_cls(
                            model_family, use_draft_model=True, draft_quantization=quant
                        ).get_cache_status()
                        for quant in (
                            getattr(spec, "draft_quantizations", None) or [None]
                        )
                    ]
                except ValueError as e:
                    # what the cache manager raises for a drafter shape that does
                    # not add up; anything else is a bug worth surfacing
                    logger.warning(
                        "Ignoring the drafter of %s (%s): %s",
                        model_family.model_name,
                        spec.model_format,
                        e,
                    )
                    spec_dict["draft_cache_status"] = []
            specs.append(spec_dict)
        return specs, list(download_hubs)

    async def _to_llm_reg(
        self, llm_family: "LLMFamilyV2", is_builtin: bool
    ) -> Dict[str, Any]:
        from ..model.llm.cache_manager import LLMCacheManager

        instance_cnt = await self.get_instance_count(llm_family.model_name)
        version_cnt = await self.get_model_version_count(llm_family.model_name, "LLM")

        if self._has_inprocess_worker():
            # TODO: does not work when the supervisor and worker are running on separate nodes.
            _llm_family = llm_family.copy()
            specs, download_hubs = self._get_spec_dicts(_llm_family, LLMCacheManager)
            res = {
                **llm_family.dict(),
                "is_builtin": is_builtin,
                "model_specs": specs,
                "download_hubs": download_hubs,
            }
        else:
            res = {**llm_family.dict(), "is_builtin": is_builtin}
        res["model_version_count"] = version_cnt
        res["model_instance_count"] = instance_cnt
        return res

    async def _to_embedding_model_reg(
        self, model_family: "EmbeddingModelFamilyV2", is_builtin: bool
    ) -> Dict[str, Any]:
        from ..model.embedding.cache_manager import EmbeddingCacheManager

        instance_cnt = await self.get_instance_count(model_family.model_name)
        version_cnt = await self.get_model_version_count(
            model_family.model_name, "embedding"
        )

        if self._has_inprocess_worker():
            _family = model_family.copy()
            # TODO: does not work when the supervisor and worker are running on separate nodes.
            specs, download_hubs = self._get_spec_dicts(_family, EmbeddingCacheManager)
            res = {
                **model_family.dict(),
                "is_builtin": is_builtin,
                "model_specs": specs,
                "download_hubs": download_hubs,
            }
        else:
            res = {
                **model_family.dict(),
                "is_builtin": is_builtin,
            }
        res["model_version_count"] = version_cnt
        res["model_instance_count"] = instance_cnt
        return res

    async def _to_rerank_model_reg(
        self, model_family: "RerankModelFamilyV2", is_builtin: bool
    ) -> Dict[str, Any]:
        from ..model.rerank.cache_manager import RerankCacheManager

        instance_cnt = await self.get_instance_count(model_family.model_name)
        version_cnt = await self.get_model_version_count(
            model_family.model_name, "rerank"
        )

        if self._has_inprocess_worker():
            _family = model_family.copy()
            # TODO: does not work when the supervisor and worker are running on separate nodes.
            specs, download_hubs = self._get_spec_dicts(_family, RerankCacheManager)
            res = {
                **model_family.dict(),
                "is_builtin": is_builtin,
                "model_specs": specs,
                "download_hubs": download_hubs,
            }
        else:
            res = {
                **model_family.dict(),
                "is_builtin": is_builtin,
            }
        res["model_version_count"] = version_cnt
        res["model_instance_count"] = instance_cnt
        return res

    async def _to_image_model_reg(
        self, model_family: "ImageModelFamilyV2", is_builtin: bool
    ) -> Dict[str, Any]:
        from ..model.image.core import get_image_registration_specs

        instance_cnt = await self.get_instance_count(model_family.model_name)
        version_cnt = await self.get_model_version_count(
            model_family.model_name, "image"
        )

        if self._has_inprocess_worker():
            # TODO: does not work when the supervisor and worker are running on separate nodes.
            res = {
                **model_family.dict(),
                "model_specs": get_image_registration_specs(model_family),
                "download_hubs": [model_family.model_hub],
                "is_builtin": is_builtin,
            }
        else:
            res = {
                **model_family.dict(),
                "is_builtin": is_builtin,
            }
        res["model_version_count"] = version_cnt
        res["model_instance_count"] = instance_cnt
        return res

    async def _to_audio_model_reg(
        self, model_family: "AudioModelFamilyV2", is_builtin: bool
    ) -> Dict[str, Any]:
        from ..model.cache_manager import CacheManager

        instance_cnt = await self.get_instance_count(model_family.model_name)
        version_cnt = await self.get_model_version_count(
            model_family.model_name, "audio"
        )

        if self._has_inprocess_worker():
            # TODO: does not work when the supervisor and worker are running on separate nodes.
            cache_manager = CacheManager(model_family)
            # Create model_specs with cache_status for frontend compatibility
            model_specs = [
                {
                    "model_format": "pytorch",
                    "model_hub": model_family.model_hub,
                    "model_id": model_family.model_id,
                    "cache_status": cache_manager.get_cache_status(),
                }
            ]
            res = {
                **model_family.dict(),
                "model_specs": model_specs,
                "download_hubs": [model_family.model_hub],
                "is_builtin": is_builtin,
            }
        else:
            res = {
                **model_family.dict(),
                "is_builtin": is_builtin,
            }
        res["model_version_count"] = version_cnt
        res["model_instance_count"] = instance_cnt
        return res

    async def _to_video_model_reg(
        self, model_family: "VideoModelFamilyV2", is_builtin: bool
    ) -> Dict[str, Any]:
        from ..model.video.cache_manager import VideoCacheManager

        instance_cnt = await self.get_instance_count(model_family.model_name)
        version_cnt = await self.get_model_version_count(
            model_family.model_name, "video"
        )

        if self._has_inprocess_worker():
            # TODO: does not work when the supervisor and worker are running on separate nodes.
            cache_manager = VideoCacheManager(model_family)
            # Create model_specs with cache_status for frontend compatibility
            model_specs = [
                {
                    "model_format": "pytorch",
                    "model_hub": model_family.model_hub,
                    "model_id": model_family.model_id,
                    "cache_status": cache_manager.get_cache_status(),
                }
            ]
            res = {
                **model_family.dict(),
                "model_specs": model_specs,
                "download_hubs": [model_family.model_hub],
                "is_builtin": is_builtin,
            }
        else:
            res = {
                **model_family.dict(),
                "is_builtin": is_builtin,
            }
        res["model_version_count"] = version_cnt
        res["model_instance_count"] = instance_cnt
        return res

    async def _to_flexible_model_reg(
        self, model_spec: "FlexibleModelSpec", is_builtin: bool
    ) -> Dict[str, Any]:
        instance_cnt = await self.get_instance_count(model_spec.model_name)
        version_cnt = await self.get_model_version_count(
            model_spec.model_name, "flexible"
        )

        if self._has_inprocess_worker():
            res = {
                **model_spec.dict(),
                "cache_status": True,
                "is_builtin": is_builtin,
            }
        else:
            res = {
                **model_spec.dict(),
                "is_builtin": is_builtin,
            }
        res["model_version_count"] = version_cnt
        res["model_instance_count"] = instance_cnt
        return res

    @log_async(logger=logger)
    async def list_model_registrations(
        self, model_type: str, detailed: bool = False, is_builtin: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        def sort_helper(item):
            assert isinstance(item["model_name"], str)
            return item.get("model_name").lower()

        ret: List[Dict[str, Any]] = []

        # Always get model registrations from workers, including local deployment
        # In local deployment, supervisor acts as its own worker
        workers = list(self._worker_address_to_worker.values())
        results: List[List[Dict[str, Any]]] = await asyncio.gather(
            *[
                list_model_registrations_compat(
                    worker, model_type, detailed=detailed, is_builtin=is_builtin
                )
                for worker in workers
            ]
        )
        for result in results:
            ret.extend(result)
        if model_type.lower() in ("audio", "image", "world", "3d", "decision"):
            ret = _merge_model_registrations(ret, detailed)

        ret.sort(key=sort_helper)
        return ret

    @log_sync(logger=logger)
    async def get_model_registration(self, model_type: str, model_name: str) -> Any:
        # Always search in workers first, including local deployment
        # In local deployment, supervisor acts as its own worker
        workers = list(self._worker_address_to_worker.values())
        for worker in workers:
            f = await worker.get_model_registration(model_type, model_name)
            if f is not None:
                return f

        raise ValueError(f"Model {model_name} not found")

    async def recommend_model(self, request: Dict[str, Any]) -> dict:
        from .model_recommendation import (
            MEMORY_WORKLOAD_FIELDS,
            ModelRecommendationRequest,
            RecommendationModelNotFound,
            message,
            select_recommendation,
        )

        body = ModelRecommendationRequest.parse_obj(request)
        workers = sorted(self._worker_address_to_worker.items())
        results = await asyncio.gather(
            *[
                worker.get_model_recommendation_info(
                    body.model_name,
                    body.constraints.enable_virtual_env,
                    model_type=body.model_type,
                    **(
                        {"memory_options": body.constraints.memory_options()}
                        if body.model_type == "LLM"
                        and body.constraints.__fields_set__ & MEMORY_WORKLOAD_FIELDS
                        else {}
                    ),
                )
                for _, worker in workers
            ],
            return_exceptions=True,
        )
        snapshots, warnings = [], []
        found = False
        for (address, worker), result in zip(workers, results):
            if isinstance(
                result, TypeError
            ) and "unexpected keyword argument 'memory_options'" in str(result):
                warnings.append(
                    message(
                        "worker_memory_options_unsupported",
                        f"Worker {address} does not support memory workload options; its candidates are unverified. Upgrade the worker to enable workload estimates.",
                    )
                )
                try:
                    result = await worker.get_model_recommendation_info(
                        body.model_name,
                        body.constraints.enable_virtual_env,
                        model_type=body.model_type,
                    )
                    result = {
                        **result,
                        "memory_estimates": {},
                        "engine_memory_estimates": {},
                    }
                except Exception as exc:
                    result = exc
            if isinstance(result, BaseException):
                logger.warning(
                    "Recommendation discovery failed on %s: %s", address, result
                )
                warnings.append(
                    message(
                        "worker_discovery_failed",
                        f"Discovery failed on worker {address}; its candidates were excluded.",
                    )
                )
                continue
            if not result["model_exists"]:
                continue
            found = True
            target = body.constraints.worker_ip
            if target is not None and target not in (
                address,
                self._get_worker_host(address),
            ):
                continue
            snapshots.append({**result, "worker_ip": address})
        if workers and not found and not warnings:
            raise RecommendationModelNotFound(f"Model {body.model_name} not found")
        if not workers:
            warnings.append(
                message(
                    "no_workers",
                    "No workers are available to verify the model registration.",
                )
            )
        return select_recommendation(body, snapshots, warnings)

    async def query_engines_by_model_name(
        self,
        model_name: str,
        model_type: Optional[str] = None,
        enable_virtual_env: Optional[bool] = None,
    ):
        # search in worker first
        workers = list(self._worker_address_to_worker.values())
        if (model_type or "").lower() in (
            "llm",
            "embedding",
            "rerank",
            "audio",
            "world",
            "3d",
            "decision",
        ):
            worker_results = await asyncio.gather(
                *[
                    worker.query_engines_by_model_name(
                        model_name,
                        model_type=model_type,
                        enable_virtual_env=enable_virtual_env,
                    )
                    for worker in workers
                ]
            )
            merged = _merge_worker_engine_params(worker_results)
            if merged is not None:
                return merged
        else:
            for worker in workers:
                res = await worker.query_engines_by_model_name(
                    model_name,
                    model_type=model_type,
                    enable_virtual_env=enable_virtual_env,
                )
                if res is not None:
                    return res

        if enable_virtual_env is None:
            from ..constants import XINFERENCE_ENABLE_VIRTUAL_ENV

            enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV
        if enable_virtual_env:
            return get_engine_params_by_name_with_virtual_env(
                model_type, model_name, enable_virtual_env=enable_virtual_env
            )
        if model_type == "image":
            return await asyncio.to_thread(
                get_engine_params_by_name,
                model_type,
                model_name,
                enable_virtual_env=enable_virtual_env,
            )
        return get_engine_params_by_name(
            model_type, model_name, enable_virtual_env=enable_virtual_env
        )

    @log_async(logger=logger)
    @shared_registry_operation
    async def register_model(
        self,
        model_type: str,
        model: str,
        persist: bool,
        worker_ip: Optional[str] = None,
    ):
        if model_type in self._custom_register_type_to_cls:
            (
                model_spec_cls,
                register_fn,
                _,
                generate_fn,
            ) = self._custom_register_type_to_cls[model_type]

            model_spec = model_spec_cls.parse_raw(model)
            # parse_raw() applies the caller's JSON verbatim, and
            # Config.extra = "allow" lets it set is_builtin as well.
            # A client-submitted registration is never a vetted
            # built-in, so reset it regardless of what the payload
            # requested; allow_trust_remote_code() trusts this flag
            # to enable trust_remote_code.
            if hasattr(model_spec, "is_builtin"):
                model_spec.is_builtin = False

            # check if model already registered
            try:
                model = await self.get_model_registration(
                    model_type, model_spec.model_name
                )
                if model is not None:
                    raise ValueError(
                        f"Model {model_spec.model_name} already registered"
                    )
            except ValueError as e:
                if "not found" in str(e):
                    pass
                else:
                    raise e
            except Exception:
                logger.error("Get model registration failed.", exc_info=True)
                raise

            target_ip_worker_ref = (
                self._get_worker_ref_by_ip(worker_ip) if worker_ip is not None else None
            )
            if (
                worker_ip is not None
                and not self.is_local_deployment()
                and target_ip_worker_ref is None
            ):
                raise ValueError(
                    f"Worker ip address {worker_ip} is not in the cluster."
                )

            if target_ip_worker_ref:
                await target_ip_worker_ref.register_model(model_type, model, persist)
                return

            address = (
                getattr(self, "_shared_worker_address", None) or self.control_address
            )
            async with cache_operation_lock(address):
                try:
                    register_fn(model_spec, persist)
                    await publish_registered_cache(
                        self._cache_tracker_ref,
                        address,
                        model_type,
                        model_spec,
                        generate_fn,
                    )
                except (Exception, asyncio.CancelledError):
                    await finish_before_cancelling(
                        unregister_registered_cache(
                            self._cache_tracker_ref,
                            address,
                            self._custom_register_type_to_cls,
                            model_type,
                            model_spec.model_name,
                            expected_spec=model_spec,
                        )
                    )
                    raise

            try:
                await self._sync_register_model(
                    model_type, model, persist, model_spec.model_name
                )
            except (Exception, asyncio.CancelledError):
                await finish_before_cancelling(
                    SupervisorActor._unregister_local_model(
                        self,
                        model_type,
                        model_spec.model_name,
                        expected_spec=model_spec,
                    )
                )
                raise
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def _shares_model_registry(self, address):
        return address == (self._shared_worker_address or self.address)

    def _has_inprocess_worker(self):
        return (
            self.is_local_deployment()
            and len(self._worker_address_to_worker) == 1
            and self._shares_model_registry(next(iter(self._worker_address_to_worker)))
        )

    async def _sync_register_model(
        self, model_type: str, model: str, persist: bool, model_name: str
    ):
        registration_id = uuid.uuid4().hex
        attempted: List[Tuple[xo.ActorRefType["WorkerActor"], Optional[str]]] = []

        async def register(worker):
            attempted.append((worker, registration_id))
            try:
                await worker.register_model(
                    model_type, model, persist, registration_id=registration_id
                )
            except TypeError as exc:
                if "unexpected keyword argument 'registration_id'" not in str(exc):
                    raise
                attempted.pop()
                await worker.register_model(model_type, model, persist)
                attempted.append((worker, None))

        async def rollback():
            for worker, attempt in attempted:
                try:
                    if attempt is None:
                        await worker.unregister_model(model_type, model_name)
                    else:
                        await worker.unregister_model(
                            model_type, model_name, registration_id=attempt
                        )
                except Exception:
                    logger.warning(
                        "Could not roll back registration for %s",
                        model_name,
                        exc_info=True,
                    )

        logger.info(f"begin sync model: {model_name} to worker")
        try:
            # Sync model to all workers.
            for name, worker in list(self._worker_address_to_worker.items()):
                logger.info(f"sync model: {model_name} to {name}")
                if self._shares_model_registry(name):
                    # Ignore: when worker and supervisor at the same node.
                    logger.info(
                        f"ignore sync model: {model_name} to {name} for same node"
                    )
                else:
                    await finish_before_cancelling(register(worker))
                    logger.info(f"success sync model: {model_name} to {name}")
        except (Exception, asyncio.CancelledError):
            await finish_before_cancelling(rollback())
            raise

    async def _unregister_local_model(
        self, model_type: str, model_name: str, *, expected_spec: Any = None
    ) -> None:
        address = getattr(self, "_shared_worker_address", None) or self.control_address
        async with cache_operation_lock(address):
            await unregister_registered_cache(
                self._cache_tracker_ref,
                address,
                self._custom_register_type_to_cls,
                model_type,
                model_name,
                expected_spec=expected_spec,
            )

    @log_async(logger=logger)
    @shared_registry_operation
    async def unregister_model(self, model_type: str, model_name: str):
        if model_type in self._custom_register_type_to_cls:
            for address, worker in self._worker_address_to_worker.items():
                if not self._shares_model_registry(address):
                    await worker.unregister_model(model_type, model_name)

            await finish_before_cancelling(
                SupervisorActor._unregister_local_model(self, model_type, model_name)
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    async def update_model_type(
        self, model_type: str, *, model_name: Optional[str] = None
    ) -> None:
        """Resolve and download a single GitHub snapshot for every Worker."""
        from .exceptions import ModelCatalogUnavailableError, ModelCatalogUpdateError
        from .model_catalog import download_github_catalog

        async with self._model_catalog_update_lock:
            workers = list(self._worker_address_to_worker.items())
            if not workers:
                raise ModelCatalogUnavailableError(
                    "No workers available to update the model catalog"
                )

            try:
                commit, family_name, catalog = await asyncio.to_thread(
                    download_github_catalog, model_type.lower(), model_name
                )
            except Exception as e:
                logger.error(
                    "GitHub model catalog download failed (%s)", type(e).__name__
                )
                raise ModelCatalogUpdateError(
                    "Failed to download model catalog"
                ) from None

            results = await asyncio.gather(
                *(
                    worker.update_model_type(
                        model_type, commit, catalog=catalog, model_name=family_name
                    )
                    for _, worker in workers
                ),
                return_exceptions=True,
            )
            failed = False
            for (address, _), result in zip(workers, results):
                if isinstance(result, BaseException):
                    failed = True
                    logger.error(
                        "Model catalog update failed on worker %s (%s)",
                        address,
                        type(result).__name__,
                    )
            if failed:
                raise ModelCatalogUpdateError(
                    "One or more workers failed to update the model catalog"
                )

    def _gen_model_uid(self, model_name: str) -> str:
        if model_name not in self._model_uid_to_replica_info:
            return model_name
        logger.debug(
            f"{model_name} exists in xinference. Generate suffix to {model_name} for model_uid."
        )
        return f"{model_name}-{gen_random_string(8)}"

    async def get_model_versions(self, model_type: str, model_name: str) -> List[Dict]:
        versions = await call_typed_cache_tracker(
            self._cache_tracker_ref.get_model_versions, model_name, model_type
        )
        if model_type.lower() != "image":
            return versions

        from ..model.image.minimax_h3 import MINIMAX_H3_IMAGE_NAME
        from ..model.image.utils import OCRIA_MODEL_NAMES

        # MiniMax plain and ControlNet rows can have identical cache IDs.
        # The old serializer never put the fallback on OCRia rows.
        if model_name == MINIMAX_H3_IMAGE_NAME or model_name in OCRIA_MODEL_NAMES:
            return versions

        normalized = []
        for version in versions:
            if (
                version.get("controlnet") == "zoe-depth"
                and version["model_version"] == model_name
            ):
                version = version.copy()
                del version["controlnet"]
            normalized.append(version)
        return normalized

    async def get_model_version_count(
        self, model_name: str, model_type: Optional[str] = None
    ) -> int:
        return await call_typed_cache_tracker(
            self._cache_tracker_ref.get_model_version_count, model_name, model_type
        )

    async def _resolve_decision_version_workers(
        self, model_version: str, *, pinned: Optional[Set[str]] = None
    ) -> Tuple[Tuple, List[str]]:
        """Return the parsed version and the worker addresses that can launch it."""
        from ..model.decision.core import BUILTIN_DECISION_MODELS

        try:
            local = parse_model_version(model_version, "decision")
        except ValueError:
            if not isinstance(model_version, str) or not model_version:
                raise
            local = ()

        async def resolve(worker: xo.ActorRefType["WorkerActor"]) -> Tuple:
            if self._shares_model_registry(worker.address):
                return local
            if local and local[0] in BUILTIN_DECISION_MODELS:
                # Built-in sources only need hub forwarding on older workers.
                family = await worker.get_model_registration("decision", local[0])
                if family and any(
                    spec.cache_name == model_version for spec in family.model_specs
                ):
                    return local
                return ()
            return await worker.resolve_decision_model_version(model_version)

        workers = {
            address: worker
            for address, worker in self._worker_address_to_worker.items()
            if not pinned or address in pinned
        }
        lookups = asyncio.gather(
            *(
                xo.wait_for(resolve(worker), _WORKER_METADATA_RPC_TIMEOUT)
                for worker in workers.values()
            ),
            return_exceptions=True,
        )
        # Let each xo.wait_for cancel its own RPC if the caller goes away.
        results = await asyncio.shield(lookups)
        matches: Dict[str, Tuple] = {}
        unresolved: Dict[str, BaseException] = {}
        for (address, worker), result in zip(workers.items(), results):
            if self._worker_address_to_worker.get(address) is not worker:
                unresolved[address] = RuntimeError("Worker registration changed.")
            elif isinstance(result, tuple) and result:
                matches[address] = result
            elif isinstance(result, BaseException) and not isinstance(
                result, ValueError
            ):
                unresolved[address] = result
        if unresolved and (pinned or not matches):
            raise RuntimeError(
                f"Could not resolve Decision model version on {', '.join(unresolved)}."
            ) from next(iter(unresolved.values()))
        parsed = next(iter(matches.values()), ())
        if any(result != parsed for result in matches.values()):
            raise ValueError(f"Decision model version {model_version!r} is ambiguous.")
        if not matches and (
            not pinned or pinned.issuperset(self._worker_address_to_worker)
        ):
            raise ValueError(
                f"Decision model version {model_version!r} is not registered."
            )
        if pinned and pinned.difference(matches):
            raise ValueError(
                f"Each selected worker must have Decision model version {model_version!r}."
            )
        return parsed, list(matches)

    @log_async(logger=logger)
    async def launch_model_by_version(
        self,
        model_uid: Optional[str],
        model_type: str,
        model_engine: Optional[str],
        model_version: str,
        replica: int = 1,
        n_gpu: Optional[Union[int, str]] = "auto",
        wait_ready: bool = True,
        replica_config: Optional[List[ReplicaConfig]] = None,
        autoscaling: Optional[Dict[str, Any]] = None,
    ):
        from ..model.image.minimax_h3 import (
            MINIMAX_H3_IMAGE_NAME,
            get_native_cache_name,
            parse_native_cache_version,
        )

        parse_results: Tuple
        kwargs: Dict[str, Any] = {}
        native_image_version = (
            parse_native_cache_version(model_version) if model_type == "image" else None
        )
        if native_image_version is not None:
            native_image_engine, hub = native_image_version
            if (
                model_engine is not None
                and model_engine.lower() != native_image_engine.lower()
            ):
                raise ValueError(
                    f"{model_version} requires the {native_image_engine} engine"
                )
            model_engine = native_image_engine
            parse_results = (MINIMAX_H3_IMAGE_NAME,)
            if hub:
                from ..model.image.core import match_diffusion

                family = match_diffusion(MINIMAX_H3_IMAGE_NAME, hub)
                if model_version != get_native_cache_name(
                    family, model_version.partition("--")[0]
                ):
                    raise ValueError(
                        f"Invalid MiniMax-H3-Image model version: {model_version}"
                    )
                kwargs["download_hub"] = hub
        elif (
            model_type == "decision"
            and self._worker_address_to_worker
            and not self._has_inprocess_worker()
        ):
            pinned = (
                {device.worker_ip for cfg in replica_config for device in cfg.devices}
                if replica_config and not self.is_local_deployment()
                else None
            )
            (
                parse_results,
                worker_addresses,
            ) = await self._resolve_decision_version_workers(
                model_version, pinned=pinned
            )
            if replica_config is None:
                kwargs["worker_ip"] = ",".join(worker_addresses)
        else:
            parse_results = parse_model_version(model_version, model_type)

        model_name = parse_results[0]
        quantization = parse_results[3] if model_type == "LLM" else None
        model_format = parse_results[2] if model_type == "LLM" else None
        if model_type == "image" and len(parse_results) >= 3:
            from ..model.image.core import resolve_image_model_engine

            kwargs["download_hub"], model_format = parse_results[1:3]
            if len(parse_results) == 4:
                quantization = parse_results[3]
            expected_engine = resolve_image_model_engine(
                model_name, model_format=model_format
            )
            assert expected_engine is not None
            if (
                model_engine is not None
                and model_engine.lower() != expected_engine.lower()
            ):
                raise ValueError(
                    f"{model_version} requires the {expected_engine} engine"
                )
            model_engine = expected_engine
        elif model_type == "image" and len(parse_results) == 2:
            versions = await self.get_model_versions(model_type, model_name)
            quantization = next(
                (
                    version.get("quantization")
                    for version in versions
                    if version["model_version"] == model_version
                    and version.get("model_type", model_type) == model_type
                ),
                None,
            )
            if not quantization:
                kwargs["controlnet"] = parse_results[1]

        if model_type == "3d":
            kwargs["download_hub"] = parse_results[1]
        if model_type == "decision":
            model_format, quantization = parse_results[1:3]
            kwargs["download_hub"] = (
                parse_results[3] if len(parse_results) == 4 else "huggingface"
            )
            kwargs["_xinference_decision_version"] = model_version
        if autoscaling is not None:
            kwargs["autoscaling"] = autoscaling
        return await self.launch_builtin_model(
            model_uid=model_uid,
            model_name=model_name,
            model_engine=model_engine,
            model_size_in_billions=parse_results[1] if model_type == "LLM" else None,
            model_format=model_format,
            quantization=quantization,
            model_type=model_type,
            replica=replica,
            n_gpu=n_gpu,
            wait_ready=wait_ready,
            model_version=model_version,
            replica_config=replica_config,
            **kwargs,
        )

    @staticmethod
    def _get_worker_host(address: str) -> str:
        """Return the host portion of a registered worker address."""
        if address.startswith("["):
            closing_bracket = address.find("]")
            if closing_bracket != -1:
                return address[1:closing_bracket]

        host, separator, port = address.rpartition(":")
        if separator and port.isdigit():
            return host
        return address

    def _resolve_worker_addresses(self, worker_ip: Union[str, List[str]]) -> List[str]:
        """Resolve bare hosts and full worker addresses to registered addresses.

        A full ``host:port`` value identifies one concrete worker. A bare host
        keeps the legacy behavior and expands to every worker registered on
        that host. The same resolver is used by regular and sharded launches so
        both paths interpret ``worker_ip`` consistently.
        """
        raw_entries = worker_ip if isinstance(worker_ip, list) else [worker_ip]
        requested = [
            entry.strip()
            for item in raw_entries
            for entry in str(item).split(",")
            if entry.strip()
        ]

        host_to_addresses: Dict[str, List[str]] = {}
        for address in self._worker_address_to_worker:
            host_to_addresses.setdefault(self._get_worker_host(address), []).append(
                address
            )

        resolved_addresses: List[str] = []
        for entry in requested:
            if entry in self._worker_address_to_worker:
                resolved_addresses.append(entry)
                continue

            matched_addresses = host_to_addresses.get(entry)
            if not matched_addresses:
                raise ValueError(f"Worker ip address {entry} is not in the cluster.")
            resolved_addresses.extend(matched_addresses)

        return list(dict.fromkeys(resolved_addresses))

    def _get_worker_refs_by_ip(
        self, ip: Union[str, List[str]]
    ) -> List[xo.ActorRefType["WorkerActor"]]:
        addresses = self._resolve_worker_addresses(ip)
        refs = [self._worker_address_to_worker[address] for address in addresses]
        logger.debug(
            f"Found {len(refs)} workers for worker addresses {addresses}: "
            f"{[r.address for r in refs]}"
        )
        return refs

    def _get_worker_ref_by_address(
        self, address: str
    ) -> Optional[xo.ActorRefType["WorkerActor"]]:
        """Resolve a worker by its full ``ip:port`` address (exact match).

        Unlike ``_get_worker_refs_by_ip`` (which matches on the IP prefix and is
        therefore ambiguous when one host runs several workers), this matches
        the complete registered address key, which is what ``replica_config``
        requires.
        """
        return self._worker_address_to_worker.get(address)

    async def _resolve_replica_config(
        self,
        model_uid: str,
        replica: int,
        replica_config: List[ReplicaConfig],
        *,
        cpu_only_model: Optional[str] = None,
        reservation_versions: Optional[Dict[str, int]] = None,
    ) -> Tuple[
        List[
            Tuple[
                xo.ActorRefType["WorkerActor"],
                Optional[List[int]],
                Optional[Union[int, str]],
            ]
        ],
        Dict[int, Optional[str]],
    ]:
        """Validate and resolve ``replica_config`` into per-replica targets.

        Runs entirely before any replica is launched so that a bad config fails
        cleanly (no partial deployment, no leaked actors). Returns, aligned by
        replica index:
          * a list of ``(worker_ref, gpu_idx_or_None, n_gpu)`` to dispatch to, and
          * a map ``replica_id -> replica_uid`` label for status tracking.

        Stateful checks performed here: worker registered in the cluster, GPU
        index exists on the target worker, and (when the worker disallows
        multi-replica-per-GPU) static cross-replica GPU conflicts.
        """
        # Structural validation + default replica_uid fill.
        configs = normalize_replica_configs(model_uid, replica, replica_config)
        if cpu_only_model is not None:
            for config in configs:
                device = config.devices[0]
                validate_cpu_only_placement(
                    cpu_only_model, device.n_gpu, device.gpu_idx
                )

        is_local = self.is_local_deployment()
        registered = list(self._worker_address_to_worker.keys())

        # 1. Resolve worker ref per replica (exact ip:port; local short-circuit).
        resolved_worker: List[Optional[xo.ActorRefType["WorkerActor"]]] = []
        for idx, cfg in enumerate(configs):
            address = cfg.devices[0].worker_ip
            worker_ref = self._get_worker_ref_by_address(address)
            if worker_ref is None:
                if is_local:
                    worker_ref = next(
                        iter(self._worker_address_to_worker.values()), None
                    )
                    if worker_ref is None:
                        raise RuntimeError("No available worker found")
                    logger.warning(
                        "Local deployment, ignore replica_config worker_ip %s.",
                        address,
                    )
                else:
                    raise ValueError(
                        f"replica_config[{idx}].worker_ip '{address}' is not in the "
                        f"cluster. Registered workers: {registered}"
                    )
            resolved_worker.append(worker_ref)

        # 2. Fetch GPU allocation snapshots for the distinct target workers.
        distinct: Dict[str, xo.ActorRefType["WorkerActor"]] = {}
        for ref in resolved_worker:
            assert ref is not None
            distinct[ref.address] = ref
        alloc_results: Dict[str, Any] = {}
        if distinct and cpu_only_model is None:
            addrs = list(distinct.keys())
            snapshots = await asyncio.gather(
                *[distinct[a].get_gpu_allocation_status() for a in addrs],
                return_exceptions=True,
            )
            for a, snap in zip(addrs, snapshots):
                if isinstance(snap, Exception):
                    raise ValueError(
                        f"Failed to query GPU status of worker {a} while "
                        f"validating replica_config: {snap}"
                    )
                alloc_results[a] = snap
                if reservation_versions is not None:
                    reservation_versions[a] = _reservation_version(snap)

        # 3. Validate GPU existence + static cross-replica conflicts per worker.
        per_worker_used: Dict[str, Set[int]] = {}
        resolved_targets: List[
            Tuple[
                xo.ActorRefType["WorkerActor"],
                Optional[List[int]],
                Optional[Union[int, str]],
            ]
        ] = []
        replica_uid_map: Dict[int, Optional[str]] = {}
        for idx, cfg in enumerate(configs):
            device = cfg.devices[0]
            worker_ref = resolved_worker[idx]
            assert worker_ref is not None
            address = worker_ref.address
            gpu_idx = list(device.gpu_idx) if device.gpu_idx else None
            if gpu_idx:
                total = set(alloc_results[address].get("total") or [])
                invalid = set(gpu_idx) - total
                if invalid:
                    raise ValueError(
                        f"replica_config[{idx}].gpu_idx {gpu_idx} is not visible on "
                        f"worker {address}; visible GPU indexes: {sorted(total)}"
                    )
                allow_share = bool(
                    alloc_results[address].get("allow_multi_replica_per_gpu", False)
                )
                if not allow_share:
                    used = per_worker_used.setdefault(address, set())
                    overlap = used.intersection(gpu_idx)
                    if overlap:
                        raise ValueError(
                            f"replica_config GPU conflict on worker {address}: GPU "
                            f"indexes {sorted(overlap)} requested by more than one "
                            f"replica, and this worker disallows sharing a GPU."
                        )

                    allocation = alloc_results[address]
                    existing_models = allocation.get("models") or {}
                    existing_user_specified = allocation.get("user_specified") or {}
                    occupied = {
                        gpu
                        for gpu in gpu_idx
                        if existing_models.get(gpu)
                        or existing_models.get(str(gpu))
                        or existing_user_specified.get(gpu)
                        or existing_user_specified.get(str(gpu))
                    }
                    if occupied:
                        raise ValueError(
                            f"replica_config GPU conflict on worker {address}: GPU "
                            f"indexes {sorted(occupied)} are already occupied, and "
                            "this worker disallows sharing a GPU."
                        )
                    used.update(gpu_idx)
            target_n_gpu = (
                len(gpu_idx) if gpu_idx and device.n_gpu == "auto" else device.n_gpu
            )
            resolved_targets.append(
                (worker_ref, gpu_idx, None if cpu_only_model else target_n_gpu)
            )
            replica_uid_map[idx] = cfg.replica_uid

        return resolved_targets, replica_uid_map

    @staticmethod
    async def _resolve_download_hub_from_workers(
        worker_refs: List[xo.ActorRefType["WorkerActor"]],
        download_hub: Optional[str],
        model_path: Optional[str],
        *,
        fallback: Optional[Callable[[], List[xo.ActorRefType["WorkerActor"]]]] = None,
    ) -> Optional[str]:
        """Resolve one concrete hub from the selected workers' environments."""
        unique_workers = {worker_ref.address: worker_ref for worker_ref in worker_refs}
        if not unique_workers:
            raise RuntimeError("No workers selected for download hub resolution")

        addresses = sorted(unique_workers)
        resolved_hubs = await asyncio.gather(
            *[
                unique_workers[address].resolve_download_hub(download_hub, model_path)
                for address in addresses
            ]
        )
        worker_hubs = dict(zip(addresses, resolved_hubs))
        if len(set(resolved_hubs)) != 1 and fallback is not None:
            # Topology is a preference. Retry placement once, only on a real
            # mismatch, and reuse the hub answers of any overlapping Workers.
            retry = {worker.address: worker for worker in fallback()}
            missing = sorted(retry.keys() - worker_hubs.keys())
            hubs = await asyncio.gather(
                *(
                    retry[a].resolve_download_hub(download_hub, model_path)
                    for a in missing
                )
            )
            worker_hubs.update(zip(missing, hubs))
            addresses = sorted(retry)
            resolved_hubs = [worker_hubs[a] for a in addresses]
        if len(set(resolved_hubs)) != 1:
            details = ", ".join(
                f"{address}={worker_hubs[address] or 'none'}" for address in addresses
            )
            raise ValueError(
                "Selected workers resolved different download hubs "
                f"({details}). Specify download_hub explicitly so every worker "
                "uses the same model source."
            )
        return resolved_hubs[0]

    async def _snapshot_cache_download(
        self, cache_uid: str, preserve_status: bool = False
    ) -> Dict[str, Any]:
        details = await self.get_cache_builtin_model_progress_details(cache_uid)
        task = self._download_task_store.get(cache_uid)
        if task is None:
            return details
        if not preserve_status and task.get("status") in {"pausing", "paused"}:
            return details

        changes: Dict[str, Any] = {
            "progress": float(details.get("progress") or 0),
            "download_files": details.get("download_files") or [],
        }
        stage = str(details.get("stage") or "pending")
        if not preserve_status:
            changes["status"] = (
                "downloading" if stage == "downloading" else task.get("status")
            )
        self._download_task_store.update(cache_uid, **changes)
        return details

    async def _monitor_cache_download(self, cache_uid: str) -> None:
        while cache_uid in self._cache_uid_to_worker:
            try:
                await self._snapshot_cache_download(cache_uid)
            except Exception:
                logger.debug(
                    "Failed to persist download progress for %s",
                    cache_uid,
                    exc_info=True,
                )
            await asyncio.sleep(1)

    def _record_cache_download_error(
        self, cache_uid: str, error: BaseException
    ) -> None:
        task = self._download_task_store.get(cache_uid)
        if task is None:
            return
        if cache_uid in self._cache_pause_requested or task.get("status") in {
            "pausing",
            "paused",
        }:
            self._download_task_store.update(cache_uid, status="paused", error=None)
            return
        if cache_uid in self._cache_cancel_requested:
            self._download_task_store.delete(cache_uid)
            return

        interrupted = isinstance(
            error,
            (
                asyncio.CancelledError,
                ConnectionError,
                xo.ActorNotExist,
                xo.ServerClosed,
            ),
        )
        self._download_task_store.update(
            cache_uid,
            status="interrupted" if interrupted else "failed",
            error=str(error) or type(error).__name__,
        )

    @log_async(logger=logger)
    async def cache_builtin_model(
        self,
        cache_uid: Optional[str],
        model_name: str,
        model_size_in_billions: Optional[Union[int, str]],
        model_format: Optional[str],
        quantization: Optional[str],
        model_engine: Optional[str],
        model_type: str = "LLM",
        peft_model_config: Optional[PeftModelConfig] = None,
        worker_ip: Optional[Union[str, List[str]]] = None,
        download_hub: Optional[
            Literal["auto", "huggingface", "modelscope", "openmind_hub", "csghub"]
        ] = None,
        model_path: Optional[str] = None,
        enable_virtual_env: Optional[bool] = None,
        virtual_env_packages: Optional[List[str]] = None,
        _resume: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Cache one model on one worker without creating a running instance."""
        download_repositories = kwargs.pop("_download_repositories", None)
        cache_uid = cache_uid or f"cache-{gen_random_string(12)}"
        if not is_valid_model_uid(cache_uid):
            raise ValueError(
                "The cache UID is invalid. Please specify a non-empty UID with "
                "at most 100 characters and no reserved replica suffix. "
                "The cache UID cannot be '.' or '..'."
            )

        is_local_deployment = self.is_local_deployment()
        if worker_ip is not None and not is_local_deployment:
            worker_refs = self._get_worker_refs_by_ip(worker_ip)
            worker_ref = await self._choose_worker(
                [worker.address for worker in worker_refs]
            )
        else:
            if worker_ip is not None:
                logger.warning(
                    "You specified worker_ip %s in local mode; ignoring it.", worker_ip
                )
            worker_ref = await self._choose_worker()

        download_hub = typing.cast(
            Optional[Literal["huggingface", "modelscope", "openmind_hub", "csghub"]],
            await self._resolve_download_hub_from_workers(
                [worker_ref], download_hub, model_path
            ),
        )

        if cache_uid in self._cache_uid_to_worker:
            raise ValueError(f"Cache operation {cache_uid} is already running")
        existing_task = self._download_task_store.get(cache_uid)
        if existing_task is not None and not _resume:
            raise ValueError(
                f"Cache operation {cache_uid} already exists; resume or cancel it"
            )

        worker_address = worker_ref.address
        payload = {
            "cache_uid": cache_uid,
            "model_name": model_name,
            "model_size_in_billions": model_size_in_billions,
            "model_format": model_format,
            "quantization": quantization,
            "model_engine": model_engine,
            "model_type": model_type,
            "peft_model_config": (
                peft_model_config.to_dict() if peft_model_config is not None else None
            ),
            "worker_ip": worker_address,
            "download_hub": download_hub,
            "model_path": model_path,
            "enable_virtual_env": enable_virtual_env,
            "virtual_env_packages": virtual_env_packages,
            **kwargs,
        }
        if download_repositories is None:
            download_repositories = (
                await worker_ref.resolve_model_download_repositories(payload)
            )
        payload["_download_repositories"] = download_repositories

        # Repository resolution is an actor call and may yield. Recheck the UID
        # before persisting, then reserve it only after the fallible preflight
        # and SQLite write have succeeded. This prevents a failed preflight from
        # leaving a cache UID permanently marked as running.
        if cache_uid in self._cache_uid_to_worker:
            raise ValueError(f"Cache operation {cache_uid} is already running")
        latest_task = self._download_task_store.get(cache_uid)
        if latest_task is not None and not _resume:
            raise ValueError(
                f"Cache operation {cache_uid} already exists; resume or cancel it"
            )
        if _resume and latest_task is not None:
            existing_task = latest_task
        self._download_task_store.upsert(
            {
                "cache_uid": cache_uid,
                "model_name": model_name,
                "model_type": model_type,
                "model_engine": model_engine,
                "model_version": kwargs.get("model_version"),
                "worker_address": worker_address,
                "status": "resuming" if _resume else "pending",
                "progress": (existing_task or {}).get("progress", 0),
                "payload": payload,
                "download_files": (existing_task or {}).get("download_files", []),
                "error": None,
                "created_at": (existing_task or {}).get("created_at"),
            }
        )
        self._cache_uid_to_worker[cache_uid] = worker_ref
        monitor_task: Optional[asyncio.Task] = None
        worker_counted = False
        try:
            self._workers_launching[worker_address] = (
                self._workers_launching.get(worker_address, 0) + 1
            )
            worker_counted = True
            monitor_task = asyncio.create_task(self._monitor_cache_download(cache_uid))
            if model_type.lower() == "decision":
                kwargs["_download_repositories"] = download_repositories
            result = await worker_ref.cache_builtin_model(
                cache_uid=cache_uid,
                model_name=model_name,
                model_size_in_billions=model_size_in_billions,
                model_format=model_format,
                quantization=quantization,
                model_engine=model_engine,
                model_type=model_type,
                peft_model_config=peft_model_config,
                download_hub=download_hub,
                model_path=model_path,
                enable_virtual_env=enable_virtual_env,
                virtual_env_packages=virtual_env_packages,
                **kwargs,
            )
            self._download_task_store.delete(cache_uid)
            return result
        except asyncio.CancelledError as e:
            self._record_cache_download_error(cache_uid, e)
            raise
        except Exception as e:
            self._record_cache_download_error(cache_uid, e)
            raise
        finally:
            if monitor_task is not None:
                monitor_task.cancel()
                try:
                    await monitor_task
                except asyncio.CancelledError:
                    pass
            self._cache_uid_to_worker.pop(cache_uid, None)
            self._cache_pause_requested.discard(cache_uid)
            self._cache_cancel_requested.discard(cache_uid)
            if worker_counted:
                active_count = self._workers_launching.get(worker_address, 1) - 1
                if active_count <= 0:
                    self._workers_launching.pop(worker_address, None)
                else:
                    self._workers_launching[worker_address] = active_count

    @log_async(logger=logger)
    async def _launch_builtin_model(
        self,
        model_uid: Optional[str],
        model_name: str,
        model_size_in_billions: Optional[Union[int, str]],
        model_format: Optional[str],
        quantization: Optional[str],
        model_engine: Optional[str],
        model_type: Optional[str],
        replica: int = 1,
        n_gpu: Optional[Union[int, str]] = "auto",
        n_worker: Optional[int] = 1,
        request_limits: Optional[int] = None,
        wait_ready: bool = True,
        model_version: Optional[str] = None,
        peft_model_config: Optional[PeftModelConfig] = None,
        worker_ip: Optional[str] = None,
        gpu_idx: Optional[Union[int, List[int]]] = None,
        replica_config: Optional[List[ReplicaConfig]] = None,
        download_hub: Optional[
            Literal["auto", "huggingface", "modelscope", "csghub"]
        ] = None,
        model_path: Optional[str] = None,
        enable_virtual_env: Optional[bool] = None,
        virtual_env_packages: Optional[List[str]] = None,
        envs: Optional[Dict[str, str]] = None,
        virtual_env_find_links: Optional[List[str]] = None,
        virtual_env_index_url: Optional[str] = None,
        virtual_env_extra_index_urls: Optional[List[str]] = None,
        autoscaling: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> str:
        if "_embedding_autoscaling" in kwargs or "_replica_autoscaling" in kwargs:
            raise ValueError(
                "Internal autoscaling settings are reserved for replica recovery"
            )
        kwargs.pop("_xinference_minimax_legacy_cache", None)
        if model_type in (None, "LLM"):
            # LLM spec formats are lowercase; normalize the shared and the
            # per-replica formats before any launch check compares them.
            if model_format is not None and not isinstance(model_format, str):
                raise ValueError(
                    f"model_format must be a string, got {type(model_format).__name__}"
                )
            if model_format:
                model_format = model_format.lower()
            for cfg in replica_config or []:
                replica_format = cfg.engine_config.get("model_format")
                if replica_format is None:
                    continue
                if not isinstance(replica_format, str):
                    raise ValueError(
                        "replica_config engine_config.model_format must be a "
                        f"string, got {type(replica_format).__name__}"
                    )
                cfg.engine_config["model_format"] = replica_format.lower()
        if model_type == "image" and model_version and download_hub in (None, "auto"):
            from ..model.image.minimax_h3 import (
                MINIMAX_H3_IMAGE_NAME,
                MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES,
            )

            if (
                model_name == MINIMAX_H3_IMAGE_NAME
                and model_version in MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES
            ):
                # An unscoped version request may reuse a verified old snapshot
                # from a different hub than the worker's default.
                kwargs["_xinference_minimax_legacy_cache"] = True
        n_worker = normalize_n_worker(n_worker)
        cpu_only = is_cpu_only_model(model_type, model_name)
        if cpu_only:
            validate_cpu_only_placement(
                model_name, n_gpu, gpu_idx, kwargs.get("device")
            )
        policy = None
        provider = None
        if autoscaling is not None:
            provider = resolve_replica_policy_provider()
            if provider is None:
                raise ValueError("Replica policy extension is unavailable")
            policy, placements = await provider.prepare_launch(
                self,
                autoscaling,
                model_type=model_type,
                n_worker=n_worker,
                n_gpu=None if cpu_only and replica_config is None else n_gpu,
                worker_ip=worker_ip,
                gpu_idx=gpu_idx,
                replica_config=replica_config,
                request_limits=request_limits,
                replica=replica,
            )
            replica_config = placements
            replica = len(placements)
            n_gpu = "auto"
        from ..model.llm.context_length import validate_context_length_launch

        validate_context_length_launch(model_type or "LLM", model_engine, kwargs)
        from ..model.llm.weight_cache import parse_weight_cache_option

        weight_cache_option = parse_weight_cache_option(
            kwargs.get("enable_weight_cache")
        )
        # Ignore the former opt-in on restored deployments.
        kwargs.pop("enable_kv_cache_handoff", None)
        if weight_cache_option is True:
            if (model_type or "LLM").lower() != "llm":
                raise ValueError("enable_weight_cache requires an LLM model")
            if (model_engine or "").lower() not in ("vllm", "sglang"):
                raise ValueError("enable_weight_cache requires vLLM or SGLang")
            if n_worker != 1:
                raise ValueError("enable_weight_cache requires one worker per replica")
        if (model_type or "").lower() == "audio":
            from ..model.audio.core import resolve_audio_model_name_and_engine

            model_name, model_engine = resolve_audio_model_name_and_engine(
                model_name, model_engine
            )
        elif (model_type or "").lower() == "world":
            from ..model.world.core import resolve_world_model_engine

            model_engine = resolve_world_model_engine(model_name, model_engine)
        elif (model_type or "").lower() == "3d":
            from ..model.three_d.core import resolve_three_d_model_engine

            model_engine = resolve_three_d_model_engine(model_name, model_engine)

        if n_worker != 1 and (model_engine or "").lower() == "strata":
            raise ValueError("Strata requires one worker per replica")
        if self.is_local_deployment() and n_worker > 1:  # type: ignore
            # ignore n_worker > 1 if local deployment
            logger.warning("Local deployment, ignore n_worker(%s)", n_worker)
            n_worker = 1

        if weight_cache_option is None:
            if (model_type or "LLM").lower() == "llm" and (
                model_engine or ""
            ).lower() in ("vllm", "sglang"):
                # Engine/platform checks run in the actual model environment.
                # Each replica owns an independent cache on its own worker.
                if n_worker != 1:
                    kwargs["enable_weight_cache"] = False
            else:
                kwargs.pop("enable_weight_cache", None)

        if replica_config is not None:
            # replica_config pins each replica to a single worker, so it is
            # incompatible with sharded launch (n_worker>1) and with the legacy
            # global worker_ip / n_gpu / gpu_idx parameters.
            if n_worker > 1:  # type: ignore
                raise ValueError(
                    "replica_config is incompatible with n_worker>1 (sharded launch)."
                )
            if worker_ip is not None or gpu_idx is not None or n_gpu != "auto":
                raise ValueError(
                    "replica_config cannot be used together with the legacy "
                    "worker_ip / n_gpu / gpu_idx parameters."
                )
        if cpu_only:
            n_gpu = None
            gpu_idx = None

        if model_uid is not None:
            # Old allocations must be released before placement validates GPUs.
            await self._recover_failed_initial_model_launch(model_uid)

        if n_worker > 1:  # type: ignore
            from ..model.llm.vllm.xavier.transport import (
                normalize_xavier_transport_backend,
            )
            from ..model.llm.xavier.backends.config import normalize_cache_backend
            from ..model.llm.xavier.transport import validate_gpu_cache_budget

            # Shards bypass the single-worker Xavier setup below. Consume its
            # defaults and reject unsupported options before dispatching workers.
            if kwargs.get("xavier_cache_backend") == "lmcache":
                raise ValueError("The LMCache backend requires one worker per replica")
            normalize_cache_backend(
                kwargs.pop("xavier_cache_backend", None),
                kwargs.pop("xavier_cache_backend_config", None),
            )
            transport_backend = normalize_xavier_transport_backend(
                kwargs.pop(
                    "vllm_transfer_backend_type",
                    kwargs.pop("transfer_backend_type", None),
                )
            )
            if transport_backend == "nixl":
                raise ValueError(
                    "NIXL requires explicit prefill and decode replica roles"
                )
            if kwargs.pop("enable_xavier", False):
                raise ValueError("Xavier requires one worker per replica")
            if kwargs.pop("xavier_cache_bytes", None) is not None:
                raise ValueError(
                    "xavier_cache_bytes requires Xavier shared CPU caching and a positive integer"
                )
            validate_gpu_cache_budget(
                kwargs.pop("xavier_gpu_cache_bytes", None), False, replica
            )
            if (model_engine or "").lower() == "trt-llm":
                raise ValueError("TRT-LLM currently requires one worker per replica")
            # distributed inference
            return await self._launch_builtin_sharded_model(
                model_uid,
                model_name,
                model_size_in_billions,
                model_format,
                quantization,
                model_engine,
                model_type,
                replica=replica,
                n_gpu=n_gpu,
                n_worker=n_worker,
                request_limits=request_limits,
                wait_ready=wait_ready,
                model_version=model_version,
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
                **kwargs,
            )

        # A version lookup supplies the exact workers eligible for dispatch.
        ignore_worker_ip = self.is_local_deployment() and not (
            model_type == "decision" and kwargs.get("_xinference_decision_version")
        )
        target_worker_refs = (
            []
            if worker_ip is None or ignore_worker_ip
            else self._get_worker_refs_by_ip(worker_ip)
        )
        if worker_ip is not None and not ignore_worker_ip and not target_worker_refs:
            raise ValueError(f"Worker ip address {worker_ip} is not in the cluster.")
        if worker_ip is not None and ignore_worker_ip:
            logger.warning(
                f"You specified the worker ip: {worker_ip} in local mode, "
                f"xinference will ignore this option."
            )

        if kwargs.get("enable_tensorizer", None) and (
            model_engine is None
            or model_engine.lower() != "transformers"
            or model_format != "pytorch"
            or quantization != "none"
            or model_type != "LLM"
        ):
            raise ValueError(
                "Tensorizer can only be enabled for LLM models with Transformers engine, PyTorch format, and none quantization."
            )

        if kwargs.get("enable_tensorizer", None) and model_name in [
            "OmniLMM",
            "yi-vl-chat",
            "deepseek-vl-chat",
        ]:
            raise ValueError("Tensorizer is not supported for %s." % model_name)

        if model_uid is None:
            model_uid = self._gen_model_uid(model_name)

        if not is_valid_model_uid(model_uid):
            raise ValueError(
                "The model UID is invalid. Please specify the model UID by "
                "0 < length <= 100, not ending with the reserved replica "
                "suffix '-rep<number>', and not equal to '.' or '..'."
            )
        service_address = None

        # Resolve per-replica placement (replica_config) BEFORE any side effects
        # below (xavier actor creation, replica_info, instance_info) so that a
        # bad config fails cleanly with no leaked actors or partial state.
        resolved_targets: Optional[
            List[
                Tuple[
                    xo.ActorRefType["WorkerActor"],
                    Optional[List[int]],
                    Optional[Union[int, str]],
                ]
            ]
        ] = None
        replica_uid_map: Dict[int, Optional[str]] = {}
        reservation_versions: Dict[str, int] = {}
        reserved_gpus: Dict[str, Dict[str, List[int]]] = {}
        if replica_config is not None:
            (
                resolved_targets,
                replica_uid_map,
            ) = await self._resolve_replica_config(
                model_uid,
                replica,
                replica_config,
                cpu_only_model=model_name if cpu_only else None,
                reservation_versions=reservation_versions,
            )
            for idx, (ref, pins, _) in enumerate(resolved_targets):
                if pins and reservation_versions.get(ref.address):
                    owner = build_replica_model_uid(model_uid, idx)
                    reserved_gpus.setdefault(ref.address, {})[owner] = pins

        pd_enabled = validate_pd_replica_configs(
            replica_config,
            model_engine,
            model_type,
            allow_shared_cache=bool(kwargs.get("enable_xavier")),
        )
        transport_backend = kwargs.pop(
            "vllm_transfer_backend_type", kwargs.pop("transfer_backend_type", None)
        )
        from ..model.llm.vllm.xavier.transport import normalize_xavier_transport_backend

        transport_backend = normalize_xavier_transport_backend(transport_backend)
        if transport_backend == "nixl" and not pd_enabled:
            raise ValueError("NIXL requires explicit prefill and decode replica roles")
        replica_engines = [
            (cfg.model_engine or model_engine or "").lower()
            for cfg in replica_config or []
        ]
        if "strata" in (replica_engines or [(model_engine or "").lower()]):
            if n_worker != 1 or pd_enabled or kwargs.get("enable_xavier"):
                raise ValueError(
                    "Strata requires one worker per replica and uses its own KV cache"
                )
        vllm_pd = pd_enabled and set(replica_engines) == {"vllm"}
        if vllm_pd:
            assert replica_config is not None
            resolve_pd_block_size(replica_config, kwargs)
        heterogeneous_pd = pd_enabled and len(set(replica_engines)) > 1
        heterogeneous_cache = not pd_enabled and len(set(replica_engines)) > 1
        if heterogeneous_cache and (n_worker != 1 or transport_backend != "xavier"):
            raise ValueError(
                "Cross-engine shared caching requires one worker per replica and Xavier"
            )
        if (model_engine or "").lower() == "trt-llm" and n_worker != 1:
            raise ValueError("TRT-LLM currently requires one worker per replica")
        host_handoff = heterogeneous_pd and "mlx" in replica_engines
        if (
            pd_enabled
            and not heterogeneous_pd
            and any(cfg.model_engine for cfg in replica_config or [])
        ):
            model_engine = next(
                cfg.model_engine for cfg in replica_config or [] if cfg.model_engine
            )
        if heterogeneous_pd and transport_backend != "xavier":
            raise ValueError(
                "Cross-engine PD requires Xavier transport"
                if host_handoff
                else "Cross-engine PD requires Xavier GPU transport"
            )
        # Xavier-related
        from ..model.llm.xavier.backends.config import normalize_cache_backend

        cache_backend, cache_backend_config = normalize_cache_backend(
            kwargs.pop("xavier_cache_backend", None),
            kwargs.pop("xavier_cache_backend_config", None),
        )
        requested_xavier = bool(kwargs.pop("enable_xavier", False))
        pd_history = pd_enabled and cache_backend == "lmcache"
        pd_mlx_prefill = pd_enabled and any(
            cfg.role == "prefill" and engine == "mlx"
            for cfg, engine in zip(replica_config or [], replica_engines)
        )
        if cache_backend != "native" and (
            not (requested_xavier or pd_enabled)
            or not pd_enabled
            and (model_engine or "").lower() not in {"vllm", "sglang", "trt-llm", "mlx"}
            or model_type not in (None, "LLM")
            or not pd_enabled
            and any(
                engine != (model_engine or "").lower() for engine in replica_engines
            )
            or transport_backend != "xavier"
            or kwargs.get("xavier_gpu_cache_bytes") is not None
            and kwargs["xavier_gpu_cache_bytes"] != 0
            or kwargs.get("xavier_cache_bytes") is not None
            and not pd_mlx_prefill
        ):
            raise ValueError(
                "The LMCache backend requires enable_xavier with ordinary "
                "vLLM V1, SGLang, TRT-LLM or MLX replicas, or Xavier P/D roles, "
                "and backend cpu_bytes for history instead of native cache budgets"
            )
        if pd_history and set(replica_engines) != {"mlx"}:
            # The existing canonical GPU/host handoff works for homogeneous
            # groups too, and lets P's independent history use portable pages.
            heterogeneous_pd = True
            host_handoff = "mlx" in replica_engines
        cache_namespace = gen_random_string(32) if cache_backend != "native" else None
        shared_cache_backend = (
            {
                "name": cache_backend,
                "config": cache_backend_config,
                "namespace": cache_namespace,
            }
            if cache_backend != "native"
            else None
        )
        mlx_xavier = (
            (requested_xavier or pd_enabled)
            and transport_backend == "xavier"
            and (model_engine or "").lower() == "mlx"
            and not heterogeneous_pd
            and not heterogeneous_cache
        )
        if (
            (requested_xavier or pd_enabled)
            and (model_engine or "").lower() == "mlx"
            and not heterogeneous_pd
            and not heterogeneous_cache
        ):
            if transport_backend != "xavier":
                raise ValueError("MLX Xavier requires the xavier transport")
            if (
                model_type not in (None, "LLM")
                or model_format != "mlx"
                or quantization not in (None, "none", "fp16", "bf16")
            ):
                raise ValueError("MLX Xavier requires unquantized MLX text weights")
            if policy is None:
                kwargs["_xavier_cache_config"] = {
                    "address": (service_address or model_service_address(self)),
                    "uid": f"xavier-cache-{model_uid}",
                }
            elif cache_backend != "native":
                raise ValueError("MLX replica handoff requires native Xavier storage")
        sglang_xavier = (
            (requested_xavier or pd_enabled)
            and transport_backend == "xavier"
            and model_engine is not None
            and model_engine.lower() == "sglang"
            and not heterogeneous_pd
            and not heterogeneous_cache
        )
        sglang_nixl = (
            pd_enabled
            and transport_backend == "nixl"
            and model_engine is not None
            and model_engine.lower() == "sglang"
        )
        trt_engine = (model_engine or "").lower() == "trt-llm"
        trt_xavier = (
            (requested_xavier or pd_enabled)
            and trt_engine
            and transport_backend == "xavier"
            and not heterogeneous_pd
            and not heterogeneous_cache
        )
        trt_nixl = pd_enabled and trt_engine and transport_backend == "nixl"
        if trt_xavier or trt_nixl:
            if (
                model_type not in (None, "LLM")
                or model_format not in (None, "pytorch")
                or quantization not in (None, "none")
                or n_worker != 1
            ):
                raise ValueError(
                    "TRT-LLM P/D and Xavier require unquantized PyTorch LLM weights and one worker per replica"
                )
        if trt_nixl and requested_xavier:
            raise ValueError("TRT-LLM native NIXL cannot also enable Xavier")
        if trt_xavier and policy is None:
            kwargs["_xavier_cache_config"] = {
                "address": (service_address or model_service_address(self)),
                "uid": f"xavier-cache-{model_uid}",
            }
        if sglang_nixl and (requested_xavier or n_worker != 1):
            raise ValueError(
                "SGLang native NIXL requires one worker per replica without enable_xavier"
            )
        enable_xavier: bool = (
            (requested_xavier or pd_enabled)
            and transport_backend == "xavier"
            and model_engine is not None
            and model_engine.lower() == "vllm"
            and not heterogeneous_pd
            and not heterogeneous_cache
        )
        policy_xavier = policy is not None and (
            enable_xavier or sglang_xavier or trt_xavier or mlx_xavier
        )
        replica_handoff = policy_xavier and not pd_enabled and n_worker == 1
        if policy_xavier and not replica_handoff:
            raise ValueError(
                "Xavier with replica autoscaling requires ordinary single-worker "
                "vLLM, SGLang, TRT-LLM or MLX replicas"
            )
        if replica_handoff:
            control = self._controller_control
            if control is not None and (
                getattr(control.authority, "supports_model_service_recovery", False)
                is not True
                or not callable(
                    getattr(control.authority, "destroy_model_service", None)
                )
            ):
                raise ValueError(
                    "Xavier scale-in with controller failover requires "
                    "model service recovery and session-fenced destroy_model_service"
                )
            if cache_backend_config.get("l2_backend", "filesystem") != "filesystem":
                raise ValueError("Autoscaled LMCache requires filesystem L2 storage")
            if getattr(provider, "SUPPORTS_XAVIER_SCALE_IN", False) is not True:
                raise ValueError(
                    "Xavier scale-in requires a replica policy provider "
                    "with Xavier scale-in handoff support"
                )
        cache_bytes = kwargs.pop("xavier_cache_bytes", None)
        if replica_handoff and cache_backend == "native" and cache_bytes is None:
            cache_bytes = 512 * 1024**2
        xavier_tp = kwargs.get("tensor_parallel_size")
        if xavier_tp is None:
            gpu_indices, gpu_count = (
                resolved_targets[0][1:] if resolved_targets else (gpu_idx, n_gpu)
            )
            xavier_tp = (
                len(gpu_indices)
                if isinstance(gpu_indices, list) and gpu_indices
                else gpu_count if isinstance(gpu_count, int) else 1
            )
        vllm_sharded_lmcache = (
            shared_cache_backend is not None
            and enable_xavier
            and not pd_enabled
            and not replica_handoff
            and kwargs.get("xavier_gpu_cache_bytes") is None
            and (
                int(xavier_tp) > 1
                or int(kwargs.get("pipeline_parallel_size") or n_worker or 1) > 1
            )
        )
        # The byte tier transports complete engine-owned hybrid checkpoints.
        # Parallel vLLM replicas use rank-sharded snapshots instead.
        if (
            shared_cache_backend
            and enable_xavier
            and not pd_enabled
            and not vllm_sharded_lmcache
            and (
                replica_handoff
                or replica == 1
                or kwargs.get("xavier_gpu_cache_bytes") == 0
            )
        ):
            cache_bytes = cache_backend_config["cpu_bytes"]
            if not replica_handoff:
                kwargs.setdefault("xavier_gpu_cache_bytes", 0)
        vllm_cpu_prefix = enable_xavier and not pd_enabled and cache_bytes is not None
        mlx_prefill = host_handoff and pd_mlx_prefill
        if cache_bytes is not None and (
            not (
                heterogeneous_cache
                or vllm_cpu_prefix
                or mlx_xavier
                or mlx_prefill
                or trt_xavier
                and not pd_enabled
                or sglang_xavier
                and not pd_enabled
            )
            or type(cache_bytes) is not int
            or cache_bytes <= 0
        ):
            raise ValueError(
                "xavier_cache_bytes requires Xavier shared CPU caching and a positive integer"
            )
        if sglang_xavier and n_worker != 1:
            raise ValueError(
                "SGLang Xavier requires the xavier transport and one worker per replica"
            )
        # Plain SGLang replica sharing stores the engine's own host pools, so
        # quantized and tensor-parallel checkpoints are validated by the engine.
        sglang_pool_sharing = sglang_xavier and not pd_enabled
        if sglang_pool_sharing and model_format not in (
            None,
            "pytorch",
            "fp8",
            "fp4",
            "gptq",
            "awq",
            "bnb",
        ):
            raise ValueError(
                "SGLang Xavier requires PyTorch, FP8, FP4, GPTQ, AWQ or bitsandbytes weights"
            )
        if sglang_xavier or heterogeneous_pd or heterogeneous_cache:
            if model_type not in (None, "LLM") or (
                not sglang_pool_sharing
                and (
                    (
                        not host_handoff
                        and not heterogeneous_cache
                        and model_format not in (None, "pytorch")
                    )
                    or quantization not in (None, "none")
                )
            ):
                raise ValueError(
                    "Cross-engine Xavier sharing requires unquantized LLM weights"
                    if heterogeneous_cache
                    else (
                        "Cross-engine Xavier PD requires unquantized PyTorch LLM weights"
                        if heterogeneous_pd
                        else "SGLang Xavier requires unquantized PyTorch LLM weights"
                    )
                )
            if host_handoff or heterogeneous_cache:
                for cfg, engine in zip(replica_config or [], replica_engines):
                    replica_format = cfg.engine_config.get("model_format", model_format)
                    allowed_formats = ("mlx",) if engine == "mlx" else (None, "pytorch")
                    if replica_format not in allowed_formats:
                        raise ValueError(
                            "Cross-engine sharing requires PyTorch CUDA and MLX Metal weights"
                            if heterogeneous_cache
                            else "NVIDIA/MLX PD requires PyTorch NVIDIA and MLX Metal weights"
                        )
        if sglang_xavier and not replica_handoff:
            kwargs["_xavier_cache_config"] = {
                "address": (service_address or model_service_address(self)),
                "uid": f"xavier-cache-{model_uid}",
                # Replicas may share a host; each sizes its HiCache pool alone.
                "replicas": replica,
            }
        if (
            shared_cache_backend
            and (sglang_xavier or trt_xavier)
            and not replica_handoff
        ):
            kwargs["_xavier_cache_config"]["read_timeout"] = cache_backend_config[
                "read_timeout"
            ]
        from ..model.llm.xavier.transport import validate_gpu_cache_budget

        gpu_cache_bytes = validate_gpu_cache_budget(
            kwargs.pop("xavier_gpu_cache_bytes", None),
            enable_xavier
            or (sglang_xavier or trt_xavier)
            and pd_enabled
            or heterogeneous_pd,
            replica,
        )
        if (
            sglang_xavier or trt_xavier or heterogeneous_pd
        ) and gpu_cache_bytes not in (
            None,
            0,
        ):
            raise ValueError(
                "Cross-engine Xavier GPU PD does not yet support retained GPU history"
                if heterogeneous_pd
                else f"{model_engine} Xavier GPU PD does not yet support retained GPU history"
            )
        if vllm_cpu_prefix and gpu_cache_bytes not in (None, 0):
            raise ValueError(
                "vLLM hybrid CPU caching can only be combined with xavier_gpu_cache_bytes=0"
            )
        if pd_enabled and enable_xavier and gpu_cache_bytes is None:
            gpu_cache_bytes = 256 * 1024 * 1024
        store_address = None
        store_port = None
        world_size = None
        if (
            enable_xavier
            and replica <= 1
            and gpu_cache_bytes != 0
            and not vllm_sharded_lmcache
            and not replica_handoff
        ):
            logger.warning("Disabling single-replica Xavier without GPU prefix mode.")
            enable_xavier = False
        use_xavier_collective = (
            enable_xavier
            and not replica_handoff
            and (not vllm_cpu_prefix or gpu_cache_bytes == 0)
        )
        if use_xavier_collective:
            world_size = replica + 1

        model_size = str(model_size_in_billions) if model_size_in_billions else ""
        logger.debug(
            f"Enter launch_builtin_model, model_uid: {model_uid}, model_name: {model_name}, model_size: {model_size}, "
            f"model_format: {model_format}, quantization: {quantization}, replica: {replica}, enable_xavier: {enable_xavier}, "
            f"worker_ip: {worker_ip}, kwargs: {kwargs}"
        )

        async def _launch_one_model(
            worker_ref,
            _replica_model_uid,
            rank: int,
            target_gpu_idx=None,
            replica_n_gpu=None,
            replica_uid=None,
        ):
            assert model_uid is not None
            if _replica_model_uid in self._replica_model_uid_to_worker:
                raise ValueError(
                    f"Model is already in the model list, uid: {_replica_model_uid}"
                )

            nonlocal store_address
            nonlocal store_port

            # Calculate replica_id for status tracking
            replica_id = rank - 1

            # Resolve the GPU indexes early so they can be recorded in the
            # CREATING status below. Xavier rank 0 is the coordinator and does
            # not allocate replica GPUs.
            replica_gpu_idx = target_gpu_idx
            if replica_gpu_idx is None and not (use_xavier_collective and rank == 0):
                replica_gpu_idx = assign_replica_gpu(
                    _replica_model_uid, replica, gpu_idx
                )

            # Initialize replica status
            import time

            if rank > 0:
                await self._status_guard_ref.update_replica_status(
                    model_uid,
                    replica_id,
                    {
                        "replica_model_uid": _replica_model_uid,
                        "worker_address": worker_ref.address,
                        "status": LaunchStatus.CREATING.name,
                        "created_ts": int(time.time()),
                        "replica_uid": replica_uid,
                        "gpu_idx": replica_gpu_idx,
                    },
                )
            xavier_config = (
                {
                    "block_tracker_uid": self._block_tracker_mapping[model_uid].uid,
                    "block_tracker_address": self._block_tracker_mapping[
                        model_uid
                    ].address,
                    "rank": rank,
                    "role": (
                        replica_config[rank - 1].role
                        if pd_enabled and rank and replica_config is not None
                        else "hybrid"
                    ),
                    "vllm_transfer_backend_type": transport_backend,
                    "world_size": world_size,
                    "gpu_cache_bytes": gpu_cache_bytes,
                    "store_address": store_address,
                    "store_port": store_port,
                }
                if use_xavier_collective
                else None
            )

            if vllm_cpu_prefix or replica_handoff:
                cache_ref = self._xavier_cache_mapping[model_uid]
                xavier_config = xavier_config or {}
                xavier_config["cpu_prefix_cache"] = {
                    "address": cache_ref.address,
                    "uid": cache_ref.uid,
                    "capacity_bytes": cache_bytes,
                }
                if replica_handoff:
                    flag = (
                        "native_scale_in"
                        if cache_backend == "native"
                        else "autoscaling_lmcache"
                    )
                    xavier_config[flag] = True
                    pool_config = xavier_config["cpu_prefix_cache"]
                    if sglang_xavier:
                        assert policy is not None
                        # Scale-out reuses this budget. The initial placement
                        # count is not an upper bound for automatic sizing.
                        pool_config["replicas"] = policy.dict().get("max_replicas")
                    if shared_cache_backend and (sglang_xavier or trt_xavier):
                        pool_config.update(
                            capacity_bytes=cache_backend_config["cpu_bytes"],
                            read_timeout=cache_backend_config["read_timeout"],
                        )

            if (
                xavier_config is not None
                and cache_backend != "native"
                and not replica_handoff
            ):
                xavier_config["cache_backend"] = {
                    "name": cache_backend,
                    "config": cache_backend_config,
                    "namespace": f"{cache_namespace}-{rank}",
                }

            if use_xavier_collective and rank == 0:
                self._initial_model_launches[model_uid].workers[_replica_model_uid] = [
                    worker_ref
                ]
                rank0_address, _port = await worker_ref.launch_rank0_model(
                    _replica_model_uid, xavier_config
                )
                store_address = self._get_worker_host(rank0_address)
                store_port = _port

                self._replica_model_uid_to_worker[_replica_model_uid] = worker_ref
                return rank0_address

            nonlocal model_type

            # LLM as default for compatibility
            model_type = model_type or "LLM"

            # Track this worker as launching so reverse-channel dead
            # detection is exempted during long model downloads.
            _addr = worker_ref.address
            self._workers_launching[_addr] = self._workers_launching.get(_addr, 0) + 1

            replica_kwargs = dict(kwargs)
            replica_engine = model_engine
            replica_path = model_path
            replica_format = model_format
            replica_quantization = quantization
            if pd_enabled or heterogeneous_cache:
                assert replica_config is not None
                cfg = replica_config[rank - 1]
                replica_engine = cfg.model_engine or model_engine
                replica_kwargs.update(cfg.engine_config)
                if vllm_pd:
                    # Role overrides may contain null, so apply the shared
                    # size after merging them.
                    if "block_size" in kwargs:
                        replica_kwargs["block_size"] = kwargs["block_size"]
                    else:
                        replica_kwargs.pop("block_size", None)
                replica_path = replica_kwargs.pop("model_path", model_path)
                replica_format = replica_kwargs.pop("model_format", model_format)
            if heterogeneous_cache:
                if (
                    replica_engine or ""
                ).lower() == "mlx" and "trt-llm" in replica_engines:
                    replica_quantization = "bf16"
                replica_kwargs["_xavier_cache_config"] = {
                    "address": (service_address or model_service_address(self)),
                    "uid": f"xavier-cache-{model_uid}",
                    "shared_prefix": True,
                    "writer": f"{model_uid}-{rank}-{uuid.uuid4().hex}",
                    "logical_dtype": (
                        "bfloat16" if "trt-llm" in replica_engines else "float16"
                    ),
                    "capacity_bytes": cache_bytes or 512 * 1024**2,
                }
            if heterogeneous_pd:
                if (
                    replica_engine or ""
                ).lower() == "mlx" and "trt-llm" in replica_engines:
                    # Select the unquantized MLX registry entry; the checkpoint
                    # itself remains byte-identical to the CUDA replica.
                    replica_quantization = "bf16"
                assert replica_config is not None
                from ..model.llm.xavier.transport import get_transport_host

                replica_kwargs["_xavier_cache_config"] = {
                    "address": (service_address or model_service_address(self)),
                    "uid": f"xavier-cache-{model_uid}",
                    "role": replica_config[rank - 1].role,
                    "rank": rank,
                    "host": get_transport_host(worker_ref.address),
                    "heterogeneous": True,
                    "logical_dtype": (
                        "bfloat16" if "trt-llm" in replica_engines else "float16"
                    ),
                    "gpu_cache_bytes": 0,
                    "host_handoff": host_handoff,
                }
            if (sglang_xavier or trt_xavier) and pd_enabled:
                assert replica_config is not None
                from ..model.llm.xavier.transport import get_transport_host

                replica_kwargs["_xavier_cache_config"] = {
                    **kwargs["_xavier_cache_config"],
                    "role": replica_config[rank - 1].role,
                    "rank": rank,
                    "host": get_transport_host(worker_ref.address),
                }
            elif mlx_xavier and pd_enabled:
                assert replica_config is not None
                replica_kwargs["_xavier_cache_config"] = {
                    **kwargs["_xavier_cache_config"],
                    "role": replica_config[rank - 1].role,
                }
            if pd_enabled and transport_backend == "nixl":
                assert replica_config is not None
                replica_kwargs["_nixl_config"] = {
                    "role": replica_config[rank - 1].role,
                }
                if sglang_nixl:
                    from ..model.llm.xavier.transport import get_transport_host

                    replica_kwargs["_nixl_config"]["host"] = get_transport_host(
                        worker_ref.address
                    )
            try:
                if pd_history and cfg.role == "prefill":
                    from ..model.llm.xavier.history import XavierHistoryProxy

                    history = self._xavier_history_mapping[model_uid][0]
                    proxy = await SupervisorActor._create_model_service_actor(
                        self,
                        XavierHistoryProxy,
                        {"address": history.address, "uid": history.uid},
                        cache_backend_config["cpu_bytes"],
                        read_timeout=cache_backend_config["read_timeout"],
                        address=worker_ref.address,
                        uid=f"xavier-history-proxy-{model_uid}-{rank}",
                    )
                    self._xavier_history_mapping[model_uid].append(proxy)
                    replica_kwargs["_xavier_cache_config"]["prefix_cache"] = {
                        "address": proxy.address,
                        "uid": f"xavier-history-proxy-{model_uid}-{rank}",
                        "capacity_bytes": cache_backend_config["cpu_bytes"],
                        "shared_prefix": True,
                        "writer": f"{model_uid}-{rank}-{uuid.uuid4().hex}",
                        "write_behind": True,
                        "read_timeout": cache_backend_config["read_timeout"],
                    }
                if (
                    heterogeneous_pd
                    and (replica_engine or "").lower() == "mlx"
                    and cfg.role == "prefill"
                ):
                    from ..model.llm.xavier.backends.bytes.pd import XavierHostPDSource

                    source_uid = f"xavier-host-pd-{model_uid}-{rank}"
                    source = await SupervisorActor._create_model_service_actor(
                        self,
                        XavierHostPDSource,
                        self._xavier_cache_mapping[model_uid],
                        rank,
                        capacity_bytes=cache_bytes or 512 * 1024**2,
                        address=worker_ref.address,
                        uid=source_uid,
                    )
                    self._xavier_source_mapping.setdefault(model_uid, []).append(source)
                    replica_kwargs["_xavier_cache_config"].update(
                        source_address=source.address, source_uid=source_uid
                    )
                self._initial_model_launches[model_uid].workers[_replica_model_uid] = [
                    worker_ref
                ]
                if policy is not None:
                    policy_key = (
                        "_embedding_autoscaling"
                        if (model_type or "").lower() == "embedding"
                        else "_replica_autoscaling"
                    )
                    replica_kwargs[policy_key] = policy.dict()
                launch_n_gpu = n_gpu if replica_n_gpu is None else replica_n_gpu
                if replica_n_gpu == 0:
                    launch_n_gpu = None
                if replica_gpu_idx is None and launch_n_gpu:
                    _set_gpu_reservations(
                        replica_kwargs,
                        reservation_versions.get(_addr, 0),
                        reserved_gpus.get(_addr, {}),
                    )
                subpool_address = await worker_ref.launch_builtin_model(
                    model_uid=_replica_model_uid,
                    model_name=model_name,
                    model_size_in_billions=model_size_in_billions,
                    model_format=replica_format,
                    quantization=replica_quantization,
                    model_engine=replica_engine,
                    model_type=model_type,
                    n_gpu=launch_n_gpu,
                    request_limits=request_limits,
                    peft_model_config=peft_model_config,
                    gpu_idx=replica_gpu_idx,
                    download_hub=download_hub,
                    model_path=replica_path,
                    enable_virtual_env=enable_virtual_env,
                    virtual_env_packages=virtual_env_packages,
                    virtual_env_find_links=virtual_env_find_links,
                    virtual_env_index_url=virtual_env_index_url,
                    virtual_env_extra_index_urls=virtual_env_extra_index_urls,
                    envs=envs,
                    xavier_config=xavier_config,
                    **replica_kwargs,
                )
                # Track the worker before waiting so a failed load is cleaned up.
                # Worker.get_model rejects requests until wait_for_load completes.
                self._replica_model_uid_to_worker[_replica_model_uid] = worker_ref
                capabilities = await worker_ref.wait_for_load(_replica_model_uid)
                if heterogeneous_cache:
                    if capabilities is None:  # Retained Worker predating snapshots.
                        capabilities = await retained_capabilities(
                            worker_ref, _replica_model_uid
                        )
                    replica_info.replica_capabilities[replica_id] = capabilities

                # Update replica status to READY
                await self._status_guard_ref.update_replica_status(
                    model_uid, replica_id, {"status": LaunchStatus.READY.name}
                )
                return subpool_address
            except Exception as e:
                # Update replica status to ERROR
                await self._status_guard_ref.update_replica_status(
                    model_uid,
                    replica_id,
                    {"status": LaunchStatus.ERROR.name, "error_message": str(e)},
                )
                raise
            finally:
                # Decrement launching counter
                _cnt = self._workers_launching.get(_addr, 1) - 1
                if _cnt <= 0:
                    self._workers_launching.pop(_addr, None)
                else:
                    self._workers_launching[_addr] = _cnt

        async def _launch_model():
            nonlocal download_hub
            try:
                if pd_history:
                    from ..model.llm.xavier.backends.bytes.history import (
                        XavierHistoryCacheActor,
                    )

                    history = await SupervisorActor._create_model_service_actor(
                        self,
                        XavierHistoryCacheActor,
                        shared_cache_backend,
                        # CUDA workers host LMCache on Linux, including when the
                        # supervisor/P replica runs on a Mac. All-MLX groups
                        # require a Linux model-service host for LMCache.
                        address=next(
                            (
                                target[0].address
                                for target, engine in zip(
                                    resolved_targets or [], replica_engines
                                )
                                if engine != "mlx"
                            ),
                            service_address or model_service_address(self),
                        ),
                        uid=f"xavier-history-{model_uid}",
                    )
                    self._xavier_history_mapping[model_uid] = [history]
                if heterogeneous_cache or vllm_cpu_prefix or replica_handoff:
                    from ..model.llm.xavier.backends.bytes.storage import (
                        XavierBytesCacheActor,
                    )

                    cache_actor_class = XavierBytesCacheActor
                    if replica_handoff and trt_xavier:
                        from ..model.llm.trt_llm.scale_in import (
                            TRTLMCacheActor,
                            TRTReplicaCacheActor,
                        )

                        cache_actor_class = (
                            TRTLMCacheActor
                            if shared_cache_backend
                            else TRTReplicaCacheActor
                        )
                    elif shared_cache_backend:
                        from ..model.llm.xavier.backends.bytes.history import (
                            XavierHistoryCacheActor,
                        )

                        cache_actor_class = XavierHistoryCacheActor
                    elif replica_handoff:
                        from ..model.llm.xavier.backends.bytes.storage import (
                            XavierReplicaCacheActor,
                        )

                        cache_actor_class = XavierReplicaCacheActor
                    elif (
                        vllm_cpu_prefix
                        and not shared_cache_backend
                        and not heterogeneous_cache
                    ):
                        from ..model.llm.xavier.backends.bytes.hybrid import (
                            XavierHybridCacheActor,
                        )

                        cache_actor_class = XavierHybridCacheActor

                    cache_ref = await SupervisorActor._create_model_service_actor(
                        self,
                        cache_actor_class,
                        **(
                            {"cache_backend": shared_cache_backend}
                            if shared_cache_backend
                            else {"capacity_bytes": cache_bytes or 512 * 1024**2}
                        ),
                        address=(service_address or model_service_address(self)),
                        uid=f"xavier-cache-{model_uid}",
                    )
                    self._xavier_cache_mapping[model_uid] = cache_ref
                    if replica_handoff and shared_cache_backend:
                        # A Supervisor upgrade can leave the service pool on
                        # the previous actor class. Keep its constructor wire
                        # compatible and require opt-in before launching workers.
                        try:
                            await xo.wait_for(cache_ref.enable_scale_in(), 30)
                        except AttributeError as exc:
                            raise RuntimeError(
                                "Upgrade the Xavier cache service host to support "
                                "LMCache scale-in"
                            ) from exc
                if heterogeneous_pd:
                    from ..model.llm.sglang.xavier.directory import XavierPDDirectory

                    cache_ref = await SupervisorActor._create_model_service_actor(
                        self,
                        XavierPDDirectory,
                        address=(service_address or model_service_address(self)),
                        uid=f"xavier-cache-{model_uid}",
                    )
                    if not hasattr(self, "_xavier_cache_mapping"):
                        self._xavier_cache_mapping = {}
                    self._xavier_cache_mapping[model_uid] = cache_ref
                if (sglang_xavier or mlx_xavier or trt_xavier) and not replica_handoff:
                    if mlx_xavier:
                        from ..model.llm.xavier.backends.bytes.storage import (
                            XavierBytesCacheActor,
                        )

                        cache_actor_class = XavierBytesCacheActor
                        if shared_cache_backend and not pd_enabled:
                            from ..model.llm.xavier.backends.bytes.history import (
                                XavierHistoryCacheActor,
                            )

                            cache_actor_class = XavierHistoryCacheActor

                        cache_ref = await SupervisorActor._create_model_service_actor(
                            self,
                            cache_actor_class,
                            **(
                                {"cache_backend": shared_cache_backend}
                                if shared_cache_backend and not pd_enabled
                                else {
                                    "capacity_bytes": cache_bytes or 512 * 1024 * 1024
                                }
                            ),
                            address=(service_address or model_service_address(self)),
                            uid=kwargs["_xavier_cache_config"]["uid"],
                        )
                    elif pd_enabled:
                        from ..model.llm.sglang.xavier.directory import (
                            XavierPDDirectory,
                        )

                        cache_ref = await SupervisorActor._create_model_service_actor(
                            self,
                            XavierPDDirectory,
                            address=(service_address or model_service_address(self)),
                            uid=kwargs["_xavier_cache_config"]["uid"],
                        )
                    else:
                        from ..model.llm.xavier.backends.torch.storage import (
                            XavierCacheActor,
                        )

                        cache_ref = await SupervisorActor._create_model_service_actor(
                            self,
                            XavierCacheActor,
                            capacity_bytes=(
                                cache_backend_config["cpu_bytes"]
                                if shared_cache_backend
                                else cache_bytes or 512 * 1024 * 1024
                            ),
                            **(
                                {"cache_backend": shared_cache_backend}
                                if shared_cache_backend
                                else {}
                            ),
                            address=(service_address or model_service_address(self)),
                            uid=kwargs["_xavier_cache_config"]["uid"],
                        )
                    self._xavier_cache_mapping[model_uid] = cache_ref
                if use_xavier_collective:
                    from ..model.llm.xavier.block_tracker import BlockTracker
                    from ..model.llm.xavier.collective_manager import CollectiveManager

                    self._block_tracker_mapping[model_uid] = (
                        await SupervisorActor._create_model_service_actor(
                            self,
                            BlockTracker,
                            address=(service_address or model_service_address(self)),
                            uid=f"{BlockTracker.default_uid()}-{model_uid}",
                        )
                    )
                    self._collective_manager_mapping[model_uid] = (
                        await SupervisorActor._create_model_service_actor(
                            self,
                            CollectiveManager,
                            address=(service_address or model_service_address(self)),
                            model_uid=model_uid,
                            uid=f"{CollectiveManager.default_uid()}-{model_uid}",
                        )
                    )
                strategy = None
                device = kwargs.get("device")
                cpu_placement = cpu_only or (
                    gpu_idx is None
                    and isinstance(device, str)
                    and device.lower().startswith("cpu")
                )
                use_gpu = not (
                    cpu_placement
                    or n_gpu is None
                    or (isinstance(n_gpu, int) and n_gpu <= 0)
                )
                if gpu_idx is None and use_gpu:
                    strategy_name = (XINFERENCE_LAUNCH_STRATEGY or "").lower()
                    normalized = strategy_name.replace("-", "_")
                    if normalized in ("idlefirst", "idle_first_launch_strategy"):
                        strategy = IdleFirstLaunchStrategy(self._worker_status)
                    else:
                        logger.debug(
                            "Launch strategy %s not recognized, fallback to load-first",
                            strategy_name,
                        )
                worker_candidates = []
                if resolved_targets is None:
                    # Pre-fetch worker loads for balanced scheduling

                    if target_worker_refs:
                        workers = target_worker_refs
                    else:
                        workers = list(self._worker_address_to_worker.values())

                    if not workers:
                        raise RuntimeError("No available worker found")

                    # Fetch loads in parallel to minimize latency
                    counts = await asyncio.gather(
                        *[w.get_model_count() for w in workers],
                        return_exceptions=True,
                    )
                    # Fetch per-worker GPU allocation snapshots for visibility/scheduling.
                    allocations = (
                        [None] * len(workers)
                        if cpu_placement
                        else await asyncio.gather(
                            *[w.get_gpu_allocation_status() for w in workers],
                            return_exceptions=True,
                        )
                    )

                    for w_ref, count, alloc in zip(workers, counts, allocations):
                        if isinstance(count, Exception):
                            logger.warning(
                                f"Failed to get model count from worker: {count}"
                            )
                            continue
                        if isinstance(alloc, Exception):
                            from ..extensions import get_extensions

                            log = logger.warning if get_extensions() else logger.debug
                            log(
                                "Failed to fetch GPU allocation snapshot from worker %s: %s",
                                w_ref.address,
                                alloc,
                            )
                            if get_extensions():
                                continue
                            alloc = None
                        reservation_versions[w_ref.address] = _reservation_version(
                            alloc
                        )
                        worker_candidates.append(
                            {
                                "ref": w_ref,
                                "count": count,
                                "alloc": (
                                    _placement_snapshot(alloc, kwargs, envs)
                                    if isinstance(alloc, dict)
                                    else alloc
                                ),
                            }
                        )

                    if not worker_candidates:
                        raise RuntimeError("No available worker found")

                    logger.debug(
                        f"Worker candidates for {model_uid}: {[{'addr': c['ref'].address, 'count': c['count']} for c in worker_candidates]}"
                    )
                    logger.debug(
                        "GPU allocation snapshots: %s",
                        [
                            {"addr": c["ref"].address, "alloc": c.get("alloc")}
                            for c in worker_candidates
                        ],
                    )

                # Pre-check: ensure no replica uid already exists before entering
                # asyncio.gather, preventing partial-deploy-then-rollback.
                for _pre_check_uid in iter_replica_model_uid(model_uid, replica):
                    if _pre_check_uid in self._replica_model_uid_to_worker:
                        raise ValueError(
                            f"Model is already in the model list, uid: {_pre_check_uid}"
                        )

                def plan_placements(worker_candidates, strategy, *, retry=False):
                    placements: List[
                        Tuple[
                            int,
                            str,
                            xo.ActorRefType["WorkerActor"],
                            Optional[List[int]],
                            Optional[Union[int, str]],
                        ]
                    ] = []
                    for _idx, rep_model_uid in enumerate(
                        iter_replica_model_uid(model_uid, replica)
                    ):
                        if resolved_targets is not None:
                            worker_ref, target_gpu_idx, target_n_gpu = resolved_targets[
                                _idx
                            ]
                            logger.debug(
                                f"Replica {_idx} pinned by replica_config to "
                                f"{worker_ref.address} (gpu_idx: {target_gpu_idx})"
                            )
                        else:
                            replica_candidates = (
                                SupervisorActor._filter_gpu_worker_candidates(
                                    worker_candidates, n_gpu
                                )
                                if gpu_idx is None and use_gpu
                                else worker_candidates
                            )
                            if strategy is not None:
                                target_n_gpu = n_gpu
                                requested_gpu = (
                                    n_gpu if isinstance(n_gpu, int) else None
                                )
                                worker_ref, target_gpu_idx = strategy.select_worker(
                                    replica_candidates, n_gpu=requested_gpu
                                )
                                current_count = None
                                for candidate in replica_candidates:
                                    if candidate["ref"] == worker_ref:
                                        candidate["count"] += 1
                                        current_count = candidate["count"]
                                        break
                                logger.debug(
                                    f"Replica {_idx} assigned to {worker_ref.address} (count: {current_count})"
                                )
                            else:
                                target_n_gpu = n_gpu
                                replica_candidates.sort(
                                    key=lambda x: (x["count"], x["ref"].address)
                                )
                                best_candidate = replica_candidates[0]
                                worker_ref = best_candidate["ref"]
                                target_gpu_idx = None
                                best_candidate["count"] += 1
                                if (
                                    gpu_idx is None
                                    and use_gpu
                                    and best_candidate["alloc"]
                                ):
                                    reserve_free_gpu_slots(
                                        best_candidate["alloc"],
                                        n_gpu if isinstance(n_gpu, int) else 1,
                                    )
                                logger.debug(
                                    f"Replica {_idx} assigned to {worker_ref.address} (count: {best_candidate['count']})"
                                )
                        refs = self._model_uid_to_replica_info[
                            model_uid
                        ].replica_to_worker_refs[_idx]
                        if retry:
                            refs.clear()
                        refs.append(worker_ref)
                        placements.append(
                            (
                                _idx,
                                rep_model_uid,
                                worker_ref,
                                target_gpu_idx,
                                target_n_gpu,
                            )
                        )

                    return placements

                # Only idle-first topology scoring can change the Worker set.
                # Snapshot before selection mutates the per-replica load maps.
                resolve_hub = self._resolve_download_hub_from_workers
                if (
                    strategy is not None
                    and replica > 1
                    and isinstance(n_gpu, int)
                    and n_gpu > 1
                    and len(worker_candidates) > 1
                    and any(
                        (c["alloc"] or {}).get("scheduler_topology")
                        for c in worker_candidates
                    )
                ):
                    legacy = []
                    for candidate in worker_candidates:
                        allocation = candidate["alloc"]
                        if allocation:
                            allocation = allocation.copy()
                            allocation.pop("scheduler_topology", None)
                            # Only the local model reservations are mutable.
                            if "models" in allocation:
                                allocation["models"] = copy.deepcopy(
                                    allocation["models"]
                                )
                        legacy.append({**candidate, "alloc": allocation})

                    def retry_without_topology():
                        placements[:] = plan_placements(
                            legacy,
                            IdleFirstLaunchStrategy(self._worker_status),
                            retry=True,
                        )
                        return [item[2] for item in placements]

                    resolve_hub = functools.partial(
                        resolve_hub, fallback=retry_without_topology
                    )

                placements = plan_placements(worker_candidates, strategy)

                download_hub = typing.cast(
                    Optional[Literal["huggingface", "modelscope", "csghub"]],
                    await resolve_hub(
                        [placement[2] for placement in placements],
                        download_hub,
                        model_path,
                    ),
                )

                # Prepare all launch tasks only after every selected worker has
                # agreed on one concrete hub.
                launch_tasks = []
                task_metadata = []  # Store (worker_ref, rep_model_uid, is_rank0, idx)
                for (
                    _idx,
                    rep_model_uid,
                    worker_ref,
                    target_gpu_idx,
                    target_n_gpu,
                ) in placements:
                    if use_xavier_collective and _idx == 0:
                        """
                        Start the rank 0 model actor on the worker that holds the rank 1 replica,
                        solely for constructing the collective communication world.
                        """
                        _uid = model_uid + "-rank0"
                        # For Xavier, rank0 must be launched first, so we await it immediately
                        rank0_address = await _launch_one_model(
                            worker_ref, _uid, 0, target_gpu_idx, target_n_gpu
                        )
                        task_metadata.append(
                            (worker_ref, _uid, True, _idx, rank0_address)
                        )

                    # Add regular replica launch task to parallel batch
                    launch_tasks.append(
                        _launch_one_model(
                            worker_ref,
                            rep_model_uid,
                            _idx + 1,
                            target_gpu_idx,
                            replica_n_gpu=target_n_gpu,
                            replica_uid=replica_uid_map.get(_idx),
                        )
                    )
                    task_metadata.append((worker_ref, rep_model_uid, False, _idx, None))

                # Launch all replicas in parallel
                logger.debug(
                    f"Launching {len(launch_tasks)} replicas in parallel for model {model_uid}"
                )
                results = await asyncio.gather(*launch_tasks, return_exceptions=True)

                # Process results and build worker_refs and rank_addresses
                worker_refs = []
                rank_addresses = []

                # Add rank0 if it exists (Xavier case)
                if use_xavier_collective:
                    rank0_metadata = task_metadata[0]
                    worker_refs.append((rank0_metadata[0], rank0_metadata[1]))
                    rank_addresses.append(rank0_metadata[4])
                    task_metadata = task_metadata[1:]  # Remove rank0 from metadata

                # Process parallel launch results
                for idx, (result, metadata) in enumerate(zip(results, task_metadata)):
                    worker_ref, rep_model_uid, is_rank0, _idx, _ = metadata

                    # CancelledError is a BaseException, not an Exception.
                    if isinstance(result, (Exception, asyncio.CancelledError)):
                        logger.error(
                            f"Failed to launch replica {rep_model_uid}: {result}"
                        )
                        raise result

                    worker_refs.append((worker_ref, rep_model_uid))
                    rank_addresses.append(result)

                # For xavier, start all the vllm instances first,
                # and then start the transfer component,
                # because the transfer actor needs all the rank addresses used for collective communication
                if use_xavier_collective:
                    if vllm_pd:
                        tracker = self._block_tracker_mapping[model_uid]
                        await tracker.validate_direct_kv_dtypes()
                    logger.debug(f"Init transfer component for xavier...")
                    collective_manager_ref = self._collective_manager_mapping[model_uid]
                    tasks = []
                    for worker_ref, rep_model_uid in worker_refs:
                        tasks.append(
                            worker_ref.start_transfer_for_vllm(
                                rep_model_uid, rank_addresses
                            )
                        )
                    # Here you must use asyncio.gather, not a for loop,
                    # or you will get stuck.
                    await asyncio.gather(*tasks)

                    # init collective_manager
                    for idx, addr in enumerate(rank_addresses):
                        await collective_manager_ref.register_rank(
                            idx, addr, update=False
                        )

                    logger.debug(f"Init transfer component for xavier done.")
                if pd_enabled:
                    from .pd_model import PDModelActor

                    pd_ref = await SupervisorActor._create_model_service_actor(
                        self,
                        PDModelActor,
                        model_uid,
                        transport_backend=transport_backend,
                        model_engine=(
                            "heterogeneous" if heterogeneous_pd else model_engine
                        ),
                        handoff_mode="host" if host_handoff else "gpu",
                        mlx_prefill=mlx_prefill,
                        address=(service_address or model_service_address(self)),
                        uid=f"{model_uid}-{PDModelActor.default_uid()}",
                    )
                    # Track the actor before registration so rollback can destroy it.
                    self._pd_model_mapping[model_uid] = pd_ref
                    for idx, rep_model_uid, worker_ref, _, _ in placements:
                        actor = await worker_ref.get_model(model_uid=rep_model_uid)
                        if replica_config[idx].role == "prefill":
                            await pd_ref.add_prefill_actor(
                                rep_model_uid,
                                actor,
                                model_engine=replica_config[idx].model_engine
                                or model_engine,
                            )
                        else:
                            await pd_ref.add_decode_actor(rep_model_uid, actor)
                    self._pd_roles[model_uid] = {
                        idx: cfg.role for idx, cfg in enumerate(replica_config)
                    }
                await SupervisorActor._notify_model_services_changed(self, model_uid)
                if policy is not None:
                    self._start_replica_autoscaler(model_uid, policy, model_type)
            except (Exception, asyncio.CancelledError):
                if self._initial_model_launches[model_uid].cancelling:
                    # The cancellation coordinator owns rollback until every
                    # launch RPC has settled and every initial replica is gone.
                    raise
                await self._fail_initial_model_launch(model_uid)
                raise

        if request_limits is not None and request_limits < 0:
            raise ValueError(
                "The `request_limits` parameter must be greater or equal than 0."
            )

        if (
            await SupervisorActor._status_publication_pending(self, model_uid)
            or model_uid in self._model_uid_to_replica_info
            or model_uid in self._initial_model_launches
        ):
            raise ValueError(f"Model is already in the model list, uid: {model_uid}")
        SupervisorActor._check_manual_drain_released(self, model_uid)
        SupervisorActor._check_model_not_recovering(self, model_uid)
        # Set replica info first for exception handler to terminate model.
        replica_info = self._build_replica_info(replica)
        if heterogeneous_cache:
            replica_info.replica_capabilities = dict.fromkeys(range(replica))
        replica_info.prefill_routing = prefill_routing_enabled(
            model_engine, kwargs.get("prefill_admission")
        )
        self._model_uid_to_replica_info[model_uid] = replica_info
        try:
            service_address = await SupervisorActor._resolve_model_service_address(
                self, model_uid
            )
        except BaseException:
            if self._model_uid_to_replica_info.get(model_uid) is replica_info:
                self._model_uid_to_replica_info.pop(model_uid)
            raise
        if self._model_uid_to_replica_info.get(model_uid) is not replica_info:
            raise ValueError(f"Model launch reservation was removed, uid: {model_uid}")
        if "_xavier_cache_config" in kwargs:
            kwargs["_xavier_cache_config"]["address"] = (
                service_address or model_service_address(self)
            )
        if pd_enabled:
            self._pd_model_mapping[model_uid] = None
        # Redeploy clears any stale unexpected-termination markers for this uid.
        former_claims = SupervisorActor._get_claims(self, model_uid)
        self._clear_unexpected_down_replicas(model_uid)
        instance_info = InstanceInfo(
            model_name=model_name,
            model_uid=model_uid,
            model_version=model_version,
            model_ability=[],
            replica=replica,
            status=LaunchStatus.CREATING.name,
            instance_created_ts=int(time.time()),
        )
        await self._status_guard_ref.set_instance_info(model_uid, instance_info)
        await self._run_initial_model_launch(
            model_uid, _launch_model(), wait_ready, former_claims
        )
        return model_uid

    @functools.wraps(_launch_builtin_model)
    async def launch_builtin_model(self, *args, **kwargs):
        if "model_python_executable" in kwargs:
            raise ValueError(
                "model_python_executable is reserved for internal recovery"
            )
        if "_assistant_setup_id" in kwargs:
            raise ValueError(
                "_assistant_setup_id is reserved for assistant provisioning"
            )
        model_uid = await self._launch_builtin_model(*args, **kwargs)
        # Public launch admits a new instance, unlike trusted autostart replay
        # or history/policy edits of the current instance.
        async with self._autostart_store_lock:
            await asyncio.to_thread(
                self._launch_history_store.clear_launch_runtime, model_uid
            )
        return model_uid

    async def _launch_builtin_sharded_model(
        self,
        model_uid: Optional[str],
        model_name: str,
        model_size_in_billions: Optional[Union[int, str]],
        model_format: Optional[str],
        quantization: Optional[str],
        model_engine: Optional[str],
        model_type: Optional[str],
        replica: int = 1,
        n_gpu: Optional[Union[int, str]] = "auto",
        n_worker: Optional[int] = 1,
        request_limits: Optional[int] = None,
        wait_ready: bool = True,
        model_version: Optional[str] = None,
        peft_model_config: Optional[PeftModelConfig] = None,
        worker_ip: Optional[str] = None,
        gpu_idx: Optional[Union[int, List[int]]] = None,
        download_hub: Optional[
            Literal["auto", "huggingface", "modelscope", "csghub"]
        ] = None,
        model_path: Optional[str] = None,
        enable_virtual_env: Optional[bool] = None,
        virtual_env_packages: Optional[List[str]] = None,
        envs: Optional[Dict[str, str]] = None,
        virtual_env_find_links: Optional[List[str]] = None,
        virtual_env_index_url: Optional[str] = None,
        virtual_env_extra_index_urls: Optional[List[str]] = None,
        **kwargs,
    ):
        n_worker = normalize_n_worker(n_worker)
        if model_uid is not None:
            await self._recover_failed_initial_model_launch(model_uid)
        available_workers = []
        # search workers if registered
        tasks = []
        if not worker_ip:
            all_workers = list(self._worker_address_to_worker)
            for worker in all_workers:
                tasks.append(
                    self._worker_address_to_worker[worker].get_model_registration(
                        model_type, model_name
                    )
                )
            res = await asyncio.gather(*tasks)
            for worker, res in zip(all_workers, res):
                # check regi
                if res:
                    available_workers.append(worker)
            if not available_workers:
                # no registration, use all workers
                available_workers = all_workers
        else:
            available_workers = self._resolve_worker_addresses(worker_ip)

        # Validation of n_worker, intercept if it is greater than the available workers.
        if n_worker > len(available_workers):  # type: ignore
            raise ValueError(
                "n_worker cannot be larger than the number of available workers."
            )

        async def _launch_model():
            nonlocal download_hub, model_type
            pending_shards: Dict[str, List[xo.ActorRefType["WorkerActor"]]] = {}
            try:
                # Pre-check: ensure no replica uid already exists before
                # launching, preventing partial-deploy-then-rollback.
                for _pre_check_uid in iter_replica_model_uid(model_uid, replica):
                    if _pre_check_uid in self._replica_model_uid_to_worker:
                        raise ValueError(
                            f"Model is already in the model list, uid: {_pre_check_uid}"
                        )

                shard_placements: List[
                    Tuple[
                        int,
                        str,
                        Optional[List[int]],
                        List[xo.ActorRefType["WorkerActor"]],
                    ]
                ] = []
                for _idx, rep_model_uid in enumerate(
                    iter_replica_model_uid(model_uid, replica)
                ):
                    remaining_workers = list(available_workers)
                    replica_gpu_idx = assign_replica_gpu(
                        rep_model_uid, replica, gpu_idx
                    )
                    worker_refs: List[xo.ActorRefType["WorkerActor"]] = []
                    for i_worker in range(n_worker):
                        worker_ref = await self._choose_worker(
                            remaining_workers, require_resource_admission=True
                        )
                        if worker_ref.address in remaining_workers:
                            remaining_workers.remove(worker_ref.address)
                        self._model_uid_to_replica_info[
                            model_uid
                        ].replica_to_worker_refs[_idx].append(worker_ref)
                        worker_refs.append(worker_ref)
                    shard_placements.append(
                        (_idx, rep_model_uid, replica_gpu_idx, worker_refs)
                    )

                download_hub = typing.cast(
                    Optional[Literal["huggingface", "modelscope", "csghub"]],
                    await self._resolve_download_hub_from_workers(
                        [
                            worker_ref
                            for _, _, _, worker_refs in shard_placements
                            for worker_ref in worker_refs
                        ],
                        download_hub,
                        model_path,
                    ),
                )
                model_type = model_type or "LLM"

                for _, rep_model_uid, replica_gpu_idx, worker_refs in shard_placements:
                    self._initial_model_launches[model_uid].workers[
                        rep_model_uid
                    ] = worker_refs
                    driver_info = None
                    for i_worker, worker_ref in enumerate(worker_refs):
                        if i_worker > 1:
                            assert (
                                driver_info is not None
                            ), "driver info should be passed by first model shard"
                        info = await worker_ref.launch_builtin_model(
                            model_uid=rep_model_uid,
                            model_name=model_name,
                            model_size_in_billions=model_size_in_billions,
                            model_format=model_format,
                            quantization=quantization,
                            model_engine=model_engine,
                            model_type=model_type,
                            n_gpu=n_gpu,
                            request_limits=request_limits,
                            peft_model_config=peft_model_config,
                            gpu_idx=replica_gpu_idx,
                            download_hub=download_hub,
                            model_path=model_path,
                            enable_virtual_env=enable_virtual_env,
                            virtual_env_packages=virtual_env_packages,
                            virtual_env_find_links=virtual_env_find_links,
                            virtual_env_index_url=virtual_env_index_url,
                            virtual_env_extra_index_urls=virtual_env_extra_index_urls,
                            envs=envs,
                            shard=i_worker,
                            n_worker=n_worker,
                            driver_info=driver_info,
                            **kwargs,
                        )
                        # Keep acknowledged shards local until launch completes or fails.
                        pending_shards[rep_model_uid] = worker_refs[: i_worker + 1]
                        if i_worker == 0:
                            # info will be subpool address + driver info
                            # for shard 0
                            driver_info = info[1]
                    self._replica_model_uid_to_worker[rep_model_uid] = worker_refs
                    pending_shards.pop(rep_model_uid, None)

                    # for distributed inference,
                    # launch will run asynchronously,
                    # wait for load complete
                    for worker_ref in worker_refs:
                        await worker_ref.wait_for_load(rep_model_uid)
            except (Exception, asyncio.CancelledError):
                if self._initial_model_launches[model_uid].cancelling:
                    raise
                self._replica_model_uid_to_worker.update(pending_shards)
                await self._fail_initial_model_launch(model_uid)
                raise

        if model_uid is None:
            model_uid = self._gen_model_uid(model_name)

        if not is_valid_model_uid(model_uid):
            raise ValueError(
                "The model UID is invalid. Please specify the model UID by "
                "0 < length <= 100, not ending with the reserved replica "
                "suffix '-rep<number>', and not equal to '.' or '..'."
            )

        if request_limits is not None and request_limits < 0:
            raise ValueError(
                "The `request_limits` parameter must be greater or equal than 0."
            )

        if (
            await SupervisorActor._status_publication_pending(self, model_uid)
            or model_uid in self._model_uid_to_replica_info
            or model_uid in self._initial_model_launches
        ):
            raise ValueError(f"Model is already in the model list, uid: {model_uid}")
        SupervisorActor._check_manual_drain_released(self, model_uid)
        SupervisorActor._check_model_not_recovering(self, model_uid)

        # Set replica info first for exception handler to terminate model.
        info = self._build_replica_info(replica)
        info.prefill_routing = prefill_routing_enabled(
            model_engine, kwargs.get("prefill_admission")
        )
        self._model_uid_to_replica_info[model_uid] = info
        # Redeploy clears any stale unexpected-termination markers for this uid.
        former_claims = SupervisorActor._get_claims(self, model_uid)
        self._clear_unexpected_down_replicas(model_uid)
        instance_info = InstanceInfo(
            model_name=model_name,
            model_uid=model_uid,
            model_version=model_version,
            model_ability=[],
            replica=replica,
            n_worker=n_worker,
            status=LaunchStatus.CREATING.name,
            instance_created_ts=int(time.time()),
        )
        await self._status_guard_ref.set_instance_info(model_uid, instance_info)
        await self._run_initial_model_launch(
            model_uid, _launch_model(), wait_ready, former_claims
        )
        return model_uid

    async def get_launch_builtin_model_progress(self, model_uid: str) -> float:
        details = await self.get_launch_builtin_model_progress_details(model_uid)
        return float(details["progress"])

    async def _get_operation_progress_details(
        self,
        targets: List[Tuple[str, Dict[str, Any]]],
        target_key: str,
        default_stage: str,
    ) -> Dict[str, Any]:
        """Aggregate ProgressTracker entries for launch and cache operations."""
        all_progress = 0.0
        target_details: List[Dict[str, Any]] = []
        download_files: List[Dict[str, Any]] = []
        stages: Set[str] = set()

        for request_id, metadata in targets:
            try:
                (
                    progress,
                    info,
                    details,
                ) = await self._progress_tracker.get_progress_details(request_id)
            except KeyError:
                if "status" not in metadata:
                    continue
                progress, info, details = 0.0, None, {}

            details = details if isinstance(details, dict) else {}
            stage = str(details.get("stage") or default_stage)
            status = metadata.get("status")
            if status == LaunchStatus.READY.name:
                progress, stage = 1.0, "completed"
            elif status is not None:
                progress = min(progress, 0.99)
                if stage == "completed":
                    stage = (
                        "loading"
                        if status == LaunchStatus.LOADING.name
                        else default_stage
                    )
                if status == LaunchStatus.ERROR.name:
                    stage = "failed"
            files = details.get("download_files")
            files = files if isinstance(files, list) else []
            normalized_files = []
            for file_info in files:
                if not isinstance(file_info, dict):
                    continue
                normalized_file = dict(file_info)
                normalized_file.update(metadata)
                normalized_files.append(normalized_file)

            all_progress += progress
            stages.add(stage)
            download_files.extend(normalized_files)
            target_details.append(
                {
                    **metadata,
                    "progress": progress,
                    "stage": stage,
                    "info": info,
                    "updated_at": details.get("updated_at"),
                    "download_files": normalized_files,
                    "dependency_install_completed": details.get(
                        "dependency_install_completed"
                    ),
                    "dependency_install_total": details.get("dependency_install_total"),
                    "dependency_install_plan": details.get("dependency_install_plan"),
                    "dependency_install_status": details.get(
                        "dependency_install_status"
                    ),
                }
            )

        stage = next(
            (
                candidate
                for candidate in (
                    "failed",
                    "downloading",
                    "installing_dependencies",
                    "waiting_for_dependencies",
                    "loading",
                    "cancelled",
                    "completed",
                )
                if candidate in stages
            ),
            sorted(stages)[0] if stages else default_stage,
        )
        return {
            "progress": (all_progress / len(target_details) if target_details else 0.0),
            "stage": stage,
            "download_files": download_files,
            target_key: target_details,
        }

    async def get_launch_builtin_model_progress_details(
        self, model_uid: str, assistant_setup_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return launch progress plus current per-file download activity."""
        try:
            replica_info = self._model_uid_to_replica_info[model_uid]
        except KeyError:
            return {
                "progress": 0.0,
                "stage": "pending",
                "download_files": [],
                "replicas": [],
            }
        targets: List[Tuple[str, Dict[str, Any]]] = []
        statuses = (
            await self._status_guard_ref.get_replica_statuses(model_uid)
            if self._status_guard_ref is not None
            else []
        )
        by_uid = {status.replica_model_uid: status for status in statuses}
        replica_uids = set(self._iter_active_replica_model_uids(model_uid))
        replica_uids.update(
            uid
            for uid, status in by_uid.items()
            if uid
            and status.status
            in {
                LaunchStatus.CREATING.name,
                LaunchStatus.LOADING.name,
                LaunchStatus.UPDATING.name,
                LaunchStatus.ERROR.name,
            }
        )
        for rep_model_uid in sorted(replica_uids):
            _, replica_id = parse_replica_model_uid(rep_model_uid)
            status = by_uid.get(rep_model_uid)
            targets.append(
                (
                    f"launching-{rep_model_uid}",
                    {
                        "replica_id": replica_id,
                        "replica_model_uid": rep_model_uid,
                        **({"status": status.status} if status is not None else {}),
                    },
                )
            )
        progress = await self._get_operation_progress_details(
            targets, target_key="replicas", default_stage="launching"
        )
        if assistant_setup_id is not None:
            from .launch_history_store import AssistantAutostartConflict

            for replica in progress["replicas"]:
                if replica.get("status") != LaunchStatus.READY.name:
                    continue
                uid = replica["replica_model_uid"]
                if (
                    await SupervisorActor._replica_assistant_setup_id(self, uid)
                    != assistant_setup_id
                    or self._model_uid_to_replica_info.get(model_uid)
                    is not replica_info
                ):
                    raise AssistantAutostartConflict(
                        f"Running model {model_uid} does not belong to this assistant setup."
                    )
                progress["assistant_setup_verified"] = True
        return progress

    async def get_cache_builtin_model_progress_details(
        self, cache_uid: str
    ) -> Dict[str, Any]:
        worker_ref = self._cache_uid_to_worker.get(cache_uid)
        metadata = {"cache_uid": cache_uid}
        if worker_ref is not None:
            metadata["worker_address"] = worker_ref.address
        task = self._download_task_store.get(cache_uid)
        details: Dict[str, Any]
        if task is not None and worker_ref is None:
            # A persisted paused/interrupted task must win over stale progress
            # retained by ProgressTrackerActor from the previous process.
            details = {"targets": []}
        else:
            details = await self._get_operation_progress_details(
                [(f"caching-{cache_uid}", metadata)],
                target_key="targets",
                default_stage="pending",
            )
        if task is not None and not details["targets"]:
            worker_address = task.get("worker_address")
            return {
                "progress": task.get("progress", 0),
                "stage": task.get("status", "pending"),
                "download_files": task.get("download_files", []),
                "targets": [
                    {
                        "cache_uid": cache_uid,
                        "worker_address": worker_address,
                        "progress": task.get("progress", 0),
                        "stage": task.get("status", "pending"),
                        "info": task.get("error"),
                        "updated_at": task.get("updated_at"),
                        "download_files": task.get("download_files", []),
                    }
                ],
            }
        return details

    async def pause_cache_builtin_model(self, cache_uid: str) -> Dict[str, Any]:
        task = self._download_task_store.get(cache_uid)
        if task is None:
            raise RuntimeError(f"Cache operation {cache_uid} does not exist")
        if task.get("status") not in ACTIVE_DOWNLOAD_STATUSES:
            raise RuntimeError(
                f"Cache operation {cache_uid} cannot be paused from "
                f"state {task.get('status')}"
            )
        worker_ref = self._cache_uid_to_worker.get(cache_uid)
        if worker_ref is None:
            resume_task = self._cache_uid_to_task.get(cache_uid)
            if resume_task is not None and not resume_task.done():
                self._cache_pause_requested.add(cache_uid)
                self._download_task_store.update(
                    cache_uid, status="pausing", error=None
                )
                resume_task.cancel()
                try:
                    await resume_task
                except asyncio.CancelledError:
                    pass
                self._download_task_store.update(cache_uid, status="paused", error=None)
                self._cache_pause_requested.discard(cache_uid)
            else:
                self._download_task_store.update(
                    cache_uid,
                    status="interrupted",
                    error="Download worker is no longer available",
                )
            return typing.cast(Dict[str, Any], self._download_task_store.get(cache_uid))

        try:
            await self._snapshot_cache_download(cache_uid, preserve_status=True)
        except Exception:
            logger.debug(
                "Failed to snapshot cache operation %s before pausing",
                cache_uid,
                exc_info=True,
            )
        self._cache_pause_requested.add(cache_uid)
        self._download_task_store.update(cache_uid, status="pausing", error=None)
        try:
            await worker_ref.cancel_cache_model(cache_uid)
        except Exception as e:
            self._cache_pause_requested.discard(cache_uid)
            self._download_task_store.update(
                cache_uid, status="interrupted", error=str(e) or type(e).__name__
            )
            raise RuntimeError(
                f"Failed to pause cache operation {cache_uid}; "
                "it was marked interrupted"
            ) from e
        self._download_task_store.update(cache_uid, status="paused", error=None)
        self._cache_pause_requested.discard(cache_uid)
        return typing.cast(Dict[str, Any], self._download_task_store.get(cache_uid))

    async def resume_cache_builtin_model(self, cache_uid: str) -> Dict[str, Any]:
        task = self._download_task_store.get(cache_uid)
        if task is None:
            raise RuntimeError(f"Cache operation {cache_uid} does not exist")
        if task.get("status") not in RESUMABLE_DOWNLOAD_STATUSES:
            raise RuntimeError(
                f"Cache operation {cache_uid} cannot be resumed from "
                f"state {task.get('status')}"
            )
        active_task = self._cache_uid_to_task.get(cache_uid)
        if cache_uid in self._cache_uid_to_worker or (
            active_task is not None and not active_task.done()
        ):
            raise RuntimeError(f"Cache operation {cache_uid} is already running")

        payload = dict(task.get("payload") or {})
        if not payload:
            raise RuntimeError(f"Cache operation {cache_uid} has no resume payload")
        payload["cache_uid"] = cache_uid
        peft_model_config = payload.get("peft_model_config")
        if isinstance(peft_model_config, dict):
            payload["peft_model_config"] = PeftModelConfig.from_dict(peft_model_config)

        worker_address = task.get("worker_address")
        if worker_address not in self._worker_address_to_worker:
            worker_host = (
                self._get_worker_host(worker_address) if worker_address else None
            )
            payload["worker_ip"] = (
                worker_host
                if worker_host
                and any(
                    self._get_worker_host(address) == worker_host
                    for address in self._worker_address_to_worker
                )
                else None
            )

        self._download_task_store.update(cache_uid, status="resuming", error=None)

        async def _resume_download() -> None:
            try:
                await self.cache_builtin_model(_resume=True, **payload)
            except BaseException as e:
                # Worker selection and hub resolution happen before
                # cache_builtin_model installs its own error handler.
                current = self._download_task_store.get(cache_uid)
                if current is not None and current.get("status") == "resuming":
                    self._record_cache_download_error(cache_uid, e)
                raise

        resume_task = asyncio.create_task(_resume_download())
        self._cache_uid_to_task[cache_uid] = resume_task

        def _consume_result(done_task: asyncio.Task) -> None:
            self._cache_uid_to_task.pop(cache_uid, None)
            if done_task.cancelled():
                return
            error = done_task.exception()
            if error is not None:
                logger.warning("Resumed model download %s failed: %s", cache_uid, error)

        resume_task.add_done_callback(_consume_result)
        return typing.cast(Dict[str, Any], self._download_task_store.get(cache_uid))

    async def cancel_cache_builtin_model(self, cache_uid: str):
        worker_ref = self._cache_uid_to_worker.get(cache_uid)
        if worker_ref is None:
            resume_task = self._cache_uid_to_task.get(cache_uid)
            if resume_task is not None and not resume_task.done():
                self._cache_cancel_requested.add(cache_uid)
                try:
                    resume_task.cancel()
                    try:
                        await resume_task
                    except asyncio.CancelledError:
                        pass
                    self._download_task_store.delete(cache_uid)
                finally:
                    self._cache_cancel_requested.discard(cache_uid)
                return
            if self._download_task_store.delete(cache_uid):
                return
            raise RuntimeError(f"Cache operation {cache_uid} is not running")
        self._cache_cancel_requested.add(cache_uid)
        try:
            await worker_ref.cancel_cache_model(cache_uid)
            self._download_task_store.delete(cache_uid)
        finally:
            self._cache_cancel_requested.discard(cache_uid)

    async def delete_cache_builtin_model(self, cache_uid: str) -> Dict[str, Any]:
        """Stop a cache task and remove its task-owned Hub artifacts."""
        task = self._download_task_store.get(cache_uid)
        if task is None:
            raise RuntimeError(f"Cache operation {cache_uid} does not exist")

        worker_ref = self._cache_uid_to_worker.get(cache_uid)
        if task.get("status") in ACTIVE_DOWNLOAD_STATUSES:
            await self.pause_cache_builtin_model(cache_uid)
            task = self._download_task_store.get(cache_uid) or task

        worker_address = task.get("worker_address")
        if worker_ref is None and worker_address:
            worker_ref = self._worker_address_to_worker.get(worker_address)
        if worker_ref is None and worker_address:
            worker_host = self._get_worker_host(worker_address)
            same_host_workers = [
                ref
                for address, ref in self._worker_address_to_worker.items()
                if self._get_worker_host(address) == worker_host
            ]
            if len(same_host_workers) == 1:
                worker_ref = same_host_workers[0]
        if worker_ref is None:
            raise RuntimeError(
                f"Worker for cache operation {cache_uid} is not available; "
                "download files were not deleted"
            )

        target_worker_host = (
            self._get_worker_host(worker_address) if worker_address else None
        )
        protected_payloads = []
        for other_task in self._download_task_store.list_unfinished():
            if other_task.get("cache_uid") == cache_uid:
                continue
            other_address = other_task.get("worker_address")
            if (
                target_worker_host
                and other_address
                and self._get_worker_host(other_address) != target_worker_host
            ):
                continue
            payload = other_task.get("payload")
            if isinstance(payload, dict):
                protected_payloads.append(payload)

        payload = task.get("payload")
        if not isinstance(payload, dict) or not payload:
            raise RuntimeError(f"Cache operation {cache_uid} has no cleanup payload")
        result = await worker_ref.delete_cache_model_artifacts(
            payload, protected_payloads
        )
        self._download_task_store.delete(cache_uid)
        return typing.cast(Dict[str, Any], result)

    async def list_model_downloads(self) -> List[Dict[str, Any]]:
        """Return active launches and resumable cache-only downloads."""
        infos = await self._status_guard_ref.get_instance_info()
        downloads: List[Dict[str, Any]] = []

        for task in self._download_task_store.list_unfinished():
            cache_uid = task["cache_uid"]
            if cache_uid in self._cache_uid_to_worker:
                try:
                    await self._snapshot_cache_download(cache_uid)
                    task = self._download_task_store.get(cache_uid) or task
                except Exception:
                    logger.debug(
                        "Failed to refresh model download %s", cache_uid, exc_info=True
                    )

            worker_address = task.get("worker_address")
            download_files = [
                {**file_info, "worker_address": worker_address}
                for file_info in task.get("download_files", [])
            ]
            stage = str(task.get("status") or "pending")
            progress = float(task.get("progress") or 0)
            payload = task.get("payload") or {}
            downloads.append(
                {
                    "kind": "cache",
                    "cache_uid": cache_uid,
                    "model_name": task["model_name"],
                    "model_uid": cache_uid,
                    "model_version": task.get("model_version"),
                    "model_type": task.get("model_type"),
                    "model_engine": task.get("model_engine"),
                    "model_size_in_billions": payload.get("model_size_in_billions"),
                    "model_format": payload.get("model_format"),
                    "quantization": payload.get("quantization"),
                    "status": stage,
                    "instance_created_ts": int(task.get("created_at") or 0),
                    "updated_at": task.get("updated_at"),
                    "progress": progress,
                    "stage": stage,
                    "error": task.get("error"),
                    "resumable": stage in RESUMABLE_DOWNLOAD_STATUSES,
                    "download_files": download_files,
                    "replicas": [
                        {
                            "replica_id": 0,
                            "replica_model_uid": cache_uid,
                            "progress": progress,
                            "stage": stage,
                            "info": task.get("error"),
                            "updated_at": task.get("updated_at"),
                            "worker_address": worker_address,
                            "download_files": download_files,
                        }
                    ],
                }
            )

        for info in infos:
            if info.status not in {
                LaunchStatus.CREATING.name,
                LaunchStatus.LOADING.name,
            }:
                continue

            details = await self.get_launch_builtin_model_progress_details(
                info.model_uid
            )
            if details.get("stage") != "downloading":
                continue

            worker_by_replica = {
                status.replica_model_uid: status.worker_address
                for status in (info.replica_statuses or [])
            }
            replicas = []
            for replica in details.get("replicas", []):
                replica_info = dict(replica)
                worker_address = worker_by_replica.get(
                    replica_info.get("replica_model_uid")
                )
                replica_info["worker_address"] = worker_address
                replica_info["download_files"] = [
                    {**file_info, "worker_address": worker_address}
                    for file_info in replica_info.get("download_files", [])
                ]
                replicas.append(replica_info)

            download_files = [
                file_info
                for replica in replicas
                for file_info in replica["download_files"]
            ]
            downloads.append(
                {
                    "kind": "launch",
                    "cache_uid": None,
                    "model_name": info.model_name,
                    "model_uid": info.model_uid,
                    "model_version": info.model_version,
                    "status": info.status,
                    "instance_created_ts": info.instance_created_ts,
                    **details,
                    "download_files": download_files,
                    "replicas": replicas,
                    "error": None,
                    "resumable": False,
                }
            )

        return sorted(
            downloads,
            key=lambda item: (item.get("instance_created_ts", 0), item["model_uid"]),
            reverse=True,
        )

    async def cancel_launch_builtin_model(self, model_uid: str):
        operation = self._initial_model_launches.get(model_uid)
        if operation is None:
            raise ValueError(f"No initial launch in progress for model {model_uid}")
        await self._wait_for_initial_launch_cleanup(model_uid, operation)

    async def _wait_for_initial_launch_cleanup(
        self, model_uid: str, operation: InitialModelLaunch, *, delete: bool = False
    ) -> None:
        registered = False

        async def request_cleanup():
            nonlocal registered
            async with self._get_model_replica_lock(model_uid):
                if self._initial_model_launches.get(model_uid) is not operation or (
                    operation.task.done() and not operation.cancelling
                ):
                    if delete:
                        await self._reject_stale_launch_delete(model_uid)
                    raise ValueError(
                        f"No initial launch in progress for model {model_uid}"
                    )
                operation.delete_requested |= delete
                cleanup = operation.cleanup_task
                if cleanup is None or cleanup.done():
                    if not operation.cancelling:
                        operation.cancelling = True
                        operation.task.cancel()
                    cleanup = operation.cleanup_task = asyncio.create_task(
                        self._finish_initial_launch_cancellation(model_uid, operation)
                    )
                    cleanup.add_done_callback(
                        lambda completed: (
                            completed.exception() if not completed.cancelled() else None
                        )
                    )
                registered = True
            return await asyncio.shield(cleanup)

        request = asyncio.create_task(request_cleanup())
        try:
            done, _ = await asyncio.wait(
                [request], timeout=XINFERENCE_CANCEL_LAUNCH_TIMEOUT
            )
            if request in done:
                await request
                return
            raise InitialModelLaunchStopping(
                f"Initial launch is still stopping: {model_uid}"
                if registered
                else f"Cleanup request was not registered for {model_uid}; retry the request"
            )
        finally:
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)

    async def _finish_initial_launch_cancellation(
        self, model_uid: str, operation: InitialModelLaunch
    ) -> None:
        async def stop(
            replica_uid: str, worker: xo.ActorRefType["WorkerActor"]
        ) -> None:
            try:
                await worker.cancel_launch_model(replica_uid)
            except RuntimeError:
                # Ready replicas and asynchronously loading engines no
                # longer have a worker launch guard; terminate them too.
                pass
            await worker.terminate_model(model_uid=replica_uid)

        try:
            await asyncio.gather(
                *(
                    stop(uid, worker)
                    for uid, workers in operation.workers.items()
                    for worker in workers
                ),
                return_exceptions=True,
            )
            await asyncio.gather(operation.task, return_exceptions=True)
            # A launch RPC can publish its model while cancellation is
            # being acknowledged. Sweep again after dispatch has drained.
            results = await asyncio.gather(
                *(
                    worker.terminate_model(model_uid=uid)
                    for uid, workers in operation.workers.items()
                    for worker in workers
                ),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            replica_uids = [
                uid for uid in operation.workers if not uid.endswith("-rank0")
            ]
            # Rank 0 was stopped above, so distributed actor cleanup must
            # not try its worker again.
            self._replica_model_uid_to_worker.pop(model_uid + "-rank0", None)
            await self._clear_model_routing(model_uid, replica_uids)
        except BaseException:
            SupervisorActor._restore_claims(self, operation)
            raise
        finally:
            # Preserve the existing cancelled-launch ERROR record. Keep
            # ownership on failure so a retry cannot target a new model.
            await self._status_guard_ref.update_instance_info(
                model_uid, {"status": LaunchStatus.ERROR.name}
            )
        async with self._get_model_replica_lock(model_uid):
            if operation.delete_requested:
                await self._status_guard_ref.remove_failed_instance_info(model_uid)
            SupervisorActor._restore_claims(self, operation)
            self._initial_model_launches.pop(model_uid, None)

    async def _published_instances(self, guard, **filters) -> List[InstanceInfo]:
        unpublished = getattr(self, "_unpublished_model_status", {})
        hidden = set(unpublished)
        infos = await guard.get_instance_info(**filters)
        hidden.update(unpublished)
        return [info for info in infos if info.model_uid not in hidden]

    async def get_instance_info(
        self, model_name: Optional[str], model_uid: Optional[str]
    ) -> List[Dict]:
        infos = await SupervisorActor._published_instances(
            self, self._status_guard_ref, model_name=model_name, model_uid=model_uid
        )
        result = []
        for info in sorted(infos, key=lambda info: info.model_uid):
            operation = self._initial_model_launches.get(info.model_uid)
            record = {
                **info.dict(),
                "can_cancel_launch": bool(
                    operation and (operation.cancelling or not operation.task.done())
                ),
            }
            if info.model_uid in getattr(self, "_pd_model_mapping", {}):
                SupervisorActor._strip_pd_decision_ability(record)
                # A loaded worker can report READY before the P/D route exists.
                if (
                    info.model_uid in self._block_tracker_mapping
                    and info.model_uid not in self._pd_roles
                    and record["status"] == LaunchStatus.READY.name
                ):
                    record["status"] = LaunchStatus.LOADING.name
            if operation is not None and record["can_cancel_launch"]:
                record["launch_id"] = operation.launch_id
            autoscaling = SupervisorActor.get_replica_autoscaling_status(
                self, info.model_uid
            )
            if autoscaling is not None:
                record["autoscaling"] = autoscaling
            result.append(record)
        return result

    async def _get_replica_runtime_info(
        self, replica_model_uids: Set[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Return model subprocess addresses and accelerators for replicas.

        ``worker_address`` identifies the Worker actor and normally contains
        the Worker's service port.  The address exposed by the Worker model
        specification, however, identifies the model subprocess/subpool and
        contains the port where that replica is actually running.  Keep this
        lookup at replica granularity so that the model-level deduplication in
        :meth:`list_models` cannot discard addresses for other replicas.

        The lookup is best effort.  Replica status should remain available if
        a Worker is temporarily unreachable; callers can then fall back to the
        Worker address or the model-level description.
        """
        if not replica_model_uids:
            return {}

        refs_by_address: Dict[str, xo.ActorRefType["WorkerActor"]] = {}
        for replica_model_uid in replica_model_uids:
            worker_refs = self._replica_model_uid_to_worker.get(replica_model_uid)
            if worker_refs is None:
                continue
            if not isinstance(worker_refs, (list, tuple)):
                worker_refs = [worker_refs]
            for worker_ref in worker_refs:
                refs_by_address.setdefault(worker_ref.address, worker_ref)

        if not refs_by_address:
            return {}

        async def _fetch_one(
            worker_address: str, worker_ref: xo.ActorRefType["WorkerActor"]
        ) -> Dict[str, Dict[str, Any]]:
            try:
                return await xo.wait_for(
                    worker_ref.list_models(),
                    XINFERENCE_LIST_MODELS_PER_WORKER_TIMEOUT,
                )
            except Exception as ex:
                logger.debug(
                    "get_replica_statuses: failed to get model addresses from "
                    "worker %s: %s",
                    worker_address,
                    ex,
                )
                return {}

        parts = await asyncio.gather(
            *(_fetch_one(addr, ref) for addr, ref in refs_by_address.items())
        )
        runtime_info: Dict[str, Dict[str, Any]] = {}
        for part in parts:
            for replica_model_uid in replica_model_uids:
                model_spec = part.get(replica_model_uid)
                if not model_spec:
                    continue
                info = runtime_info.setdefault(replica_model_uid, {})
                model_address = model_spec.get("address")
                if isinstance(model_address, str) and model_address:
                    info["model_address"] = model_address
                accelerators = model_spec.get("accelerators")
                if accelerators is not None:
                    if isinstance(accelerators, (list, tuple, set)):
                        info["accelerators"] = [
                            str(accelerator) for accelerator in accelerators
                        ]
                    else:
                        info["accelerators"] = [str(accelerators)]
        return runtime_info

    async def get_replica_statuses(self, model_uid: str) -> List[Dict]:
        """Get replica statuses and their actual model runtime information."""
        unpublished = getattr(self, "_unpublished_model_status", {})
        if model_uid in unpublished:
            return []
        replica_statuses = await self._status_guard_ref.get_replica_statuses(model_uid)
        if model_uid in unpublished:
            return []
        replica_model_uids = {
            status.replica_model_uid
            for status in replica_statuses
            if status.replica_model_uid
        }
        runtime_info = await self._get_replica_runtime_info(replica_model_uids)
        return [
            {
                "replica_id": status.replica_id,
                "replica_model_uid": status.replica_model_uid,
                "worker_address": status.worker_address,
                "model_address": runtime_info.get(status.replica_model_uid, {}).get(
                    "model_address"
                ),
                "accelerators": runtime_info.get(status.replica_model_uid, {}).get(
                    "accelerators"
                ),
                "status": status.status,
                "created_ts": status.created_ts,
                "error_message": status.error_message,
                "replica_uid": status.replica_uid,
                "gpu_idx": status.gpu_idx,
            }
            for status in replica_statuses
        ]

    async def get_instance_count(self, model_name: str) -> int:
        if getattr(self, "_unpublished_model_status", None):
            return len(await self.get_instance_info(model_name, None))
        return await self._status_guard_ref.get_instance_count(model_name)

    async def _control_available(self):
        control = getattr(self, "_controller_control", None)
        if control is None:
            return True

        async def check():
            from .control_session import ControlSessionRejected

            try:
                await control.check()
                return True
            except ControlSessionRejected:
                return False

        loop = self._actor_loop
        if asyncio.get_running_loop() is loop:
            return await check()
        future = asyncio.run_coroutine_threadsafe(check(), loop)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            future.cancel()
            raise

    async def _check_dead_nodes(self):
        state = getattr(self, "_upgrade_state", None)
        maintenance = state.maintenance if state is not None else None
        while True:
            if not await SupervisorActor._control_available(self):
                await asyncio.sleep(XINFERENCE_HEALTH_CHECK_INTERVAL)
                continue
            if maintenance is not None and not maintenance.begin():
                await asyncio.sleep(0.1)
                continue
            try:
                await SupervisorHandoffMixin._check_abandoned_worker_handoffs(self)
                dead_nodes = []
                dead_worker_refs = {}
                dead_worker_generations = {}
                for address, status in self._worker_status.items():
                    if self._ownership_registry().protected(address):
                        continue
                    generation = self._worker_metadata_generation.get(address)
                    if (
                        time.time() - status.update_time
                        > XINFERENCE_HEALTH_CHECK_TIMEOUT
                    ):
                        status.failure_remaining_count -= 1
                    else:
                        status.failure_remaining_count = (
                            XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD
                        )

                    if status.failure_remaining_count <= 0:
                        dead_models = []
                        for model_uid in self._replica_model_uid_to_worker:
                            worker_refs = self._replica_model_uid_to_worker[model_uid]
                            if not isinstance(worker_refs, (list, tuple)):
                                worker_refs = [worker_refs]
                            for worker_ref in worker_refs:
                                model_address = worker_ref.address
                                if model_address == address:
                                    dead_models.append(model_uid)
                        logger.error(
                            "Worker dead. address: %s, influenced models: %s",
                            address,
                            dead_models,
                        )
                        # Defer model/replica cleanup to after this iteration so
                        # we never await while iterating _worker_status.
                        dead_nodes.append(address)
                        dead_worker_refs[address] = self._worker_address_to_worker.get(
                            address
                        )
                        dead_worker_generations[address] = generation
                    elif (
                        status.failure_remaining_count
                        != XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD
                    ):
                        logger.error(
                            "Worker timeout. address: %s, check count remaining %s...",
                            address,
                            status.failure_remaining_count,
                        )

                removed_nodes = []
                for address in dead_nodes:
                    # Per-replica unexpected-termination recording + replica-level
                    # mapping cleanup (preserves healthy replicas of multi-replica
                    # models on surviving workers) + TERMINATED for fully-gone models.
                    if await self._remove_dead_worker(
                        address,
                        dead_worker_refs[address],
                        dead_worker_generations[address],
                    ):
                        removed_nodes.append(address)
                dead_nodes = removed_nodes
                if dead_nodes:
                    # Autostart owns relaunching a model TERMINATED above, same
                    # trigger as mark_replica_dead's last-replica-death path.
                    self._schedule_autostart()

                # ---- Reverse-channel probe ----
                # Heartbeat only covers worker->supervisor; this probes
                # supervisor->worker so we detect dead reverse channels
                # even when the worker process is alive.
                for address, worker_ref in list(self._worker_address_to_worker.items()):
                    if address in dead_nodes:
                        self._reverse_ping_failures.pop(address, None)
                        continue
                    generation = self._worker_metadata_generation.get(address)
                    try:
                        await xo.wait_for(worker_ref.ping(), timeout=5)
                        # Reset on success
                        self._reverse_ping_failures.pop(address, None)
                    except Exception:
                        if (
                            self._ownership_registry().protected(address)
                            or self._worker_address_to_worker.get(address) != worker_ref
                            or self._worker_metadata_generation.get(address)
                            != generation
                        ):
                            continue
                        # If the worker is launching a model, exempt it from
                        # reverse-channel dead detection. Long-running
                        # downloads can starve the actor event loop for
                        # minutes, but the worker is still alive.
                        # Heartbeat path still detects real process crashes.
                        if address in self._workers_launching:
                            logger.warning(
                                "Worker reverse-channel timeout. address: %s "
                                "(launching model, reverse-channel check skipped)",
                                address,
                            )
                            # Do NOT accumulate failure count; reset it so
                            # that when launching finishes, the worker starts
                            # with a clean slate.
                            self._reverse_ping_failures.pop(address, None)
                            continue

                        count = self._reverse_ping_failures.get(address, 0) + 1
                        self._reverse_ping_failures[address] = count
                        if count >= XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD:
                            # Treat as dead — same cleanup as heartbeat failure
                            status = self._worker_status.get(address)
                            if status is not None:
                                status.failure_remaining_count = 0
                            dead_models = [
                                replica_model_uid
                                for replica_model_uid in (
                                    self._replica_model_uid_to_worker
                                )
                                for wr in (
                                    self._replica_model_uid_to_worker[replica_model_uid]
                                    if isinstance(
                                        self._replica_model_uid_to_worker[
                                            replica_model_uid
                                        ],
                                        (list, tuple),
                                    )
                                    else [
                                        self._replica_model_uid_to_worker[
                                            replica_model_uid
                                        ]
                                    ]
                                )
                                if wr.address == address
                            ]
                            logger.error(
                                "Worker reverse-channel dead. address: %s, "
                                "influenced models: %s",
                                address,
                                dead_models,
                            )
                            # Per-replica unexpected-termination recording +
                            # replica-level mapping cleanup + TERMINATED for
                            # fully-gone models. Iterating a copied list above,
                            # so full worker removal here is safe and keeps
                            # _worker_status consistent with workers_total.
                            if await self._remove_dead_worker(
                                address, worker_ref, generation
                            ):
                                self._schedule_autostart()
                                dead_nodes.append(address)
                                self._reverse_ping_failures.pop(address, None)
                        else:
                            logger.error(
                                "Worker reverse-channel timeout. address: %s, "
                                "check count remaining %s...",
                                address,
                                XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD - count,
                            )
            finally:
                if maintenance is not None:
                    maintenance.end()
                await asyncio.sleep(XINFERENCE_HEALTH_CHECK_INTERVAL)

    async def _monitor_token_router_nodes(self) -> None:
        state = getattr(self, "_upgrade_state", None)
        maintenance = state.maintenance if state is not None else None
        while True:
            if not await SupervisorActor._control_available(self):
                await asyncio.sleep(XINFERENCE_HEALTH_CHECK_INTERVAL)
                continue
            if maintenance is not None and not maintenance.begin():
                await asyncio.sleep(0.1)
                continue
            try:
                transitions = await asyncio.to_thread(
                    self._token_router_orchestration.sweep_nodes
                )
                for transition in transitions:
                    logger.info(
                        "Router Agent state changed. node_id=%s previous=%s current=%s "
                        "heartbeat_age_seconds=%.3f",
                        transition["node_id"],
                        transition["previous_status"],
                        transition["connectivity_status"],
                        transition["heartbeat_age_seconds"],
                    )
            except Exception:
                logger.exception("Failed to monitor Router Agent lifecycle")
            finally:
                if maintenance is not None:
                    maintenance.end()
            await asyncio.sleep(XINFERENCE_TOKEN_ROUTER_AGENT_MONITOR_SECONDS)

    async def _reject_stale_launch_delete(self, model_uid: str) -> NoReturn:
        # A stale DELETE may acknowledge absence but must preserve any current model or record.
        if (
            model_uid not in self._initial_model_launches
            and model_uid not in self._model_uid_to_replica_info
            and not await self._status_guard_ref.get_instance_info(model_uid=model_uid)
        ):
            raise ModelAlreadyAbsent(model_uid)
        raise LaunchDeletePreconditionFailed("The original launch is no longer active")

    async def _replica_assistant_setup_id(self, replica_uid: str) -> Optional[str]:
        from .worker_registry import call_worker_route

        worker = self._replica_model_uid_to_worker.get(replica_uid)
        if isinstance(worker, (tuple, list)):
            worker = worker[0] if worker else None
        if worker is None:
            return None
        args = await call_worker_route(
            self, replica_uid, worker, "get_launch_args", model_uid=replica_uid
        )
        return args.get("_assistant_setup_id") if args else None

    @log_async(logger=logger)
    async def terminate_model(
        self,
        model_uid: str,
        suppress_exception=False,
        *,
        launch_id: Optional[str] = None,
        require_launch_id: bool = False,
        assistant_setup_id: Optional[str] = None,
    ):
        operation = self._initial_model_launches.get(model_uid)
        if assistant_setup_id is not None and operation is not None:
            return False
        if (
            operation is not None
            and operation.task is not asyncio.current_task()
            and (operation.cancelling or not operation.task.done())
        ):
            if launch_id is None and not require_launch_id:
                # Older API workers use the positional RPC and expect a refusal.
                raise ValueError(
                    "Initial launch is in progress; cancel the launch instead"
                )
            if launch_id != operation.launch_id:
                raise LaunchDeletePreconditionFailed(
                    "Refresh instance information and use the current launch_id to delete this launch"
                )
            return await self._wait_for_initial_launch_cleanup(
                model_uid, operation, delete=True
            )
        async with self._get_model_replica_lock(model_uid):
            if launch_id is not None:
                await self._reject_stale_launch_delete(model_uid)
            if assistant_setup_id is not None:
                replica_info = self._model_uid_to_replica_info.get(model_uid)
                if replica_info is None:
                    return False
                replicas = list(self._iter_active_replica_model_uids(model_uid))
                if not replicas or self._initial_model_launches.get(model_uid):
                    return False
                owners = await asyncio.gather(
                    *(
                        SupervisorActor._replica_assistant_setup_id(self, uid)
                        for uid in replicas
                    )
                )
                if (
                    any(owner != assistant_setup_id for owner in owners)
                    or self._model_uid_to_replica_info.get(model_uid)
                    is not replica_info
                    or list(self._iter_active_replica_model_uids(model_uid)) != replicas
                ):
                    return False
            SupervisorActor._check_manual_replica_drain_idle(self, model_uid)
            # A timed-out observer can release this lock before the Worker
            # finishes or the replica controller reconciles its routing.
            # Reject the entire DELETE before disturbing any sibling.
            if model_uid in getattr(
                self, "_scale_in_terminations", {}
            ).values() or SupervisorActor._replica_drain_pending(self, model_uid):
                raise ValueError(
                    "Replica scale-in is still settling. Retry model deletion later."
                )
            if self._initial_model_launches.get(model_uid) is not operation:
                raise ValueError(f"Model launch ownership changed, uid: {model_uid}")
            if (
                operation is not None
                and operation.cleanup_pending
                and not operation.cancelling
                and (operation.task.done() or operation.task is asyncio.current_task())
            ):
                await self._cleanup_failed_initial_model_launch(model_uid, operation)
                if operation.task.done():
                    await self._status_guard_ref.remove_failed_instance_info(model_uid)
                return
            if operation is not None and operation.task is not asyncio.current_task():
                raise ValueError(
                    "Initial launch is in progress; cancel the launch instead"
                )
            task = self._model_reload_tasks.pop(model_uid, None)
            if task is not None:
                # Do not await an actor RPC cancellation: a hung engine cannot
                # acknowledge it. Worker termination forcibly removes the pool.
                task.cancel()
            result = await self._terminate_model(model_uid, suppress_exception)
            return True if assistant_setup_id is not None else result

    async def _terminate_model(self, model_uid: str, suppress_exception=False):
        async def _terminate_one_model(_replica_model_uid):
            worker_refs = self._replica_model_uid_to_worker.get(
                _replica_model_uid, None
            )
            if not isinstance(worker_refs, (list, tuple)):
                worker_refs = [worker_refs]

            for worker_ref in worker_refs:
                if worker_ref is None:
                    raise ValueError(
                        f"Model not found in the model list, uid: {_replica_model_uid}"
                    )
                await worker_ref.terminate_model(model_uid=_replica_model_uid)
            self._replica_model_uid_to_worker.pop(_replica_model_uid, None)
            # A sibling may fail termination, leaving the model partially routed.
            info = self._model_uid_to_replica_info.get(model_uid)
            if info is not None:
                _invalidate_replica_capabilities(info)

        replica_info = self._model_uid_to_replica_info.get(model_uid, None)
        if replica_info is None:
            recovering = {
                key: address
                for key, address in self._recovering_replicas.items()
                if key[0] == model_uid
            }
            # A restarted Worker must not bring back a model deleted meanwhile.
            self._clear_unexpected_down_replicas(model_uid)
            # It has to stop its replica before the model can be launched again.
            self._recovering_replicas.update(recovering)
            if model_uid in getattr(self, "_retired_xavier_models", ()):
                return
            autoscaler = getattr(self, "_replica_autoscalers", {}).pop(model_uid, None)
            if autoscaler is not None:
                autoscaler.close()
                return
            if recovering:
                return
            if suppress_exception:
                return
            # Launch rollback removes routing but retains the failure details.
            # Check and remove in one actor call so a new CREATING instance
            # reusing the UID cannot be removed by a stale failure lookup.
            if await self._status_guard_ref.remove_failed_instance_info(model_uid):
                return
            raise ModelAlreadyAbsent(
                f"Model not found in the model list, uid: {model_uid}"
            )

        rep_model_uids = list(self._iter_active_replica_model_uids(model_uid))
        with SupervisorActor._refuse_claims(self, model_uid):
            results = await asyncio.gather(
                *(_terminate_one_model(rep_uid) for rep_uid in rep_model_uids),
                return_exceptions=True,
            )
        errors = [r for r in results if isinstance(r, Exception)]
        if errors and not suppress_exception:
            raise errors[0]
        await self._clear_model_routing(model_uid, rep_model_uids)

    async def _clear_model_routing(
        self, model_uid: str, rep_model_uids: List[str]
    ) -> None:
        autoscaler = getattr(self, "_replica_autoscalers", {}).pop(model_uid, None)
        if autoscaler is not None:
            autoscaler.close()
        self._model_uid_to_replica_info.pop(model_uid, None)
        self._model_reload_status.pop(model_uid, None)
        self._clear_unexpected_down_replicas(model_uid)
        for replica_model_uid in rep_model_uids:
            self._replica_model_uid_to_worker.pop(replica_model_uid, None)
            self._replica_model_uid_to_worker_shards.pop(replica_model_uid, None)
            self._clear_replica_model_gpu_memory(replica_model_uid)
        self._invalidate_list_models_debounce_cache()

        await self._cleanup_distributed_actors(model_uid)

    @staticmethod
    def _worker_has_gpu_capacity(alloc: Dict[str, Any], n_gpu: int) -> bool:
        total = unreserved_gpu_indices(alloc, alloc.get("total") or ())
        if len(total) < n_gpu:
            return False
        if alloc.get("allow_multi_replica_per_gpu", False):
            return True

        models = alloc.get("models") or {}
        user_specified = alloc.get("user_specified") or {}
        occupied = {
            gpu
            for gpu in total
            if models.get(gpu)
            or models.get(str(gpu))
            or user_specified.get(gpu)
            or user_specified.get(str(gpu))
        }
        return len(total - occupied) >= n_gpu

    @classmethod
    def _filter_gpu_worker_candidates(
        cls,
        candidates: List[Dict[str, Any]],
        n_gpu: Optional[Union[int, str]],
    ) -> List[Dict[str, Any]]:
        requested_gpu = n_gpu if isinstance(n_gpu, int) else 1
        feasible = [
            candidate
            for candidate in candidates
            if candidate["alloc"]
            and cls._worker_has_gpu_capacity(candidate["alloc"], requested_gpu)
        ]
        unknown = [candidate for candidate in candidates if not candidate["alloc"]]
        gpu_workers = [
            candidate
            for candidate in candidates
            if candidate["alloc"] and candidate["alloc"].get("total")
        ]
        if feasible:
            return feasible
        if unknown:
            # Keep best-effort compatibility when a worker cannot report its
            # allocation snapshot, but never prefer it over known capacity.
            return unknown
        if gpu_workers or isinstance(n_gpu, int):
            raise RuntimeError(f"No worker has capacity for {requested_gpu} GPU(s)")
        return candidates

    async def _select_worker_for_scale_up(
        self,
        n_gpu: Optional[Union[int, str]],
        *,
        decision_version: Optional[str] = None,
        launch_args: Optional[Dict[str, Any]] = None,
        reservation_versions: Optional[Dict[str, int]] = None,
    ) -> Tuple[xo.ActorRefType["WorkerActor"], Optional[List[int]]]:
        """Select a scale-up target using launch-time load/GPU snapshots."""
        from ..extensions import get_extensions

        if decision_version:
            _, worker_addresses = await self._resolve_decision_version_workers(
                decision_version
            )
            workers = [
                self._worker_address_to_worker[address]
                for address in worker_addresses
                if address in self._worker_address_to_worker
            ]
        else:
            workers = list(self._worker_address_to_worker.values())
        if not workers:
            raise RuntimeError("No available worker found")

        counts, allocations = await asyncio.gather(
            asyncio.gather(
                *[worker.get_model_count() for worker in workers],
                return_exceptions=True,
            ),
            asyncio.gather(
                *[worker.get_gpu_allocation_status() for worker in workers],
                return_exceptions=True,
            ),
        )
        candidates: List[Dict[str, Any]] = []
        options = launch_args or {}
        for worker_ref, count, alloc in zip(workers, counts, allocations):
            if isinstance(count, Exception):
                logger.warning(
                    "Failed to get model count from worker %s: %s",
                    worker_ref.address,
                    count,
                )
                continue
            if isinstance(alloc, Exception):
                log = logger.warning if get_extensions() else logger.debug
                log(
                    "Failed to fetch GPU allocation snapshot from worker %s: %s",
                    worker_ref.address,
                    alloc,
                )
                if get_extensions():
                    continue
                alloc = None
            if reservation_versions is not None:
                reservation_versions[worker_ref.address] = _reservation_version(alloc)
            if isinstance(alloc, dict) and alloc.get("scheduler_topology"):
                alloc = _placement_snapshot(alloc, options, options.get("envs"))
            candidates.append({"ref": worker_ref, "count": count, "alloc": alloc})

        if not candidates:
            raise RuntimeError("No available worker found")

        use_gpu = not (n_gpu is None or (isinstance(n_gpu, int) and n_gpu <= 0))
        if use_gpu:
            candidates = SupervisorActor._filter_gpu_worker_candidates(
                candidates, n_gpu
            )

            strategy_name = (XINFERENCE_LAUNCH_STRATEGY or "").lower()
            normalized = strategy_name.replace("-", "_")
            if normalized in ("idlefirst", "idle_first_launch_strategy"):
                strategy = IdleFirstLaunchStrategy(self._worker_status)
                return strategy.select_worker(
                    candidates,
                    n_gpu=n_gpu if isinstance(n_gpu, int) else None,
                )

        candidates.sort(
            key=lambda candidate: (candidate["count"], candidate["ref"].address)
        )
        return candidates[0]["ref"], None

    @log_async(logger=logger)
    async def add_model_replica(
        self,
        model_uid: str,
        replica_config: Optional[ReplicaConfig] = None,
        model_engine: Optional[str] = None,
        n_gpu: Optional[Union[int, str]] = None,
    ) -> Dict[str, Any]:
        """Add one replica while serializing scale changes for this model."""
        async with self._get_model_replica_lock(model_uid):
            SupervisorActor._check_manual_autoscaling(self, model_uid)
            SupervisorActor._check_manual_replica_drain_idle(self, model_uid)
            return await self._add_model_replica(
                model_uid, replica_config, model_engine=model_engine, n_gpu=n_gpu
            )

    @log_async(logger=logger)
    async def add_model_replicas(
        self,
        model_uid: str,
        replica: int = 1,
        replica_configs: Optional[List[ReplicaConfig]] = None,
        model_engine: Optional[str] = None,
        n_gpu: Optional[Union[int, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Add multiple replicas as one serialized, rollback-safe operation."""
        if replica < 1:
            raise ValueError("The replica count to add must be at least 1")
        if replica_configs is not None and len(replica_configs) != replica:
            raise ValueError("replica_configs length must match replica")
        if any(cfg.model_engine or cfg.engine_config for cfg in replica_configs or []):
            raise ValueError("Per-replica engine settings require explicit PD roles")

        async with self._get_model_replica_lock(model_uid):
            SupervisorActor._check_manual_autoscaling(self, model_uid)
            SupervisorActor._check_manual_replica_drain_idle(self, model_uid)
            results: List[Dict[str, Any]] = []
            try:
                for index in range(replica):
                    config = (
                        replica_configs[index] if replica_configs is not None else None
                    )
                    results.append(
                        await self._add_model_replica(
                            model_uid,
                            config,
                            model_engine=model_engine,
                            n_gpu=n_gpu,
                            pending_configs=itertools.islice(
                                replica_configs or (), index + 1, None
                            ),
                        )
                    )
            except Exception:
                claims = SupervisorActor._get_claims(self, model_uid)
                for result in reversed(results):
                    try:
                        with self._refuse_claims(result["replica_model_uid"]):
                            await self._terminate_model_replica(
                                model_uid, result["replica_id"], suppress_exception=True
                            )
                    except Exception:
                        logger.warning(
                            "Failed to roll back replica %s after scale-up failure",
                            result.get("replica_model_uid"),
                            exc_info=True,
                        )
                # The new replicas may have reused the IDs of lost ones.
                self._lost_replica_workers.update(claims)
                raise
            return results

    async def _add_model_replica(
        self,
        model_uid: str,
        replica_config: Optional[ReplicaConfig] = None,
        model_engine: Optional[str] = None,
        n_gpu: Optional[Union[int, str]] = None,
        *,
        pending_configs: Iterable[ReplicaConfig] = (),
    ) -> Dict[str, Any]:
        """Add a new replica to an already-running model (scale-up).

        Retrieves the original launch arguments from any existing replica,
        optionally resolves a target worker/GPU via ``replica_config``, and
        launches a single new replica.  The round-robin scheduler is
        refreshed to include the new replica automatically.

        Raises ``ValueError`` for models that do not support scale-up (e.g.
        Xavier or sharded models).

        Returns a dict with ``replica_id``, ``replica_model_uid``, and
        ``worker_address`` for the caller.
        """
        self._check_model_reload_idle(model_uid)
        # ---- 1. Look up the model ------------------------------------------------
        if model_uid in self._initial_model_launches:
            raise ValueError("Initial launch must finish before adding replicas")
        if model_uid in self._pd_model_mapping:
            raise ValueError(
                "PD topology cannot be resized in place; terminate and relaunch the model"
            )
        if replica_config and (
            replica_config.model_engine or replica_config.engine_config
        ):
            raise ValueError("Per-replica engine settings require explicit PD roles")
        replica_info = self._model_uid_to_replica_info.get(model_uid)
        if replica_info is None:
            raise ValueError(f"Model not found in the model list, uid: {model_uid}")

        if not replica_info.active_replica_ids:
            raise ValueError(f"Model has no active replicas, uid: {model_uid}")

        # ---- 2. Generate new replica id -----------------------------------------
        autoscaler = getattr(self, "_replica_autoscalers", {}).get(model_uid)
        reserved = autoscaler.draining if autoscaler is not None else set()
        reserved = reserved.union(replica_info.unconfirmed_xavier)
        # A restarted Worker is loading these again.
        reserved = reserved.union(
            index for uid, index in self._recovering_replicas if uid == model_uid
        )
        new_replica_id = max(reserved.union(replica_info.active_replica_ids)) + 1
        new_replica_uid = build_replica_model_uid(model_uid, new_replica_id)

        # ---- 3. Idempotency check ------------------------------------------------
        if new_replica_uid in self._replica_model_uid_to_worker:
            raise ValueError(f"Replica already exists, uid: {new_replica_uid}")

        # Keep retiring IDs reserved, but never depend on a retiring Worker
        # for the launch arguments of a new replica.
        source_id = next(
            (
                index
                for index in replica_info.active_replica_ids
                if not self._replica_is_draining(model_uid, index)
            ),
            None,
        )
        if source_id is None:
            raise RuntimeError(f"No serving replica for {model_uid}")
        any_replica_uid = build_replica_model_uid(model_uid, source_id)
        existing_worker_ref = self._replica_model_uid_to_worker.get(any_replica_uid)
        if existing_worker_ref is None:
            raise ValueError(
                f"Cannot find worker for existing replica: {any_replica_uid}"
            )
        # Normalise sharded-worker tuples to a single ref for the RPC lookup.
        if isinstance(existing_worker_ref, (list, tuple)):
            existing_worker_ref = existing_worker_ref[0]
        launch_args = await existing_worker_ref.get_launch_args(any_replica_uid)
        if not launch_args:
            raise RuntimeError(
                f"Cannot retrieve launch args for {any_replica_uid}; "
                f"the model may have been terminated concurrently."
            )

        # ---- 5. Check scale-up eligibility ---------------------------------------
        xavier_config = launch_args.get("xavier_config")
        if xavier_config:
            if not uses_replica_handoff(xavier_config):
                raise ValueError(
                    "Adding replicas to Xavier-distributed models is not supported."
                )
            engine = launch_args.get("model_engine") or ""
            if engine.lower() not in ("vllm", "sglang", "trt-llm", "mlx"):
                raise ValueError(
                    "Xavier scale-out requires a vLLM, SGLang, TRT-LLM or MLX source"
                )
            if model_engine and model_engine.lower() != engine.lower():
                raise ValueError(f"Xavier scale-out requires the same {engine} engine")
            cache_ref = self._xavier_cache_mapping.get(model_uid)
            if cache_ref is None:
                raise RuntimeError(f"Xavier storage is unavailable for {model_uid}")
            flag = (
                "native_scale_in"
                if xavier_config.get("native_scale_in")
                else "autoscaling_lmcache"
            )
            xavier_config = {
                flag: True,
                "cpu_prefix_cache": {
                    **xavier_config["cpu_prefix_cache"],
                    "address": cache_ref.address,
                    "uid": cache_ref.uid,
                },
            }
        if launch_args.get("n_worker", 1) > 1:
            raise ValueError(
                "Adding replicas to sharded models (n_worker > 1) is not supported."
            )

        # ---- 6. Resolve target worker / GPU --------------------------------------
        model_name = launch_args.get("model_name", "")
        decision_version = (
            launch_args.get("_xinference_decision_version")
            if len(self._worker_address_to_worker) > 1
            and (launch_args.get("model_type") or "").lower() == "decision"
            else None
        )
        cpu_only = is_cpu_only_model(launch_args.get("model_type"), model_name)
        if cpu_only:
            validate_cpu_only_placement(
                model_name, n_gpu, None, launch_args.get("device")
            )
        default_replica_uid = f"{model_uid}-{new_replica_id}"
        target_n_gpu: Optional[Union[int, str]]
        pending_pins: Dict[str, List[int]] = {}
        reservation_versions: Dict[str, int] = {}
        if replica_config is not None:
            # normalize_replica_configs aligns defaults to the list index. Scale-up
            # resolves one item at a time, so supply the actual replica id default.
            scale_config = replica_config
            if replica_config.replica_uid is None:
                scale_config = replica_config.copy(
                    update={"replica_uid": default_replica_uid}
                )
            _resolved_targets, _replica_uid_map = await self._resolve_replica_config(
                model_uid,
                replica=1,
                replica_config=[scale_config],
                cpu_only_model=model_name if cpu_only else None,
                reservation_versions=reservation_versions,
            )
            target_worker_ref, target_gpu_idx, target_n_gpu = _resolved_targets[0]
            # Earlier additions already appear in the live snapshot. Account
            # only for later pins on this Worker, without extra allocation RPCs.
            if (
                not target_gpu_idx
                and target_n_gpu
                and reservation_versions.get(target_worker_ref.address)
            ):
                for offset, cfg in enumerate(pending_configs, 1):
                    if len(cfg.devices) != 1:
                        continue  # Validated in order by _resolve_replica_config.
                    device = cfg.devices[0]
                    if not device.gpu_idx:
                        continue
                    destination = self._get_worker_ref_by_address(device.worker_ip)
                    if destination is None and self.is_local_deployment():
                        destination = target_worker_ref
                    if (
                        destination is not None
                        and destination.address == target_worker_ref.address
                    ):
                        owner = build_replica_model_uid(
                            model_uid, new_replica_id + offset
                        )
                        pending_pins[owner] = list(device.gpu_idx)
            replica_uid_label = _replica_uid_map.get(0)
            if decision_version:
                await self._resolve_decision_version_workers(
                    decision_version, pinned={target_worker_ref.address}
                )
        else:
            replica_uid_label = default_replica_uid
            target_n_gpu = (
                n_gpu if n_gpu is not None else launch_args.get("n_gpu", "auto")
            )
            if cpu_only:
                target_n_gpu = None
            cached_gpu_idx = launch_args.get("gpu_idx")
            if (
                target_n_gpu == "auto"
                and isinstance(cached_gpu_idx, (list, tuple))
                and cached_gpu_idx
            ):
                # Legacy explicit placement cached n_gpu="auto" alongside the
                # concrete indexes. Preserve the effective GPU count while
                # discarding those stale worker-local indexes.
                target_n_gpu = len(cached_gpu_idx)
            target_worker_ref, target_gpu_idx = await self._select_worker_for_scale_up(
                target_n_gpu,
                decision_version=decision_version,
                launch_args=launch_args,
                reservation_versions=reservation_versions,
            )

        # The placement/API layer uses 0 to express an explicit CPU choice,
        # while WorkerActor follows the launch API convention that CPU is
        # represented by None and rejects non-positive integer GPU counts.
        if target_n_gpu == 0:
            target_n_gpu = None

        existing_statuses = await self._status_guard_ref.get_replica_statuses(model_uid)
        existing_replica_uids = {
            (
                status.get("replica_uid")
                if isinstance(status, dict)
                else status.replica_uid
            )
            for status in existing_statuses
        }
        if replica_uid_label in existing_replica_uids:
            raise ValueError(
                f"Replica uid already exists for model {model_uid}: "
                f"{replica_uid_label}"
            )

        # ---- 7. Prepare launch args for the new replica -------------------------
        modified_args: Dict[str, Any] = dict(launch_args)
        if xavier_config:
            modified_args["xavier_config"] = xavier_config
        modified_args["model_uid"] = new_replica_uid
        modified_args["n_gpu"] = target_n_gpu
        if model_engine is not None:
            modified_args["model_engine"] = model_engine
        if (modified_args.get("model_type") or "LLM").lower() == "llm" and (
            modified_args.get("model_engine") or ""
        ).lower() in ("vllm", "sglang"):
            # Retention is local to a replica. Preserve an explicit choice;
            # otherwise the destination resolves Auto in its own environment.
            modified_args.setdefault("enable_weight_cache", None)
        else:
            modified_args.pop("enable_weight_cache", None)
        # Always overwrite gpu_idx so a placement config without explicit GPUs
        # does not inherit an old replica's pinned indexes.
        modified_args["gpu_idx"] = target_gpu_idx
        if target_gpu_idx is None and target_n_gpu:
            _set_gpu_reservations(
                modified_args,
                reservation_versions.get(target_worker_ref.address, 0),
                pending_pins,
            )
        # Strip internal fields that must not be forwarded verbatim.
        modified_args.pop("replica", None)
        modified_args.pop("replica_config", None)
        modified_args.pop("worker_ip", None)
        modified_args.pop("launch_ts", None)
        modified_args.pop("origin_uid", None)
        modified_args.pop("cached_xoscar_address", None)

        # ---- 8. Mark the new replica as creating before the potentially slow RPC.
        await self._status_guard_ref.update_replica_status(
            model_uid,
            new_replica_id,
            {
                "replica_model_uid": new_replica_uid,
                "worker_address": target_worker_ref.address,
                "status": LaunchStatus.CREATING.name,
                "created_ts": int(time.time()),
                "replica_uid": replica_uid_label,
                "gpu_idx": list(target_gpu_idx) if target_gpu_idx else None,
            },
        )

        # ---- 9. Launch the new replica on the target worker ---------------------
        worker_address = target_worker_ref.address
        self._workers_launching[worker_address] = (
            self._workers_launching.get(worker_address, 0) + 1
        )
        self._replicas_loading.add((model_uid, new_replica_id))
        instance_key = (model_uid, new_replica_id)
        self._replica_instances[instance_key] = (
            self._replica_instances.get(instance_key, 0) + 1
        )
        try:
            await target_worker_ref.launch_builtin_model(**modified_args)
            await target_worker_ref.wait_for_load(new_replica_uid)
        except Exception:
            # Best-effort cleanup: terminate the partially-launched replica on the
            # worker so it doesn't leak GPU memory.
            try:
                await target_worker_ref.terminate_model(
                    model_uid=new_replica_uid, is_model_die=True
                )
            except Exception:
                pass
            # A reconnect during launch/load may already have published this
            # replica. Remove that replayed route as well as the worker model.
            self._replica_model_uid_to_worker.pop(new_replica_uid, None)
            self._replica_model_uid_to_worker_shards.pop(new_replica_uid, None)
            current_info = self._model_uid_to_replica_info.get(model_uid)
            if current_info is not None:
                current_info.replica_to_worker_refs.pop(new_replica_id, None)
                current_info.active_replica_ids = [
                    index
                    for index in current_info.active_replica_ids
                    if index != new_replica_id
                ]
                self._refresh_replica_scheduler(current_info)
            self._invalidate_list_models_debounce_cache()
            try:
                await self._status_guard_ref.remove_replica_status(
                    model_uid, new_replica_id
                )
            except Exception:
                logger.warning(
                    "Failed to remove creating status for replica %s",
                    new_replica_uid,
                    exc_info=True,
                )
            if xavier_config:
                try:
                    await SupervisorActor._notify_model_services_changed(
                        self, model_uid
                    )
                except Exception:
                    logger.warning(
                        "Failed to report launch rollback for %s",
                        model_uid,
                        exc_info=True,
                    )
            raise
        finally:
            self._replicas_loading.discard((model_uid, new_replica_id))
            current = self._workers_launching.get(worker_address, 1) - 1
            if current <= 0:
                self._workers_launching.pop(worker_address, None)
            else:
                self._workers_launching[worker_address] = current

        # ---- 10. Register routing & replica info --------------------------------
        # Worker RPCs can re-enter add_worker and replace ReplicaInfo while
        # replaying the worker's snapshot. Publish into the current object,
        # not the one captured before launching; replay may already include us.
        replica_info = self._model_uid_to_replica_info.get(model_uid)
        if replica_info is None:
            replica_info = self._build_replica_info(0)
            self._model_uid_to_replica_info[model_uid] = replica_info
        self._replica_model_uid_to_worker[new_replica_uid] = target_worker_ref
        replica_info.replica_to_worker_refs[new_replica_id] = [target_worker_ref]
        if new_replica_id not in replica_info.active_replica_ids:
            replica_info.active_replica_ids.append(new_replica_id)
        self._refresh_replica_scheduler(replica_info)
        # The id can be one a dead worker took down; it is serving again.
        self._unexpected_down_replicas.pop((model_uid, new_replica_id), None)
        if xavier_config and getattr(self, "_controller_control", None) is not None:
            replica_info.pending_service_notification = True

        # ---- 11. Update status guard ---------------------------------------------
        # Note: update_replica_status does NOT bump instance_info.replica, so we
        # must explicitly update it afterward (mirrors terminate asymmetry).
        await self._status_guard_ref.update_replica_status(
            model_uid,
            new_replica_id,
            {
                "replica_model_uid": new_replica_uid,
                "worker_address": worker_address,
                "status": LaunchStatus.READY.name,
                "replica_uid": replica_uid_label,
                "gpu_idx": list(target_gpu_idx) if target_gpu_idx else None,
            },
        )
        await self._status_guard_ref.update_instance_info(
            model_uid,
            {"replica": len(replica_info.active_replica_ids)},
        )

        # ---- 12. Invalidate caches -----------------------------------------------
        self._invalidate_list_models_debounce_cache()

        if replica_info.pending_service_notification:
            # A loaded replica belongs to this deployment even if recording
            # the service graph fails. Retry only the notification on a tick.
            await SupervisorActor._notify_model_services_changed(self, model_uid)
            replica_info.pending_service_notification = False

        logger.info(
            "Added replica %d (%s) to model %s on worker %s",
            new_replica_id,
            new_replica_uid,
            model_uid,
            worker_address,
        )
        return {
            "replica_id": new_replica_id,
            "replica_model_uid": new_replica_uid,
            "worker_address": worker_address,
        }

    @log_async(logger=logger)
    async def terminate_model_replica(
        self, model_uid: str, replica_id: int, suppress_exception: bool = False
    ) -> int:
        async with self._get_model_replica_lock(model_uid):
            SupervisorActor._check_manual_autoscaling(self, model_uid)
            SupervisorActor._check_manual_replica_drain_idle(self, model_uid)
            replica_model_uid = build_replica_model_uid(model_uid, replica_id)
            with SupervisorActor._refuse_claims(self, replica_model_uid):
                return await self._terminate_model_replica(
                    model_uid, replica_id, suppress_exception
                )

    def _check_manual_drain_released(self, model_uid: str) -> None:
        """Keep a model UID reserved until its drain cleanup has finished.

        Drain cleanup addresses StatusGuard and distributed services by model
        UID. Until the drain is terminal, a relaunch with the same UID could
        have its state overwritten by that cleanup.
        """
        drain = getattr(self, "_manual_replica_drains", {}).get(model_uid)
        if drain is not None and drain.reserves_uid:
            raise ValueError(
                f"Replica drain {drain.request_id} of model {model_uid} has not "
                "finished; retry its deletion before launching this model UID"
            )

    def _check_manual_replica_drain_idle(self, model_uid: str) -> None:
        drain = getattr(self, "_manual_replica_drains", {}).get(model_uid)
        if drain is not None and drain.reserves_uid:
            raise ValueError("A manual replica drain is in progress")

    def _finish_manual_replica_drain(
        self, drain: ManualReplicaDrain, status: Literal["cancelled", "succeeded"]
    ) -> None:
        self._set_manual_drain_lease(drain, None)
        if drain.status not in ("cancelled", "succeeded"):
            drain.status = status
            if status == "cancelled":
                self._lift_manual_drain_cache_fence(drain)
        self._release_manual_drain_hold(drain)

    async def _check_manual_drain_cache_fence(
        self,
        model_uid: str,
        replica_id: int,
        worker,
        replicas: Dict[int, xo.ActorRefType],
    ) -> Dict[str, str]:
        """Refuse a Xavier drain that the running actors cannot complete safely.

        A Supervisor or Worker relaunch can retain model actors and model
        services running an earlier release. Such a target replica cannot stop
        peers from reading its KV cache, and such a collective manager cannot
        retire the target's rank, so recovering the survivor later would fail.
        The Worker must also support deleting only the confirmed instance.
        Check these capabilities before diverting traffic.
        """
        manager = getattr(self, "_collective_manager_mapping", {}).get(model_uid)
        try:
            if manager is None:
                raise AttributeError("retire_rank")
            await manager.get_retired_ranks()
            # Without an owner, this only counts: it never lifts a fence that
            # another drain owns.
            await replicas[replica_id].fence_peer_cache_leases(0)
        except AttributeError as error:
            raise ValueError(
                "The model runs Xavier actors from a version that cannot drain a "
                "replica safely; relaunch the model before draining one of its "
                "replicas"
            ) from error
        try:
            await worker.get_replica_drain_status(
                build_replica_model_uid(model_uid, replica_id)
            )
            return await worker.get_drain_replica_tokens(
                {
                    build_replica_model_uid(model_uid, i): ref
                    for i, ref in replicas.items()
                }
            )
        except AttributeError as error:
            raise ValueError(
                "Upgrade the Worker before draining a replica of this Xavier model"
            ) from error

    async def _exclude_drained_xavier_rank(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> None:
        """Retire the Xavier rank of a replica that is being deleted.

        Otherwise the block tracker keeps listing its snapshots, survivors keep
        trying to load them from a rank that no longer exists, and recovering
        the survivor later contacts the destroyed transfer actor.
        """
        if not drain.peer_cache:
            return
        # Rank 0 is the tracker; replica ``i`` is Xavier rank ``i + 1``.
        rank = drain.replica_id + 1
        # Starting the drain checked that the manager can retire ranks. A
        # failure stops the deletion before the worker terminates the replica:
        # the drain becomes "unknown", and its ID retries the idempotent
        # retirement. Otherwise recovering the survivor would later reach the
        # destroyed transfer actor.
        manager = self._collective_manager_mapping[model_uid]
        drain.retirement_manager = manager
        await manager.retire_rank(rank)

    def _lift_manual_drain_cache_fence(self, drain: ManualReplicaDrain) -> None:
        """Let peers lease the target's KV cache again; the fence also expires."""
        target = drain.replicas.get(drain.replica_id)
        if target is None or not drain.peer_cache:
            return

        async def lift() -> None:
            try:
                await target.fence_peer_cache_leases(0, drain.fence_owner)
            except Exception:
                logger.debug(
                    "Could not lift the KV lease fence of replica %s",
                    drain.replica_id,
                    exc_info=True,
                )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        tasks = self.__dict__.setdefault("_manual_drain_fence_tasks", set())
        task = loop.create_task(lift())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    def _release_manual_drain_hold(self, drain: ManualReplicaDrain) -> None:
        if drain.holds_maintenance and not drain.reserves_uid:
            drain.holds_maintenance = False
            self._upgrade_state.maintenance.end()

    @contextmanager
    def _reserve_drain_worker_updates(self, worker_address: str) -> Iterator[None]:
        # A replay can re-arm a cancelled Xavier drain before its Worker
        # status updates finish. Track that writer before the hold is renewed.
        drains = [
            drain
            for model_uid, drain in getattr(self, "_manual_replica_drains", {}).items()
            if (
                drain.holds_maintenance
                or (
                    drain.status == "cancelled"
                    and not drain.delete_confirmed
                    and drain.retirement_manager is not None
                    and self._collective_manager_mapping.get(model_uid)
                    is drain.retirement_manager
                )
            )
            and drain.worker.address == worker_address
        ]
        for drain in drains:
            drain.worker_updates += 1
        try:
            yield
        finally:
            for drain in drains:
                drain.worker_updates -= 1
                self._release_manual_drain_hold(drain)

    async def _finish_manual_drain_cleanup(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> None:
        """Run or join the drain's single cleanup owner until it finishes.

        A concurrent caller (a DELETE retry or a replica-death callback) waits
        for the active cleanup instead of starting a second one. A failure
        leaves ``cleanup_pending`` set, so a retry with the same drain ID
        resumes it. The work never waits on a Worker DELETE RPC: the DELETE
        path only reaches cleanup after its RPC has returned.
        """
        while drain.cleanup_pending:
            task = drain.cleanup_task
            if task is None or task.done():
                task = drain.cleanup_task = asyncio.ensure_future(
                    SupervisorActor._run_manual_drain_cleanup(self, model_uid, drain)
                )
            await asyncio.shield(task)

    async def _run_manual_drain_cleanup(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> None:
        worker, topology = drain.worker, drain.topology
        if not drain.delete_confirmed:
            await self._abandon_manual_replica_drain(model_uid, drain)
        while drain.cleanup_replica_ids:
            pending = drain.cleanup_replica_ids[:]
            for replica_id in pending:
                info = self._model_uid_to_replica_info.get(model_uid)
                if info is None or replica_id not in info.active_replica_ids:
                    await self._status_guard_ref.remove_replica_status(
                        model_uid, replica_id
                    )
            if len(pending) == len(drain.cleanup_replica_ids):
                published_count = await SupervisorActor._publish_replica_eviction(
                    self, model_uid, strict=True
                )
                info = self._model_uid_to_replica_info.get(model_uid)
                live_count = len(info.active_replica_ids) if info is not None else 0
                if published_count != live_count:
                    # A Worker eviction or inventory replay may have changed
                    # routing while the status RPC was in flight.
                    continue
            # Callbacks can enqueue another eviction during publication. The
            # same task publishes it before releasing the UID.
            del drain.cleanup_replica_ids[: len(pending)]
        if (
            not drain.delete_confirmed
            and drain.cancel_cleanup_pending
            and drain.retirement_manager is not None
            and (drain.worker is not worker or drain.topology is not topology)
        ):
            # Inventory was replayed during cleanup. Its owner will loop and
            # check the target against the current Worker and routes.
            return
        info = self._model_uid_to_replica_info.get(model_uid)
        drain.cancel_cleanup_pending = False
        if (
            drain.delete_confirmed
            and info is not None
            and info is drain.topology
            and len(info.active_replica_ids) == 1
            and drain.replica_id not in info.active_replica_ids
        ):
            self._finish_manual_replica_drain(drain, "succeeded")
        else:
            self._finish_manual_replica_drain(drain, "cancelled")

    def _queue_manual_drain_rank_cleanup(
        self,
        model_uid: str,
        drain: ManualReplicaDrain,
        worker: xo.ActorRefType["WorkerActor"],
        info: Optional[ReplicaInfo],
    ) -> None:
        """Keep the same drain ID responsible for a retained target's rank."""
        if (
            drain.delete_confirmed
            or drain.retirement_manager is None
            or self._collective_manager_mapping.get(model_uid)
            is not drain.retirement_manager
            or info is None
            or drain.replica_id not in info.active_replica_ids
            or self._replica_model_uid_to_worker.get(
                build_replica_model_uid(model_uid, drain.replica_id)
            )
            != worker
        ):
            return
        if not drain.holds_maintenance:
            # A health eviction may have released the hold before the same
            # Worker returned with the original collective still running.
            if not self._upgrade_state.maintenance.begin():
                return
            drain.holds_maintenance = True
        drain.topology = info
        drain.worker = worker
        drain.cancel_cleanup_pending = True

    def _reconcile_manual_drain_handoff(
        self, model_uid: str, drain: ManualReplicaDrain, worker, retained_models
    ) -> None:
        drain.worker = worker
        survivor_retained = all(
            retained_models.get(build_replica_model_uid(model_uid, replica_id))
            == original
            for replica_id, original in drain.replicas.items()
            if replica_id != drain.replica_id
        )
        if survivor_retained:
            return
        # The committed snapshot is authoritative for replicas on this Worker.
        # Keep any recovered replica, and prune only routes with no actor.
        info = self._model_uid_to_replica_info.get(model_uid)
        if info is drain.topology:
            for replica_id in drain.replicas:
                uid = build_replica_model_uid(model_uid, replica_id)
                if (
                    uid not in retained_models
                    and self._replica_model_uid_to_worker.get(uid) == worker
                ):
                    self._evict_replica_route(model_uid, replica_id)
                    drain.cleanup_replica_ids.append(replica_id)
            self._invalidate_list_models_debounce_cache()
        self._queue_manual_drain_rank_cleanup(
            model_uid, drain, worker, self._model_uid_to_replica_info.get(model_uid)
        )
        self._finish_manual_replica_drain(drain, "cancelled")

    def _set_manual_drain_lease(
        self, drain: ManualReplicaDrain, seconds: Optional[float]
    ) -> None:
        """Cancel a draining or drained drain that is not renewed in time.

        Deletion states have no lease: their outcome must be reconciled.
        """
        if drain.expiry is not None:
            drain.expiry.cancel()
            drain.expiry = None
        if seconds is None:
            return

        def expire() -> None:
            drain.expiry = None
            if drain.status in ("draining", "drained"):
                logger.warning(
                    "Manual drain %s of replica %s expired; restoring routing",
                    drain.request_id,
                    drain.replica_id,
                )
                self._finish_manual_replica_drain(drain, "cancelled")

        drain.expiry = asyncio.get_running_loop().call_later(seconds, expire)

    async def begin_manual_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> Dict[str, Any]:
        async with self._get_model_replica_lock(model_uid):
            existing = self._manual_replica_drains.get(model_uid)
            if existing is not None and existing.request_id == request_id:
                if existing.replica_id != replica_id:
                    raise ValueError("The request ID belongs to a different replica")
                if existing.status in ("cancelled", "succeeded"):
                    # A finished record may describe an earlier deployment.
                    raise ValueError(
                        f"Drain request ID {request_id} already finished as "
                        f"{existing.status}; use a new request ID"
                    )
                return existing.public()
            self._check_manual_replica_drain_idle(model_uid)
            self._check_manual_autoscaling(model_uid)
            self._check_model_reload_idle(model_uid)
            info = self._model_uid_to_replica_info.get(model_uid)
            if (
                info is None
                or len(info.active_replica_ids) != 2
                or replica_id not in info.active_replica_ids
                or model_uid in self._pd_model_mapping
                or model_uid in self._initial_model_launches
            ):
                raise ValueError(
                    "Manual drain requires two fixed replicas and an active target"
                )
            active_replica_ids = tuple(info.active_replica_ids)
            first, second = (
                self._replica_model_uid_to_worker.get(
                    build_replica_model_uid(model_uid, i)
                )
                for i in active_replica_ids
            )
            if first is None or isinstance(first, (list, tuple)) or first != second:
                raise ValueError(
                    "Manual drain requires both replicas on the same Worker"
                )
            descriptions = await asyncio.gather(
                *(
                    self.describe_model(
                        model_uid,
                        selected_replica_uid=build_replica_model_uid(model_uid, i),
                    )
                    for i in active_replica_ids
                )
            )
            if any(
                desc.get("model_type") != "LLM"
                or str(desc.get("model_engine", "")).lower() != "vllm"
                for desc in descriptions
            ):
                raise ValueError("Manual drain requires a vLLM language model")
            replicas = {
                i: await self._get_replica_model(model_uid, i)
                for i in active_replica_ids
            }
            peer_cache = model_uid in getattr(self, "_block_tracker_mapping", {})
            worker_replica_tokens = (
                await self._check_manual_drain_cache_fence(
                    model_uid, replica_id, first, replicas
                )
                if peer_cache
                else None
            )
            if (
                self._model_uid_to_replica_info.get(model_uid) is not info
                or tuple(info.active_replica_ids) != active_replica_ids
                or any(
                    self._replica_model_uid_to_worker.get(
                        build_replica_model_uid(model_uid, index)
                    )
                    != first
                    for index in active_replica_ids
                )
                or not self._upgrade_state.maintenance.begin()
            ):
                raise ValueError("The model topology or Supervisor changed")
            drain = ManualReplicaDrain(
                request_id,
                replica_id,
                info,
                replicas,
                first,
                peer_cache=peer_cache,
                worker_replica_tokens=worker_replica_tokens,
            )
            self._manual_replica_drains[model_uid] = drain
            self._set_manual_drain_lease(drain, MANUAL_DRAIN_POLL_LEASE)
            return drain.public()

    def get_manual_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> Dict[str, Any]:
        return self._manual_replica_drain(model_uid, replica_id, request_id).public()

    def _manual_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> ManualReplicaDrain:
        drain = self._manual_replica_drains.get(model_uid)
        if (
            drain is None
            or drain.replica_id != replica_id
            or drain.request_id != request_id
        ):
            raise ValueError("Manual replica drain was not found")
        return drain

    async def _verify_manual_replica_drain(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> bool:
        # A confirmed change cannot be undone, so end the drain and release
        # its maintenance hold. RPC errors propagate and leave it retryable.
        info = self._model_uid_to_replica_info.get(model_uid)
        if not self._manual_drain_pair_routed(model_uid, drain):
            await self._cancel_changed_manual_drain(model_uid, drain)
            raise ValueError(
                "The model topology changed during manual drain; "
                "the drain was cancelled"
            )
        for replica_id, original in drain.replicas.items():
            if await self._get_replica_model(model_uid, replica_id) != original:
                await self._cancel_changed_manual_drain(model_uid, drain)
                raise ValueError(
                    "A replica changed during manual drain; the drain was cancelled"
                )
        target = drain.replicas[drain.replica_id]
        # Survivor requests may still read KV blocks leased from the target.
        # Stop new leases first, then wait for the held ones to be released:
        # releasing a lease on a terminated target fails.
        peer_leases = (
            await target.fence_peer_cache_leases(
                MANUAL_DRAIN_CACHE_FENCE, drain.fence_owner
            )
            if drain.peer_cache
            else 0
        )
        load = await target.get_chat_routing_load()
        if self._model_uid_to_replica_info.get(
            model_uid
        ) is not info or not self._manual_drain_pair_routed(model_uid, drain):
            await self._cancel_changed_manual_drain(model_uid, drain)
            raise ValueError(
                "The model topology changed during manual drain; "
                "the drain was cancelled"
            )
        if type(peer_leases) is int and peer_leases > 0:
            logger.debug(
                "Manual drain %s waits for %d KV leases on replica %s",
                drain.request_id,
                peer_leases,
                drain.replica_id,
            )
            return False
        return type(load) is int and load == 0

    def _manual_drain_pair_routed(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> bool:
        info = self._model_uid_to_replica_info.get(model_uid)
        return (
            info is drain.topology
            and tuple(info.active_replica_ids) == tuple(drain.replicas)
            and all(
                self._replica_model_uid_to_worker.get(
                    build_replica_model_uid(model_uid, replica_id)
                )
                == drain.worker
                for replica_id in drain.replicas
            )
        )

    async def _cancel_changed_manual_drain(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> None:
        if drain.status == "deleting":
            drain.status = "unknown"
        if drain.status == "unknown":
            # Reconcile before releasing routing and maintenance. A failed
            # cleanup stays retryable with the original drain ID.
            drain.cancel_cleanup_pending = True
        if drain.cleanup_pending:
            await self._finish_manual_drain_cleanup(model_uid, drain)
        self._finish_manual_replica_drain(drain, "cancelled")

    async def renew_manual_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> Dict[str, Any]:
        """Keep a ``draining`` drain alive while its API poller waits."""
        drain = self._manual_replica_drain(model_uid, replica_id, request_id)
        if drain.status != "draining":
            raise ValueError("The manual replica drain is not in progress")
        self._set_manual_drain_lease(drain, MANUAL_DRAIN_POLL_LEASE)
        return drain.public()

    async def confirm_manual_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> bool:
        async with self._get_model_replica_lock(model_uid):
            drain = self._manual_replica_drain(model_uid, replica_id, request_id)
            if drain.status == "drained":
                return True
            if drain.status != "draining":
                raise ValueError("The manual replica drain is not in progress")
            idle = await self._verify_manual_replica_drain(model_uid, drain)
            if drain.status != "draining":
                raise ValueError("The manual replica drain is not in progress")
            if not idle:
                self._set_manual_drain_lease(drain, MANUAL_DRAIN_POLL_LEASE)
                return False
            drain.status = "drained"
            self._set_manual_drain_lease(drain, MANUAL_DRAIN_DELETE_LEASE)
            return True

    async def cancel_manual_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> Dict[str, Any]:
        async with self._get_model_replica_lock(model_uid):
            drain = self._manual_replica_drain(model_uid, replica_id, request_id)
            if drain.status in ("draining", "drained"):
                self._finish_manual_replica_drain(drain, "cancelled")
            elif drain.status != "cancelled":
                raise ValueError("The replica deletion can no longer be cancelled")
            return drain.public()

    async def terminate_drained_model_replica(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> int:
        async with self._get_model_replica_lock(model_uid):
            drain = self._manual_replica_drain(model_uid, replica_id, request_id)
            if drain.cleanup_pending:
                # A Worker callback may have cancelled the drain already, but
                # the original deployment's cleanup is still owed.
                await self._finish_manual_drain_cleanup(model_uid, drain)
                if drain.status != "succeeded":
                    raise ValueError(
                        "The original replicas changed during manual drain; "
                        "the drain was cancelled"
                    )
            if drain.status == "succeeded":
                info = self._model_uid_to_replica_info.get(model_uid)
                if info is not None and replica_id in info.active_replica_ids:
                    # A later scale-up reused this replica ID.
                    raise ValueError(
                        f"Drain request ID {request_id} already removed an "
                        "earlier replica; start a new drain"
                    )
                return 1
            if drain.status not in ("drained", "unknown"):
                raise ValueError("A confirmed replica drain is required")
            if drain.status == "unknown" and not (
                await self._manual_drain_survivor_intact(model_uid, drain)
            ):
                await self._cancel_changed_manual_drain(model_uid, drain)
                raise ValueError(
                    "The original replicas changed during manual drain; "
                    "the drain was cancelled"
                )
            worker_deleted = drain.status == "unknown" and (
                await self._manual_drain_target_removed(model_uid, drain)
            )
            if not worker_deleted and not await self._verify_manual_replica_drain(
                model_uid, drain
            ):
                raise ValueError("The target replica is no longer idle")
            if drain.status == "cancelled":
                raise ValueError("A confirmed replica drain is required")
            self._set_manual_drain_lease(drain, None)
            drain.status = "deleting"
            try:
                # Inside the guard: an interrupted deletion becomes "unknown"
                # and the same drain ID can retry it.
                await self._exclude_drained_xavier_rank(model_uid, drain)
                if drain.status == "cancelled":
                    await self._cancel_changed_manual_drain(model_uid, drain)
                    raise ValueError(
                        "The deployment changed during manual replica deletion"
                    )
                if worker_deleted:
                    if (
                        drain.retirement_manager is not None
                        and not await self._manual_drain_target_removed(
                            model_uid, drain
                        )
                    ):
                        await self._cancel_changed_manual_drain(model_uid, drain)
                        raise ValueError(
                            "A replica changed during manual drain; the drain was cancelled"
                        )
                    remaining = await self._finalize_replica_termination(
                        model_uid, replica_id, drain=drain
                    )
                else:
                    if drain.retirement_manager is not None:
                        # Rank retirement yields while a replica can die or
                        # recover. Recheck both actors and renew the KV fence
                        # before sending the Worker DELETE.
                        if not await self._verify_manual_replica_drain(
                            model_uid, drain
                        ):
                            raise ValueError("The target replica is no longer idle")
                        self._check_manual_replica_deletion(model_uid, drain)
                    remaining = await self._terminate_model_replica(
                        model_uid, replica_id, drain=drain
                    )
                if remaining != 1:
                    raise ValueError("The surviving replica could not be confirmed")
            except DrainReplicaChanged:
                await self._cancel_changed_manual_drain(model_uid, drain)
                raise
            except BaseException:
                if drain.status == "deleting":
                    drain.status = "unknown"
                raise
            self._finish_manual_replica_drain(drain, "succeeded")
            return remaining

    async def _manual_drain_target_status(
        self, drain: ManualReplicaDrain, target_uid: str
    ) -> Optional[str]:
        if not drain.peer_cache:
            return await drain.worker.get_model_launch_status(target_uid)
        status = await drain.worker.get_replica_drain_status(target_uid)
        if status == LaunchStatus.CREATING.name:
            raise ValueError(
                "The target replica is still recovering or launching. "
                "Retry deletion with the same drain ID."
            )
        return status

    async def _manual_drain_target_removed(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> bool:
        target_uid = build_replica_model_uid(model_uid, drain.replica_id)
        worker, topology = drain.worker, drain.topology
        # The routing entry can outlive a lost Worker reply, or already be gone
        # if the following StatusGuard update failed. Check the recorded owner.
        if await self._manual_drain_target_status(drain, target_uid) is not None:
            return False
        survivor_id = next(
            index for index in drain.replicas if index != drain.replica_id
        )
        survivor = await self._get_replica_model(model_uid, survivor_id)
        info = self._model_uid_to_replica_info.get(model_uid)
        if (
            info is not topology
            or drain.topology is not topology
            or tuple(info.active_replica_ids)
            not in (tuple(drain.replicas), (survivor_id,))
            or survivor != drain.replicas[survivor_id]
            or drain.worker != worker
            or not self._manual_drain_routes_match(model_uid, drain, worker)
        ):
            raise ValueError("The model topology changed during manual drain")
        return True

    async def _manual_drain_survivor_intact(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> bool:
        survivor_id = next(
            index for index in drain.replicas if index != drain.replica_id
        )
        info = self._model_uid_to_replica_info.get(model_uid)
        if (
            info is not drain.topology
            or survivor_id not in info.active_replica_ids
            or self._replica_model_uid_to_worker.get(
                build_replica_model_uid(model_uid, survivor_id)
            )
            != drain.worker
        ):
            return False
        survivor = await self._get_replica_model(model_uid, survivor_id)
        return (
            survivor == drain.replicas[survivor_id]
            and self._model_uid_to_replica_info.get(model_uid) is info
        )

    async def _abandon_manual_replica_drain(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> None:
        """Claim cleanup for a drain whose original replica pair is gone.

        Live and recreated replicas keep their routes. If an interrupted
        deletion already removed the target, drop only its stale route and
        queue its status row for cleanup before the drain ends.
        """
        target_uid = build_replica_model_uid(model_uid, drain.replica_id)
        owner, topology = drain.worker, drain.topology
        manager = drain.retirement_manager

        def stale_target_routed() -> bool:
            return (
                (
                    drain.status == "unknown"
                    or (drain.status == "cancelled" and drain.cancel_cleanup_pending)
                )
                and drain.worker is owner
                and self._model_uid_to_replica_info.get(model_uid) is topology
                and drain.replica_id in topology.active_replica_ids
                and self._replica_model_uid_to_worker.get(target_uid) == owner
                and (
                    manager is None
                    or self._collective_manager_mapping.get(model_uid) is manager
                )
            )

        if not stale_target_routed():
            return
        target_status = await self._manual_drain_target_status(drain, target_uid)
        if not stale_target_routed():
            return
        if target_status is None:
            self._evict_replica_route(model_uid, drain.replica_id)
            self._invalidate_list_models_debounce_cache()
            drain.cleanup_replica_ids.append(drain.replica_id)
            return

        if manager is not None:
            target = await self._get_replica_model(model_uid, drain.replica_id)
            if not stale_target_routed():
                return
            # If the survivor was evicted, the target is now the only live
            # replica. Preserve it as a member without rebuilding the old mesh.
            missing_peer_rank = next(
                (
                    replica_id + 1
                    for replica_id in drain.replicas
                    if replica_id not in topology.active_replica_ids
                ),
                None,
            )
            await manager.restore_retired_rank(
                drain.replica_id + 1, target.address, missing_peer_rank
            )
            drain.retirement_manager = None

    def _evict_replica_route(self, model_uid: str, replica_id: int) -> None:
        replica_model_uid = build_replica_model_uid(model_uid, replica_id)
        self._replica_model_uid_to_worker.pop(replica_model_uid, None)
        self._replica_model_uid_to_worker_shards.pop(replica_model_uid, None)
        self._clear_replica_model_gpu_memory(replica_model_uid)
        replica_info = self._model_uid_to_replica_info.get(model_uid)
        if replica_info is not None:
            replica_info.replica_to_worker_refs.pop(replica_id, None)
            if replica_id in replica_info.active_replica_ids:
                replica_info.active_replica_ids.remove(replica_id)
            self._refresh_replica_scheduler(replica_info)

    async def _reserve_replica_scale_in_drain(
        self, model_uid: str, replica_uid: str, model
    ) -> Optional[Tuple[str, int]]:
        if (
            getattr(self, "_controller_control", None) is None
            or model_uid not in self._xavier_cache_mapping
        ):
            return None
        worker = self._replica_model_uid_to_worker.get(replica_uid)
        if worker is None or isinstance(worker, (list, tuple)):
            raise RuntimeError("The source replica changed during scale-in")
        # Pin the donor before dispatch. Worker RPC retries must keep the
        # registration even if the actor address and UID are reused.
        registration = await xo.wait_for(model.scale_in_registration(), 3)
        if self._replica_model_uid_to_worker.get(replica_uid) is not worker:
            raise DrainReplicaChanged()
        return await xo.wait_for(
            worker.reserve_scale_in_drain(replica_uid, model, registration), 5
        )

    async def _prepare_replica_cache_for_scale_in(
        self,
        model_uid: str,
        replica_uid: str,
        model,
        drain_ticket: Optional[Tuple[str, int]] = None,
    ) -> Optional[ReplicaCacheHandoff]:
        cache = getattr(self, "_xavier_cache_mapping", {}).get(model_uid)
        if cache is None:
            return None
        worker = self._replica_model_uid_to_worker.get(replica_uid)
        if worker is None or isinstance(worker, (list, tuple)):
            raise RuntimeError("The source replica changed during scale-in")
        launch_args = await xo.wait_for(worker.get_launch_args(replica_uid), 5)
        if not launch_args:
            raise RuntimeError("The source replica changed during scale-in")
        if not uses_replica_handoff(launch_args.get("xavier_config")):
            return None
        if drain_ticket is None:
            tokens = await xo.wait_for(
                worker.get_drain_replica_tokens({replica_uid: model}), 5
            )
            token = tokens[replica_uid]
            lease = await xo.wait_for(cache.begin_scale_in(), 5)
        else:
            lease = await xo.wait_for(cache.begin_scale_in(), 5)
            token = await xo.wait_for(
                worker.prepare_scale_in_handoff(
                    replica_uid, model, drain_ticket, cache, lease
                ),
                5,
            )
        handoff = ReplicaCacheHandoff(
            cache, lease, worker, token, drain_ticket=drain_ticket
        )
        try:
            if drain_ticket is None:
                export = model.preserve_replica_prefix_cache(lease)
            else:
                export = model.preserve_replica_prefix_cache(lease, drain_ticket, cache)
            await xo.wait_for(export, 125)
        except (Exception, asyncio.CancelledError):
            await self._release_replica_cache_scale_in(handoff)
            raise
        return handoff

    async def _release_replica_cache_scale_in(
        self, handoff: ReplicaCacheHandoff
    ) -> None:
        if handoff.termination_dispatched or handoff.drain_ticket is not None:
            # A ticket transfers ownership before export. A lost reply cannot
            # distinguish live rollback from a dead donor with surviving ranks.
            return
        try:
            await xo.wait_for(handoff.cache.release_scale_in(handoff.lease), timeout=5)
        except Exception:
            logger.warning(
                "Could not release the replica KV handoff lease", exc_info=True
            )

    async def _restore_scale_in_route(
        self, model_uid: str, replica_id: int, worker, model, ticket: Tuple[str, int]
    ) -> None:
        """Reinstate only a retained registration omitted by a concurrent replay."""
        await self._discard_unpublished_status(model_uid)
        uid = build_replica_model_uid(model_uid, replica_id)
        registry = self._ownership_registry()
        lock = registry.lock(worker.address)
        # add_worker can have filtered the pending resource but not yet
        # published its snapshot. Let that writer finish before retrying.
        if lock.locked():
            raise ModelNotReadyError("Worker registration in progress")
        async with lock:
            if uid in self._replica_model_uid_to_worker:
                return
            current = self._worker_address_to_worker.get(worker.address)
            if current is None:
                raise ModelNotReadyError("Worker registration unavailable")
            if current != worker:
                return
            inventory = await xo.wait_for(
                current.controller_inventory(include_services=True), 5
            )
            if registry.incarnations.get(worker.address) != inventory["incarnation"]:
                raise DrainReplicaChanged()
            if await xo.wait_for(model.scale_in_registration(), 3) != ticket[0]:
                return
            rows = [
                row
                for row in inventory["replicas"]
                if row["replica_model_uid"] == uid and row.get("n_worker", 1) == 1
            ]
            if (
                uid in inventory["unsupported"]
                or len(rows) != 1
                or not await self._filter_worker_inventory(current, rows)
            ):
                raise ModelNotReadyError("Retained replica has not been readmitted")
            info = self._model_uid_to_replica_info.get(model_uid)
            if (
                info is None
                or uid in self._replica_model_uid_to_worker
                or self._worker_address_to_worker.get(worker.address) is not current
                or (model_uid, replica_id) in self._replicas_loading
            ):
                raise DrainReplicaChanged()
            key = (model_uid, replica_id)
            members = set(info.active_replica_ids)
            self._publishing_replicas.add(key)
            # Even the last live sibling can disappear during staging.
            self._unpublished_model_status[model_uid] = replica_id
            try:
                await self._rebuild_worker_status_guard_state(
                    current.address, rows, replica_count=len(members | {replica_id})
                )
                # A recovering donor can reuse the same UID without a death
                # callback. Its ticket must still be ready after staging.
                await xo.wait_for(
                    current.get_drain_replica_tokens(
                        {uid: model}, drain_ticket=ticket, validate_only=True
                    ),
                    3,
                )
                if self._controller_control is not None:
                    await self._controller_control.check()
                # A sibling can rebuild this model under a different Worker
                # lock. Death callbacks also run while the route is withheld.
                if (
                    key not in self._publishing_replicas
                    or self._model_uid_to_replica_info.get(model_uid) is not info
                    or set(info.active_replica_ids) != members
                    or self._worker_address_to_worker.get(worker.address) is not current
                    or registry.incarnations.get(worker.address)
                    != inventory["incarnation"]
                    or uid in self._replica_model_uid_to_worker
                    or key in self._replicas_loading
                ):
                    raise DrainReplicaChanged()
            except BaseException:
                await self._discard_unpublished_status(model_uid)
                raise
            finally:
                self._publishing_replicas.discard(key)
            self._replica_model_uid_to_worker[uid] = current
            info.replica_to_worker_refs[replica_id] = [current]
            if replica_id not in info.active_replica_ids:
                info.active_replica_ids.append(replica_id)
            self._refresh_replica_scheduler(info)
            self._replica_instances[key] = self._replica_instances.get(key, 0) + 1
            self._unexpected_down_replicas.pop(key, None)
            del self._unpublished_model_status[model_uid]
            self._invalidate_list_models_debounce_cache()

    async def _reconcile_replica_cache_scale_in(
        self, model_uid: str, replica_id: int, model, handoff: ReplicaCacheHandoff
    ) -> bool:
        replica_uid = build_replica_model_uid(model_uid, replica_id)
        info = self._model_uid_to_replica_info.get(model_uid)
        instance = self._replica_instances.get((model_uid, replica_id))

        def changed():
            routed = self._replica_model_uid_to_worker.get(replica_uid)
            return (
                routed != handoff.worker
                and (routed is not None or handoff.drain_ticket is None)
            ) or self._xavier_cache_mapping.get(model_uid) != handoff.cache

        if changed():
            return True
        if handoff.drain_ticket is not None:
            from .control_session import ControlSessionRejected

            # Only the Worker can resume the captured donor. A lost rank
            # can turn rollback into retirement, so read the outcome after
            # release. Stale tickets are a no-op on a replacement.
            try:
                await xo.wait_for(
                    handoff.worker.release_scale_in_drain(
                        replica_uid, model, handoff.drain_ticket
                    ),
                    5,
                )
            except asyncio.TimeoutError:
                # The Worker may still be settling. Retry the same ticket
                # before reading the donor state or restoring its route.
                return False
            except ControlSessionRejected as exc:
                if exc.reason in {"scale_in_pending", "scale_in_unconfirmed"}:
                    return False
                raise
        state = await xo.wait_for(
            handoff.worker.reconcile_scaled_in_model(replica_uid, handoff.token), 5
        )
        if changed():
            return True
        if (
            self._model_uid_to_replica_info.get(model_uid) is not info
            or self._replica_instances.get((model_uid, replica_id)) != instance
        ):
            # Inventory replay can replace the topology while retaining the
            # drained actor. Recheck its token on the next stable snapshot.
            return False
        if state == "retiring":
            return False
        # A fenced token can belong to a donor whose replacement is ready
        # before its next full Worker report. Only retirement proves absence.
        if (
            handoff.drain_ticket is not None
            and state not in ("retired", "ready")
            and replica_uid not in self._replica_model_uid_to_worker
        ):
            return False
        if state == "retired":
            await self._finalize_replica_termination(model_uid, replica_id)
        elif state in ("ready", "fenced"):
            # Only the original donor can have its admission restored.
            if state == "ready" and handoff.drain_ticket is None:
                await xo.wait_for(model.cancel_replica_drain(), 5)
            elif state == "ready" and handoff.drain_ticket is not None:
                await self._restore_scale_in_route(
                    model_uid, replica_id, handoff.worker, model, handoff.drain_ticket
                )
                if replica_uid not in self._replica_model_uid_to_worker:
                    return False
            if handoff.termination_dispatched:
                handoff.termination_dispatched = False
                await self._release_replica_cache_scale_in(handoff)
        return True

    async def _terminate_model_replica(
        self,
        model_uid: str,
        replica_id: int,
        suppress_exception: bool = False,
        *,
        drain: Optional[ManualReplicaDrain] = None,
        cache_handoff: Optional[ReplicaCacheHandoff] = None,
    ) -> int:
        self._check_model_reload_idle(model_uid)
        if model_uid in self._pd_model_mapping:
            raise ValueError(
                "PD topology cannot be resized in place; terminate and relaunch the model"
            )
        replica_model_uid = build_replica_model_uid(model_uid, replica_id)
        replica_info = self._model_uid_to_replica_info.get(model_uid)
        worker_refs = self._replica_model_uid_to_worker.get(replica_model_uid)
        if (
            replica_info is None
            or replica_id not in replica_info.active_replica_ids
            or worker_refs is None
        ):
            # Terminal records can outlive routing (worker loss or an interrupted
            # delete). Allow users to remove them without requiring a live route.
            statuses = await self._status_guard_ref.get_replica_statuses(model_uid)
            terminated = any(
                status.replica_id == replica_id
                and status.status == LaunchStatus.TERMINATED.name
                for status in statuses
            )
            replica_info = self._model_uid_to_replica_info.get(model_uid)
            worker_refs = self._replica_model_uid_to_worker.get(replica_model_uid)
            if not terminated:
                if replica_info is None:
                    raise ValueError(
                        f"Model not found in the model list, uid: {model_uid}"
                    )
                if replica_id not in replica_info.active_replica_ids:
                    raise ValueError(
                        f"Replica not found in the model list, uid: {model_uid}, replica_id: {replica_id}"
                    )
                if worker_refs is None:
                    raise ValueError(
                        f"Model not found in the model list, uid: {replica_model_uid}"
                    )
        if worker_refs is None:
            worker_refs = []
        if not isinstance(worker_refs, (list, tuple)):
            worker_refs = [worker_refs]

        topology = drain.topology if drain is not None else None
        try:
            for worker_ref in worker_refs:
                if cache_handoff is not None:
                    if (
                        worker_ref != cache_handoff.worker
                        or self._xavier_cache_mapping.get(model_uid)
                        != cache_handoff.cache
                    ):
                        raise RuntimeError(
                            "The source replica changed during KV handoff"
                        )
                    # The control hook may still be committing the Worker's
                    # receipt. Only bound observation, never cancel its owner.
                    termination = asyncio.ensure_future(
                        worker_ref.terminate_scaled_in_model(
                            replica_model_uid,
                            cache_handoff.token,
                            cache_handoff.cache.address,
                            cache_handoff.cache.uid,
                            cache_handoff.lease,
                        )
                    )
                    cache_handoff.termination_dispatched = True
                    self._scale_in_terminations[termination] = model_uid
                    termination.add_done_callback(self._scale_in_termination_done)
                    await asyncio.wait_for(
                        asyncio.shield(termination), _SCALE_IN_TERMINATION_TIMEOUT
                    )
                elif drain is not None and drain.worker_replica_tokens is not None:
                    await worker_ref.terminate_drained_model(
                        model_uid=replica_model_uid, tokens=drain.worker_replica_tokens
                    )
                else:
                    await worker_ref.terminate_model(model_uid=replica_model_uid)
        except ScaleInNotStarted:
            if cache_handoff is not None:
                cache_handoff.termination_dispatched = False
            raise
        except Exception:
            if not suppress_exception:
                raise

        if drain is not None and drain.topology is not topology:
            # A reconnect may have replayed the target while deletion was in
            # flight. Confirm that this UID is gone before dropping its route.
            self._check_manual_replica_deletion(model_uid, drain)
            owner, replayed_topology = drain.worker, drain.topology
            target_status = await self._manual_drain_target_status(
                drain, replica_model_uid
            )
            self._check_manual_replica_deletion(model_uid, drain)
            if drain.worker is not owner or drain.topology is not replayed_topology:
                raise ValueError(
                    "The deployment changed during manual replica deletion"
                )
            if target_status is not None:
                await self._cancel_changed_manual_drain(model_uid, drain)
                raise ValueError(
                    "The deployment changed during manual replica deletion"
                )
        return await self._finalize_replica_termination(
            model_uid, replica_id, drain=drain, lost=not worker_refs
        )

    def _scale_in_termination_done(self, task: asyncio.Future) -> None:
        self._scale_in_terminations.pop(task, None)
        if not task.cancelled():
            # Observe late exceptions. The token-based reconciliation path
            # independently checks whether the Worker accepted the claim.
            task.exception()

    def _check_manual_replica_deletion(
        self, model_uid: str, drain: ManualReplicaDrain
    ) -> None:
        if (
            drain.status != "deleting"
            or self._model_uid_to_replica_info.get(model_uid) is not drain.topology
            or not self._manual_drain_routes_match(model_uid, drain, drain.worker)
        ):
            raise ValueError("The deployment changed during manual replica deletion")

    def _manual_drain_routes_match(
        self,
        model_uid: str,
        drain: ManualReplicaDrain,
        owner: xo.ActorRefType["WorkerActor"],
    ) -> bool:
        for replica_id in drain.replicas:
            worker = self._replica_model_uid_to_worker.get(
                build_replica_model_uid(model_uid, replica_id)
            )
            if worker != owner and (
                replica_id != drain.replica_id or worker is not None
            ):
                return False
        return True

    async def _finalize_replica_termination(
        self,
        model_uid: str,
        replica_id: int,
        *,
        drain: Optional[ManualReplicaDrain] = None,
        lost: bool = False,
    ) -> int:
        if drain is not None:
            self._check_manual_replica_deletion(model_uid, drain)
            self._evict_replica_route(model_uid, replica_id)
            self._unexpected_down_replicas.pop((model_uid, replica_id), None)
            self._invalidate_list_models_debounce_cache()
            drain.delete_confirmed = True
            drain.cleanup_replica_ids.append(replica_id)
            await self._finish_manual_drain_cleanup(model_uid, drain)
            if drain.status != "succeeded":
                raise ValueError(
                    "The deployment changed during manual replica deletion"
                )
            return 1
        replica_model_uid = build_replica_model_uid(model_uid, replica_id)
        self._replica_model_uid_to_worker.pop(replica_model_uid, None)
        self._replica_model_uid_to_worker_shards.pop(replica_model_uid, None)
        # terminate_model can synchronously reconnect/replay before returning.
        # Its callback must remain free to run: acquiring the scale lock in
        # add_worker would deadlock this RPC. Re-read state after the await.
        replica_info = self._model_uid_to_replica_info.get(model_uid)
        if replica_info is not None:
            replica_info.replica_to_worker_refs.pop(replica_id, None)
            replica_info.active_replica_ids = [
                index
                for index in replica_info.active_replica_ids
                if index != replica_id
            ]
            self._refresh_replica_scheduler(replica_info)

        await self._status_guard_ref.remove_replica_status(model_uid, replica_id)
        # StatusGuard may retain other terminal rows; these are not live replicas.
        replica_info = self._model_uid_to_replica_info.get(model_uid)
        remaining_replica_count = (
            len(replica_info.active_replica_ids) if replica_info is not None else 0
        )
        self._clear_replica_model_gpu_memory(replica_model_uid)
        self._unexpected_down_replicas.pop((model_uid, replica_id), None)
        self._invalidate_list_models_debounce_cache()
        if not remaining_replica_count and SupervisorActor._has_xavier_drain(
            self, model_uid
        ):
            # Both confirmed and lost donors finish at the end of the tick,
            # after the policy releases its last drain.
            if replica_info is not None:
                replica_info.pending_xavier_ready = True
            return 0
        # Removing what was lost already does not give up the other lost replicas.
        SupervisorActor._cancel_claims(
            self, model_uid, replica_id if remaining_replica_count or lost else None
        )
        await self._status_guard_ref.update_instance_info(
            model_uid,
            {
                "replica": remaining_replica_count,
                "status": (
                    LaunchStatus.READY.name
                    if remaining_replica_count
                    else LaunchStatus.TERMINATED.name
                ),
            },
        )
        if remaining_replica_count > 0:
            return remaining_replica_count

        self._model_uid_to_replica_info.pop(model_uid, None)
        if not lost:
            self._clear_unexpected_down_replicas(model_uid)

        await self._cleanup_distributed_actors(
            model_uid, terminate_rank0_on_worker=True
        )

        return 0

    async def _create_model_service_actor(
        self, actor_class, *args, address, uid, **kwargs
    ):
        control = getattr(self, "_controller_control", None)
        if control is not None and callable(
            getattr(control.authority, "create_model_service", None)
        ):
            return await control.invoke(
                "create_model_service",
                actor_class,
                args,
                kwargs,
                address,
                uid,
                timeout=None,
                preserve_errors=True,
            )
        return await xo.create_actor(
            actor_class, *args, **kwargs, address=address, uid=uid
        )

    async def _destroy_model_service_actor(self, ref, *, xavier_cache: bool = False):
        control = getattr(self, "_controller_control", None)
        if control is not None and callable(
            getattr(control.authority, "destroy_model_service", None)
        ):
            return await control.invoke(
                "destroy_model_service", ref, timeout=None, preserve_errors=True
            )
        if (
            xavier_cache
            and control is not None
            and getattr(control.authority, "supports_model_service_recovery", False)
            is True
        ):
            raise RuntimeError(
                "Refusing unfenced destruction of a recoverable Xavier cache"
            )
        return await xo.destroy_actor(ref)

    async def _resolve_model_service_address(self, model_uid):
        control = getattr(self, "_controller_control", None)
        if control is None or not callable(
            getattr(control.authority, "model_service_address", None)
        ):
            return None
        address = await control.invoke("model_service_address", model_uid)
        if not isinstance(address, str) or not address:
            raise ValueError("Expected a model service actor address")
        return address

    async def _notify_model_services_changed(self, model_uid):
        control = getattr(self, "_controller_control", None)
        if control is not None and callable(
            getattr(control.authority, "model_services_changed", None)
        ):
            await control.invoke("model_services_changed", model_uid)

    async def _cleanup_distributed_actors(
        self, model_uid: str, terminate_rank0_on_worker: bool = True
    ) -> None:
        """Tear down supervisor-side actors/mappings created for distributed
        (Xavier) models when the last replica of ``model_uid`` goes away: the
        rank0 model, the collective manager, and the block tracker.

        Shared by terminate_model_replica (graceful teardown) and
        mark_replica_dead (auto-recover exhaustion). Without this, exhausting
        AUTO_RECOVER_LIMIT on a distributed model would leak the rank0 actor and
        the collective/block-tracker mappings, and a later launch reusing the
        same uid could hit stale actors.

        terminate_rank0_on_worker: when True, RPC the worker to terminate the
        rank0 model. Both terminate_model_replica (graceful) and
        mark_replica_dead (auto-recover exhaustion) pass True: rank0 is a
        SEPARATE subpool (launch_rank0_model appends its own sub pool with its
        own address) that a regular replica's OOM does NOT terminate -- the
        worker's recover_sub_pool only acts on the subpool whose address died,
        so an exhausted regular replica leaves rank0 alive. Dropping only the
        supervisor mapping would leak the rank0 actor/subpool. The RPC is
        bounded by xo.wait_for(5s) so a stalled worker cannot hold up the
        death-recovery tail path; failure/timeout is non-fatal.

        Deliberately does NOT touch _unexpected_down_replicas: callers decide
        whether the down marker stays lit (terminate clears it, mark_replica_dead
        keeps it for the failure gauge).
        """
        pd_ref = self._pd_model_mapping.pop(model_uid, None)
        cache_ref = self._xavier_cache_mapping.pop(model_uid, None)
        self._pd_roles.pop(model_uid, None)
        if pd_ref is not None:
            try:
                await SupervisorActor._destroy_model_service_actor(self, pd_ref)
            except Exception:
                logger.debug(
                    "Failed to destroy PD router for %s", model_uid, exc_info=True
                )
        for source in self._xavier_source_mapping.pop(model_uid, []):
            try:
                await xo.wait_for(
                    SupervisorActor._destroy_model_service_actor(self, source),
                    timeout=5,
                )
            except Exception:
                logger.warning(
                    "Destroy Xavier host source failed for %s", model_uid, exc_info=True
                )
        # Proxies own immutable CPU copies only. Drain them before closing the
        # optional L2 store; live PD sources have their own completion protocol.
        for history in reversed(self._xavier_history_mapping.pop(model_uid, [])):
            try:
                await SupervisorActor._destroy_model_service_actor(self, history)
            except Exception:
                logger.warning(
                    "Destroy Xavier history failed for %s", model_uid, exc_info=True
                )
        if cache_ref is not None:
            try:
                await SupervisorActor._destroy_model_service_actor(
                    self, cache_ref, xavier_cache=True
                )
            except Exception:
                logger.warning(
                    "Destroy Xavier cache failed for %s", model_uid, exc_info=True
                )

        rank0_uid = model_uid + "-rank0"
        rank0_worker_refs = self._replica_model_uid_to_worker.pop(rank0_uid, None)
        if rank0_worker_refs is not None and terminate_rank0_on_worker:
            if not isinstance(rank0_worker_refs, (list, tuple)):
                rank0_worker_refs = [rank0_worker_refs]
            for worker_ref in rank0_worker_refs:
                try:
                    await xo.wait_for(
                        worker_ref.terminate_model(model_uid=rank0_uid),
                        timeout=5,
                    )
                except Exception as e:
                    logger.debug(
                        "Terminate rank0 model failed, model uid: %s, error: %s",
                        rank0_uid,
                        e,
                    )

        collective_manager_ref = self._collective_manager_mapping.pop(model_uid, None)
        if collective_manager_ref is not None:
            try:
                await SupervisorActor._destroy_model_service_actor(
                    self, collective_manager_ref
                )
            except Exception as e:
                logger.debug(
                    "Destroy collective_manager_ref failed, model uid: %s, error: %s",
                    model_uid,
                    e,
                )

        block_tracker_ref = self._block_tracker_mapping.pop(model_uid, None)
        if block_tracker_ref is not None:
            try:
                await SupervisorActor._destroy_model_service_actor(
                    self, block_tracker_ref
                )
            except Exception as e:
                logger.debug(
                    "Destroy block_tracker_ref failed, model uid: %s, error: %s",
                    model_uid,
                    e,
                )

        try:
            await SupervisorActor._notify_model_services_changed(self, model_uid)
        except Exception:
            logger.warning(
                "Failed to report model service cleanup for %s",
                model_uid,
                exc_info=True,
            )

    async def mark_replica_dead(self, replica_model_uid: str) -> None:
        """Called back by worker after its local recover_sub_pool exhausts
        AUTO_RECOVER_LIMIT (worker.py "Stop recreating model actor.").

        Responsibilities: evict the dead replica from the round-robin scheduler
        and light up model_unexpected_termination; when the single/last replica
        dies, advance base_uid to TERMINATED and tear down the distributed
        (Xavier) actors/mappings via _cleanup_distributed_actors.

        Does NOT call back worker.terminate_model for the dead replica itself --
        the worker already terminated it locally before giving up recreating
        (recover_sub_pool calls terminate_model(is_model_die=True)). It DOES, on
        last-replica death, terminate the separate rank0 actor via
        _cleanup_distributed_actors, because a regular replica's OOM does not
        reach rank0's distinct subpool (see that helper).
        Equivalent to terminate_model_replica's "eviction half" (minus the dead
        replica's worker RPC) plus _record_unexpected_down_replicas'
        "observability half". Idempotent: no-op if the replica is already evicted.
        """
        parsed = self._get_model_uid_and_replica_index(replica_model_uid)
        if parsed is None:
            return
        base_uid, replica_idx = parsed
        # A terminal callback can precede publication of the restored route.
        # Invalidate that write even when there is no live route to evict.
        if getattr(self, "_publishing_replicas", None):
            self._publishing_replicas.discard(parsed)
        instances = getattr(self, "_replica_instances", {})
        instance = instances.get(parsed)
        if base_uid in getattr(self, "_pd_model_mapping", {}):
            await self.unregister_pd_replica(base_uid, replica_model_uid)

        replica_info = self._model_uid_to_replica_info.get(base_uid)
        if replica_info is None:
            return  # model already gone, idempotent no-op
        if replica_idx not in replica_info.active_replica_ids:
            return  # replica already evicted, idempotent no-op

        # Observability half: read model_name BEFORE any TERMINATED transition.
        # get_instance_info filters out TERMINATED entries; right now base_uid is
        # the ERROR the worker set (not filtered), so model_name is readable.
        try:
            info_list = await self._status_guard_ref.get_instance_info(
                model_uid=base_uid
            )
            m_name = info_list[0].model_name if info_list else "unknown"
        except Exception:
            m_name = "unknown"
        if (
            self._model_uid_to_replica_info.get(base_uid) is not replica_info
            or instances.get(parsed) != instance
            or replica_idx not in replica_info.active_replica_ids
        ):
            return
        self._unexpected_down_replicas[(base_uid, replica_idx)] = m_name
        # The Worker gave up on it, so its restart does not bring the model back.
        # A Worker that lost it before a DELETE must not do that either.
        SupervisorActor._cancel_claims(self, base_uid, replica_idx)
        logger.warning(
            "Replica down: worker exhausted auto-recover limit. "
            "model_uid: %s, model_name: %s, replica_index: %s",
            base_uid,
            m_name,
            replica_idx,
        )

        # Eviction half: mirror terminate_model_replica, minus
        # worker_ref.terminate_model.
        SupervisorActor._evict_replica_route(self, base_uid, replica_idx)

        drain = getattr(self, "_manual_replica_drains", {}).get(base_uid)
        if drain is not None and (
            drain.cleanup_pending
            or (
                drain.topology is replica_info
                and replica_idx in drain.replicas
                # An in-flight Worker DELETE settles before reconciliation.
                and drain.status in ("draining", "drained", "unknown")
            )
        ):
            drain.cleanup_replica_ids.append(replica_idx)
            # Worker callbacks may arrive while the owner awaits rank0
            # teardown. Hand off the eviction without awaiting that RPC.
            if drain.cleanup_task is not None and not drain.cleanup_task.done():
                return
            try:
                await SupervisorActor._finish_manual_drain_cleanup(
                    self, base_uid, drain
                )
            except Exception:
                logger.warning(
                    "Could not finish the manual drain cleanup of %s after "
                    "replica %s died; retry the drained replica's deletion",
                    base_uid,
                    replica_idx,
                    exc_info=True,
                )
            return
        await self._status_guard_ref.remove_replica_status(base_uid, replica_idx)
        await SupervisorActor._publish_replica_eviction(self, base_uid)

    def _replica_drain_pending(self, model_uid: str) -> bool:
        # Retirement still owns the empty topology while a replayed sibling's
        # READY write is pending, even after the policy released its ticket.
        controller = getattr(self, "_replica_autoscalers", {}).get(model_uid)
        if controller is None:
            return False
        info = self._model_uid_to_replica_info.get(model_uid)
        return bool(
            getattr(controller, "draining", None)
            or getattr(info, "pending_xavier_ready", False)
            or getattr(info, "unconfirmed_xavier", None)
        )

    def _has_xavier_drain(self, model_uid: str) -> bool:
        return (
            getattr(self, "_controller_control", None) is not None
            and model_uid in self._xavier_cache_mapping
            and SupervisorActor._replica_drain_pending(self, model_uid)
        )

    async def _publish_replica_eviction(
        self, base_uid: str, *, strict: bool = False
    ) -> int:
        """Publish the live replica count, taking a fully gone model offline.

        With ``strict``, a failed ``TERMINATED`` write raises so drain cleanup
        stays retryable; otherwise it is logged, as for replica death.
        """
        # StatusGuard may retain terminal rows; only ReplicaInfo represents
        # replicas that are still live and routable.
        replica_info = self._model_uid_to_replica_info.get(base_uid)
        remaining = len(replica_info.active_replica_ids) if replica_info else 0
        if remaining or SupervisorActor._has_xavier_drain(self, base_uid):
            if not remaining and replica_info is not None:
                replica_info.pending_xavier_ready = True
            status = LaunchStatus.READY if remaining else LaunchStatus.UPDATING
            await self._status_guard_ref.update_instance_info(
                base_uid,
                {"replica": remaining, "status": status.name},
            )
            return remaining

        # Single replica / last replica died -> take the model fully offline.
        self._model_uid_to_replica_info.pop(base_uid, None)

        # Tear down distributed (Xavier) actors/mappings. rank0 is a separate
        # subpool that the regular replica's OOM did NOT terminate (the worker
        # only recovered the dead replica's own subpool), so we must RPC the
        # worker to terminate it -- dropping just the supervisor mapping would
        # leak the rank0 actor/subpool. The RPC is bounded (xo.wait_for 5s) and
        # best-effort. Keeps the _unexpected_down_replicas marker lit for the
        # failure gauge.
        await self._cleanup_distributed_actors(base_uid, terminate_rank0_on_worker=True)

        try:
            await self._status_guard_ref.update_instance_info(
                base_uid, {"status": LaunchStatus.TERMINATED.name}
            )
        except Exception:
            if strict:
                raise
            logger.warning("Failed to mark %s TERMINATED in status guard", base_uid)

        # Autostart owns relaunching a dead model; this is its 4th trigger,
        # alongside startup, upsert_autostart_model and add_worker.
        self._schedule_autostart()
        return 0

    def _start_replica_autoscaler(
        self, model_uid: str, policy: Any, model_type: Optional[str]
    ) -> None:
        current = self._replica_autoscalers.get(model_uid)
        if current is not None:
            if current.policy == policy and not current.closed:
                return
            current.close()
        provider = resolve_replica_policy_provider()
        if provider is not None:
            state = self._replica_autoscalers[model_uid] = provider.create_controller(
                policy, model_type=model_type or "LLM"
            )
            state.task = asyncio.create_task(state.run(self, model_uid))

    def _check_manual_autoscaling(self, model_uid: str) -> None:
        if model_uid in getattr(self, "_replica_autoscalers", {}):
            raise ValueError(
                "This deployment manages its replica count through autoscaling"
            )

    async def get_model_prefill_metrics(self, model_uid: str) -> list[dict[str, float]]:
        """Let batch schedulers check online prefill pressure without reserving a turn."""
        info = self._model_uid_to_replica_info.get(model_uid)
        if info is None:
            return []

        async def read(index: int):
            try:
                model = await self._get_replica_model(
                    model_uid, index, rpc_timeout=_CHAT_ROUTING_PROBE_TIMEOUT
                )
                return await xo.wait_for(
                    model.get_prefill_metrics(), _CHAT_ROUTING_PROBE_TIMEOUT
                )
            except Exception:
                return None

        samples = await asyncio.gather(
            *(read(index) for index in info.active_replica_ids)
        )
        return [sample for sample in samples if isinstance(sample, dict)]

    def get_replica_autoscaling_status(
        self, model_uid: str, *, include_model_type: bool = False
    ) -> Optional[Dict[str, Any]]:
        state = getattr(self, "_replica_autoscalers", {}).get(model_uid)
        if state is None:
            return None
        info = self._model_uid_to_replica_info.get(model_uid)
        ready = (
            0 if info is None else len(set(info.active_replica_ids) - state.draining)
        )
        status = state.status(ready)
        if include_model_type:
            status["model_type"] = state.model_type
        return status

    def get_embedding_autoscaling_status(
        self, model_uid: str
    ) -> Optional[Dict[str, Any]]:
        return self.get_replica_autoscaling_status(model_uid)

    def _xavier_retirement_owner(
        self, address: str, original: Optional[str]
    ) -> Optional[str]:
        # Registration retires the previous incarnation only after inventory
        # replay. An uncommitted replacement cannot speak for the old Worker.
        registry = self._ownership_registry()
        current = registry.incarnations.get(address)
        if original == current or original in registry.retired.get(address, ()):
            return current
        return None

    async def _settle_xavier_retirement(
        self, model_uid: str, state: Any, cache: Any, info: ReplicaInfo
    ) -> None:
        # Keep ownership across the last proof and the corrective READY
        # write even when another sibling has stayed routed throughout.
        info.pending_xavier_ready = True
        registry = self._ownership_registry()
        # Even a committed replacement must prove the resource empty.
        for index, placement in list(info.unconfirmed_xavier.items()):
            address, original = placement
            worker = self._worker_address_to_worker.get(address)
            incarnation = self._xavier_retirement_owner(address, original)
            if not incarnation or worker is None or registry.lock(address).locked():
                continue
            uid = build_replica_model_uid(model_uid, index)
            resources = await xo.wait_for(
                worker.controller_resource_state(uid, include_recovery=True), 3
            )
            if (
                resources.get("empty") is True
                and resources.get("incarnation") == incarnation
                and registry.incarnations.get(address) == incarnation
                and resources.get("resource") == uid
                and self._worker_address_to_worker.get(address) is worker
                and not registry.lock(address).locked()
                and info.unconfirmed_xavier.get(index) is placement
            ):
                del info.unconfirmed_xavier[index]
        if info.unconfirmed_xavier:
            return
        # Inventory replay can restore a sibling while StatusGuard is writing.
        # Commit retirement only after the last reversible operation.
        if not info.active_replica_ids:
            await _await_handoff_status_update(
                self._status_guard_ref.update_instance_info(
                    model_uid, {"replica": 0, "status": LaunchStatus.TERMINATED.name}
                )
            )
            await self._controller_control.check()

        def still_owned():
            return (
                self._model_uid_to_replica_info.get(model_uid) is info
                and self._replica_autoscalers.get(model_uid) is state
                and self._xavier_cache_mapping.get(model_uid) is cache
                and not state.draining
            )

        if not still_owned():
            return
        if info.active_replica_ids:
            members = tuple(info.active_replica_ids)
            await _await_handoff_status_update(
                self._status_guard_ref.update_instance_info(
                    model_uid,
                    {"replica": len(members), "status": LaunchStatus.READY.name},
                )
            )
            await self._controller_control.check()
            # A second inventory can omit the sibling while READY is in
            # flight. Leave the next tick to publish the current membership.
            if (
                still_owned()
                and tuple(info.active_replica_ids) == members
                # Full inventory and health eviction both hold this lock
                # through their status lookups and route updates.
                and not any(
                    registry.lock(ref.address).locked()
                    for index in members
                    for ref in info.replica_to_worker_refs[index]
                )
            ):
                info.pending_xavier_ready = False
            return
        if info.unconfirmed_xavier:
            return
        # A late registration must not recreate destroyed services, even
        # after an idempotent DELETE. Only a fresh launch owns the UID again.
        self._retired_xavier_models.add(model_uid)
        for superseded in self._ownership_registry().registrations.values():
            superseded.add(model_uid)
        state.close()
        del self._replica_autoscalers[model_uid]
        del self._model_uid_to_replica_info[model_uid]
        await self._cleanup_distributed_actors(
            model_uid, terminate_rank0_on_worker=True
        )
        self._schedule_autostart()

    async def reconcile_autoscaled_replicas(self, model_uid: str) -> None:
        state = self._replica_autoscalers.get(model_uid)
        if state is None or model_uid in self._initial_model_launches or self._standby:
            return
        lock = self._get_model_replica_lock(model_uid)
        if lock.locked():
            return
        async with lock:
            if (
                self._replica_autoscalers.get(model_uid) is not state
                or not self._upgrade_state.maintenance.begin()
            ):
                return
            try:
                control = getattr(self, "_controller_control", None)
                # The autoscaler task may inherit the original launch request's
                # control context. Each tick can retire or recreate the same UID
                # and must have its own durable operation identity.
                scope = (
                    control.fence.local_scope(control.fence.capture_event())
                    if control is not None
                    else nullcontext()
                )
                with scope:
                    # A failed compensation must not depend on another
                    # rollback attempt. The donor may already be gone.
                    if model_uid in getattr(self, "_unpublished_model_status", ()):
                        try:
                            await self._discard_unpublished_status(model_uid)
                        except Exception:
                            logger.warning(
                                "Status cleanup pending for %s",
                                model_uid,
                                exc_info=True,
                            )
                    cache = (
                        getattr(self, "_xavier_cache_mapping", {}).get(model_uid)
                        if control
                        else None
                    )
                    await state.reconcile(self, model_uid)
                    if (
                        control is None
                        or cache is None
                        or self._xavier_cache_mapping.get(model_uid) is not cache
                        or self._replica_autoscalers.get(model_uid) is not state
                        or (info := self._model_uid_to_replica_info.get(model_uid))
                        is None
                    ):
                        return
                    # A terminal donor can disappear without a rollback RPC.
                    # Finish a deferred last-replica eviction only for the
                    # same deployment, after the controller drops its drain.
                    if (
                        (info.pending_xavier_ready or info.unconfirmed_xavier)
                        and not state.draining
                        and model_uid not in self._unpublished_model_status
                    ):
                        try:
                            await self._settle_xavier_retirement(
                                model_uid, state, cache, info
                            )
                        except Exception:
                            logger.warning(
                                "Xavier retirement pending for %s",
                                model_uid,
                                exc_info=True,
                            )
                    if info.pending_service_notification and info.active_replica_ids:
                        await control.check()
                        if (
                            self._model_uid_to_replica_info.get(model_uid) is info
                            and self._xavier_cache_mapping.get(model_uid) is cache
                            and self._replica_autoscalers.get(model_uid) is state
                            and info.active_replica_ids
                        ):
                            await self._notify_model_services_changed(model_uid)
                            info.pending_service_notification = False
            finally:
                self._upgrade_state.maintenance.end()

    @log_async(logger=logger, is_expected_exception=_is_expected_lookup_error)
    async def get_model(
        self,
        model_uid: str,
        routing_key: Optional[str] = None,
        *,
        for_inference: bool = True,
        required_features: tuple[str, ...] = (),
    ) -> xo.ActorRefType["ModelActor"]:
        model, _ = await self._select_model(
            model_uid,
            routing_key,
            for_inference=for_inference,
            routing_request=(
                {"required_features": required_features} if required_features else None
            ),
        )
        return model

    @log_async(
        logger=logger,
        ignore_kwargs=["routing_request"],
        is_expected_exception=_is_expected_lookup_error,
    )
    async def get_chat_model(
        self,
        model_uid: str,
        routing_key: Optional[str],
        reservation_id: str,
        routing_request: Optional[dict] = None,
    ) -> Union[
        Tuple[xo.ActorRefType["ModelActor"], bool],
        Tuple[xo.ActorRefType["ModelActor"], bool, bool],
    ]:
        model, reserved = await self._select_model(
            model_uid, routing_key, reservation_id, routing_request
        )
        # Older API servers expect a pair. Only the producer needs a cleanup RPC.
        if routing_request and routing_request.get("return_prefill_status"):
            info = self._model_uid_to_replica_info.get(model_uid)
            owner = (
                reserved
                and info is not None
                and info.flights.owns(routing_request["prefix_hint"], reservation_id)
            )
            return model, reserved, owner
        return model, reserved

    def _large_prefill_pair(self, uid: str, info: ReplicaInfo) -> tuple:
        if len(info.active_replica_ids) != 2:
            return ()
        instances = getattr(self, "_replica_instances", {})
        pair = tuple((r, instances.get((uid, r))) for r in info.active_replica_ids)
        if not all(self._replica_is_routable(uid, r, info, gen) for r, gen in pair):
            return ()
        return pair

    def large_prefill_event(
        self, replica_model_uid: str, ticket: str, action: str
    ) -> str:
        """Short, idempotent lease operations; never await a model on this path."""
        uid, replica = parse_replica_model_uid(replica_model_uid)
        info = self._model_uid_to_replica_info.get(uid)
        if info is None or replica not in info.active_replica_ids:
            return "skip"
        pair = self._large_prefill_pair(uid, info)
        if (
            not pair
            or not XINFERENCE_PREFILL_ROUTING
            or not xl_prefill_routing_enabled()
        ):
            info.large_prefill = None
            return "skip"
        group = info.large_prefill
        if group is None or group.instances != pair:
            group = info.large_prefill = LargePrefillGroup(pair)
        now = time.monotonic()
        result = group.event(replica, ticket, action, now)
        if result == "grant" and group.sampling(replica, ticket):
            # One bounded probe per lease heartbeat, not one per incoming chat.
            peer = next(r for r, _ in pair if r != replica)
            tasks = self.__dict__.setdefault("_large_prefill_probes", set())
            task = asyncio.create_task(
                self._sample_large_prefill_peer(uid, peer, group, replica, ticket, now)
            )
            group.probe = task
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        return result

    async def _sample_large_prefill_peer(
        self,
        uid: str,
        peer: int,
        group: LargePrefillGroup,
        replica: int,
        ticket: str,
        at: float,
    ) -> None:
        try:
            model = await self._get_replica_model(
                uid, peer, rpc_timeout=_CHAT_ROUTING_PROBE_TIMEOUT
            )
            slots = await xo.wait_for(
                model.get_large_prefill_capacity(), _CHAT_ROUTING_PROBE_TIMEOUT
            )
        except Exception:
            # Old workers and unavailable measurements preserve normal routing.
            slots = None
        # A disabled or unsupported peer returns None. Only a valid zero
        # means the peer actually checked capacity and refused the request.
        if type(slots) is not int or slots < 0:
            event = "probe_error"
            slots = 0
        else:
            event = "probe_available" if slots else "probe_full"
        info = self._model_uid_to_replica_info.get(uid)
        if info is not None and info.large_prefill is group:
            info.large_prefill_events[event] += 1
        group.sample(replica, ticket, at, slots)

    async def reselect_prefill(
        self, source: str, ticket: str, route: PrefillRoute, deadline: float, rid: str
    ):
        """Claim one fresh, shared diversion slot without moving local work."""
        if not XINFERENCE_PREFILL_ROUTING or not xl_prefill_reselect_enabled():
            return None
        uid, replica = parse_replica_model_uid(source)
        info = self._model_uid_to_replica_info.get(uid)
        group = info.large_prefill if info is not None else None
        if group is None or group.instances != route.pair:
            return None
        peer = next(r for r, _ in route.pair if r != replica)

        def valid():
            state = getattr(self, "_replica_autoscalers", {}).get(uid)
            return (
                time.time() < deadline
                and self._model_uid_to_replica_info.get(uid) is info
                and info.large_prefill is group
                and group.instances == self._large_prefill_pair(uid, info)
                and group.sampling(replica, ticket)
                and not (state and state.should_avoid(peer))
                and info.flights.can_redirect(route.prefix, route.reservation)
            )

        # Reuse this heartbeat's probe, even if its response races this RPC.
        if group.probe is not None:
            await asyncio.shield(group.probe)
        if not valid() or not group.redirect(replica, time.monotonic()):
            return None
        model = await self._get_replica_model(
            uid, peer, rpc_timeout=_CHAT_ROUTING_PROBE_TIMEOUT
        )
        handed_off = False
        try:
            reserved = await xo.wait_for(
                model.reserve_prefill_transfer(rid, deadline),
                _CHAT_ROUTING_PROBE_TIMEOUT,
            )
            if reserved is True and valid():
                handed_off = True
                return model
            return None
        finally:
            if not handed_off:
                # Even a timed-out RPC can have acquired a reservation.
                try:
                    await xo.wait_for(model.release_chat_reservation(rid), 0.1)
                except Exception:
                    logger.debug("Peer reservation cleanup failed", exc_info=True)

    def _prefer_large_prefill_peer(
        self, uid: str, info: ReplicaInfo, candidates: List[int]
    ) -> None:
        group = info.large_prefill
        if group is None or len(candidates) != 2 or not XINFERENCE_PREFILL_ROUTING:
            return
        if group.instances != self._large_prefill_pair(uid, info):
            info.large_prefill = None
            return
        state = getattr(self, "_replica_autoscalers", {}).get(uid)
        if state is not None and state.should_avoid(candidates[1]):
            return
        if group.redirect(candidates[0], time.monotonic()):
            candidates.reverse()
            info.large_prefill_events["initial_redirect"] += 1

    def finish_chat_prefill(
        self, model_uid: str, prefix: str, reservation: str
    ) -> None:
        info = self._model_uid_to_replica_info.get(model_uid)
        if info is not None:
            info.flights.finish(prefix, reservation)

    async def get_realtime_endpoint(
        self, model_uid: str, subject: str, task: str
    ) -> Dict[str, Any]:
        state = self._replica_autoscalers.get(model_uid)
        info = getattr(self, "_model_uid_to_replica_info", {}).get(model_uid)
        if state is None and (
            task != "full_duplex" or info is None or len(info.active_replica_ids) <= 1
        ):
            model = await self.get_model(model_uid)
            return await model.get_realtime_endpoint(subject, task)
        if info is None or not info.active_replica_ids:
            raise RealtimeError("endpoint_unavailable", "Model is not ready", 1013)
        # Calls can last minutes. Try the other replicas when the first one
        # has no free session slots, even when autoscaling is disabled.
        ids = list(info.active_replica_ids)
        first = next(info.scheduler)
        start = ids.index(first) if first in ids else 0
        candidates = ids[start:] + ids[:start]
        if state is not None:
            candidates.sort(key=state.should_avoid)
        busy = False
        retried: Set[int] = set()
        instances = getattr(self, "_replica_instances", {})
        for replica_id in candidates:
            topology = self._model_uid_to_replica_info.get(model_uid)
            instance = instances.get((model_uid, replica_id))

            def current() -> bool:
                return SupervisorActor._replica_is_routable(
                    self, model_uid, replica_id, topology, instance
                )

            if not current():
                continue
            try:
                model = await self._get_replica_model(model_uid, replica_id)
                if current():
                    descriptor = await model.get_realtime_endpoint(subject, task)
                    if current():
                        return descriptor
                    # Return a stale reservation to the actor that issued it.
                    # A fresh lookup could release against its replacement.
                    try:
                        await xo.wait_for(
                            model.release_realtime_ticket(descriptor["ticket"]),
                            XINFERENCE_GET_MODEL_RPC_TIMEOUT,
                        )
                    except Exception:
                        logger.debug(
                            "Could not release stale realtime ticket", exc_info=True
                        )
            except RealtimeError as exc:
                if current():
                    if exc.code == "capacity_exceeded":
                        busy = True
                    elif exc.code != "endpoint_unavailable":
                        raise
            except (
                ModelNotReadyError,
                xo.ActorNotExist,
                xo.ServerClosed,
                ConnectionError,
                asyncio.TimeoutError,
            ):
                pass
            except Exception:
                # A worker may still publish a stopping route, or lose the
                # model while a lookup is pending. Keep unrelated errors.
                if current():
                    uid = build_replica_model_uid(model_uid, replica_id)
                    stopping = await self._is_replica_stopping(uid)
                    if current() and not stopping:
                        raise
            if not current() and replica_id not in retried:
                # Try a replacement once, after the remaining siblings.
                retried.add(replica_id)
                candidates.append(replica_id)
        if busy:
            raise RealtimeError(
                "capacity_exceeded", "Realtime capacity unavailable", 1013
            )
        raise RealtimeError("endpoint_unavailable", "Model is not ready", 1013)

    async def release_realtime_ticket(
        self, replica_model_uid: str, ticket: str
    ) -> bool:
        """Return a failed handshake to its issuing replica without rescheduling."""
        model_uid, replica_id = parse_replica_model_uid(replica_model_uid)
        if replica_id < 0:
            return False
        model = await self._get_replica_model(model_uid, replica_id)
        return await model.release_realtime_ticket(ticket)

    async def _is_replica_stopping(self, uid: str) -> bool:
        """Whether the worker routed for ``uid`` reports it as stopping or stopped.

        Only the worker's own answer counts: a failed or unanswered read is not.
        The call is direct: ``actor_call`` would add a metadata keyword that
        ``WorkerActor.get_model_status`` does not accept.
        """
        try:
            route = self._replica_model_uid_to_worker[uid]
            worker = route[0] if isinstance(route, (list, tuple)) else route
            status = await xo.wait_for(
                worker.get_model_status(uid), XINFERENCE_GET_MODEL_RPC_TIMEOUT
            )
        except Exception:
            return False
        return getattr(status, "model_state", None) in ("stopping", "stopped")

    async def _select_model(
        self,
        model_uid: str,
        routing_key: Optional[str],
        reservation_id: Optional[str] = None,
        routing_request: Optional[dict] = None,
        *,
        for_inference: bool = True,
    ) -> Tuple[xo.ActorRefType["ModelActor"], bool]:
        if model_uid in self._pd_model_mapping:
            if model_uid not in self._pd_roles:
                raise ModelNotReadyError(f"PD model {model_uid} is not ready")
            return self._pd_model_mapping[model_uid], False
        replica_info = self._model_uid_to_replica_info.get(model_uid, None)
        if replica_info is None:
            available_uids = list(self._model_uid_to_replica_info.keys())
            raise ValueError(
                f"Model not found in the model list, uid: {model_uid}. "
                f"Available model uids: {available_uids}"
            )

        if not replica_info.active_replica_ids:
            raise ValueError(f"Model not found in the model list, uid: {model_uid}")

        eligible = None
        if for_inference:
            if routing_request and routing_request.get("required_features"):
                eligible = eligible_replicas(
                    replica_info.replica_capabilities,
                    replica_info.active_replica_ids,
                    routing_request["required_features"],
                )
            multi = len(replica_info.active_replica_ids) > 1
            interactive = routing_request and routing_request.get("interactive")
            prefix = None
            if (
                multi
                and routing_request
                and not interactive
                and (
                    model_uid in getattr(self, "_block_tracker_mapping", {})
                    or model_uid in getattr(self, "_xavier_cache_mapping", {})
                )
            ):
                prefix = routing_request.get("prefix_hint")
            # Only probe new keyless requests with long text on supported
            # replicas. Preserve the ordinary fast path for short prompts.
            route_prefill = (
                XINFERENCE_PREFILL_ROUTING
                and multi
                and getattr(replica_info, "prefill_routing", False)
                and routing_request
                and routing_request.get("prefix_hint")
            )
            if (
                routing_key is not None
                or (multi and interactive)
                # Local-first overflow must try the other replicas before
                # treating a busy round-robin choice as a full deployment.
                or (multi and routing_request and routing_request.get("check_capacity"))
                or prefix
                or route_prefill
            ):
                return await self._get_affinity_model(
                    model_uid,
                    replica_info,
                    routing_key,
                    reservation_id,
                    routing_request,
                    # A prefix flight may have been started by a request with
                    # different constraints. Never join it across candidate sets.
                    prefix=(
                        prefix
                        if eligible is None
                        or len(eligible) == len(replica_info.active_replica_ids)
                        else None
                    ),
                    eligible=eligible,
                )
        state = getattr(self, "_replica_autoscalers", {}).get(model_uid)
        if not for_inference:
            # One full cycle preserves the next turn for every iterator holder.
            candidates = list(
                itertools.islice(
                    replica_info.scheduler, len(replica_info.active_replica_ids)
                )
            )
            if state is not None:
                candidates = sorted(candidates, key=state.should_avoid)
            candidates = [
                replica
                for replica in candidates
                if not SupervisorActor._replica_is_draining(self, model_uid, replica)
            ]
            last_error: Exception = ModelNotReadyError(
                f"Model {model_uid} has no available replica"
            )
            stopping: Optional[Exception] = None
            has_sibling = len(candidates) > 1
            for replica_id in candidates:
                uid = build_replica_model_uid(model_uid, replica_id)
                try:
                    model = await self._get_replica_model(model_uid, replica_id)
                except ModelNotReadyError as exc:
                    last_error = exc
                except Exception as exc:
                    # A sole candidate keeps the ordinary lookup timeout.
                    is_stopping = has_sibling and await self._is_replica_stopping(uid)
                    if uid not in self._replica_model_uid_to_worker:
                        continue
                    if not is_stopping:
                        raise
                    stopping = stopping or exc
                else:
                    if uid in self._replica_model_uid_to_worker and not (
                        SupervisorActor._replica_is_draining(
                            self, model_uid, replica_id
                        )
                    ):
                        return model, False
            raise stopping if stopping is not None else last_error
        first = replica_info.next_eligible(eligible)
        # Advance round robin once per eligible turn. Replaced instances get one
        # retry after the other candidates.
        ids = replica_info.active_replica_ids
        start = ids.index(first) if first in ids else 0
        candidates = ids[start:] + ids[:start]
        if eligible is not None:
            candidates = [idx for idx in candidates if idx in eligible]
        if state is not None:
            candidates = sorted(candidates, key=state.should_avoid)
        if getattr(replica_info, "large_prefill", None) is not None:
            self._prefer_large_prefill_peer(model_uid, replica_info, candidates)
        last_error = ModelNotReadyError(f"Model {model_uid} has no available replica")
        saved_stopping: Optional[
            Tuple[Exception, int, Optional[ReplicaInfo], Optional[int]]
        ] = None
        attempts = 0
        instances = getattr(self, "_replica_instances", {})

        def routable(
            replica_id: int, topology: Optional[ReplicaInfo], instance: Optional[int]
        ) -> bool:
            return replica_info.supports_request(
                replica_id, routing_request
            ) and SupervisorActor._replica_is_routable(
                self, model_uid, replica_id, topology, instance
            )

        retried: Set[int] = set()

        def retry_if_replaced(replica_id: int) -> None:
            # Ask the current deployment's instance once, after the rest.
            topology = self._model_uid_to_replica_info.get(model_uid)
            current = instances.get((model_uid, replica_id))
            if replica_id not in retried and routable(replica_id, topology, current):
                retried.add(replica_id)
                candidates.append(replica_id)

        for replica_id in candidates:
            topology = self._model_uid_to_replica_info.get(model_uid)
            if (
                topology is not replica_info
                and routing_request
                and routing_request.get("required_features")
            ):
                raise ModelNotReadyError("Deployment changed during replica selection")
            instance = instances.get((model_uid, replica_id))
            uid = build_replica_model_uid(model_uid, replica_id)
            # A replica without a route yet is still asked: it reports launching.
            routed = uid in self._replica_model_uid_to_worker
            if (
                topology is None
                or replica_id not in topology.active_replica_ids
                or SupervisorActor._replica_is_draining(self, model_uid, replica_id)
            ):
                continue
            attempts += 1
            try:
                model = await self._get_replica_model(model_uid, replica_id)
            except ModelNotReadyError as exc:
                if routed and not routable(replica_id, topology, instance):
                    retry_if_replaced(replica_id)
                else:
                    last_error = exc
                continue
            except Exception as exc:
                if not routable(replica_id, topology, instance):
                    retry_if_replaced(replica_id)
                    continue
                # Skip a stopping fallback; the first replica keeps its error.
                # Recheck identity after the status probe, which can also yield.
                is_stopping = attempts > 1 and await self._is_replica_stopping(uid)
                if not routable(replica_id, topology, instance):
                    retry_if_replaced(replica_id)
                    continue
                if not is_stopping:
                    raise
                if saved_stopping is None:
                    saved_stopping = (exc, replica_id, topology, instance)
                continue
            if routable(replica_id, topology, instance):
                return model, False
            retry_if_replaced(replica_id)
        # A saved stopping error counts only while its instance is still routed.
        if saved_stopping is not None and routable(*saved_stopping[1:]):
            raise saved_stopping[0]
        raise last_error

    def _replica_is_routable(
        self,
        model_uid: str,
        replica_id: int,
        topology: Optional[ReplicaInfo],
        instance: Optional[int],
        *,
        allow_draining: bool = False,
    ) -> bool:
        return (
            topology is not None
            and self._model_uid_to_replica_info.get(model_uid) is topology
            and replica_id in topology.active_replica_ids
            and build_replica_model_uid(model_uid, replica_id)
            in self._replica_model_uid_to_worker
            and getattr(self, "_replica_instances", {}).get((model_uid, replica_id))
            == instance
            and (
                allow_draining
                or not SupervisorActor._replica_is_draining(self, model_uid, replica_id)
            )
        )

    def _replica_is_draining(self, model_uid: str, replica_id: int) -> bool:
        state = getattr(self, "_replica_autoscalers", {}).get(model_uid)
        if state is not None and replica_id in state.draining:
            return True
        drain = getattr(self, "_manual_replica_drains", {}).get(model_uid)
        return (
            drain is not None
            and drain.replica_id == replica_id
            and drain.status not in ("cancelled", "succeeded")
        )

    async def _rank_chat_replicas(
        self,
        model_uid: str,
        info: ReplicaInfo,
        preferred: int,
        request: dict,
        *,
        prefix: Optional[str] = None,
        reservation_id: Optional[str] = None,
        unbound: bool = False,
        reroutable: Optional[dict[int, PrefillRoute]] = None,
        eligible: Optional[set[int]] = None,
    ) -> tuple[list[int], dict[int, Any]]:
        replicas = (
            preferred,
            *(
                r
                for r in info.active_replica_ids
                if r != preferred and (eligible is None or r in eligible)
            ),
        )

        timings: Dict[int, Tuple[float, float]] = {}
        pressure: dict[int, float] = {}
        include_timings = "messages" in request and not request.get("interactive")

        async def probe(replica):
            model = None
            try:
                model = await self._get_replica_model(
                    model_uid, replica, rpc_timeout=_CHAT_ROUTING_PROBE_TIMEOUT
                )
                if XINFERENCE_PREFILL_ROUTING:
                    try:
                        load, metrics, costs = await xo.wait_for(
                            model.get_chat_prefill_load(
                                include_timings=include_timings
                            ),
                            _CHAT_ROUTING_PROBE_TIMEOUT,
                        )
                    except AttributeError as exc:
                        # Retained workers can predate the prefill probe.
                        if "has no attribute 'get_chat_prefill_load'" not in str(exc):
                            raise
                    else:
                        if metrics is not None:
                            pressure[replica] = metrics["pending_prefill_tokens"]
                        if costs is not None and include_timings:
                            timings[replica] = costs
                        return model, load
                if include_timings:
                    try:
                        load, costs = await xo.wait_for(
                            model.get_chat_routing_cost(), _CHAT_ROUTING_PROBE_TIMEOUT
                        )
                    except AttributeError as exc:
                        # Only workers without the combined probe need a second RPC.
                        if "has no attribute 'get_chat_routing_cost'" not in str(exc):
                            raise
                    else:
                        if costs is not None:
                            timings[replica] = costs
                        return model, load
                return model, await xo.wait_for(
                    model.get_chat_routing_load(), _CHAT_ROUTING_PROBE_TIMEOUT
                )
            except Exception:
                # Missing signals (including rolling upgrades) keep the usual
                # affinity and reservation path available.
                return model, None

        async def probe_all():
            # Bound each RPC separately. A slow replica must not discard
            # healthy snapshots, even if its cancellation reply stalls.
            results = await asyncio.gather(*(probe(r) for r in replicas))
            return dict(zip(replicas, results)), timings, pressure

        # Share only in-flight, prompt-independent load RPCs. Each caller
        # retains its own token lookup, tie breaker and admission checks.
        slot = None
        batch = info.prefix_probes if prefix else None
        if prefix and batch is None:
            batch = info.prefix_probes = _PrefixBatch(asyncio.create_task(probe_all()))
        if prefix and batch is not None and len(batch.slots) < _MAX_CHAT_PREFIX_PROBES:
            slot = _PrefixProbe(prefix, preferred)
            batch.slots.append(slot)
            try:
                shared, timings, pressure = await asyncio.shield(batch.probe)
            except BaseException:
                batch.slots.remove(slot)
                if not batch.slots:
                    if info.prefix_probes is batch:
                        info.prefix_probes = None
                    batch.probe.cancel()
                raise
            snapshots = [shared[r] for r in replicas]
        else:
            snapshots = await asyncio.gather(*(probe(r) for r in replicas))
        models = {
            replica: model
            for replica, (model, _) in zip(replicas, snapshots)
            if model is not None
        }
        loads = {
            replica: load
            for replica, (_, load) in zip(replicas, snapshots)
            if type(load) is int
        }
        if batch is not None and slot is not None and info.prefix_probes is batch:
            info.prefix_probes = None
            if len(loads) == len(replicas):
                batch.plan(info.flights, loads)
        cached, prompt_length = {}, 0
        tracker = getattr(self, "_block_tracker_mapping", {}).get(model_uid)
        unsupported = tracker is None
        model = next((model for model, _ in snapshots if model is not None), None)
        if (
            loads
            and tracker is not None
            and "messages" in request
            and model is not None
        ):

            async def match():
                nonlocal unsupported
                config = request["config"]
                tokens = await xo.wait_for(
                    model.get_chat_routing_tokens(request["messages"], config),
                    _CHAT_ROUTING_PROBE_TIMEOUT,
                )
                if not tokens:
                    unsupported = tokens is None
                    return {}, 0
                cached = await xo.wait_for(
                    tracker.match_routing_prefixes(tokens, config.get("cache_salt")),
                    _CHAT_ROUTING_PROBE_TIMEOUT,
                )
                return cached, len(tokens)

            try:
                cached, prompt_length = await match()
            except Exception:
                logger.debug("Chat routing cache probe unavailable", exc_info=True)

        # Compare milliseconds only with a complete, fresh set of observations.
        # Do not mix estimated times with the count-based fallback in one ranking.
        cached = {
            rank: count
            for rank, count in cached.items()
            if type(count) is int and 0 <= count <= prompt_length
        }
        have_pressure = bool(loads) and loads.keys() <= pressure.keys()
        estimates = {}
        if (
            prompt_length
            and loads
            and loads.keys() <= timings.keys()
            and any(cached.get(replica + 1) for replica in loads)
        ):
            for replica, work in loads.items():
                per_request, per_token = timings[replica]
                remaining = max(0, prompt_length - cached.get(replica + 1, 0))
                # Both estimates cover in-flight requests. Take the larger
                # backlog estimate before adding the new prompt's cold work.
                backlog = work * per_request
                if have_pressure:
                    backlog = max(backlog, pressure[replica] * per_token)
                estimates[replica] = backlog + remaining * per_token

        def score(replica):
            if estimates:
                return estimates.get(replica, float("inf"))
            load = loads.get(replica, float("inf"))
            # A largely cached prefill can justify one extra in-flight
            # request. Interactive traffic chooses the least loaded replica.
            tokens = cached.get(replica + 1, 0)
            if have_pressure:
                # Estimate cold work in 8K scheduler steps. Retain a charge
                # for concurrent decodes and reservations not yet submitted.
                uncached = prompt_length - tokens
                return load + (pressure.get(replica, 0) + uncached) / 8192
            return load - 2 * tokens / max(1, prompt_length)

        if inference_diagnostics.ENABLED and request.get("diagnostic_id"):
            fields: Dict[str, Any] = {
                "inference_id": request["diagnostic_id"],
                "loads": loads,
            }
            # Missing probe data is unknown. Never tokenize or issue RPCs for tracing.
            if estimates:
                fields["estimated_ttft_ms"] = {
                    replica: round(ms, 3) for replica, ms in estimates.items()
                }
            if prompt_length:
                fields["resident_tokens"] = {
                    replica: cached[replica + 1]
                    for replica in loads
                    if replica + 1 in cached
                }
                fields["probe_tokens"] = prompt_length
            inference_diagnostics.record("routing", **fields)
        if not loads:
            return sorted(replicas, key=lambda replica: replica not in models), models
        ranked = sorted(replicas, key=score)
        pinned = False
        if (
            slot is not None
            and batch is not None
            and not any(cached.values())
            and len(loads) == len(replicas)
        ):
            # A producer can finish during this request's own token lookup.
            target = None
            follower = None
            owner = batch.owners.get(slot.prefix)
            if owner and info.flights.owns(slot.prefix, owner[1]):
                target = owner[0]
            elif (
                # Keep the one-request spread tolerance in the same units as
                # the ranking, including pending cold work on each replica.
                (batch.spread and score(ranked[-1]) - score(ranked[0]) <= 1)
                or score(slot.replica) == score(ranked[0]) == score(preferred)
            ):
                target = slot.replica
            if (
                not owner
                and reservation_id
                and sum(p.prefix == slot.prefix for p in batch.slots) == 1
            ):
                follower = info.flights.join(slot.prefix, loads, reservation_id)
                if follower is not None:
                    target = follower
            if target is not None:
                ranked.remove(target)
                ranked.insert(0, target)
                pinned = bool(owner or follower is not None or batch.spread)
        # A prefix hint alone is not affinity. Leave concurrent groups, known
        # cache advantages and producer/follower reservations on their route.
        if (
            unbound
            and (
                getattr(info, "large_prefill", None) is not None
                or reroutable is not None
            )
            and len(loads) == len(replicas) == 2
            and not pinned
            and (batch is None or len(batch.slots) == 1)
            and (not prefix or slot is not None)
            and cached.get(ranked[0] + 1, 0) == cached.get(ranked[1] + 1, 0)
        ):
            first = ranked[0]
            # Initial skew blocks immediate diversion. A later offer must
            # pass a fresh capacity check even if this peer was busy here.
            if loads[ranked[1]] <= loads[first] + 1:
                self._prefer_large_prefill_peer(model_uid, info, ranked)
            if (
                reroutable is not None
                and first == ranked[0]
                and reservation_id
                and (unsupported or all(r + 1 in cached for r in replicas))
            ):
                pair = self._large_prefill_pair(model_uid, info)
                if pair:
                    reroutable[first] = PrefillRoute(
                        pair, request["prefix_hint"], reservation_id
                    )
        return ranked, models

    async def _get_affinity_model(
        self,
        model_uid: str,
        info: ReplicaInfo,
        routing_key: Optional[str],
        reservation_id: Optional[str] = None,
        routing_request: Optional[dict] = None,
        *,
        prefix: Optional[str] = None,
        eligible: Optional[set[int]] = None,
    ) -> Tuple[xo.ActorRefType["ModelActor"], bool]:
        routes = info.routing_keys

        def unavailable(replica: int) -> bool:
            return (
                (eligible is not None and replica not in eligible)
                or not info.supports_request(replica, routing_request)
                or SupervisorActor._replica_is_draining(self, model_uid, replica)
            )

        preferred = routes.get(routing_key) if routing_key is not None else None
        if (
            preferred is None
            or preferred not in info.active_replica_ids
            or (eligible is not None and preferred not in eligible)
        ):
            preferred = info.next_eligible(eligible)
            # Publish the first choice before awaiting a worker so concurrent
            # requests for a new key start with the same replica.
            if routing_key is not None:
                routes[routing_key] = preferred
        else:
            # An existing session retains its own tie-breaker.
            prefix = None
        if routing_key is not None:
            routes.move_to_end(routing_key)
            if len(routes) > _MAX_ROUTING_KEYS_PER_MODEL:
                routes.popitem(last=False)
        # Consume the scheduler only when falling back, so displaced sessions
        # spread across replicas without disturbing ordinary sticky requests.
        candidates: Iterator[int] = itertools.chain(
            (preferred,),
            (
                replica
                for replica in itertools.islice(
                    info.scheduler, len(info.active_replica_ids)
                )
                if replica != preferred
            ),
            # Other requests can advance the shared scheduler during a probe.
            # Include any replicas that its interleaved iteration skipped.
            tuple(info.active_replica_ids),
        )
        models: Dict[int, Any] = {}
        ranked = None
        reroutable: Optional[dict[int, PrefillRoute]] = None
        if (
            routing_request
            and eligible is None
            and routing_request.get("allow_prefill_reselect") is True
            and routing_request.get("prefix_hint")
            and not routing_request.get("interactive")
            and routing_key is None
            and len(info.active_replica_ids) == 2
            and XINFERENCE_PREFILL_ROUTING
            and xl_prefill_reselect_enabled()
        ):
            reroutable = {}
        # A constraint by itself must not turn sticky placement (in particular
        # an explicit priority) into a fan-out of load probes. A single
        # compatible replica also needs no ranking.
        if (
            routing_request
            and len(info.active_replica_ids) > 1
            and (eligible is None or len(eligible) > 1)
            and (
                not routing_request.get("required_features")
                or routing_request.get("interactive")
                or routing_request.get("allow_missing")
                or routing_request.get("check_capacity")
                or routing_request.get("prefix_hint")
                or "messages" in routing_request
            )
        ):
            try:
                ranked, models = await self._rank_chat_replicas(
                    model_uid,
                    info,
                    preferred,
                    routing_request,
                    prefix=prefix,
                    reservation_id=reservation_id,
                    unbound=routing_key is None,
                    reroutable=reroutable,
                    eligible=eligible,
                )
                candidates = iter(ranked)
            except asyncio.TimeoutError:
                pass
        busy = None
        last_error: Optional[Exception] = None
        preserve_route = False
        tried = set()
        reserved_model = None
        reserved_replica = None

        async def release_reservation(model) -> None:
            try:
                await xo.wait_for(
                    model.release_chat_reservation(reservation_id),
                    _AFFINITY_CAPACITY_TIMEOUT,
                )
            except Exception:
                logger.debug("Chat reservation cleanup failed", exc_info=True)

        @asynccontextmanager
        async def reservation_guard() -> AsyncGenerator[None, None]:
            nonlocal reserved_replica
            try:
                yield
            except BaseException:
                reserved_replica = None
                if reserved_model is not None:
                    cleanup = asyncio.create_task(release_reservation(reserved_model))
                    # Keep ownership through repeated cancellation. The helper's
                    # RPC deadline bounds this wait, without an outer timer.
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            pass
                raise
            finally:
                if prefix and reservation_id:
                    info.flights.settle(prefix, reservation_id, reserved_replica)

        async def lookup_candidates() -> (
            AsyncGenerator[Tuple[int, Optional[asyncio.Task]], None]
        ):
            if ranked is None:
                for replica in candidates:
                    yield replica, None
                return
            # Reuse reachable refs before starting ordinary worker lookups.
            for replica in ranked:
                if replica in models:
                    yield replica, None
            tasks = {
                asyncio.create_task(
                    self._get_replica_model(model_uid, replica, rpc_timeout=None)
                ): replica
                for replica in ranked
                if replica not in models
                and replica not in tried
                and replica in info.active_replica_ids
                and not unavailable(replica)
            }
            pending = set(tasks)
            try:
                while pending:
                    done, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in tasks:
                        if task in done:
                            yield tasks[task], task
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        async with reservation_guard(), aclosing(lookup_candidates()) as lookups:
            async for replica, lookup in lookups:
                if replica in tried or unavailable(replica):
                    continue
                tried.add(replica)
                try:
                    try:
                        model = models.get(replica)
                        if lookup is not None:
                            model = await lookup
                        elif model is None:
                            model = await self._get_replica_model(
                                model_uid, replica, rpc_timeout=None
                            )
                    except Exception as exc:
                        cause = getattr(exc, "__wrapped__", exc)
                        if type(cause) is not Exception:
                            raise
                        # Retained Workers report last_error as a plain Exception.
                        # Confirm the diagnostic, or its removal during cleanup.
                        status = await xo.wait_for(
                            self.get_model_status(
                                build_replica_model_uid(model_uid, replica)
                            ),
                            _AFFINITY_CAPACITY_TIMEOUT,
                        )
                        if status is not None and (
                            not status.last_error or status.last_error not in str(exc)
                        ):
                            raise
                        logger.warning(
                            "Skipping unavailable chat replica %s",
                            build_replica_model_uid(model_uid, replica),
                            exc_info=True,
                        )
                        last_error = exc
                        continue
                    available = True
                    reserved = False
                    if len(info.active_replica_ids) > 1:
                        try:
                            needs_capacity_probe = reservation_id is None
                            if reservation_id is not None:
                                try:
                                    route = (reroutable or {}).get(replica)
                                    if route is not None:
                                        try:
                                            reserved = await xo.wait_for(
                                                # Retained actors must deserialize arguments
                                                # before they can report a missing method.
                                                model.reserve_reroutable_chat(
                                                    route.pair,
                                                    route.prefix,
                                                    route.reservation,
                                                ),
                                                _AFFINITY_CAPACITY_TIMEOUT,
                                            )
                                        except AttributeError:
                                            # Retained actor without reselect support.
                                            reserved = False
                                    if not reserved:
                                        reserved = await xo.wait_for(
                                            model.reserve_chat_request(reservation_id),
                                            _AFFINITY_CAPACITY_TIMEOUT,
                                        )
                                    available = reserved
                                    if reserved:
                                        reserved_model = model
                                except asyncio.TimeoutError:
                                    # The actor may have committed before the reply timed out.
                                    await release_reservation(model)
                                    raise
                                except AttributeError as exc:
                                    if (
                                        "has no attribute 'reserve_chat_request'"
                                        not in str(exc)
                                    ):
                                        raise
                                    needs_capacity_probe = True
                            if needs_capacity_probe:
                                available = await xo.wait_for(
                                    model.can_accept_chat_request(),
                                    _AFFINITY_CAPACITY_TIMEOUT,
                                )
                        except asyncio.TimeoutError:
                            # A slow probe does not establish that a live actor is
                            # unavailable. Keep it as a fallback and retain affinity.
                            available = False
                            if replica == preferred:
                                preserve_route = True
                        except AttributeError as exc:
                            # Supervisor upgrades retain actors from older versions.
                            if "has no attribute 'can_accept_chat_request'" not in str(
                                exc
                            ):
                                raise
                except ModelNotReadyError:
                    continue
                except (
                    RuntimeError,
                    ValueError,
                    ConnectionError,
                    asyncio.TimeoutError,
                    xo.ActorNotExist,
                    xo.ServerClosed,
                ) as exc:
                    logger.warning(
                        "Skipping unavailable chat replica %s",
                        build_replica_model_uid(model_uid, replica),
                        exc_info=True,
                    )
                    last_error = exc
                    continue
                current_info = self._model_uid_to_replica_info.get(model_uid)
                if (
                    current_info is not info
                    or replica not in info.active_replica_ids
                    or unavailable(replica)
                ):
                    if reserved:
                        await release_reservation(model)
                        reserved_model = None
                    if current_info is not info:
                        break
                    continue
                if available:
                    # A concurrent request may already have moved or evicted this key.
                    if (
                        routing_key is not None
                        and not preserve_route
                        and routes.get(routing_key) == preferred
                    ):
                        routes[routing_key] = replica
                    if reserved:
                        reserved_replica = replica
                    return model, reserved
                if busy is None:
                    busy = (replica, model)
        if (
            busy is not None
            and self._model_uid_to_replica_info.get(model_uid) is info
            and busy[0] in info.active_replica_ids
            and not unavailable(busy[0])
        ):
            # Preserve the model's normal admission/error handling when every
            # reachable replica is at its limit or reloading.
            return busy[1], False
        if last_error is not None:
            raise last_error
        raise ModelNotReadyError(
            f"Model {model_uid} has no ready replica, please retry later"
        )

    async def _get_replica_model(
        self,
        model_uid: str,
        replica_id: int,
        *,
        rpc_timeout: Optional[float] = None,
    ) -> xo.ActorRefType["ModelActor"]:
        replica_model_uid = build_replica_model_uid(model_uid, replica_id)
        worker_ref = self._replica_model_uid_to_worker.get(replica_model_uid, None)
        if worker_ref is None:
            # replica_info exists but worker route not yet registered —
            # model is being launched (wait_ready=False), not missing.
            # Raise ModelNotReadyError (503) instead of ValueError (404)
            # so the negative cache is not poisoned and clients get a
            # retry-friendly response.
            raise ModelNotReadyError(
                f"Model {model_uid} is launching, not yet ready for inference"
            )
        if isinstance(worker_ref, (list, tuple)):
            # get first worker to fetch information if model across workers
            worker_ref = worker_ref[0]
        assert not isinstance(
            worker_ref, (list, tuple)
        ), "worker_ref must be a single worker"
        try:
            return await call_worker_route(
                self,
                replica_model_uid,
                worker_ref,
                "get_model",
                rpc_timeout=rpc_timeout,
                model_uid=replica_model_uid,
            )
        except ModelNotReadyError:
            raise ModelNotReadyError(
                f"Model {model_uid} is loading, please retry later"
            )

    @log_async(logger=logger)
    async def get_model_status(self, replica_model_uid: str):
        worker_ref = self._replica_model_uid_to_worker.get(replica_model_uid, None)
        if worker_ref is None:
            raise ValueError(
                f"Model not found in the model list, uid: {replica_model_uid}"
            )
        if isinstance(worker_ref, (list, tuple)):
            # get status from first shard if model has multiple shards across workers
            worker_ref = worker_ref[0]
        assert not isinstance(
            worker_ref, (list, tuple)
        ), "worker_ref must be a single worker"
        return await worker_ref.get_model_status(replica_model_uid)

    @log_async(logger=logger)
    async def describe_model(
        self,
        model_uid: str,
        for_recovery: bool = False,
        *,
        selected_replica_uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        replica_info = self._model_uid_to_replica_info.get(model_uid, None)
        if for_recovery and (
            replica_info is None or not replica_info.active_replica_ids
        ):
            for (known_uid, _), model_name in self._unexpected_down_replicas.items():
                if known_uid == model_uid:
                    return {"model_name": model_name}

        if replica_info is None:
            raise ValueError(f"Model not found in the model list, uid: {model_uid}")
        if not replica_info.active_replica_ids:
            raise ValueError(f"Model not found in the model list, uid: {model_uid}")
        if selected_replica_uid is not None and model_uid not in self._pd_model_mapping:
            selected_model_uid, replica_id = parse_replica_model_uid(
                selected_replica_uid
            )
            if (
                selected_model_uid != model_uid
                or replica_id not in replica_info.active_replica_ids
            ):
                raise ModelNotReadyError(
                    f"Model {model_uid}'s selected replica is no longer ready"
                )
            replica_model_uid = selected_replica_uid
        else:
            selected_replica_uid = None
            # Use the first live replica to avoid consuming the scheduler. Skip
            # replicas without a route yet (launching or relaunching), so one
            # loading replica does not hide the others.
            replica_uids = [
                build_replica_model_uid(model_uid, replica_id)
                for replica_id in replica_info.active_replica_ids
            ]
            replica_model_uid = next(
                (
                    uid
                    for uid in replica_uids
                    if uid in self._replica_model_uid_to_worker
                ),
                replica_uids[0],
            )
        worker_ref = self._replica_model_uid_to_worker.get(replica_model_uid, None)
        if worker_ref is None:
            raise ModelNotReadyError(
                f"Model {model_uid} is launching, not yet ready for inference"
            )
        if isinstance(worker_ref, (list, tuple)):
            # get status from first shard if model has multiple shards across workers
            worker_ref = worker_ref[0]
        assert not isinstance(
            worker_ref, (list, tuple)
        ), "worker_ref must be a single worker"
        try:
            info = await worker_ref.describe_model(model_uid=replica_model_uid)
        except ValueError as exc:
            # A Worker can remove the description before we remove its route.
            # Match the original RPC arguments, which exclude xoscar's prefix.
            if selected_replica_uid is not None and exc.args == (
                f"Model not found in the model list, uid: {replica_model_uid}",
            ):
                raise ModelNotReadyError(
                    f"Model {model_uid}'s selected replica is no longer ready"
                ) from exc
            raise
        if model_uid in self._pd_model_mapping:
            SupervisorActor._strip_pd_decision_ability(info)
        elif selected_replica_uid is not None and replica_info.replica_capabilities:
            # Only the internal selected-replica lookup needs the adapter's
            # declaration. A public model description may cover other engines.
            features = replica_info.replica_capabilities.get(replica_id)
            info["supports_multiple_choices"] = features is not None and "n" in features
        info["replica"] = replica_info.replica
        return info

    @staticmethod
    def _strip_pd_decision_ability(info: Dict[str, Any]) -> None:
        abilities = info.get("model_ability") or []
        if "decision" in abilities:
            info["model_ability"] = [
                ability for ability in abilities if ability != "decision"
            ]

    def _clear_worker_model_gpu_memory(self, worker_address: str) -> bool:
        removed = self._worker_model_gpu_memory.pop(worker_address, None) is not None
        self._worker_model_gpu_memory_update_time.pop(worker_address, None)
        if removed:
            self._invalidate_list_models_debounce_cache()
        return removed

    def _clear_replica_model_gpu_memory(self, replica_model_uid: str) -> bool:
        """Remove one replica without discarding other models on its worker."""
        changed = False
        for worker_address, per_model in list(self._worker_model_gpu_memory.items()):
            if per_model.pop(replica_model_uid, None) is None:
                continue
            changed = True
            if not per_model:
                self._worker_model_gpu_memory.pop(worker_address, None)
                self._worker_model_gpu_memory_update_time.pop(worker_address, None)
        if changed:
            self._invalidate_list_models_debounce_cache()
        return changed

    def _expire_worker_model_gpu_memory(self, now: Optional[float] = None) -> bool:
        """Drop GPU-memory snapshots that have exceeded their trust TTL."""
        now = time.time() if now is None else now
        expired_workers = [
            worker_address
            for worker_address in self._worker_model_gpu_memory
            if now - self._worker_model_gpu_memory_update_time.get(worker_address, 0.0)
            > XINFERENCE_MODEL_GPU_MEMORY_CACHE_TTL
        ]
        if not expired_workers:
            return False

        for worker_address in expired_workers:
            self._worker_model_gpu_memory.pop(worker_address, None)
            self._worker_model_gpu_memory_update_time.pop(worker_address, None)
            logger.info(
                "Expired model GPU memory snapshot for worker %s after %ss",
                worker_address,
                XINFERENCE_MODEL_GPU_MEMORY_CACHE_TTL,
            )
        self._invalidate_list_models_debounce_cache()
        return True

    @staticmethod
    def _is_valid_model_gpu_memory(value: object) -> bool:
        if not isinstance(value, dict):
            return False
        return all(
            isinstance(replica_uid, str)
            and isinstance(per_gpu, dict)
            and bool(per_gpu)
            and all(
                (
                    (isinstance(gpu_idx, int) and not isinstance(gpu_idx, bool))
                    or (isinstance(gpu_idx, str) and gpu_idx.isdigit())
                )
                and isinstance(memory, int)
                and not isinstance(memory, bool)
                and memory >= 0
                for gpu_idx, memory in per_gpu.items()
            )
            for replica_uid, per_gpu in value.items()
        )

    def _process_model_gpu_memory_report(
        self, worker_address: str, status: Dict[str, Any]
    ) -> None:
        """Apply the internal three-state GPU-memory telemetry protocol."""
        if not isinstance(status, dict) or "model_gpu_memory" not in status:
            # Collection was skipped or failed. Keep the last valid snapshot
            # until its trust TTL expires.
            return

        model_gpu_memory = status.pop("model_gpu_memory")
        if not self._is_valid_model_gpu_memory(model_gpu_memory):
            logger.warning(
                "Ignoring invalid model_gpu_memory from worker %s: %s",
                worker_address,
                type(model_gpu_memory).__name__,
            )
            return

        if model_gpu_memory:
            self._worker_model_gpu_memory[worker_address] = model_gpu_memory
            self._worker_model_gpu_memory_update_time[worker_address] = time.time()
            self._invalidate_list_models_debounce_cache()
        else:
            self._clear_worker_model_gpu_memory(worker_address)

    @log_async(logger=logger)
    async def list_models(self) -> Dict[str, Dict[str, Any]]:
        # Fast path: return cached result if within debounce window.
        # During rapid UI refresh (every ~1 s), this prevents redundant
        # RPC sweeps to all workers, reducing concurrent xoscar transport
        # pressure.  Set XINFERENCE_LIST_MODELS_DEBOUNCE_SECONDS=0 to
        # disable debounce caching.
        # Use the timestamp (not the dict) as the cache-validity sentinel
        # so that a genuinely empty model list ({}) is also cached.
        now = time.time()
        self._expire_worker_model_gpu_memory(now)
        if (
            XINFERENCE_LIST_MODELS_DEBOUNCE_SECONDS > 0
            and self._list_models_result_cache_time > 0
            and (now - self._list_models_result_cache_time)
            < XINFERENCE_LIST_MODELS_DEBOUNCE_SECONDS
        ):
            logger.debug(
                "list_models: returning cached result (age %.1fs, %d models)",
                now - self._list_models_result_cache_time,
                len(self._list_models_result_cache),
            )
            return self._list_models_result_cache.copy()

        # Single-flight: only one cache-miss RPC sweep at a time.
        # Concurrent callers wait on the lock and then double-check the
        # cache (which may have been filled by the preceding sweep).
        async with self._list_models_sweep_lock:
            now = time.time()
            self._expire_worker_model_gpu_memory(now)
            if (
                XINFERENCE_LIST_MODELS_DEBOUNCE_SECONDS > 0
                and self._list_models_result_cache_time > 0
                and (now - self._list_models_result_cache_time)
                < XINFERENCE_LIST_MODELS_DEBOUNCE_SECONDS
            ):
                logger.debug(
                    "list_models: returning cached result after waiting "
                    "for in-flight sweep (age %.1fs, %d models)",
                    now - self._list_models_result_cache_time,
                    len(self._list_models_result_cache),
                )
                return self._list_models_result_cache.copy()

            # Snapshot the cache version before the RPC sweep so that if
            # _invalidate_list_models_debounce_cache is called concurrently
            # (e.g. from a launch / termination), the stale sweep result
            # is not written back over the invalidation.
            current_version = self._list_models_cache_version

            ret: Dict[str, Dict[str, Any]] = {}

            workers = list(self._worker_address_to_worker.items())
            if not workers:
                return {}

            async def _fetch_one(
                worker_address: str, worker_ref: xo.ActorRefType["WorkerActor"]
            ) -> Dict[str, Dict[str, Any]]:
                try:
                    result = await xo.wait_for(
                        worker_ref.list_models(),
                        XINFERENCE_LIST_MODELS_PER_WORKER_TIMEOUT,
                    )
                    # Update cache on success
                    self._list_models_cache[worker_address] = result
                    return result
                except Exception as ex:
                    cached = self._list_models_cache.get(worker_address, {})
                    if cached:
                        logger.warning(
                            "list_models from worker %s failed or timed out: %s, "
                            "returning cached result (%d models)",
                            worker_address,
                            ex,
                            len(cached),
                        )
                    else:
                        logger.warning(
                            "list_models from worker %s failed or timed out: %s",
                            worker_address,
                            ex,
                        )
                    return cached

            parts = await asyncio.gather(
                *(_fetch_one(addr, ref) for addr, ref in workers)
            )
            for part in parts:
                ret.update(part)

            # Cache per-replica GPU info before dedup (for get_cluster_metrics_data)
            replica_gpu_cache: Dict[str, list] = {}
            for replica_uid, spec in ret.items():
                accelerators = spec.get("accelerators")
                if accelerators:
                    replica_gpu_cache[replica_uid] = [str(a) for a in accelerators]
            self._replica_gpu_cache = replica_gpu_cache

            # Keep worker-returned specs in _list_models_cache pristine. The
            # replica count and GPU-memory fields below are response-only
            # decorations; mutating cached specs would let stale telemetry leak
            # back into a later fallback response after a worker RPC failure.
            running_model_info = {
                parse_replica_model_uid(k)[0]: dict(v) for k, v in ret.items()
            }

            for uid in self._pd_model_mapping.keys() & running_model_info.keys():
                SupervisorActor._strip_pd_decision_ability(running_model_info[uid])

            # Aggregate per-process GPU memory (real-time, from
            # nvmlDeviceGetComputeRunningProcesses) into base-model granularity so
            # the REST /v1/models response can surface it. _worker_model_gpu_memory
            # is keyed by worker_address -> replica_model_uid -> {gpu_idx -> bytes}.
            # GPU indices are local to each worker, so the worker dimension must be
            # preserved: aggregating by gpu_idx alone would merge same-numbered GPUs
            # on different physical hosts. Result shape:
            # {base_uid: {worker_address: {gpu_idx: bytes}}}, summed across replicas
            # that live on the same worker.
            base_gpu_memory: Dict[str, Dict[str, Dict[int, int]]] = defaultdict(
                lambda: defaultdict(lambda: defaultdict(int))
            )
            for worker_address, per_model in self._worker_model_gpu_memory.items():
                for replica_uid, per_gpu in per_model.items():
                    try:
                        base_uid = parse_replica_model_uid(replica_uid)[0]
                    except Exception:
                        # A malformed replica uid must not break model listing;
                        # skip this entry instead of propagating the error.
                        logger.warning(
                            "list_models: skip malformed replica uid %s in "
                            "per-model GPU memory",
                            replica_uid,
                        )
                        continue
                    for gpu_idx, mem in per_gpu.items():
                        base_gpu_memory[base_uid][worker_address][int(gpu_idx)] += int(
                            mem
                        )

            # add replica count
            stale_uids = []
            for k, v in running_model_info.items():
                replica_info = self._model_uid_to_replica_info.get(k)
                if replica_info is None:
                    # Worker still reports a replica that supervisor no longer
                    # tracks (e.g. failed launch left a stale subprocess). Skip
                    # it instead of raising KeyError, and let recover_sub_pool
                    # clean up later.
                    logger.warning(
                        "list_models: drop stale running model %s without replica info",
                        k,
                    )
                    stale_uids.append(k)
                    continue
                v["replica"] = replica_info.replica
                gpu_mem = base_gpu_memory.get(k)
                if gpu_mem:
                    # {worker_address: {gpu_idx(str): bytes}}, sorted by GPU index
                    # per worker for deterministic display.
                    v["gpu_memory"] = {
                        worker_address: {
                            str(idx): per_gpu[idx] for idx in sorted(per_gpu)
                        }
                        for worker_address, per_gpu in gpu_mem.items()
                    }
            for k in stale_uids:
                running_model_info.pop(k, None)
            # Only cache the result if no invalidation occurred during the
            # RPC sweep (e.g. a concurrent launch / termination).
            if current_version == self._list_models_cache_version:
                self._list_models_result_cache = running_model_info
                self._list_models_result_cache_time = time.time()
            return running_model_info

    def _invalidate_list_models_debounce_cache(self) -> None:
        """Clear the whole-result debounce cache so the next list_models call
        performs a fresh RPC sweep. Called after model launch / termination
        so the UI reflects model-list changes without waiting for the TTL.
        """
        self._list_models_result_cache = {}
        self._list_models_result_cache_time = 0.0
        self._list_models_cache_version += 1

    def is_local_deployment(self) -> bool:
        local_deployment = getattr(self, "_local_deployment", None)
        if local_deployment is not None:
            return (
                local_deployment
                and len(self._worker_address_to_worker) == 1
                and self._local_worker_address in self._worker_address_to_worker
            )
        # TODO: temporary.
        return (
            len(self._worker_address_to_worker) == 1
            and list(self._worker_address_to_worker)[0] == self.control_address
        )

    @log_async(logger=logger)
    async def list_cached_models(
        self, model_name: Optional[str] = None, worker_ip: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        target_ip_worker_ref = (
            self._get_worker_ref_by_ip(worker_ip) if worker_ip is not None else None
        )
        if (
            worker_ip is not None
            and not self.is_local_deployment()
            and target_ip_worker_ref is None
        ):
            raise ValueError(f"Worker ip address {worker_ip} is not in the cluster.")

        # search assigned worker and return
        if target_ip_worker_ref:
            cached_models = await target_ip_worker_ref.list_cached_models(model_name)
            cached_models = sorted(cached_models, key=lambda x: x["model_name"])
            return cached_models

        # search all worker
        cached_models = []
        for worker in self._worker_address_to_worker.values():
            res = await worker.list_cached_models(model_name)
            cached_models.extend(res)
        cached_models = sorted(cached_models, key=lambda x: x["model_name"])
        return cached_models

    @log_async(logger=logger)
    async def abort_request(
        self,
        model_uid: str,
        request_id: str,
        block_duration: float = XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
        execution_handle: Optional[str] = None,
    ) -> Dict:
        from ..model.scheduler.core import AbortRequestMessage

        pd_ref = self._pd_model_mapping.get(model_uid)
        if pd_ref is not None:
            if execution_handle is not None:
                return {"msg": AbortRequestMessage.NO_OP.name}
            return {
                "msg": await actor_call(
                    pd_ref,
                    "abort_request",
                    request_id,
                    block_duration,
                    _rpc_operation_request_id=request_id,
                )
            }
        res = {"msg": AbortRequestMessage.NO_OP.name}
        replica_info = self._model_uid_to_replica_info.get(model_uid, None)
        if not replica_info:
            return res
        # Query all replicas
        for rep_mid in self._iter_active_replica_model_uids(model_uid):
            worker_ref = self._replica_model_uid_to_worker.get(rep_mid, None)
            if worker_ref is None:
                continue
            if isinstance(worker_ref, (list, tuple)):
                # get status from first shard if model has multiple shards across workers
                worker_ref = worker_ref[0]
            assert not isinstance(
                worker_ref, (list, tuple)
            ), "worker_ref must be a single worker"
            model_ref = await actor_call(
                worker_ref,
                "get_model_for_abort",
                model_uid=rep_mid,
                _rpc_operation_request_id=request_id,
            )
            if (
                execution_handle is not None
                and not await _actor_supports_execution_handle(model_ref)
            ):
                result_info = AbortRequestMessage.NO_OP.name
            else:
                try:
                    if execution_handle is None:
                        result_info = await actor_call(
                            model_ref,
                            "abort_request",
                            request_id,
                            block_duration,
                            _rpc_operation_request_id=request_id,
                        )
                    else:
                        result_info = await actor_call(
                            model_ref,
                            "abort_request",
                            request_id,
                            block_duration,
                            _rpc_operation_request_id=request_id,
                            execution_handle=execution_handle,
                        )
                except TypeError as exc:
                    if (
                        execution_handle is None
                        or "got an unexpected keyword argument 'execution_handle'"
                        not in str(exc)
                    ):
                        raise
                    logger.warning(
                        "Execution handle abort signature mismatch; failing closed"
                    )
                    result_info = AbortRequestMessage.NO_OP.name
            res["msg"] = result_info
            if result_info == AbortRequestMessage.DONE.name:
                break
            elif result_info == AbortRequestMessage.NOT_FOUND.name:
                logger.debug(f"Request id: {request_id} not found for model {rep_mid}")
            else:
                logger.debug(f"No-op for model {rep_mid}")
        return res

    async def __pre_destroy__(self) -> None:
        control = getattr(self, "_controller_control", None)
        if control is not None:
            control.fence.ready = False
            control.fence.lifecycle.stop_background()
        try:
            autoscalers = list(getattr(self, "_replica_autoscalers", {}).values())
            for state in autoscalers:
                state.close()
            if autoscalers:
                await asyncio.gather(
                    *(state.task for state in autoscalers if state.task is not None),
                    return_exceptions=True,
                )
            isolation = getattr(self, "_isolation", None)
            if isolation is not None:
                self._isolation = None
                await asyncio.to_thread(isolation.stop)
                isolation.loop.close()
            manager = getattr(self, "_worker_relaunch_manager", None)
            if manager is not None:
                await manager.close()
            # Finish retained-weight operations before tearing down actor state.
            if self._model_reload_tasks:
                await asyncio.gather(
                    *list(self._model_reload_tasks.values()), return_exceptions=True
                )
            tasks = list(self._worker_metadata_refresh_tasks.values())
            self._worker_metadata_refresh_tasks.clear()
            self._worker_metadata_generation.clear()
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            from .otel import shutdown_otel

            await asyncio.to_thread(shutdown_otel)
            if control is not None:
                await control.invoke("close")

    def _discard_worker_metadata(self, worker_address: str) -> None:
        self._worker_metadata.pop(worker_address, None)
        self._worker_metadata_generation.pop(worker_address, None)
        task = self._worker_metadata_refresh_tasks.pop(worker_address, None)
        if task is not None and not task.done():
            # Dead-node detection runs on the supervisor isolation loop, while
            # metadata retries run on the actor loop. Schedule cancellation on
            # the task's own loop so cleanup is safe from either thread.
            try:
                task.get_loop().call_soon_threadsafe(task.cancel)
            except RuntimeError:
                # The loop may already be closed during process shutdown.
                pass

    def _start_worker_metadata_generation(self, worker_address: str) -> int:
        self._worker_metadata_next_generation += 1
        generation = self._worker_metadata_next_generation
        self._worker_metadata_generation[worker_address] = generation
        return generation

    def _is_current_worker_metadata_generation(
        self,
        worker_address: str,
        worker_ref: xo.ActorRefType["WorkerActor"],
        generation: int,
    ) -> bool:
        return (
            self._worker_metadata_generation.get(worker_address) == generation
            and self._worker_address_to_worker.get(worker_address) is worker_ref
        )

    async def _refresh_worker_metadata(
        self,
        worker_address: str,
        worker_ref: xo.ActorRefType["WorkerActor"],
        generation: int,
    ) -> bool:
        if not self._is_current_worker_metadata_generation(
            worker_address, worker_ref, generation
        ):
            return False

        try:
            metadata = await xo.wait_for(
                worker_ref.get_node_metadata(), _WORKER_METADATA_RPC_TIMEOUT
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug(
                "Failed to read optional metadata from worker %s",
                worker_address,
                exc_info=True,
            )
            return False

        if not self._is_current_worker_metadata_generation(
            worker_address, worker_ref, generation
        ):
            return False
        if not isinstance(metadata, dict):
            logger.debug(
                "Worker %s returned invalid node metadata of type %s",
                worker_address,
                type(metadata).__name__,
            )
            return False

        software_version = metadata.get("software_version")
        if not isinstance(software_version, str) or not software_version.strip():
            logger.debug(
                "Worker %s returned an invalid software_version in node metadata",
                worker_address,
            )
            return False

        self._worker_metadata[worker_address] = {
            "software_version": software_version.strip()
        }
        return True

    async def _retry_worker_metadata(
        self,
        worker_address: str,
        worker_ref: xo.ActorRefType["WorkerActor"],
        generation: int,
    ) -> None:
        current_task = asyncio.current_task()
        try:
            for retry_number, delay in enumerate(
                _WORKER_METADATA_RETRY_DELAYS, start=1
            ):
                await asyncio.sleep(delay)
                if not self._is_current_worker_metadata_generation(
                    worker_address, worker_ref, generation
                ):
                    return
                if await self._refresh_worker_metadata(
                    worker_address, worker_ref, generation
                ):
                    logger.info(
                        "Successfully refreshed worker metadata for %s, version=%s",
                        worker_address,
                        self._worker_metadata[worker_address]["software_version"],
                    )
                    return
                if retry_number < len(_WORKER_METADATA_RETRY_DELAYS):
                    logger.debug(
                        "Worker metadata refresh attempt %s failed for %s",
                        retry_number,
                        worker_address,
                    )

            if self._is_current_worker_metadata_generation(
                worker_address, worker_ref, generation
            ):
                logger.warning(
                    "Worker %s did not report software version after retries",
                    worker_address,
                )
        finally:
            if self._worker_metadata_refresh_tasks.get(worker_address) is current_task:
                self._worker_metadata_refresh_tasks.pop(worker_address, None)

    def _schedule_worker_metadata_retry(
        self,
        worker_address: str,
        worker_ref: xo.ActorRefType["WorkerActor"],
        generation: int,
    ) -> None:
        if not self._is_current_worker_metadata_generation(
            worker_address, worker_ref, generation
        ):
            return
        task = asyncio.create_task(
            self._retry_worker_metadata(worker_address, worker_ref, generation)
        )
        self._worker_metadata_refresh_tasks[worker_address] = task

    @log_async(logger=logger)
    @worker_message(registration=True, forward_incarnation=True)
    async def add_worker(
        self,
        worker_address: str,
        replica_states: Optional[List[Dict[str, Any]]] = None,
        replica_model_uids: Optional[List[str]] = None,
        _xinference_control_context=None,
        *,
        incarnation: Optional[str] = None,
        recovering_replica_uids: Collection[str] = (),
    ) -> List[str]:
        if _xinference_control_context is not None:
            from .control_session import ControlContext, ControlSessionRejected

            try:
                command = ControlContext.from_dict(_xinference_control_context)
            except (TypeError, ValueError):
                raise ControlSessionRejected("invalid_context") from None
            control = getattr(self, "_controller_control", None)
            if control is None or command.session != control.session:
                raise ControlSessionRejected("stale_session")
            async with control.fence.command(command):
                # worker_message already holds the per-Worker registration lock.
                return await inspect.unwrap(SupervisorActor.add_worker)(
                    self,
                    worker_address,
                    replica_states,
                    replica_model_uids,
                    incarnation=incarnation,
                    recovering_replica_uids=recovering_replica_uids,
                )
        from .worker import WorkerActor

        worker_ref = await xo.actor_ref(
            address=worker_address, uid=WorkerActor.default_uid()
        )
        from ..extensions import get_extensions

        expected = {extension.name for extension in get_extensions()}
        reserved_name = None
        try:
            try:
                resources = await worker_ref.get_extension_resources()
            except AttributeError as error:
                # Older upstream workers have no extension metadata RPC. Accept
                # them only when this supervisor also has no extensions.
                if "get_extension_resources" not in str(error):
                    raise
                if expected:
                    raise RuntimeError(
                        "Worker and supervisor extensions must match: "
                        "worker does not support extensions"
                    ) from error
                resources = None
            if set((resources or {}).get("extensions", {})) != expected:
                raise RuntimeError("Worker and supervisor extensions must match")
            worker_id = (resources or {}).get("worker_id")
            if worker_id:
                self._check_worker_name(worker_id, worker_address)
                self._pending_worker_names[worker_id] = worker_address
                reserved_name = worker_id
            control = getattr(self, "_controller_control", None)
            if control is not None:
                worker_ref = await control.register(worker_ref)
            replica_states = self._normalize_replica_states(
                replica_states=replica_states, replica_model_uids=replica_model_uids
            )
            replica_states = await SupervisorActor._filter_worker_inventory(
                self, worker_ref, replica_states
            )
        except Exception:
            # Rejected re-registration must not retain the old process's
            # registration or extension inventory at this address.
            self._worker_address_to_worker.pop(worker_address, None)
            self._extension_worker_resources.pop(worker_address, None)
            self._discard_worker_metadata(worker_address)
            raise
        finally:
            if reserved_name is not None:
                self._pending_worker_names.pop(reserved_name, None)
        if resources is not None:
            self._extension_worker_resources[worker_address] = resources
        else:
            self._extension_worker_resources.pop(worker_address, None)
        self._worker_address_to_worker[worker_address] = worker_ref

        # Refresh static node metadata on every registration. Clear and cancel
        # tracking from an earlier process at the same address so a downgrade or
        # delayed retry can never leave a stale version behind.
        self._discard_worker_metadata(worker_address)
        metadata_generation = self._start_worker_metadata_generation(worker_address)
        metadata_loaded = await self._refresh_worker_metadata(
            worker_address, worker_ref, metadata_generation
        )
        metadata_retry_required = (
            not metadata_loaded
            and self._is_current_worker_metadata_generation(
                worker_address, worker_ref, metadata_generation
            )
        )
        if metadata_retry_required:
            # Version metadata is display-only. Registration must remain
            # compatible with older workers that do not expose this optional RPC.
            logger.warning(
                "Failed to read software version from worker %s; "
                "worker registration will continue",
                worker_address,
            )

        try:
            await worker_ref.update_system_settings(dict(self._system_settings))
        except Exception:
            # Preserve registration compatibility with an older worker during a
            # rolling upgrade. A later settings save retries the propagation.
            logger.warning(
                "Failed to apply system settings to worker %s",
                worker_address,
                exc_info=True,
            )

        rejected = await SupervisorActor._restore_worker_inventory(
            self,
            worker_ref,
            replica_states=replica_states,
            apply_filter=False,
            incarnation=incarnation,
            recovering_replica_uids=recovering_replica_uids,
        )
        if control is not None and control.worker_registration_timeout > 60:
            # Registration holds the address lock across the provider hook.
            # It can outlast the entire forward heartbeat strike budget.
            status = self._worker_status.get(worker_address)
            if status is not None:
                status.update_time = time.time()
                status.failure_remaining_count = (
                    XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD
                )
        logger.debug("Worker %s has been added successfully", worker_address)
        if metadata_retry_required and self._is_current_worker_metadata_generation(
            worker_address, worker_ref, metadata_generation
        ):
            self._schedule_worker_metadata_retry(
                worker_address, worker_ref, metadata_generation
            )
        self._schedule_autostart()
        return rejected

    async def _filter_worker_inventory(self, worker_ref, normalized):
        control = getattr(self, "_controller_control", None)
        provider = (
            getattr(control.authority, "filter_worker_inventory", None)
            if control
            else None
        )
        if provider is not None:
            filtered = await control.invoke(
                "filter_worker_inventory", worker_ref, normalized
            )
            if not isinstance(filtered, list) or any(
                row not in normalized for row in filtered
            ):
                raise ValueError("Inventory provider may only narrow observations")
            normalized = filtered
        return normalized

    async def _restore_worker_inventory(
        self,
        worker_ref,
        replica_states=None,
        replica_model_uids=None,
        *,
        apply_filter=True,
        incarnation: Optional[str] = None,
        recovering_replica_uids: Collection[str] = (),
    ) -> List[str]:
        with SupervisorActor._reserve_drain_worker_updates(self, worker_ref.address):
            return await SupervisorActor._apply_worker_inventory(
                self,
                worker_ref,
                replica_states=replica_states,
                replica_model_uids=replica_model_uids,
                apply_filter=apply_filter,
                incarnation=incarnation,
                recovering_replica_uids=recovering_replica_uids,
            )

    async def _apply_worker_inventory(
        self,
        worker_ref,
        replica_states=None,
        replica_model_uids=None,
        *,
        apply_filter=True,
        incarnation: Optional[str] = None,
        recovering_replica_uids: Collection[str] = (),
    ) -> List[str]:
        """Apply one reported Worker snapshot through normal registration cleanup.

        Returns the claimed replicas that were not published. The Worker must
        stop them.
        """
        worker_address = worker_ref.address
        normalized = self._normalize_replica_states(
            replica_states=replica_states, replica_model_uids=replica_model_uids
        )
        claimed = [row["replica_model_uid"] for row in normalized if row.get("claimed")]
        if apply_filter:
            normalized = await SupervisorActor._filter_worker_inventory(
                self, worker_ref, normalized
            )

        # A retained Worker can replay a known mixed route without the new
        # inventory field. Recover it before publishing the route.
        for row in normalized:
            uid = row.get("replica_model_uid")
            if not isinstance(uid, str) or "inference_capabilities" in row:
                continue
            if row.get("claimed") and not self._claim_is_valid(worker_address, uid):
                continue  # It is refused below.
            parsed = self._get_model_uid_and_replica_index(uid)
            info = self._model_uid_to_replica_info.get(parsed[0]) if parsed else None
            if info is not None and info.replica_capabilities:
                row["inference_capabilities"] = await retained_capabilities(
                    worker_ref, uid
                )

        # Re-registration reconciliation: a worker restarting and reusing the
        # same address never trips dead-node detection (its fresh heartbeat
        # refreshes _worker_status before the failure threshold is hit), so the
        # death paths' StatusGuard/gauge cleanup never runs. Before rebuilding,
        # diff the replicas the supervisor still maps to this address against the
        # ones the worker reports this round; the set difference is what silently
        # went away and must be handled like an unexpected termination. Passing
        # the reported uids as skip means a worker that *did* recover its models
        # is not mis-flagged.
        reported_uids: Set[str] = set()
        # Keep the live set through the final status write. Retirement or a
        # fresh launch may invalidate a row during any StatusGuard lookup.
        superseded = self._ownership_registry().registrations.get(
            asyncio.current_task(), set()
        )
        for state in normalized:
            replica_model_uid = state.get("replica_model_uid")
            if isinstance(replica_model_uid, str):
                reported_uids.add(replica_model_uid)
        affected_replica_uids = await self._record_unexpected_down_replicas(
            worker_address, skip_replica_uids=reported_uids, superseded=superseded
        )
        base_uids_affected = await self._mark_affected_replicas_terminated(
            affected_replica_uids, superseded=superseded
        )

        drains = getattr(self, "_manual_replica_drains", {})
        retained: Dict[str, ManualReplicaDrain] = {}
        same_incarnation = (
            self._ownership_registry().incarnations.get(worker_address) == incarnation
        )
        if drains and same_incarnation:
            for model_uid, drain in list(drains.items()):
                if model_uid in superseded:
                    continue
                if drain.worker != worker_ref or drain.status in (
                    "cancelled",
                    "succeeded",
                ):
                    continue
                survivor_id = next(i for i in drain.replicas if i != drain.replica_id)
                survivor_uid = build_replica_model_uid(model_uid, survivor_id)
                if survivor_uid not in reported_uids:
                    continue
                try:
                    survivor = await xo.wait_for(
                        worker_ref.get_model(model_uid=survivor_uid),
                        XINFERENCE_GET_MODEL_RPC_TIMEOUT,
                    )
                except Exception:
                    logger.debug(
                        "Could not confirm drain survivor %s during replay",
                        survivor_uid,
                        exc_info=True,
                    )
                else:
                    if survivor == drain.replicas[survivor_id]:
                        retained[model_uid] = drain
        retained = {
            uid: drain
            for uid, drain in retained.items()
            if self._model_uid_to_replica_info.get(uid) is drain.topology
        }

        # Route publication and drain reconciliation must stay synchronous.
        # The pending DELETE may be waiting on this add_worker call.
        retired_models = getattr(self, "_retired_xavier_models", ())
        if retired_models or superseded:
            # A registration that arrives after terminal commit cannot
            # resurrect a route whose service actors are being destroyed.
            def retired(row):
                uid = row.get("replica_model_uid")
                key = isinstance(uid, str) and self._get_model_uid_and_replica_index(
                    uid
                )
                return key and (key[0] in retired_models or key[0] in superseded)

            normalized = [row for row in normalized if not retired(row)]
        # A restarted Worker has loaded these again.
        normalized = [
            row
            for row in normalized
            if not row.get("claimed")
            or self._claim_is_valid(worker_address, row["replica_model_uid"])
        ]
        published = {row.get("replica_model_uid") for row in normalized}
        rejected = [uid for uid in claimed if uid not in published]
        self._rebuild_worker_replica_state(worker_ref, normalized, preserve=superseded)
        # The reported model actors may have replaced the ones a pending lookup
        # reached, so every replayed replica starts a new instance.
        for state in normalized:
            replica_model_uid = state.get("replica_model_uid")
            if isinstance(replica_model_uid, str):
                parsed = self._get_model_uid_and_replica_index(replica_model_uid)
                if parsed is not None:
                    self._replica_instances[parsed] = (
                        self._replica_instances.get(parsed, 0) + 1
                    )
        for model_uid, drain in drains.items():
            if model_uid in superseded:
                continue
            if drain.worker.address != worker_address or drain.status == "succeeded":
                continue
            info = self._model_uid_to_replica_info.get(model_uid)
            if drain.status == "cancelled":
                if same_incarnation:
                    self._queue_manual_drain_rank_cleanup(
                        model_uid, drain, worker_ref, info
                    )
                continue
            if (
                retained.get(model_uid) is drain
                and info is not None
                and set(info.active_replica_ids).issubset(drain.replicas)
                and (
                    drain.replica_id in info.active_replica_ids
                    or drain.status in ("deleting", "unknown")
                )
                and self._manual_drain_routes_match(model_uid, drain, worker_ref)
            ):
                drain.topology = info
                drain.worker = worker_ref
            elif same_incarnation and drain.status == "deleting":
                # The in-flight DELETE settles this drain. It asks the Worker
                # whether the target is gone before dropping its route, so a
                # replayed route is never left behind for a deleted replica.
                if info is not None and self._manual_drain_routes_match(
                    model_uid, drain, worker_ref
                ):
                    drain.topology = info
                    drain.worker = worker_ref
            else:
                if same_incarnation:
                    self._queue_manual_drain_rank_cleanup(
                        model_uid, drain, worker_ref, info
                    )
                self._finish_manual_replica_drain(drain, "cancelled")
        # A replayed replica is running again (e.g. the worker was evicted by
        # the health check and came back): clear its worker-failure marker so
        # the unexpected-termination gauge stops reporting it as down. A
        # scale-up replica can be reported before its load finishes; that
        # launch clears the marker itself once wait_for_load() succeeds.
        for state in normalized:
            replica_model_uid = state.get("replica_model_uid")
            if (
                state.get("n_worker", 1) == 1
                and isinstance(replica_model_uid, str)
                and replica_model_uid in self._replica_model_uid_to_worker
            ):
                parsed = self._get_model_uid_and_replica_index(replica_model_uid)
                if parsed is not None and parsed not in self._replicas_loading:
                    self._unexpected_down_replicas.pop(parsed, None)
        SupervisorActor._restore_replica_autoscalers(self, normalized)
        await self._rebuild_worker_status_guard_state(
            worker_address, normalized, superseded=superseded
        )
        base_uids_affected |= self._finish_worker_recovery(
            worker_address, rejected, recovering_replica_uids
        )
        await self._reconcile_affected_model_statuses(
            base_uids_affected, superseded=superseded
        )
        return rejected

    def _restore_replica_autoscalers(self, normalized):
        for row in normalized:
            policy = row.get("replica_autoscaling", row.get("embedding_autoscaling"))
            uid = row.get("model_uid")
            if (
                policy is not None
                and isinstance(uid, str)
                and uid in self._model_uid_to_replica_info
                and uid not in self._initial_model_launches
            ):
                try:
                    provider = resolve_replica_policy_provider()
                    if provider is None:
                        continue
                    parsed_policy = provider.parse_policy(policy)
                except ValueError:
                    logger.warning(
                        "Invalid restored replica autoscaling policy for %s", uid
                    )
                else:
                    self._start_replica_autoscaler(
                        uid, parsed_policy, row.get("model_type", "embedding")
                    )

    def get_registered_worker_resources(self) -> List[Dict[str, Any]]:
        return [
            {
                **resources,
                "address": address,
                "colocated": address == self._local_worker_address,
            }
            for address, resources in self._extension_worker_resources.copy().items()
            if address in self._worker_address_to_worker
        ]

    def get_worker_resource_policy(self, worker_address: str) -> List[int]:
        from ..extensions import filter_worker_resources

        resources = self._extension_worker_resources.get(worker_address)
        if resources is None or worker_address not in self._worker_address_to_worker:
            raise RuntimeError("Worker has not registered extension resources")
        inventory = [
            info
            for address, info in self._extension_worker_resources.items()
            if address in self._worker_address_to_worker
        ]
        return filter_worker_resources(resources, inventory)

    def call_extension(self, name: str, operation: str, payload: Dict[str, Any]) -> Any:
        from ..extensions import call_extension

        return call_extension(name, operation, payload)

    async def update_system_settings(self, settings: Dict[str, Any]) -> None:
        """Apply settings locally and fan them out to registered workers."""
        from .system_settings_store import SystemSettings, apply_system_settings

        parsed = SystemSettings.from_legacy_dict(settings)
        self._system_settings = parsed.to_dict()
        apply_system_settings(parsed)

        workers = list(self._worker_address_to_worker.items())
        results = await asyncio.gather(
            *(
                worker_ref.update_system_settings(dict(self._system_settings))
                for _, worker_ref in workers
            ),
            return_exceptions=True,
        )
        for (worker_address, _), result in zip(workers, results):
            if isinstance(result, Exception):
                logger.warning(
                    "Failed to apply system settings to worker %s",
                    worker_address,
                    exc_info=result,
                )

    @log_async(logger=logger)
    @worker_message()
    async def remove_worker(self, worker_address: str):
        # Records downed replicas + replica-level mapping cleanup + TERMINATED
        # for fully-gone models (graceful worker shutdown is the third path
        # where models stay down until the worker returns or they are redeployed).
        await self._handle_dead_worker(worker_address)

        # Graceful shutdown acknowledges retirement. Health-check timeouts also
        # remove routing, but cannot prove that these resources are gone.
        if getattr(self, "_controller_control", None) is not None:
            # worker_message verified the sender under the registration lock.
            for uid in self._replica_autoscalers:
                info = self._model_uid_to_replica_info.get(uid)
                if info is None:
                    continue
                for index, (address, original) in list(info.unconfirmed_xavier.items()):
                    if address == worker_address and self._xavier_retirement_owner(
                        address, original
                    ):
                        del info.unconfirmed_xavier[index]
                        info.pending_xavier_ready = True
        worker_ref = self._worker_address_to_worker.get(worker_address)
        for operation in getattr(self, "_initial_model_launches", {}).values():
            if operation.cleanup_pending and not operation.cancelling:
                for workers in operation.workers.values():
                    workers[:] = [worker for worker in workers if worker != worker_ref]

        if worker_address in self._worker_address_to_worker:
            del self._worker_address_to_worker[worker_address]
            logger.debug("Worker %s has been removed successfully", worker_address)
        else:
            logger.warning(
                f"Worker {worker_address} cannot be removed since it is not registered to supervisor."
            )

        self._worker_status.pop(worker_address, None)
        self._extension_worker_resources.pop(worker_address, None)
        self._discard_worker_metadata(worker_address)
        self._clear_worker_model_gpu_memory(worker_address)
        self._invalidate_list_models_debounce_cache()
        try:
            from .otel import get_cluster_metrics_collector

            collector = get_cluster_metrics_collector()
            if collector is not None:
                collector.remove_worker(worker_address)
        except Exception:
            logger.exception(
                "Failed to remove worker status from OTEL collector for worker_address=%s",
                worker_address,
            )

    @worker_message()
    async def report_worker_status(
        self, worker_address: str, status: Dict[str, Union[ResourceStatus, GPUStatus]]
    ):
        if worker_address not in self._worker_address_to_worker:
            # Worker is reporting but is absent from the registry (typically
            # after a supervisor restart cleared it). Reject so the worker's
            # report_status reconnect branch re-runs add_worker and self-heals
            # the registry, restoring workers_total and replaying running
            # replicas. Do NOT fabricate a _worker_status entry here, otherwise
            # the registry would stay stale forever.
            raise WorkerNotRegisteredError(worker_address)

        # Remove the internal telemetry extension before storing or forwarding
        # ordinary ResourceStatus/GPUStatus data to OTEL.
        self._process_model_gpu_memory_report(worker_address, status)

        if worker_address not in self._worker_status:
            logger.debug("Worker %s resources: %s", worker_address, status)
            self._worker_status[worker_address] = WorkerStatus(
                update_time=time.time(),
                failure_remaining_count=XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD,
                status=status,
            )
        else:
            worker_status = self._worker_status[worker_address]
            worker_status.update_time = time.time()
            worker_status.status = status

        # Feed worker metrics to OTEL (no-op if OTEL is disabled)
        if status:
            try:
                from .otel import get_cluster_metrics_collector

                collector = get_cluster_metrics_collector()
                if collector is not None:
                    collector.update(worker_address, status)
            except Exception:
                logger.exception(
                    "Failed to feed worker status into OTEL collector for worker_address=%s",
                    worker_address,
                )

    @worker_message()
    async def receive_heartbeat(self, worker_address: str):
        """
        Receive lightweight heartbeat from worker.
        Only updates the timestamp without collecting resource info.
        Used for liveness detection separate from full status reporting.
        """
        if worker_address not in self._worker_address_to_worker:
            # Worker not in the registry (typically after a supervisor restart).
            # Stay a no-op: do NOT fabricate a _worker_status entry, otherwise
            # dead-node detection would see a fake-alive worker and the registry
            # would never self-heal. Registry recovery is driven solely by
            # report_status -> report_worker_status (which raises and triggers
            # the worker's reconnect/add_worker path). We must NOT raise here:
            # heartbeat() has no reconnect branch and the worker report loop may
            # treat a raised RuntimeError as fatal and break.
            logger.debug(
                "Worker %s heartbeat ignored: not registered, waiting for "
                "report_status to re-register",
                worker_address,
            )
            return

        if worker_address not in self._worker_status:
            # New worker, create initial status with empty state
            logger.debug("Worker %s heartbeat: new worker", worker_address)
            self._worker_status[worker_address] = WorkerStatus(
                update_time=time.time(),
                failure_remaining_count=XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD,
                status={},  # Empty status, waiting for full report
            )
        else:
            # Only update timestamp, not status
            self._worker_status[worker_address].update_time = time.time()

    async def _preflight_cache_deletion(
        self, model_version: str, worker_ip: Optional[str] = None
    ) -> List[Tuple[xo.ActorRefType["WorkerActor"], CacheDeletionTarget, List[str]]]:
        target_ip_worker_ref = (
            self._get_worker_ref_by_ip(worker_ip) if worker_ip is not None else None
        )
        if (
            worker_ip is not None
            and not self.is_local_deployment()
            and target_ip_worker_ref is None
        ):
            raise ValueError(f"Worker ip address {worker_ip} is not in the cluster.")

        workers = {
            address: worker
            for address, worker in self._worker_address_to_worker.items()
            if target_ip_worker_ref is None or worker is target_ip_worker_ref
        }
        try:
            targets = await self._cache_tracker_ref.get_deletion_targets(
                model_version, list(workers)
            )
        except AttributeError as exc:
            if "has no attribute 'get_deletion_targets'" not in str(exc):
                raise
            raise ValueError(
                "The cache tracker cannot verify cache ownership."
            ) from exc
        selected = []
        for address, target in targets.items():
            worker = workers[address]
            try:
                paths = await worker.list_deletable_models(
                    model_version, expected_target=target
                )
            except TypeError as exc:
                if "unexpected keyword argument 'expected_target'" not in str(exc):
                    raise
                raise ValueError(
                    f"Worker {address} cannot verify cache ownership."
                ) from exc
            selected.append((worker, target, paths))
        return selected

    async def list_deletable_models(
        self, model_version: str, worker_ip: Optional[str] = None
    ) -> List[str]:
        selected = await SupervisorActor._preflight_cache_deletion(
            self, model_version, worker_ip
        )
        return [path for _, _, paths in selected for path in paths]

    async def confirm_and_remove_model(
        self, model_version: str, worker_ip: Optional[str] = None
    ) -> bool:
        selected = await SupervisorActor._preflight_cache_deletion(
            self, model_version, worker_ip
        )
        ret = True
        for worker, target, _ in selected:
            # Await every worker: a failure on one must not skip the rest.
            removed = await worker.confirm_and_remove_model(
                model_version=model_version, expected_target=target
            )
            ret = ret and removed
        return ret

    # Virtual environment management methods
    async def list_virtual_envs(
        self,
        model_name: Optional[str] = None,
        model_engine: Optional[str] = None,
        worker_ip: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List virtual environments across the cluster."""
        target_ip_worker_ref = (
            self._get_worker_ref_by_ip(worker_ip) if worker_ip is not None else None
        )
        if (
            worker_ip is not None
            and not self.is_local_deployment()
            and target_ip_worker_ref is None
        ):
            raise ValueError(f"Worker ip address {worker_ip} is not in the cluster.")

        # If specific worker is requested, query only that worker
        if target_ip_worker_ref:
            virtual_envs = await target_ip_worker_ref.list_virtual_envs(
                model_name, model_engine
            )
            return sorted(virtual_envs, key=lambda x: x["model_name"])

        # Otherwise, query all workers
        virtual_envs = []
        for worker_address, worker in self._worker_address_to_worker.items():
            try:
                envs = await worker.list_virtual_envs(model_name, model_engine)
                virtual_envs.extend(envs)
            except Exception as e:
                logger.warning(f"Failed to list virtual environments on worker: {e}")

        return sorted(virtual_envs, key=lambda x: x["model_name"])

    async def list_virtual_env_packages(
        self,
        model_name: str,
        model_engine: str,
        python_version: str,
        worker_ip: str,
    ) -> Dict[str, Any]:
        """List packages installed directly in one worker virtual environment."""
        target_ip_worker_ref = self._get_worker_ref_by_ip(worker_ip)
        if target_ip_worker_ref is None:
            raise ValueError(f"Worker ip address {worker_ip} is not in the cluster.")

        return await target_ip_worker_ref.list_virtual_env_packages(
            model_name, model_engine, python_version
        )

    async def remove_virtual_env(
        self,
        model_name: str,
        model_engine: Optional[str] = None,
        python_version: Optional[str] = None,
        worker_ip: Optional[str] = None,
    ) -> bool:
        """Remove a virtual environment across the cluster."""
        if not model_name:
            raise ValueError("model_name is required")

        target_ip_worker_ref = (
            self._get_worker_ref_by_ip(worker_ip) if worker_ip is not None else None
        )
        if (
            worker_ip is not None
            and not self.is_local_deployment()
            and target_ip_worker_ref is None
        ):
            raise ValueError(f"Worker ip address {worker_ip} is not in the cluster.")

        # If specific worker is requested, remove only from that worker
        if target_ip_worker_ref:
            return await target_ip_worker_ref.remove_virtual_env(
                model_name, model_engine, python_version
            )

        # Otherwise, remove from all workers that have the virtual environment
        ret = True
        workers_with_env = []

        # First, identify which workers have the virtual environment
        for worker in self._worker_address_to_worker.values():
            try:
                envs = await worker.list_virtual_envs(model_name, model_engine)
                if envs:
                    workers_with_env.append(worker)
            except Exception as e:
                logger.debug(f"Failed to check worker for virtual environment: {e}")

        # Then remove from those workers. Preserve a conflict so the API can
        # report that an active/preparing model still owns the environment.
        conflict_error: Optional[VirtualEnvConflictError] = None
        for worker in workers_with_env:
            try:
                result = await worker.remove_virtual_env(
                    model_name, model_engine, python_version
                )
                ret = ret and result
            except VirtualEnvConflictError as e:
                if conflict_error is None:
                    conflict_error = e
                logger.warning("Virtual environment is still in use on a worker: %s", e)
                ret = False
            except Exception as e:
                logger.error(f"Failed to remove virtual environment from worker: {e}")
                ret = False

        if conflict_error is not None:
            raise conflict_error
        return ret

    async def list_token_routers(self) -> List[Dict[str, Any]]:
        return [
            self._with_token_router_status(item)
            for item in self._token_router_store.list()
        ]

    async def get_token_router(self, router_uid: str) -> Optional[Dict[str, Any]]:
        item = self._token_router_store.get(router_uid)
        return self._with_token_router_status(item) if item is not None else None

    async def list_virtual_models(self) -> Dict[str, Dict[str, Any]]:
        """List enabled Token Routers as OpenAI-compatible virtual models."""
        if not XINFERENCE_TOKEN_ROUTER_ENABLED:
            return {}
        result: Dict[str, Dict[str, Any]] = {}
        for config in self._token_router_store.list():
            if not config.get("enabled"):
                continue
            virtual_model_uid = config.get("virtual_model_uid")
            if not isinstance(virtual_model_uid, str) or not virtual_model_uid:
                continue
            result[virtual_model_uid] = self._build_token_router_model_info(config)
        return result

    async def get_model_runtime_info(
        self, model_uid: str, *, require_assistant_admission: bool = False
    ) -> Dict[str, Any]:
        from .model_runtime import get_model_runtime_info

        return await get_model_runtime_info(
            self, model_uid, require_assistant_admission=require_assistant_admission
        )

    @log_async(logger=logger)
    async def describe_running_model(self, model_uid: str) -> Dict[str, Any]:
        """Describe either a public virtual model or an existing physical model."""
        if XINFERENCE_TOKEN_ROUTER_ENABLED:
            config = self._token_router_store.get_by_virtual_model_uid(model_uid)
            if config is not None and config.get("enabled"):
                return self._build_token_router_model_info(config)
        description = await self.describe_model(model_uid)
        if description.get("model_type") == "LLM":
            thinking, lifecycle, priority = await asyncio.gather(
                self._supports_thinking_budget(model_uid),
                self._supports_agent_cache_lifecycle(model_uid),
                self._supports_chat_priority(model_uid, description),
            )
            description["supports_thinking_budget"] = thinking
            if lifecycle:
                description["supports_agent_cache_lifecycle"] = True
            if priority:
                description["supports_chat_priority"] = True
            if (
                "chat" in description.get("model_ability", [])
                and model_uid not in self._pd_model_mapping
            ):
                description["supports_chat_session_affinity"] = True
        return description

    async def _supports_chat_priority(
        self, model_uid: str, description: Dict[str, Any]
    ) -> bool:
        if "chat" not in description.get("model_ability", []):
            return False

        async def probe(model: Any) -> bool:
            try:
                return await actor_call(model, "supports_chat_priority") is True
            except AttributeError:
                return False  # Legacy model without the capability hook.

        return await self._cached_replica_capability(
            model_uid, "chat_priority", probe, timeout=1
        )

    async def _supports_agent_cache_lifecycle(self, model_uid: str) -> bool:
        storage = getattr(self, "_xavier_cache_mapping", {}).get(model_uid)
        block_tracker = getattr(self, "_block_tracker_mapping", {}).get(model_uid)
        tracker = storage or block_tracker
        if tracker is None or model_uid in self._pd_model_mapping:
            return False

        info = self._model_uid_to_replica_info.get(model_uid)
        if info is None:
            return False
        reload_task = self._model_reload_tasks.get(model_uid)

        def current(probe: _CacheLifecycleProbe) -> bool:
            return (
                self._model_uid_to_replica_info.get(model_uid) is info
                and info.cache_lifecycle is probe
                and model_uid not in self._pd_model_mapping
                and self._model_reload_tasks.get(model_uid) is reload_task
                and self._block_tracker_mapping.get(model_uid) is probe.block_tracker
                and self._xavier_cache_mapping.get(model_uid) is probe.storage
                and self._model_reload_status.get(model_uid, {}).get("operation_id")
                == probe.reload_id
            )

        state = info.cache_lifecycle
        if state is None or not current(state):
            state = info.cache_lifecycle = _CacheLifecycleProbe(
                block_tracker,
                storage,
                self._model_reload_status.get(model_uid, {}).get("operation_id"),
            )
        if reload_task is not None:
            # Share only the invalidation marker. A worker can be replaced
            # under the same replica UID and address while we await the tracker.
            try:
                targets = dict(self._get_reload_targets(model_uid))
                supported = await self._probe_agent_cache_lifecycle(model_uid, tracker)
                if not supported or not current(state):
                    return False
                routes = self._get_reload_targets(model_uid)
                return len(routes) == len(targets) and all(
                    targets.get(uid) is worker for uid, worker in routes
                )
            except ValueError:
                # A temporarily missing route cannot establish support.
                return False
        now = time.monotonic()
        can_reuse = now < state.valid_until
        if can_reuse and now < state.refresh_at:
            return True

        async def check() -> bool:
            try:
                supported = await self._probe_agent_cache_lifecycle(model_uid, tracker)
                if not current(state):
                    return False
                completed = time.monotonic()
                if supported is True:
                    state.refresh_at = completed + _CACHE_LIFECYCLE_REFRESH_INTERVAL
                    state.valid_until = completed + _CACHE_LIFECYCLE_MAX_AGE
                    return True
                if supported is False:
                    state.valid_until = 0.0
                else:
                    # Back off only while the previous success is still usable.
                    state.refresh_at = completed + _CACHE_LIFECYCLE_RETRY_INTERVAL
                return False
            finally:
                state.pending = None

        # Both discovery and session updates share this bounded read. A caller's
        # deadline must not cancel the probe for another waiting request.
        if state.pending is None:
            state.pending = asyncio.create_task(check())
        # Refresh on demand without making a registration wait for a busy
        # replica. Cold and expired callers must await the same in-flight check.
        if can_reuse:
            return True
        return await asyncio.shield(state.pending) and current(state)

    async def _probe_agent_cache_lifecycle(
        self, model_uid: str, tracker: Any
    ) -> Optional[bool]:
        async def probe(model: Any) -> bool:
            try:
                return await model.supports_agent_cache_lifecycle()
            except AttributeError:
                return False  # Legacy model without the capability hook.

        try:
            # Each probe keeps its own deadline: an outer timer would cancel the
            # inner xo.wait_for() before it can send a CancelMessage.
            results = await asyncio.gather(
                xo.wait_for(tracker.get_cache_sessions([]), timeout=1),
                self._all_replicas_support(model_uid, probe, timeout=1),
                return_exceptions=True,
            )
            sessions, supported = results
            if supported is False or isinstance(sessions, AttributeError):
                return False
            if isinstance(sessions, BaseException) or isinstance(
                supported, BaseException
            ):
                return None
            return supported if isinstance(sessions, dict) else False
        except AttributeError:
            return False
        except Exception:
            logger.debug(
                "Agent cache capabilities unavailable for %s", model_uid, exc_info=True
            )
            return None

    async def engine_control(self, model_uid: str, operation: str, options: dict):
        from .engine_control import dispatch

        return await dispatch(self, model_uid, operation, options)

    async def update_cache_session(self, model_uid: str, session: dict) -> bool:
        if not await self._supports_agent_cache_lifecycle(model_uid):
            raise ValueError("This model does not support agent cache lifecycle hints")
        targets = [
            mapping[model_uid]
            for mapping in (
                getattr(self, "_block_tracker_mapping", {}),
                getattr(self, "_xavier_cache_mapping", {}),
            )
            if model_uid in mapping
        ]
        results = await asyncio.gather(
            *(target.update_cache_session(session) for target in targets)
        )
        return any(results)

    async def _supports_thinking_budget(self, model_uid: str) -> bool:
        return await self._cached_replica_capability(
            model_uid, "thinking_budget", supports_thinking_budget, timeout=3
        )

    async def _cached_replica_capability(
        self,
        model_uid: str,
        capability: Literal["thinking_budget", "chat_priority"],
        probe: Callable[[Any], Coroutine[Any, Any, bool]],
        *,
        timeout: float,
    ) -> bool:
        """Share one bounded probe per capability and stable replica group."""
        # Launch publishes routes incrementally. Like P/D and rolling reload,
        # probe it directly without caching or detaching work.
        info = getattr(self, "_model_uid_to_replica_info", {}).get(model_uid)
        if info is not None and info.replica_capabilities:
            # A mixed deployment can serve a single-feature request if any
            # active replica accepts it. Reuse the routing snapshot here too.
            feature = "priority" if capability == "chat_priority" else capability
            return any(
                feature in (info.replica_capabilities.get(idx) or ())
                for idx in info.active_replica_ids
            )
        reload_tasks = getattr(self, "_model_reload_tasks", None)
        launches = getattr(self, "_initial_model_launches", {})
        if (
            info is None
            or reload_tasks is None
            or model_uid in launches
            or model_uid in self._pd_model_mapping
            or model_uid in reload_tasks
        ):
            if info is not None:
                setattr(info, capability, None)
            # Match the deadline of the other uncached capability checks.
            return (
                await self._all_replicas_support(model_uid, probe, timeout=1)
            ) is True

        def reload_id() -> Optional[str]:
            return self._model_reload_status.get(model_uid, {}).get("operation_id")

        state = getattr(info, capability)
        if state is None or state.reload_id != reload_id():
            state = _ReplicaCapabilityProbe(reload_id())
            setattr(info, capability, state)

        def current() -> bool:
            return (
                self._model_uid_to_replica_info.get(model_uid) is info
                and getattr(info, capability) is state
                and model_uid not in launches
                and model_uid not in self._pd_model_mapping
                and model_uid not in reload_tasks
                and state.reload_id == reload_id()
            )

        async def refresh() -> None:
            replies = 0

            async def counted_probe(model: Any) -> bool:
                nonlocal replies
                supported = await probe(model)
                replies += 1
                return supported

            try:
                result = await self._all_replicas_support(
                    model_uid, counted_probe, timeout=timeout
                )
                if not current():
                    return
                now = time.monotonic()
                if result is None:
                    # Never prolong a previous answer after a transient failure.
                    state.refresh_at = now + _CAPABILITY_RETRY_INTERVAL
                    return
                # The shared probe also returns False for a missing route.
                # Drop any previous support but only cache a negative when
                # every active replica actually answered this probe.
                if not result and (
                    not replies or replies != len(info.active_replica_ids)
                ):
                    state.valid_until = 0.0
                    return
                state.supported = result
                state.refresh_at = now + _CAPABILITY_REFRESH_INTERVAL
                state.valid_until = now + _CAPABILITY_MAX_AGE
            finally:
                state.pending = None

        now = time.monotonic()
        expired = now >= state.valid_until
        if expired or now >= state.refresh_at:
            if state.pending is None:
                state.pending = asyncio.create_task(refresh())
            if expired:
                # A slow replica must not hold up the independent agent hints.
                # Leave the shared probe running for later callers, with its
                # original RPC deadline, even if this caller is cancelled.
                await asyncio.wait({state.pending}, timeout=_CAPABILITY_DISCOVERY_WAIT)
        return current() and time.monotonic() < state.valid_until and state.supported

    async def _all_replicas_support(
        self,
        model_uid: str,
        probe: Callable[[Any], Coroutine[Any, Any, bool]],
        timeout: float,
    ) -> Optional[bool]:
        """Return None for an inconclusive RPC, False for a known rejection."""
        rejected = False

        async def probe_replica(replica_uid: str) -> bool:
            nonlocal rejected
            worker = self._replica_model_uid_to_worker.get(replica_uid)
            if isinstance(worker, (list, tuple)):
                worker = worker[0] if worker else None
            if worker is None:
                rejected = True
                return False
            model = await call_worker_route(
                self, replica_uid, worker, "get_model", model_uid=replica_uid
            )
            supported = await probe(model)
            if supported is not True:
                rejected = True
            return supported

        try:
            router = self._pd_model_mapping.get(model_uid)
            if router is not None:
                supported = await xo.wait_for(probe(router), timeout=timeout)
                return supported and self._pd_model_mapping.get(model_uid) is router
            replica_uids = self._iter_active_replica_model_uids(model_uid)

            async def probe_all() -> List[Union[bool, BaseException]]:
                # xo.wait_for cancels without waiting. Let a task consume the
                # gather future's CancelledError when a replica times out.
                return await asyncio.gather(
                    *(probe_replica(uid) for uid in replica_uids),
                    return_exceptions=True,
                )

            results = await xo.wait_for(probe_all(), timeout=timeout)
            if (
                rejected
                or not results
                or replica_uids != self._iter_active_replica_model_uids(model_uid)
            ):
                return False
            return True if all(result is True for result in results) else None
        except Exception:
            # Older/unavailable workers must not prevent the details page loading.
            logger.debug(
                "Model capabilities are unavailable for %s",
                model_uid,
                exc_info=True,
            )
            # A slow peer must not mask another replica's explicit rejection.
            return False if rejected else None

    async def resolve_token_router_runtime(
        self, virtual_model_uid: str
    ) -> Optional[Dict[str, Any]]:
        """Resolve a Virtual Model UID to a ready Token Router runtime.

        ``None`` means the UID is not owned by a Token Router. A matched but
        unavailable Router returns ``available=False`` so the REST layer can
        fail closed instead of falling through to physical-model lookup.
        """
        config = self._token_router_store.get_by_virtual_model_uid(virtual_model_uid)
        if config is None:
            return None
        if not XINFERENCE_TOKEN_ROUTER_ENABLED:
            return {
                "matched": True,
                "available": False,
                "router_uid": config["router_uid"],
                "virtual_model_uid": virtual_model_uid,
                "status": "disabled",
                "revision": config["revision"],
                "error_code": "TOKEN_ROUTER_DISABLED",
            }

        status_item = self._with_token_router_status(config)
        status = status_item["status"]
        _, ready_instances, _ = self._token_router_runtime_health(config)
        base = {
            "matched": True,
            "available": False,
            "router_uid": config["router_uid"],
            "virtual_model_uid": virtual_model_uid,
            "status": status,
            "revision": config["revision"],
        }
        if status == "disabled" or not ready_instances:
            return base

        cursors = getattr(self, "_token_router_runtime_cursors", None)
        if cursors is None:
            cursors = self._token_router_runtime_cursors = {}
        cursor = cursors.get(config["router_uid"], 0)
        instance = ready_instances[cursor % len(ready_instances)]
        cursors[config["router_uid"]] = (cursor + 1) % len(ready_instances)
        return {
            **base,
            "available": True,
            "endpoint": instance["endpoint"].rstrip("/"),
            "instance_id": instance["instance_id"],
            "acked_revision": instance.get("acked_revision", 0),
        }

    def _get_tokenizer_asset_registry(self):
        registry = getattr(self, "_tokenizer_asset_registry", None)
        if registry is None:
            from .tokenizer_asset_registry import TokenizerAssetRegistry

            registry = self._tokenizer_asset_registry = TokenizerAssetRegistry()
        return registry

    def _get_tokenizer_asset_registry_lock(self) -> asyncio.Lock:
        lock = getattr(self, "_tokenizer_asset_registry_lock", None)
        if lock is None:
            lock = self._tokenizer_asset_registry_lock = asyncio.Lock()
        return lock

    async def _run_tokenizer_asset_operation(
        self, operation: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        async with self._get_tokenizer_asset_registry_lock():
            return await asyncio.to_thread(operation, *args, **kwargs)

    def _call_tokenizer_asset_registry(
        self, method_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        registry = self._get_tokenizer_asset_registry()
        registry.reload()
        return getattr(registry, method_name)(*args, **kwargs)

    async def _call_tokenizer_asset_registry_async(
        self, method_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        return await self._run_tokenizer_asset_operation(
            self._call_tokenizer_asset_registry, method_name, *args, **kwargs
        )

    def _sync_tokenizer_asset_catalog(self) -> None:
        registry = self._get_tokenizer_asset_registry()
        registry.reload()
        for item in registry.list_assets().get("items", []):
            if item.get("status") != "available" or not item.get("fingerprint"):
                continue
            asset_id = str(item["asset_id"])
            origin = str(item.get("origin") or "external")
            if origin == "builtin":
                source = {"type": "builtin", "asset_id": asset_id}
            else:
                try:
                    entry = registry._entries[asset_id]
                    source = {
                        "type": "shared_fs",
                        "path": str(registry._entry_path(entry)),
                    }
                except Exception:
                    logger.warning(
                        "Failed to resolve Tokenizer Asset source %s",
                        asset_id,
                        exc_info=True,
                    )
                    continue
            metadata = {
                key: value
                for key, value in item.items()
                if key
                not in {
                    "asset_id",
                    "origin",
                    "revision",
                    "fingerprint",
                    "capabilities",
                    "enabled",
                    "valid",
                    "status",
                    "errors",
                    "checks",
                }
            }
            self._token_router_orchestration.tokenizer_assets.import_asset(
                {
                    "asset_id": asset_id,
                    "origin": origin,
                    "revision": str(item.get("revision") or "unknown"),
                    "fingerprint": str(item["fingerprint"]),
                    "source": source,
                    "capabilities": item.get("capabilities", {}),
                    "display_name": str(item.get("display_name") or asset_id),
                    "metadata": metadata,
                    "enabled": bool(item.get("enabled", True)),
                }
            )

    def _catalog_tokenizer_asset(self, asset_id: str) -> Dict[str, Any]:
        self._sync_tokenizer_asset_catalog()
        asset = self._token_router_orchestration.get_tokenizer_asset(asset_id)
        if asset is None:
            raise KeyError(asset_id)
        return asset

    def _normalize_token_router_tokenizer_sync(
        self,
        config: Dict[str, Any],
        current: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from pathlib import Path

        from .tokenizer_asset_registry import TokenizerAssetError

        payload = dict(config)
        asset_id = str(payload.get("tokenizer_asset_id") or "").strip()
        tokenizer_path = str(payload.get("tokenizer_path") or "").strip()
        registry = self._get_tokenizer_asset_registry()
        registry.reload()

        if asset_id:
            asset = self._catalog_tokenizer_asset(asset_id)
            if not asset["enabled"]:
                raise ValueError(f"Tokenizer Asset is disabled: {asset_id}")
            source = asset.get("source", {})
            resolved_path = str(source.get("path") or "")
            if source.get("type") == "builtin":
                resolved = registry.resolve(asset_id)
                resolved_path = str(resolved["tokenizer_path"])
            if tokenizer_path and resolved_path:
                supplied = str(Path(tokenizer_path).expanduser().resolve())
                if supplied != str(Path(resolved_path).expanduser().resolve()):
                    raise TokenizerAssetError(
                        "tokenizer_asset_id and tokenizer_path resolve to different directories"
                    )
            payload.update(
                {
                    "tokenizer_asset_id": asset_id,
                    "tokenizer_asset_origin": asset["origin"],
                    "tokenizer_asset_revision": asset["revision"],
                    "tokenizer_asset_fingerprint": asset["fingerprint"],
                }
            )
            if resolved_path:
                payload["tokenizer_path"] = resolved_path
            else:
                payload.pop("tokenizer_path", None)
            return payload

        if not tokenizer_path:
            raise ValueError("tokenizer_asset_id or tokenizer_path must be provided")

        resolved_path = str(Path(tokenizer_path).expanduser().resolve())
        matched = registry.match_path(resolved_path)
        if matched is not None:
            if matched.get("status") != "available":
                detail = "; ".join(matched.get("errors", [])) or matched.get(
                    "status", "invalid"
                )
                raise TokenizerAssetError(
                    f"Tokenizer asset is not available: "
                    f"{matched['asset_id']}: {detail}"
                )
            payload.update(registry.resolve(str(matched["asset_id"]), resolved_path))
            return payload

        same_historical_path = False
        if current is not None and not current.get("tokenizer_asset_id"):
            current_path = str(current.get("tokenizer_path") or "").strip()
            if current_path:
                same_historical_path = (
                    str(Path(current_path).expanduser().resolve()) == resolved_path
                )
        if not registry.allow_custom_path and not same_historical_path:
            raise PermissionError(
                "Custom tokenizer_path is disabled; select a registered "
                "tokenizer_asset_id"
            )

        payload["tokenizer_path"] = resolved_path
        payload.pop("tokenizer_asset_id", None)
        payload.pop("tokenizer_asset_origin", None)
        payload.pop("tokenizer_asset_revision", None)
        payload.pop("tokenizer_asset_fingerprint", None)
        return payload

    async def _normalize_token_router_tokenizer(
        self,
        config: Dict[str, Any],
        current: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return await self._run_tokenizer_asset_operation(
            self._normalize_token_router_tokenizer_sync, config, current
        )

    def _list_tokenizer_assets_sync(self) -> Dict[str, Any]:
        registry = self._get_tokenizer_asset_registry()
        self._sync_tokenizer_asset_catalog()
        return {
            "items": self._token_router_orchestration.list_tokenizer_assets(),
            "allow_custom_path": registry.allow_custom_path,
            "config_error": registry.config_error,
        }

    async def list_tokenizer_assets(self) -> Dict[str, Any]:
        return await self._run_tokenizer_asset_operation(
            self._list_tokenizer_assets_sync
        )

    async def get_tokenizer_asset(self, asset_id: str) -> Dict[str, Any]:
        return await self._run_tokenizer_asset_operation(
            self._catalog_tokenizer_asset, asset_id
        )

    async def create_tokenizer_asset(
        self, data: Dict[str, Any], username: str = ""
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.create_tokenizer_asset(data, username)

    async def update_tokenizer_asset(
        self, asset_id: str, data: Dict[str, Any], username: str = ""
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.update_tokenizer_asset(
            asset_id, data, username
        )

    async def delete_tokenizer_asset(self, asset_id: str) -> bool:
        return self._token_router_orchestration.delete_tokenizer_asset(asset_id)

    def _validate_tokenizer_asset_sync(self, asset_id: str) -> Dict[str, Any]:
        asset = self._catalog_tokenizer_asset(asset_id)
        registry = self._get_tokenizer_asset_registry()
        source = asset.get("source", {})
        try:
            if source.get("type") == "builtin":
                validation = registry.validate_asset(asset_id)
            elif source.get("path"):
                validation = registry.validate_path(
                    str(source["path"]), smoke_test=True
                )
            else:
                validation = {
                    "valid": False,
                    "status": "unavailable",
                    "errors": ["Tokenizer Asset source is not available on Supervisor"],
                }
        except Exception as exc:
            validation = {"valid": False, "status": "invalid", "errors": [str(exc)]}
        if validation.get("valid"):
            updates: Dict[str, Any] = {}
            if validation.get("fingerprint"):
                updates["fingerprint"] = validation["fingerprint"]
            if validation.get("revision"):
                updates["revision"] = validation["revision"]
            if validation.get("capabilities"):
                updates["capabilities"] = validation["capabilities"]
            if updates:
                asset = self._token_router_orchestration.update_tokenizer_asset(
                    asset_id, updates, "validation"
                )
        return {
            **asset,
            **validation,
            "validated_at": validation.get("validated_at")
            or datetime.now(timezone.utc).isoformat(),
        }

    async def validate_tokenizer_asset(self, asset_id: str) -> Dict[str, Any]:
        return await self._run_tokenizer_asset_operation(
            self._validate_tokenizer_asset_sync, asset_id
        )

    def _validate_token_router_uniqueness(
        self, router_uid: str, config: Dict[str, Any]
    ) -> None:
        virtual_model_uid = config.get("virtual_model_uid")
        for current in self._token_router_store.list():
            if current["router_uid"] == router_uid:
                continue
            if current.get("virtual_model_uid") == virtual_model_uid:
                raise ValueError(
                    f"Virtual model UID is already used by Token Router "
                    f"{current['router_uid']}: {virtual_model_uid}"
                )

    async def create_token_router(
        self, router_uid: str, config: Dict[str, Any], username: str = ""
    ) -> Dict[str, Any]:
        payload = await self._normalize_token_router_tokenizer(config)
        self._validate_token_router_uniqueness(router_uid, payload)
        created = self._token_router_store.create(router_uid, payload, username)
        self._token_router_orchestration.router_created(router_uid)
        return self._with_token_router_status(created)

    async def update_token_router(
        self, router_uid: str, config: Dict[str, Any], username: str = ""
    ) -> Dict[str, Any]:
        current = self._token_router_store.get(router_uid)
        if current is None:
            raise KeyError(router_uid)
        payload = await self._normalize_token_router_tokenizer(config, current)
        self._validate_token_router_uniqueness(router_uid, payload)
        expected_revision = payload.pop("revision", None)
        if expected_revision is not None and current["revision"] != expected_revision:
            raise RuntimeError(
                f"Token Router revision conflict: expected {expected_revision}, "
                f"current {current['revision']}"
            )
        if current["enabled"]:
            prospective = dict(payload)
            prospective.update(
                {
                    "router_uid": router_uid,
                    "enabled": True,
                    "revision": current["revision"] + 1,
                }
            )
            validation = await self._validate_token_router_config(
                router_uid, prospective, check_runtime_instances=False
            )
            if not validation["valid"]:
                raise ValueError(
                    "Token Router validation failed: " + "; ".join(validation["errors"])
                )
        updated = self._token_router_store.update(
            router_uid,
            payload,
            username,
            expected_revision=expected_revision,
        )
        self._token_router_orchestration.router_config_updated(router_uid)
        return self._with_token_router_status(updated)

    async def delete_token_router(self, router_uid: str) -> bool:
        current = self._token_router_store.get(router_uid)
        if current is not None and current["enabled"]:
            raise ValueError("Disable the Token Router before deleting it")
        if (
            current is not None
            and not self._token_router_orchestration.router_delete_allowed(router_uid)
        ):
            raise ValueError(
                "Wait for Router Runtime Assignments to stop before deleting"
            )
        deleted = self._token_router_store.delete(router_uid)
        if deleted:
            self._token_router_registry.remove_router(router_uid)
            self._token_router_orchestration.router_deleted(router_uid)
        return deleted

    async def set_token_router_enabled(
        self, router_uid: str, enabled: bool, username: str = ""
    ) -> Dict[str, Any]:
        current = self._token_router_store.get(router_uid)
        if current is None:
            raise KeyError(router_uid)
        if enabled:
            validation = await self._validate_token_router_config(
                router_uid, current, check_runtime_instances=False
            )
            validation["errors"].extend(
                self._token_router_orchestration.validate_managed_deployment(router_uid)
            )
            validation["valid"] = not validation["errors"]
            if not validation["valid"]:
                raise ValueError(
                    "Token Router validation failed: " + "; ".join(validation["errors"])
                )
        updated = self._token_router_store.set_enabled(router_uid, enabled, username)
        self._token_router_orchestration.router_enabled(router_uid, enabled)
        return self._with_token_router_status(updated)

    @staticmethod
    def _token_router_backend_entries(
        config: Dict[str, Any],
    ) -> List[tuple[str, Dict[str, Any]]]:
        backends = config.get("backends", {})
        if int(config.get("config_version", 1)) == 2:
            if not isinstance(backends, list):
                return []
            return [
                (str(backend.get("id") or ""), backend)
                for backend in backends
                if isinstance(backend, dict)
            ]
        if not isinstance(backends, dict):
            return []
        return [
            (name, backend)
            for name in ("short", "long")
            if isinstance((backend := backends.get(name)), dict)
        ]

    @staticmethod
    def _token_router_engine_compatibility(
        model_info: Dict[str, Any],
    ) -> Dict[str, str]:
        engine = str(model_info.get("model_engine") or "").strip()
        normalized = engine.casefold()
        if normalized == "token_router":
            return {
                "status": "Unsupported",
                "reason": "Token Router virtual models cannot be nested",
            }
        if "sglang" in normalized:
            return {
                "status": "Unsupported",
                "reason": "SGLang is not validated for this Token Router profile",
            }
        if "vllm" in normalized:
            return {
                "status": "Verified",
                "reason": "vLLM is the verified production engine",
            }
        if not normalized:
            return {
                "status": "Unknown",
                "reason": "The running model does not report model_engine",
            }
        return {
            "status": "Unknown",
            "reason": f"Engine {engine} has not been validated for this Router",
        }

    async def list_token_router_backend_candidates(
        self, tokenizer_asset_id: Optional[str] = None
    ) -> Dict[str, Any]:
        running_models = await self.list_models()
        asset_id = str(tokenizer_asset_id or "").strip()
        asset_compatibility: Optional[set[str]] = None
        asset_error: Optional[str] = None
        if asset_id:
            try:
                asset = await self._run_tokenizer_asset_operation(
                    self._catalog_tokenizer_asset, asset_id
                )
                compatible_models = asset.get("metadata", {}).get(
                    "compatible_models", []
                )
                if not asset.get("enabled", True):
                    asset_error = f"Tokenizer asset is not available: {asset_id}"
                elif not isinstance(compatible_models, list) or not compatible_models:
                    asset_error = (
                        f"Tokenizer asset has no compatible model metadata: {asset_id}"
                    )
                else:
                    asset_compatibility = {
                        str(name).strip().casefold()
                        for name in compatible_models
                        if str(name).strip()
                    }
                    if not asset_compatibility:
                        asset_error = f"Tokenizer asset has no compatible model metadata: {asset_id}"
            except KeyError:
                asset_error = f"Tokenizer asset is not registered: {asset_id}"
            except Exception as exc:
                asset_error = f"Unable to inspect Tokenizer asset {asset_id}: {exc}"
        items: List[Dict[str, Any]] = []
        for model_uid, model_info in running_models.items():
            if not isinstance(model_info, dict):
                continue
            reasons: List[str] = []
            abilities = {
                str(value).casefold()
                for value in model_info.get("model_ability", []) or []
            }
            engine_compatibility = self._token_router_engine_compatibility(model_info)
            if model_info.get("model_type") != "LLM":
                reasons.append("model_type must be LLM")
            if "chat" not in abilities:
                reasons.append("model_ability must include chat")
            if engine_compatibility["status"] in {"Unsupported", "Unknown"}:
                reasons.append(engine_compatibility["reason"])
            model_name = str(model_info.get("model_name") or "").strip()
            if asset_error:
                reasons.append(asset_error)
            elif asset_compatibility is not None:
                if not model_name:
                    reasons.append(
                        "model_name is required for Tokenizer asset compatibility "
                        "validation"
                    )
                elif model_name.casefold() not in asset_compatibility:
                    reasons.append(
                        f"model_name is not compatible with Tokenizer asset "
                        f"{asset_id}: {model_name}"
                    )
            items.append(
                {
                    "model_uid": model_uid,
                    "model_name": model_name,
                    "model_type": model_info.get("model_type"),
                    "model_engine": model_info.get("model_engine", ""),
                    "model_format": model_info.get("model_format", ""),
                    "model_ability": model_info.get("model_ability", []),
                    "context_length": model_info.get("context_length"),
                    "compatibility_status": engine_compatibility["status"],
                    "compatibility_reason": engine_compatibility["reason"],
                    "eligible": not reasons,
                    "ineligible_reasons": reasons,
                }
            )
        items.sort(key=lambda item: (not item["eligible"], item["model_uid"]))
        return {
            "items": items,
            "errors": [asset_error] if asset_error else [],
        }

    async def _validate_token_router_config(
        self,
        router_uid: str,
        config: Dict[str, Any],
        *,
        check_runtime_instances: bool = True,
    ) -> Dict[str, Any]:
        from .model_runtime import get_model_runtime_info

        errors: List[str] = []
        warnings: List[str] = []
        asset_id = str(config.get("tokenizer_asset_id") or "").strip()
        try:
            if asset_id:
                asset = await self._run_tokenizer_asset_operation(
                    self._catalog_tokenizer_asset, asset_id
                )
                asset_validation = {
                    **asset,
                    "valid": bool(asset.get("enabled")),
                    "status": "available" if asset.get("enabled") else "disabled",
                    "errors": (
                        [] if asset.get("enabled") else ["Tokenizer Asset is disabled"]
                    ),
                    "compatible_models": asset.get("metadata", {}).get(
                        "compatible_models", []
                    ),
                }
                for key in ("origin", "revision", "fingerprint"):
                    configured = str(config.get(f"tokenizer_asset_{key}") or "")
                    current = str(asset.get(key) or "")
                    if configured and configured != current:
                        errors.append(
                            f"Tokenizer asset {key} differs from the stored Router "
                            "configuration"
                        )
            else:
                asset_validation = await self._call_tokenizer_asset_registry_async(
                    "validate_path",
                    str(config.get("tokenizer_path") or ""),
                    smoke_test=True,
                )
        except KeyError:
            asset_validation = {
                "valid": False,
                "status": "missing",
                "errors": [f"Tokenizer asset is not registered: {asset_id}"],
            }
        except Exception as exc:
            asset_validation = {
                "valid": False,
                "status": "invalid",
                "errors": [str(exc)],
            }
        errors.extend(str(error) for error in asset_validation.get("errors", []))
        for key in ("origin", "revision", "fingerprint"):
            configured = str(config.get(f"tokenizer_asset_{key}") or "")
            actual = str(asset_validation.get(key) or "")
            if configured and configured != actual:
                errors.append(
                    f"Tokenizer asset {key} differs from the stored Router configuration"
                )

        running_models = await self.list_models()
        backend_entries = self._token_router_backend_entries(config)
        runtime_model_uids = {
            str(backend.get("model_uid") or "")
            for _, backend in backend_entries
            if isinstance(backend.get("max_context_tokens"), int)
        } & running_models.keys()
        # Share one probe window across backends and allow for missing replica lists.
        runtime_infos = await asyncio.gather(
            *(
                get_model_runtime_info(self, model_uid)
                for model_uid in runtime_model_uids
            ),
            return_exceptions=True,
        )
        runtime_contexts = {
            model_uid: info["runtime_context_length"]
            for model_uid, info in zip(runtime_model_uids, runtime_infos)
            if isinstance(info, dict) and info["runtime_context_length"] is not None
        }
        compatible_models = {
            str(name).strip().casefold()
            for name in asset_validation.get("compatible_models", [])
            if str(name).strip()
        }
        backend_models: Dict[str, Dict[str, Any]] = {}
        for backend_id, backend in backend_entries:
            model_uid = str(backend.get("model_uid") or "")
            model_info = running_models.get(model_uid)
            if model_info is None:
                errors.append(f"{backend_id} backend model is not running: {model_uid}")
                continue
            backend_models[backend_id] = model_info
            if model_info.get("model_type") != "LLM":
                errors.append(f"{backend_id} backend model must be an LLM: {model_uid}")
            abilities = {
                str(value).casefold()
                for value in model_info.get("model_ability", []) or []
            }
            if "chat" not in abilities:
                errors.append(
                    f"{backend_id} backend model must support chat: {model_uid}"
                )
            compatibility = self._token_router_engine_compatibility(model_info)
            if compatibility["status"] in {"Unsupported", "Unknown"}:
                errors.append(
                    f"{backend_id} backend engine is {compatibility['status']}: "
                    f"{compatibility['reason']}"
                )
            elif compatibility["status"] == "Experimental":
                warnings.append(
                    f"{backend_id} backend engine is Experimental: "
                    f"{compatibility['reason']}"
                )
            model_name = str(model_info.get("model_name") or "").strip()
            if (
                asset_id
                and compatible_models
                and model_name.casefold() not in compatible_models
            ):
                errors.append(
                    f"{backend_id} backend model is not compatible with Tokenizer "
                    f"asset {asset_id}: {model_name or model_uid}"
                )
            configured_context = backend.get("max_context_tokens")
            actual_context = runtime_contexts.get(
                model_uid, model_info.get("context_length")
            )
            if (
                isinstance(configured_context, int)
                and isinstance(actual_context, int)
                and configured_context > actual_context
            ):
                errors.append(
                    f"{backend_id} max_context_tokens {configured_context} exceeds "
                    f"backend context_length {actual_context}: {model_uid}"
                )

        if int(config.get("config_version", 1)) == 2:
            routing = config.get("routing", {})
            for rule in routing.get("rules", []) if isinstance(routing, dict) else []:
                action = rule.get("action", {})
                if action.get("type") != "route":
                    continue
                backend_id = str(action.get("backend_id") or "")
                model_info = backend_models.get(backend_id)
                if model_info is None:
                    continue
                abilities = {
                    str(value).casefold()
                    for value in model_info.get("model_ability", []) or []
                }
                match = rule.get("match", {})
                if match.get("tools_present") is True and "tools" not in abilities:
                    errors.append(
                        f"Rule {rule.get('id')} requires tools but backend "
                        f"{backend_id} does not report tools capability"
                    )
                if match.get("thinking") is True and not (
                    {"reasoning", "hybrid"} & abilities
                ):
                    errors.append(
                        f"Rule {rule.get('id')} requires thinking but backend "
                        f"{backend_id} does not report reasoning or hybrid capability"
                    )

        if check_runtime_instances and asset_id and asset_validation.get("valid"):
            for instance in self._token_router_registry.list(router_uid):
                if not instance.get("online") or int(
                    instance.get("acked_revision", 0)
                ) < int(config["revision"]):
                    continue
                process_info = instance.get("process") or {}
                loaded = process_info.get("tokenizer_asset") or {}
                for key in ("asset_id", "origin", "revision", "fingerprint"):
                    expected_key = (
                        "tokenizer_asset_id"
                        if key == "asset_id"
                        else f"tokenizer_asset_{key}"
                    )
                    expected = str(config.get(expected_key) or "")
                    actual = str(loaded.get(key) or "")
                    if expected and actual != expected:
                        errors.append(
                            f"Router instance {instance['instance_id']} loaded Tokenizer "
                            f"asset {key} differs from the Router configuration"
                        )
        return {
            "router_uid": router_uid,
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
            "revision": int(config.get("revision", 0)),
            "tokenizer_asset": asset_validation,
        }

    async def validate_token_router(self, router_uid: str) -> Optional[Dict[str, Any]]:
        config = self._token_router_store.get(router_uid)
        if config is None:
            return None
        return await self._validate_token_router_config(router_uid, config)

    def _token_router_runtime_health(
        self, config: Dict[str, Any]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return all, effectively ready, and controllably ready Runtimes.

        This is the single source of truth shared by status reporting and the
        request dispatch path. An Agent outage does not by itself invalidate a
        healthy Runtime data plane, but it removes that Runtime from the
        controllable subset.
        """

        router_uid = config.get("router_uid")
        if not isinstance(router_uid, str) or not router_uid:
            # RouterRuntimeRegistry.list(None) returns every instance. Treat a
            # malformed config as unavailable instead of leaking another Router's
            # runtime state into this one.
            instances: List[Dict[str, Any]] = []
        else:
            instances = self._token_router_registry.list(router_uid)
        config_revision = self._safe_public_int(config.get("revision"), 0)
        revision_is_valid = config_revision > 0
        effective: List[Dict[str, Any]] = []
        controllable: List[Dict[str, Any]] = []
        for instance in instances:
            acked_revision = self._safe_public_int(instance.get("acked_revision"), 0)
            endpoint = instance.get("endpoint")
            if not (
                instance.get("online")
                and self._token_router_orchestration.runtime_is_current(instance)
                and instance.get("status") == "ready"
                and not instance.get("config_error")
                and revision_is_valid
                and acked_revision >= config_revision
                and isinstance(endpoint, str)
                and endpoint.startswith(("http://", "https://"))
            ):
                continue
            effective.append(instance)
            if self._token_router_orchestration.runtime_is_controllable(instance):
                controllable.append(instance)
        return instances, effective, controllable

    @staticmethod
    def _normalize_token_router_public_config(
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return a schema-complete copy for UI-facing Router responses.

        Router configurations are persisted across upgrades. Older records may
        not contain fields introduced by newer UI revisions, so public detail
        responses must be safe to render without changing the stored payload or
        the runtime routing semantics.
        """
        item = dict(config)
        item.setdefault("model_type", "LLM")
        item.setdefault("route_profile", "llm_chat")
        item.setdefault(
            "strategy",
            "typed_rules" if isinstance(item.get("backends"), list) else "token_budget",
        )
        model_aliases = item.get("model_aliases")
        item["model_aliases"] = (
            list(model_aliases) if isinstance(model_aliases, list) else []
        )

        tokenization = item.get("tokenization")
        normalized_tokenization = (
            dict(tokenization) if isinstance(tokenization, dict) else {}
        )
        normalized_tokenization.setdefault("executor", "process")
        normalized_tokenization.setdefault("multiprocessing_start_method", "spawn")
        normalized_tokenization.setdefault("max_workers", 2)
        normalized_tokenization.setdefault("max_active", 2)
        normalized_tokenization.setdefault("max_queue", 8)
        normalized_tokenization.setdefault("queue_timeout_seconds", 5)
        normalized_tokenization.setdefault("retry_after_seconds", 1)
        item["tokenization"] = normalized_tokenization

        backends = item.get("backends")
        typed = item.get("config_version") == 2 or isinstance(backends, list)
        if typed:
            normalized_backends = []
            for index, backend in enumerate(
                backends if isinstance(backends, list) else []
            ):
                normalized = dict(backend) if isinstance(backend, dict) else {}
                normalized.setdefault("id", f"backend-{index + 1}")
                normalized.setdefault("model_uid", "")
                normalized.setdefault("max_context_tokens", 0)
                admission = normalized.get("admission")
                normalized_admission = (
                    dict(admission) if isinstance(admission, dict) else {}
                )
                normalized_admission.setdefault("max_active", 0)
                normalized_admission.setdefault("max_queue", 0)
                normalized_admission.setdefault("queue_timeout_seconds", 5)
                normalized_admission.setdefault("retry_after_seconds", 1)
                normalized["admission"] = normalized_admission
                normalized_backends.append(normalized)
            item["backends"] = normalized_backends

            routing = item.get("routing")
            normalized_routing = dict(routing) if isinstance(routing, dict) else {}
            normalized_routing.setdefault("evaluation_mode", "first_match")
            normalized_routing.setdefault("context_reserve_tokens", 0)
            normalized_routing.setdefault("default_output_tokens", 0)
            rules = normalized_routing.get("rules")
            normalized_routing["rules"] = list(rules) if isinstance(rules, list) else []
            normalized_routing.setdefault(
                "default_action", {"type": "reject", "reason": "configuration_error"}
            )
            item["routing"] = normalized_routing
        else:
            source_backends = backends if isinstance(backends, dict) else {}
            normalized_legacy_backends: Dict[str, Dict[str, Any]] = {}
            for backend_id in ("short", "long"):
                backend = source_backends.get(backend_id)
                normalized = dict(backend) if isinstance(backend, dict) else {}
                normalized.setdefault("model_uid", "")
                normalized.setdefault("max_context_tokens", 0)
                admission = normalized.get("admission")
                normalized_admission = (
                    dict(admission) if isinstance(admission, dict) else {}
                )
                normalized_admission.setdefault("max_active", 0)
                normalized_admission.setdefault("max_queue", 0)
                normalized_admission.setdefault("queue_timeout_seconds", 5)
                normalized_admission.setdefault("retry_after_seconds", 1)
                normalized["admission"] = normalized_admission
                normalized_legacy_backends[backend_id] = normalized
            item["backends"] = normalized_legacy_backends

            routing = item.get("routing")
            normalized_routing = dict(routing) if isinstance(routing, dict) else {}
            normalized_routing.setdefault("short_threshold_tokens", 0)
            normalized_routing.setdefault("context_reserve_tokens", 0)
            normalized_routing.setdefault("default_output_tokens", 0)
            normalized_routing.setdefault("thinking_policy", "short")
            normalized_routing.setdefault("overflow_policy", "reject")
            item["routing"] = normalized_routing

        deployment = item.get("deployment")
        normalized_deployment = dict(deployment) if isinstance(deployment, dict) else {}
        normalized_deployment.setdefault("router_uid", item.get("router_uid", ""))
        normalized_deployment.setdefault("management_mode", "external")
        normalized_deployment.setdefault("desired_replicas", 0)
        normalized_deployment.setdefault("desired_state", "running")
        normalized_deployment.setdefault("placement", {})
        normalized_deployment.setdefault("rollout", {})
        normalized_deployment.setdefault("deployment_generation", 1)
        normalized_deployment.setdefault("observed_ready_assignments", 0)
        normalized_deployment.setdefault("effective_ready_runtimes", 0)
        normalized_deployment.setdefault("controllable_ready_runtimes", 0)
        normalized_deployment.setdefault("ready_replicas", 0)
        normalized_deployment.setdefault("pending_replicas", 0)
        normalized_deployment.setdefault("assignments", 0)
        item["deployment"] = normalized_deployment
        return item

    @staticmethod
    def _token_router_backend_count(config: Dict[str, Any]) -> int:
        backends = config.get("backends")
        if isinstance(backends, list):
            return sum(
                isinstance(backend, dict) and bool(backend.get("model_uid"))
                for backend in backends
            )
        if isinstance(backends, dict):
            return sum(
                isinstance(backend, dict) and bool(backend.get("model_uid"))
                for backend in backends.values()
            )
        return 0

    @staticmethod
    def _safe_public_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return default

    def _with_token_router_status(self, config: Dict[str, Any]) -> Dict[str, Any]:
        instances, effective, controllable = self._token_router_runtime_health(config)
        item = self._normalize_token_router_public_config(config)
        online = [instance for instance in instances if instance["online"]]
        config_revision = self._safe_public_int(config.get("revision"), 0)
        if not config.get("enabled"):
            status = "disabled"
        elif config_revision <= 0:
            status = "syncing"
        elif not effective:
            status = "unavailable"
        elif len(effective) < len(online) or len(controllable) < len(effective):
            status = "degraded"
        else:
            status = "ready"
        router_uid = config.get("router_uid")
        if isinstance(router_uid, str) and router_uid:
            deployment = self._token_router_orchestration.deployment_summary(
                router_uid,
                effective_ready_runtimes=effective,
                controllable_ready_runtimes=controllable,
            )
        else:
            # A malformed legacy record must remain safe to inspect and must not
            # create deployment state under an empty Router UID.
            deployment = dict(item.get("deployment") or {})
            deployment["effective_ready_runtimes"] = len(effective)
            deployment["controllable_ready_runtimes"] = len(controllable)
            deployment["ready_replicas"] = len(effective)
            desired = self._safe_public_int(deployment.get("desired_replicas"))
            deployment["pending_replicas"] = max(desired - len(effective), 0)
        if (
            deployment["management_mode"] == "managed"
            and deployment["desired_state"] == "stopped"
        ):
            status = "disabled"
        elif deployment["management_mode"] == "managed" and config.get("enabled"):
            desired = deployment["desired_replicas"]
            ready = deployment["effective_ready_runtimes"]
            manageable = deployment["controllable_ready_runtimes"]
            if ready <= 0:
                status = "unavailable"
            elif ready < desired or manageable < ready:
                status = "degraded"
            elif ready >= desired and desired > 0:
                status = "ready"
            else:
                status = "unavailable"
        item["status"] = status
        item["runtime_instances"] = len(instances)
        item["online_instances"] = len(online)
        item["deployment"] = deployment
        return item

    def _build_token_router_model_info(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Build the sanitized public model descriptor for a Token Router."""
        item = self._with_token_router_status(config)
        deployment = item["deployment"]
        virtual_model_uid = config.get("virtual_model_uid")
        if not isinstance(virtual_model_uid, str):
            virtual_model_uid = ""
        router_uid = config.get("router_uid")
        if not isinstance(router_uid, str):
            router_uid = ""
        public_deployment = {
            "management_mode": deployment.get("management_mode", "external"),
            "desired_state": deployment.get("desired_state", "running"),
            "desired_replicas": self._safe_public_int(
                deployment.get("desired_replicas")
            ),
            "ready_replicas": self._safe_public_int(deployment.get("ready_replicas")),
            "pending_replicas": self._safe_public_int(
                deployment.get("pending_replicas")
            ),
        }
        return {
            "model_name": virtual_model_uid,
            "model_type": config.get("model_type", "LLM"),
            "model_engine": "token_router",
            "model_ability": ["chat"],
            "model_kind": "virtual",
            "virtual_model_type": "token_router",
            "router_uid": router_uid,
            "router_status": item["status"],
            "route_profile": config.get("route_profile", "llm_chat"),
            "runtime_instances": self._safe_public_int(item.get("runtime_instances")),
            "online_instances": self._safe_public_int(item.get("online_instances")),
            "ready_instances": self._safe_public_int(
                deployment.get("effective_ready_runtimes")
            ),
            "backend_count": self._token_router_backend_count(config),
            "deployment": public_deployment,
        }

    async def get_token_router_status(
        self, router_uid: str
    ) -> Optional[Dict[str, Any]]:
        config = self._token_router_store.get(router_uid)
        if config is None:
            return None
        item = self._with_token_router_status(config)
        return {
            "router_uid": router_uid,
            "enabled": item["enabled"],
            "status": item["status"],
            "revision": item["revision"],
            "runtime_instances": item["runtime_instances"],
            "online_instances": item["online_instances"],
            "deployment": item["deployment"],
        }

    async def list_token_router_instances(
        self, router_uid: str
    ) -> List[Dict[str, Any]]:
        return self._token_router_registry.list(router_uid)

    async def get_token_router_metrics(
        self, router_uid: str
    ) -> Optional[Dict[str, Any]]:
        if self._token_router_store.get(router_uid) is None:
            return None
        instances = self._token_router_registry.list(router_uid)
        return {
            "router_uid": router_uid,
            "instances": [
                {
                    "instance_id": item["instance_id"],
                    "online": item["online"],
                    "metrics": item.get("metrics", {}),
                    "backend_health": item.get("backend_health", {}),
                    "process": item.get("process", {}),
                }
                for item in instances
            ],
        }

    async def register_token_router_instance(
        self, router_uid: str, instance_id: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        config = self._token_router_store.get(router_uid)
        if config is None:
            raise KeyError(router_uid)
        self._token_router_orchestration.validate_runtime_registration(router_uid, data)
        acked_revision = int(data.get("acked_revision", 0))
        if acked_revision > config["revision"]:
            raise ValueError(
                f"Router instance ACK revision {acked_revision} exceeds current "
                f"configuration revision {config['revision']}"
            )
        instance = self._token_router_registry.register(router_uid, instance_id, data)
        self._token_router_orchestration.runtime_registered(instance)
        return instance

    async def heartbeat_token_router_instance(
        self, instance_id: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        instance = self._token_router_registry.get(instance_id)
        if instance is None:
            raise KeyError(instance_id)
        self._token_router_orchestration.validate_registered_instance(instance)
        updated = self._token_router_registry.heartbeat(instance_id, data)
        self._token_router_orchestration.runtime_heartbeat(updated, data)
        return updated

    async def unregister_token_router_instance(self, instance_id: str) -> bool:
        return self._token_router_registry.unregister(instance_id)

    async def get_token_router_config_after(
        self, router_uid: str, after_revision: int
    ) -> Optional[Dict[str, Any]]:
        config = self._token_router_store.get(router_uid)
        if config is None:
            raise KeyError(router_uid)
        return config if config["revision"] > after_revision else None

    async def ack_token_router_config(
        self, instance_id: str, router_uid: str, revision: int, error: str = ""
    ) -> Dict[str, Any]:
        instance = self._token_router_registry.get(instance_id)
        if instance is None:
            raise KeyError(instance_id)
        if instance["router_uid"] != router_uid:
            raise ValueError("Router instance does not belong to router_uid")
        self._token_router_orchestration.validate_registered_instance(instance)
        config = self._token_router_store.get(router_uid)
        if config is None:
            raise KeyError(router_uid)
        if revision > config["revision"]:
            raise ValueError(
                f"Router ACK revision {revision} exceeds current configuration "
                f"revision {config['revision']}"
            )
        updated = self._token_router_registry.ack(instance_id, revision, error)
        self._token_router_orchestration.runtime_acked(updated, error)
        return updated

    async def get_token_router_deployment(
        self, router_uid: str
    ) -> Optional[Dict[str, Any]]:
        return self._token_router_orchestration.get_deployment(router_uid)

    async def update_token_router_deployment(
        self, router_uid: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.update_deployment(router_uid, data)

    async def get_token_router_prometheus_http_sd(
        self, cluster: str = ""
    ) -> List[Dict[str, Any]]:
        """Return Prometheus HTTP-SD targets for retained Runtime instances."""
        from urllib.parse import urlsplit

        cluster_name = cluster or os.environ.get("XINFERENCE_CLUSTER_NAME", "default")
        assignments = {
            str(item.get("assignment_id") or ""): item
            for item in self._token_router_orchestration.list_assignments()
        }
        targets: List[Dict[str, Any]] = []
        for runtime in self._token_router_registry.list():
            endpoint = str(runtime.get("endpoint") or "").strip()
            try:
                parsed = urlsplit(endpoint)
                host = parsed.hostname
                port = parsed.port
            except ValueError:
                continue
            if parsed.scheme not in {"http", "https"} or not host or port is None:
                continue
            target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
            assignment = assignments.get(str(runtime.get("assignment_id") or ""), {})
            targets.append(
                {
                    "targets": [target],
                    "labels": {
                        "job": "xinference-token-router-runtime",
                        "cluster": cluster_name,
                        "router_uid": str(runtime.get("router_uid") or ""),
                        "node_id": str(runtime.get("node_id") or ""),
                        "assignment_id": str(runtime.get("assignment_id") or ""),
                        "replica_index": str(
                            assignment.get(
                                "replica_index", runtime.get("replica_index", "")
                            )
                        ),
                        "assignment_generation": str(
                            runtime.get("assignment_generation") or 0
                        ),
                        "instance_id": str(runtime.get("instance_id") or ""),
                    },
                }
            )
        return targets

    async def list_token_router_nodes(
        self, include_offline: bool = True
    ) -> List[Dict[str, Any]]:
        return self._token_router_orchestration.list_nodes(
            include_offline=include_offline
        )

    async def get_token_router_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self._token_router_orchestration.get_node(node_id)

    async def set_token_router_node_state(
        self, node_id: str, state: str
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.set_node_state(node_id, state)

    async def register_token_router_node(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return self._token_router_orchestration.register_node(data)

    async def heartbeat_token_router_node(
        self, node_id: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.heartbeat_node(node_id, data)

    async def watch_token_router_assignments(
        self, node_id: str, after_cursor: str = "", wait_seconds: float = 30.0
    ) -> Optional[Dict[str, Any]]:
        return await self._token_router_orchestration.watch_assignments(
            node_id, after_cursor, wait_seconds
        )

    async def list_token_router_assignments(
        self, router_uid: Optional[str] = None, node_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        return self._token_router_orchestration.list_assignments(
            router_uid=router_uid, node_id=node_id
        )

    async def report_token_router_assignment_status(
        self, assignment_id: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.report_assignment_status(
            assignment_id, data
        )

    async def set_token_router_node_labels(
        self, node_id: str, labels: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.set_node_labels(node_id, labels)

    async def list_tokenizer_asset_bindings(
        self, asset_id: Optional[str] = None, node_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        return self._token_router_orchestration.list_tokenizer_asset_bindings(
            asset_id=asset_id, node_id=node_id
        )

    async def create_tokenizer_asset_bindings(
        self, asset_id: str, data: Dict[str, Any], username: str = ""
    ) -> List[Dict[str, Any]]:
        return self._token_router_orchestration.upsert_tokenizer_asset_bindings(
            asset_id, data, username
        )

    async def update_tokenizer_asset_binding(
        self, asset_id: str, node_id: str, data: Dict[str, Any], username: str = ""
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.update_tokenizer_asset_binding(
            asset_id, node_id, data, username
        )

    async def revalidate_tokenizer_asset_binding(
        self, asset_id: str, node_id: str, username: str = ""
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.revalidate_tokenizer_asset_binding(
            asset_id, node_id, username
        )

    async def delete_tokenizer_asset_binding(
        self, asset_id: str, node_id: str, force: bool = False
    ) -> bool:
        return self._token_router_orchestration.delete_tokenizer_asset_binding(
            asset_id, node_id, force=force
        )

    async def watch_tokenizer_asset_bindings(
        self, node_id: str, after_cursor: str = "", wait_seconds: float = 30.0
    ) -> Optional[Dict[str, Any]]:
        return await self._token_router_orchestration.watch_tokenizer_asset_bindings(
            node_id, after_cursor, wait_seconds
        )

    async def report_tokenizer_asset_binding_status(
        self, asset_id: str, node_id: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._token_router_orchestration.report_tokenizer_asset_binding_status(
            asset_id, node_id, data
        )

    async def get_workers_info(self) -> List[Dict[str, Any]]:
        ret = []
        for worker in self._worker_address_to_worker.values():
            ret.append(await worker.get_workers_info())
        return ret

    async def get_supervisor_info(self) -> Dict[str, Any]:
        ret = {
            "supervisor_ip": self.control_address,
        }
        return ret

    async def trigger_exit(self) -> bool:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except Exception as e:
            logger.info(f"trigger exit error: {e}")
            return False
        return True

    async def abort_cluster(self) -> bool:
        ret = True
        for worker in self._worker_address_to_worker.values():
            ret = ret and await worker.trigger_exit()

        ret = ret and await self.trigger_exit()
        return ret

    @staticmethod
    def record_metrics(name, op, kwargs):
        record_metrics(name, op, kwargs)

    @log_async(logger=logger, is_expected_exception=_is_progress_lookup_miss)
    async def get_progress(self, request_id: str) -> float:
        return await actor_call(
            self._progress_tracker,
            "get_progress",
            request_id,
            _rpc_operation_request_id=request_id,
        )

    @log_async(logger=logger, is_expected_exception=_is_progress_lookup_miss)
    async def get_progress_snapshot(self, request_id: str) -> Dict[str, Any]:
        return await actor_call(
            self._progress_tracker,
            "get_progress_snapshot",
            request_id,
            _rpc_operation_request_id=request_id,
        )

    async def update_replica_capabilities(
        self,
        replica_uid: str,
        worker_address: str,
        registration_id: str,
    ) -> bool:
        """A callback is just a notification. Read the current registration's
        snapshot from the routed Worker, never trust a delayed feature payload.
        Serialize these control-plane reads without locking inference.
        """
        model_uid, idx = parse_replica_model_uid(replica_uid)
        info = self._model_uid_to_replica_info.get(model_uid)
        if info is None or idx not in info.replica_capabilities:
            return False
        async with info.capability_refresh_lock:
            worker = self._replica_model_uid_to_worker.get(replica_uid)
            if (
                worker is None
                or isinstance(worker, (tuple, list))
                or worker.address != worker_address
            ):
                return False
            instance = getattr(self, "_replica_instances", {}).get((model_uid, idx))
            status = await worker.get_model_status(replica_uid)
            if (
                self._model_uid_to_replica_info.get(model_uid) is not info
                or self._replica_model_uid_to_worker.get(replica_uid) is not worker
                or getattr(self, "_replica_instances", {}).get((model_uid, idx))
                != instance
                or not registration_id
                or getattr(status, "registration_id", None) != registration_id
            ):
                return False
            info.replica_capabilities[idx] = status.inference_capabilities
            return True

    async def call_collective_manager(
        self, model_uid: str, func_name: str, *args, **kwargs
    ):
        """
        Used by worker.
        """
        # Recovery can replace an actor without changing its replica route.
        if func_name in ("unregister_rank", "register_rank") and args and args[0] > 0:
            info = self._model_uid_to_replica_info.get(model_uid)
            if info is not None:
                _invalidate_replica_capabilities(info)
            if func_name == "unregister_rank":
                await self.unregister_pd_replica(
                    model_uid, build_replica_model_uid(model_uid, args[0] - 1)
                )
        collective_manager_ref = self._collective_manager_mapping[model_uid]
        await getattr(collective_manager_ref, func_name)(*args, **kwargs)

    async def register_pd_replica(
        self,
        model_uid: str,
        replica_uid: str,
        model_ref,
        model_engine: Optional[str] = None,
    ) -> None:
        """Refresh the router after a worker recreates a replica's actor."""
        pd_ref = self._pd_model_mapping.get(model_uid)
        _, replica_idx = parse_replica_model_uid(replica_uid)
        role = self._pd_roles.get(model_uid, {}).get(replica_idx)
        if pd_ref is not None and role in ("prefill", "decode"):
            kwargs = {}
            if role == "prefill" and model_engine:
                kwargs["model_engine"] = model_engine
            await getattr(pd_ref, f"add_{role}_actor")(replica_uid, model_ref, **kwargs)

    async def unregister_pd_replica(self, model_uid: str, replica_uid: str):
        pd_ref = self._pd_model_mapping.get(model_uid)
        _, replica_idx = parse_replica_model_uid(replica_uid)
        role = self._pd_roles.get(model_uid, {}).get(replica_idx)
        if pd_ref is not None and role in ("prefill", "decode"):
            await getattr(pd_ref, f"remove_{role}_actor")(replica_uid)
