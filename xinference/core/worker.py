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
import errno
import hashlib
import hmac
import inspect
import ipaddress
import json
import logging
import os
import pathlib
import platform
import queue
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import (
    ExitStack,
    asynccontextmanager,
    contextmanager,
    nullcontext,
    suppress,
)
from contextvars import ContextVar
from dataclasses import dataclass, field
from logging import getLogger
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    no_type_check,
)

import xoscar as xo
from async_timeout import timeout
from xoscar import MainActorPoolType
from xoscar.virtualenv.uv import UVVirtualEnvManager

from .. import __version__
from ..client.restful.restful_client import Client as RESTfulClient
from ..constants import (
    XINFERENCE_ALLOW_MULTI_REPLICA_PER_GPU,
    XINFERENCE_CACHE_DIR,
    XINFERENCE_CANCEL_LAUNCH_TIMEOUT,
    XINFERENCE_DISABLE_HEALTH_CHECK,
    XINFERENCE_ENABLE_VIRTUAL_ENV,
    XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD,
    XINFERENCE_HEALTH_CHECK_INTERVAL,
    XINFERENCE_HEALTH_CHECK_TIMEOUT,
    XINFERENCE_HOME,
    XINFERENCE_LOG_CONSOLE,
    XINFERENCE_LOG_DOWNLOAD_PROGRESS,
    XINFERENCE_MAX_CONCURRENT_LAUNCHES,
    XINFERENCE_MODEL_ACTOR_AUTO_RECOVER_LIMIT,
    XINFERENCE_MODEL_DOWNLOAD_WORKERS,
    XINFERENCE_STATUS_GATHER_TIMEOUT,
    XINFERENCE_STATUS_REPORT_MULTIPLIER,
    XINFERENCE_SUBPOOL_LAUNCH_TIMEOUT,
    XINFERENCE_TCP_REQUEST_TIMEOUT,
    XINFERENCE_TENSORIZER_DIR,
    XINFERENCE_VIRTUAL_ENV_DIR,
    XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL,
    XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED,
    is_metrics_disabled,
)
from ..core.model import ModelActor
from ..core.status_guard import LaunchStatus
from ..device_utils import get_available_device_env_name, gpu_count, nvml_device_handle
from ..model.core import VirtualEnvSettings, create_model_instance
from ..model.llm.xavier.backends.config import uses_replica_handoff
from ..model.utils import (
    CACHE_SOURCE_MANIFEST,
    CancellableDownloader,
    get_cache_source_paths,
    get_engine_params_by_name,
    get_engine_params_by_name_with_virtual_env,
)
from ..model.utils import resolve_download_hub as resolve_model_download_hub
from ..types import PeftModelConfig
from ..utils import get_pip_config_args, get_real_path
from .cache_metadata import (
    cache_operation_lock,
    get_cached_model_engines,
    get_model_version_infos,
    get_other_custom_cache_paths,
    publish_registered_cache,
    uncertain_cache_workers,
    unregister_registered_cache,
)
from .cache_tracker import CacheDeletionTarget, CacheTrackerActor
from .control_session import (
    CONTROL_CONTEXT_KEY,
    MODEL_DIAGNOSTIC_RPCS,
    NATIVE_HANDOFF_RPCS,
    READ_ONLY_WORKER_RPCS,
    ControlContext,
    ControllerSession,
    ControlSessionRejected,
    SessionBoundSupervisorRef,
    WorkerControlFence,
    bind_worker_control_method,
    check_control_session,
    run_worker_control_callback,
)
from .event import Event, EventCollectorActor, EventType
from .exceptions import (
    DrainReplicaChanged,
    ModelNotReadyError,
    ModelReloadInProgress,
    ScaleInNotStarted,
)
from .gpu_topology import GpuLinks
from .launch_strategy import select_gpu_group
from .lifecycle import (
    WorkerLifecycle,
    WorkerPhase,
    finish_before_cancelling,
    management_cleanup,
    management_operation,
    spawn_management_task,
)
from .metrics import (
    clear_replica_request_gauges,
    clear_vllm_scheduler_gauges,
    launch_metrics_export_server,
    record_metrics,
    set_build_info,
    set_config_info,
    set_vllm_scheduler_gauges,
)
from .model_generation import _remove_unpublished_generation_pool
from .numa import (
    GPU_RESERVATION_VERSION,
    GPU_TOPOLOGY_ENV,
    NUMA_AWARE_ENV,
    NUMA_BIND_ENV,
    RANK_NUMA_BIND_ENV,
    can_use_numa_topology,
    discover_gpu_topology,
    topology_probe_needed,
)
from .replica_capabilities import InferenceFeature, read_actor_capabilities
from .resource import gather_node_info
from .scheduler_recovery import read_recovery, valid_devices, write_recovery
from .status_guard import StatusGuardActor
from .utils import (
    apply_engine_virtualenv_settings,
    build_replica_model_uid,
    build_subpool_envs_for_virtual_env,
    filter_virtualenv_packages_by_markers,
    find_direct_reference_packages,
    find_remote_direct_reference_packages,
    get_path_size,
    is_cpu_only_model,
    log_async,
    log_sync,
    merge_virtual_env_packages,
    normalize_n_worker,
    normalize_sglang_kernel_packages,
    parse_legacy_replica_model_uid,
    parse_replica_model_uid,
    prefill_routing_enabled,
    purge_dir,
    rewrite_direct_url_packages_for_index,
    validate_cpu_only_placement,
)
from .virtual_env_manager import VirtualEnvConflictError
from .virtual_env_manager import VirtualEnvManager as XinferenceVirtualEnvManager
from .virtual_env_manager import (
    ensure_system_torch_pin,
    expand_engine_dependency_placeholders,
    get_engine_critical_dependency_specs,
    get_engine_model_format_virtualenv_packages,
    get_engine_virtualenv_packages,
    is_cuda_compatible,
    is_model_find_links_only_requirement,
    merge_virtual_env_find_links,
    pin_sentence_transformers_numpy_abi,
    resolve_virtualenv_python_path,
    validate_virtual_env_find_links,
)
from .weight_cache import (
    WeightCacheBinding,
    cleanup_weights,
    owner_pids,
    start_owner,
    stop_owner,
    weight_owners,
)
from .worker_handoff import WorkerHandoffMixin

try:
    from xoscar.virtualenv import VirtualEnvManager
except ImportError:
    VirtualEnvManager = None

if TYPE_CHECKING:
    from .progress_tracker import Progressor

logger = getLogger(__name__)

# Share the existing recovery claim with the launch it admits. An explicit
# delete can withdraw that claim while we wait for the GPU or Supervisor.
# No recovery handles are accepted as public, persisted launch parameters.
_recovery_claim: ContextVar[Optional[Set[str]]] = ContextVar(
    "recovery_claim", default=None
)

_T = TypeVar("_T")

# Track which virtualenv paths have already been set up (install_packages +
# post-install hooks) within the current process lifetime. Maps venv_path to
# a fingerprint of the resolved package list so that a change in package
# requirements invalidates the cache. When multiple replicas share the same
# venv with the same package set, only the first one runs the full setup;
# subsequent replicas skip it to avoid downgrade/upgrade churn that can
# corrupt .so files while child subprocesses are importing torch/vllm.
_venv_setup_done: Dict[str, str] = {}

# Building the SGLang source snapshot used by Spark-X2.5 normally discovers
# optional Rust extensions through cargo.  Xinference runtime images do not
# carry a Rust toolchain; SGLang explicitly supports a pure-Python build for
# serving workloads that do not use those extensions.
_sglang_source_build_env_lock = threading.Lock()


# Failures that only mean the Supervisor could not be reached in time, not that
# it forgot this worker. OSError covers ConnectionError and, since Python 3.11,
# TimeoutError (asyncio.TimeoutError is listed for older interpreters).
_SUPERVISOR_TRANSPORT_ERRORS = (asyncio.TimeoutError, OSError, xo.ServerClosed)


def _supervisor_unreachable_budget() -> float:
    """Seconds a worker tolerates heartbeat transport failures.

    Mirrors the Supervisor's dead-worker check: a worker is declared dead once
    its last update is older than XINFERENCE_HEALTH_CHECK_TIMEOUT for
    XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD checks spaced
    XINFERENCE_HEALTH_CHECK_INTERVAL apart.
    """
    return (
        XINFERENCE_HEALTH_CHECK_TIMEOUT
        + XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD * XINFERENCE_HEALTH_CHECK_INTERVAL
    )


async def _bounded_control_report(owner, key, call, seconds):
    """Bound status replies when a suspended controller cannot ACK cancellation.

    Never use this for resource mutations: timeout does not prove remote work
    stopped. Keep at most one unresolved report per endpoint/session/method.
    Its original context and reference-generation checks still apply on resume.
    """
    fence = getattr(owner, "_control_fence", None)
    if fence is None:
        return await call()
    key = (owner._supervisor_address, key, fence.session)
    pending = getattr(owner, "_control_report_calls", None)
    if pending is None:
        pending = owner._control_report_calls = {}
    retired = getattr(owner, "_control_report_retired", None)
    if retired is None:
        retired = owner._control_report_retired = set()
    task = pending.get(key)
    owned = task is None
    if task is not None and key in retired:
        raise asyncio.TimeoutError("Previous controller report is unresolved")
    if owned:
        task = pending[key] = asyncio.create_task(call())

        def finished(done):
            pending.pop(key, None)
            retired.discard(key)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
    try:
        return await asyncio.wait_for(asyncio.shield(task), seconds)
    finally:
        if owned and not task.done():
            # Cancellation may itself need the old peer to respond. Do not
            # make an idle control fence depend on that response.
            retired.add(key)
            task.cancel()


@contextmanager
def _sglang_source_build_environment(packages: List[str]):
    uses_sglang_source_snapshot = any(
        package.split(";", 1)[0]
        .strip()
        .startswith(
            (
                "sglang @ git+https://github.com/sgl-project/sglang.git@",
                "sglang @ https://github.com/sgl-project/sglang/archive/",
            )
        )
        for package in packages
    )
    if not uses_sglang_source_snapshot:
        yield
        return

    with _sglang_source_build_env_lock:
        old_value = os.environ.get("SGLANG_BUILD_RUST_EXTS")
        os.environ["SGLANG_BUILD_RUST_EXTS"] = "none"
        try:
            yield
        finally:
            if old_value is None:
                os.environ.pop("SGLANG_BUILD_RUST_EXTS", None)
            else:
                os.environ["SGLANG_BUILD_RUST_EXTS"] = old_value


def _normalize_fingerprint_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _normalize_fingerprint_value(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_fingerprint_value(item) for item in value]
    if isinstance(value, set):
        return sorted(_normalize_fingerprint_value(item) for item in value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def _fingerprint_payload(
    packages: List[str],
    conf: dict,
    variables: dict,
    architectures: Optional[List[str]],
    *,
    model_name: Optional[str] = None,
    model_engine: Optional[str] = None,
    python_version: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "environment_format_version": 4,
        "model_name": model_name,
        "model_engine": model_engine.lower() if model_engine else None,
        "python_version": python_version,
        "packages": sorted(packages),
        "conf": _normalize_fingerprint_value(conf),
        "variables": _normalize_fingerprint_value(variables),
        "architectures": sorted(architectures or []),
    }


def _make_fingerprint(
    packages: List[str],
    conf: dict,
    variables: dict,
    architectures: Optional[List[str]],
    *,
    model_name: Optional[str] = None,
    model_engine: Optional[str] = None,
    python_version: Optional[str] = None,
) -> str:
    """Return a stable SHA256 fingerprint of all environment setup inputs.

    Includes the environment identity, canonical package list, install
    configuration, template variables, and target architectures so a change
    to any of them produces a different fingerprint and triggers a re-setup.
    """
    payload = _fingerprint_payload(
        packages,
        conf,
        variables,
        architectures,
        model_name=model_name,
        model_engine=model_engine,
        python_version=python_version,
    )
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _model_virtual_env_path(model_name: str, engine_name: str) -> str:
    python_version = ".".join(map(str, sys.version_info[:3]))
    return os.path.join(
        XINFERENCE_VIRTUAL_ENV_DIR, "v4", model_name, engine_name, python_version
    )


def _read_venv_setup_marker(venv_path: str) -> Optional[Dict[str, Any]]:
    marker_path = os.path.join(venv_path, ".xinference_setup_done")
    try:
        with open(marker_path, encoding="utf-8") as marker_file:
            marker = json.load(marker_file)
    except (OSError, ValueError, TypeError):
        return None
    return marker if isinstance(marker, dict) else None


def _should_skip_venv_setup(
    venv_path: str,
    packages: List[str],
    conf: dict,
    variables: dict,
    architectures: Optional[List[str]] = None,
    *,
    model_name: Optional[str] = None,
    model_engine: Optional[str] = None,
    python_version: Optional[str] = None,
) -> bool:
    """Return True if the venv was already set up with the given inputs.

    The JSON marker is authoritative so a restarted Worker can safely reuse a
    fully prepared environment. The process-local map is only a fast cache.
    """
    fp = _make_fingerprint(
        packages,
        conf,
        variables,
        architectures,
        model_name=model_name,
        model_engine=model_engine,
        python_version=python_version,
    )
    marker = _read_venv_setup_marker(venv_path)
    if marker is None or marker.get("fingerprint") != fp:
        return False
    _venv_setup_done[venv_path] = fp
    return True


def _mark_venv_setup_done(
    venv_path: str,
    packages: List[str],
    conf: dict,
    variables: dict,
    architectures: Optional[List[str]] = None,
    *,
    model_name: Optional[str] = None,
    model_engine: Optional[str] = None,
    python_version: Optional[str] = None,
) -> None:
    """Record that *venv_path* has been set up with the given inputs."""
    fp = _make_fingerprint(
        packages,
        conf,
        variables,
        architectures,
        model_name=model_name,
        model_engine=model_engine,
        python_version=python_version,
    )
    _venv_setup_done[venv_path] = fp
    marker_path = os.path.join(venv_path, ".xinference_setup_done")
    marker_tmp_path = f"{marker_path}.{os.getpid()}.{threading.get_ident()}.tmp"
    marker = {
        "schema_version": 1,
        "fingerprint": fp,
        "model_name": model_name,
        "model_engine": model_engine.lower() if model_engine else None,
        "python_version": python_version,
        "setup_inputs": _fingerprint_payload(
            packages,
            conf,
            variables,
            architectures,
            model_name=model_name,
            model_engine=model_engine,
            python_version=python_version,
        ),
        "updated_at": int(time.time()),
    }
    try:
        with open(marker_tmp_path, "w", encoding="utf-8") as marker_file:
            json.dump(marker, marker_file, sort_keys=True, ensure_ascii=False)
        os.replace(marker_tmp_path, marker_path)
    except OSError:
        logger.debug(
            "Failed to write .xinference_setup_done marker to %s",
            venv_path,
            exc_info=True,
        )
        try:
            os.unlink(marker_tmp_path)
        except OSError:
            pass


@dataclass
class VirtualEnvUsage:
    env_path: str
    fingerprint: str
    active_model_uids: Set[str] = field(default_factory=set)
    preparing_model_uids: Set[str] = field(default_factory=set)


# Per-venv process-local locks so the check-and-setup sequence in
# _exclusive_venv_path_lock is atomic on every platform.  The Unix
# fcntl file lock serializes across processes; the threading lock
# handles the in-process case on Windows (where fcntl is unavailable)
# and provides a fast uncontended path on Unix as well.
_venv_locks: Dict[str, threading.Lock] = {}
_venv_locks_lock = threading.Lock()
_SUPERVISOR_INIT_TIMEOUT = 60
_JUNCTION_TAG = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def _wait_for_metrics_export_server(
    metrics_thread: threading.Thread,
    address_queue: queue.Queue,
    startup_timeout: float = 10.0,
) -> Tuple[str, int]:
    deadline = time.monotonic() + startup_timeout
    while True:
        try:
            return address_queue.get(timeout=0.1)[:2]
        except queue.Empty:
            if not metrics_thread.is_alive():
                raise RuntimeError("Metrics server thread exited before startup.")
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for metrics server startup.")


# Dependency preparation can occupy every thread in the default executor.
_dependency_cancel_executor = ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="xinference-dependency-cancel"
)


async def _cancel_dependency_install(virtual_env_manager: "VirtualEnvManager") -> None:
    await asyncio.get_running_loop().run_in_executor(
        _dependency_cancel_executor, virtual_env_manager.cancel_install
    )


class ProcessGroupUVVirtualEnvManager(UVVirtualEnvManager):
    """Run xoscar-tracked dependency commands in separate POSIX sessions."""

    @contextmanager
    def _tracked_install_process(self, cmd, **kwargs):
        with super()._tracked_install_process(
            cmd, start_new_session=True, **kwargs
        ) as process:
            yield process

    def cancel_install(self):
        # Keep xoscar's cancellation flag and process lookup atomic.
        with self._install_lock:
            self._install_cancelled = True
            if self._install_process is not None:
                try:
                    os.killpg(self._install_process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


async def _wait_for_launch_cleanup(cleanup: asyncio.Future) -> None:
    # Repeated RPC cancellations must not release the launch guard while a
    # background thread is still modifying the environment.
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            continue
    cleanup.result()


@contextmanager
def _exclusive_venv_path_lock(
    env_path: str, cancel_event: Optional[threading.Event] = None
):
    """
    Serialize ``uv venv`` creation and subsequent .pth injection for the same
    logical virtualenv path. Avoids TOCTOU races when multiple model replicas
    call ``create_env`` concurrently (see Xinference virtualenv v4 layout).

    Ensures the lock file's parent directory exists before ``os.open`` so cold
    starts work after the entire venv tree was removed.

    Uses a sibling lock file ``{realpath(env_path)}.xinference-venv.lock``
    for cross-process serialization on Unix, plus a process-local per-venv
    ``threading.Lock`` that works on every platform (including Windows where
    ``fcntl`` is unavailable).
    """
    real = os.path.realpath(os.path.normpath(env_path))
    with _venv_locks_lock:
        if real not in _venv_locks:
            _venv_locks[real] = threading.Lock()
        venv_lock = _venv_locks[real]

    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(
                "Launch cancelled while waiting for the virtual environment"
            )

    with ExitStack() as stack:
        if cancel_event is None:
            stack.enter_context(venv_lock)
        else:
            while not venv_lock.acquire(timeout=0.1):
                check_cancelled()
            stack.callback(venv_lock.release)
            check_cancelled()
        if sys.platform == "win32":
            yield
            return

        import fcntl

        lock_path = f"{real}.xinference-venv.lock"
        lock_dir = os.path.dirname(lock_path)
        if lock_dir:
            os.makedirs(lock_dir, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            if cancel_event is None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                while True:
                    check_cancelled()
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        cancel_event.wait(0.1)
                check_cancelled()
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


# Strip test-injected envs from cached launch_args before recover.
# All test-specific env vars MUST use the XINFERENCE_TEST_ prefix so they can be
# stripped here and not persist across recover / worker restart cycles.
_TEST_ENV_RE = re.compile(r"^XINFERENCE_TEST_")

# Max retries for persisting cleaned launch_args to disk.
_PERSIST_RETRY_MAX = 3

# VRAM reclaim timeout (seconds) for orphan cleanup waits.
_VRAM_RECLAIM_TIMEOUT = 30
# VRAM free ratio threshold — ratio >= this means "released".
_VRAM_READY_RATIO = 0.90
_SCALE_IN_POOL_TIMEOUT = 10.0
_SCALE_IN_RENEW_INTERVAL = 45.0
# nvmlInit timeout (seconds) — bounds a stuck GPU driver so worker startup
# and pre-launch VRAM checks cannot hang indefinitely.
_NVML_INIT_TIMEOUT = 10


def _inject_auto_yarn_env(
    model: Any,
    envs: Optional[Dict[str, str]],
    launch_args: Dict[str, Any],
) -> Optional[Dict[str, str]]:
    """Persist the factory's checkpoint-aware decision for recovery and reload."""
    context_env = getattr(model, "_auto_yarn_env", None)
    if context_env:
        envs = dict(envs or {})
        envs.setdefault(context_env, "1")
        launch_args["envs"] = envs
    return envs


def _apply_model_environment_defaults(
    model: Any, model_path: Optional[str], env: Dict[str, str]
) -> None:
    from ..model.llm.llm_family import MLXLLMSpecV2

    family = model.model_family
    spec = family.model_specs[0]
    if (
        isinstance(spec, MLXLLMSpecV2)
        and family.is_builtin
        and not model_path
        and not spec.model_uri
    ):
        for name, value in (spec.environment_variables or {}).items():
            env.setdefault(name, os.environ.get(name, value))


def _resolve_default_embedding_rerank_engine(
    model_type: str,
    model_name: str,
    model_format: Optional[str],
    quantization: Optional[str],
    download_hub: Optional[str],
    model_path: Optional[str],
) -> str:
    """Pick the default engine for an embedding or rerank launch.

    Both hub resolution and spec matching may probe the Hugging Face endpoint,
    so callers on the event loop must run this in a worker thread.
    """
    resolved_hub = cast(
        Optional[Literal["huggingface", "modelscope", "openmind_hub", "csghub"]],
        resolve_model_download_hub(download_hub, model_path),
    )
    if model_type.lower() == "embedding":
        from ..model.embedding.embed_family import (
            get_default_embedding_engine,
            match_embedding,
        )

        embedding_spec = match_embedding(
            model_name, model_format, quantization, resolved_hub
        ).model_specs[0]
        return get_default_embedding_engine(model_name, embedding_spec.model_format)

    from ..model.rerank.rerank_family import get_default_rerank_engine, match_rerank

    rerank_spec = match_rerank(
        model_name, model_format, quantization, resolved_hub
    ).model_specs[0]
    return get_default_rerank_engine(rerank_spec.model_format)


def _inject_jina_v3_allocator_env(
    model_type: Optional[str],
    model_name: Optional[str],
    envs: Optional[Dict[str, str]],
    launch_args: Dict[str, Any],
) -> Optional[Dict[str, str]]:
    """Add the Jina v3 allocator default and persist it for recovery.

    The launch arguments are captured with ``locals()`` before this helper is
    called.  Updating ``envs`` alone would therefore affect the current launch
    but not the cached arguments used by worker restart recovery. Allocator
    settings inherited from the worker process count as explicit user
    configuration because xoscar applies ``envs`` on top of ``os.environ``.
    """
    if (
        not isinstance(model_type, str)
        or not isinstance(model_name, str)
        or model_type.lower() != "embedding"
        or model_name.lower() != "jina-embeddings-v3"
    ):
        return envs

    updated_envs = dict(envs or {})
    allocator_env_keys = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    if not any(key in updated_envs or key in os.environ for key in allocator_env_keys):
        updated_envs["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # ``launch_args`` is the recovery snapshot, so update it explicitly.
    launch_args["envs"] = updated_envs
    return updated_envs


def _strip_test_envs(launch_args: dict) -> Tuple[dict, Set[str]]:
    """Strip XINFERENCE_TEST_* envs from launch_args.

    Returns (cleaned_launch_args, stripped_keys). The cleaned dict is a
    shallow copy of the top level with an independent copy of envs, so
    mutating the result never affects the original. stripped_keys lets
    callers determine whether anything was actually removed.

    Exception-safe: any error returns (shallow copy of input, empty set)
    so the recover path is never blocked.
    """
    try:
        launch_args = dict(launch_args)
        original_envs = launch_args.get("envs")

        if not original_envs:
            return launch_args, set()

        if not isinstance(original_envs, dict):
            _uid = launch_args.get("model_uid", "<unknown>")
            logger.error(
                "launch_args['envs'] is %s (not dict) for model_uid=%s, "
                "launch_args_keys=%s, skip strip",
                type(original_envs).__name__,
                _uid,
                sorted(launch_args.keys()),
            )
            return launch_args, set()

        cleaned = {k: v for k, v in original_envs.items() if not _TEST_ENV_RE.match(k)}
        stripped = set(original_envs.keys()) - set(cleaned.keys())

        if cleaned:
            launch_args["envs"] = cleaned
        else:
            launch_args.pop("envs")

        return launch_args, stripped
    except Exception as e:
        logger.error("_strip_test_envs unexpected error: %s", e, exc_info=True)
        return dict(launch_args), set()


def _normalize_recovered_placement(launch_args: Dict[str, Any]) -> None:
    if is_cpu_only_model(
        launch_args.get("model_type"), launch_args.get("model_name", "")
    ):
        # Older launches could record otherwise unused GPU reservations.
        launch_args.update(n_gpu=None, gpu_idx=None)


def _query_gpu_occupying_pids(device_indices: list) -> Tuple[set, bool]:
    """List PIDs currently occupying GPU memory via pynvml.

    Returns ``(pids, complete)``. ``complete`` is False if pynvml is
    unavailable or the process query of any device failed, in which case
    ``pids`` may miss processes.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:
        return set(), False
    pids: set = set()
    complete = True
    try:
        for idx in device_indices:
            try:
                h = nvml_device_handle(int(idx))
                for pro in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                    if pro.pid:
                        pids.add(pro.pid)
            except Exception:
                complete = False
                continue
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return pids, complete


def _snapshot_gpu_occupying_pids(device_indices: list) -> set:
    """List PIDs currently occupying GPU memory via pynvml.

    Returns set of int. Gracefully degrades to empty set if pynvml is
    unavailable.
    """
    return _query_gpu_occupying_pids(device_indices)[0]


def _snapshot_gpu_free_ratio(device_indices: list) -> float:
    """Return the minimum free VRAM ratio across specified GPUs.

    Returns 0.0~1.0, or -1 if pynvml is unavailable.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:
        return -1
    min_ratio = float("inf")
    try:
        for idx in device_indices:
            try:
                h = nvml_device_handle(int(idx))
                info = pynvml.nvmlDeviceGetMemoryInfo(h)
                ratio = info.free / info.total
                if ratio < min_ratio:
                    min_ratio = ratio
            except Exception:
                continue
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return min_ratio if min_ratio != float("inf") else -1


def _parse_gpu_indices(gpu_idx) -> list:
    """Parse gpu_idx parameter into a list of GPU indices."""
    if gpu_idx is None:
        return []
    if isinstance(gpu_idx, int):
        return [gpu_idx]
    if isinstance(gpu_idx, list):
        return [int(x) for x in gpu_idx]
    if isinstance(gpu_idx, str):
        return [int(x.strip()) for x in gpu_idx.split(",") if x.strip()]
    return []


async def _wait_pids_dead(pids: set, timeout: float = 5.0):
    """Wait until all given PIDs have exited or timeout expires."""
    import psutil

    deadline = time.monotonic() + timeout
    remaining = set(pids)
    while remaining and time.monotonic() < deadline:
        still_alive = set()
        for pid in remaining:
            try:
                p = psutil.Process(pid)
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    still_alive.add(pid)
            except Exception:
                pass
        remaining = still_alive
        if remaining:
            await asyncio.sleep(0.2)


def _filter_alive_pids(pids: set) -> set:
    """Return the subset of ``pids`` that are still running (zombies excluded)."""
    import psutil

    alive = set()
    for pid in pids:
        try:
            p = psutil.Process(pid)
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                alive.add(pid)
        except Exception:
            pass
    return alive


def _descendant_pids(pids: set) -> set:
    """Return the PIDs of all live descendants of ``pids``."""
    import psutil

    descendants: set = set()
    for pid in pids:
        try:
            descendants.update(
                child.pid for child in psutil.Process(pid).children(recursive=True)
            )
        except Exception:
            continue
    return descendants


def _snapshot_replica_gpu_children(pids: set, device_indices: list) -> set:
    """Return the descendants of ``pids`` that occupy the given GPUs.

    Must be called before the replica is torn down: a native child such as a
    spawn-created EngineCore can outlive its parent, and once reparented it
    can no longer be attributed to the model.

    Every descendant is returned if the process list is not reliable for the
    replica, since any of them may be the one holding VRAM: the process query
    of a target GPU failed, or NVML attributes no process on these GPUs to
    the replica at all (no PID visibility, e.g. inside a container).
    """
    descendants = _descendant_pids(pids)
    if not descendants:
        return set()
    gpu_pids, complete = _query_gpu_occupying_pids(device_indices)
    if not complete or not gpu_pids & (descendants | set(pids)):
        return descendants
    return descendants & gpu_pids


def _gpu_left_to(processes: list, known: set, free: int, total: int) -> bool:
    """Return True if a busy GPU is used by the ``known`` processes alone.

    Its process list has to name them and nobody else, and the VRAM they
    report has to cover the gap to the ready ratio. An empty list (no PID
    visibility, e.g. inside a container), a usage that NVML does not report
    and VRAM that nobody accounts for all settle nothing.
    """
    if not processes or not {pro.pid for pro in processes} <= known:
        return False
    attributed = 0
    for pro in processes:
        used = getattr(pro, "usedGpuMemory", None)
        if not isinstance(used, int) or used < 0:
            return False
        attributed += used
    return (free + attributed) / total >= _VRAM_READY_RATIO


def _poll_gpus_for_recover(
    device_indices: list, pids: set
) -> Tuple[Optional[bool], float]:
    """Check whether the given GPUs are ready for a recovered replica.

    Returns ``(ready, min_free_ratio)``. ``ready`` is None if NVML itself is
    unavailable, so there is nothing to poll. ``min_free_ratio`` covers the
    GPUs whose memory could be read and is -1 if none could.

    Each GPU is judged on its own and has to give a memory reading. It is
    ready once it is back at the ready ratio, or once what remains on it
    belongs to this process, ``pids`` and their descendants, see
    ``_gpu_left_to``. A failed query on any GPU means not ready.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:
        return None, -1
    ready = True
    min_ratio = float("inf")
    known: Optional[set] = None
    try:
        for idx in device_indices:
            try:
                h = nvml_device_handle(int(idx))
                info = pynvml.nvmlDeviceGetMemoryInfo(h)
                ratio = info.free / info.total
            except Exception:
                ready = False
                continue
            min_ratio = min(min_ratio, ratio)
            if ratio >= _VRAM_READY_RATIO or not ready:
                continue
            try:
                processes = list(pynvml.nvmlDeviceGetComputeRunningProcesses(h))
            except Exception:
                ready = False
                continue
            if known is None:
                known = {os.getpid()} | set(pids) | _descendant_pids(pids)
            ready = _gpu_left_to(processes, known, info.free, info.total)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return ready, (min_ratio if min_ratio != float("inf") else -1)


async def _wait_vram_reclaim_after_terminate(
    device_indices: list,
    holder_pids: set,
    model_uid: str = "",
    timeout: float = _VRAM_RECLAIM_TIMEOUT,
    interval: float = 1.0,
) -> bool:
    """Wait for the VRAM of a terminated replica to be reclaimed.

    The device-wide free ratio cannot tell VRAM still held by the terminated
    replica apart from VRAM used by other models or applications on the same
    GPU. Waiting for the ratio alone therefore always runs into ``timeout``
    on a shared GPU. Only wait while one of ``holder_pids`` (the processes of
    the terminated replica, its GPU-owning children and the orphans killed
    for it) is still alive and may release more VRAM.

    Returns False only if a holder is still alive when ``timeout`` expires.
    """
    holder_pids = _filter_alive_pids(holder_pids)
    deadline = time.monotonic() + timeout
    while holder_pids:
        free_ratio = _snapshot_gpu_free_ratio(device_indices)
        if free_ratio < 0:
            return True
        if free_ratio >= _VRAM_READY_RATIO:
            logger.info(
                "VRAM reclaimed after orphan cleanup for %s, free_ratio=%.2f",
                model_uid,
                free_ratio,
            )
            return True
        if time.monotonic() >= deadline:
            logger.warning(
                "VRAM still not freed after orphan cleanup + %ds for %s "
                "(free_ratio=%.2f, alive pids=%s)",
                timeout,
                model_uid,
                free_ratio,
                sorted(holder_pids),
            )
            return False
        await asyncio.sleep(interval)
        holder_pids = _filter_alive_pids(holder_pids)
    logger.debug(
        "No process of %s is left on GPUs %s; the remaining VRAM usage "
        "belongs to other processes",
        model_uid,
        device_indices,
    )
    return True


def _scale_in_children(process) -> List[Any]:
    """Capture PID and creation time while the engine still has its parent."""
    import psutil

    if process.returncode is not None or process.pid is None:
        raise DrainReplicaChanged()
    try:
        return psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess as exc:
        raise DrainReplicaChanged() from exc


def _stop_reload_children(processes: List[Any], *, wait_for_exit: bool = True) -> bool:
    """Reap retained process identities after force-removing their actor pool."""
    import psutil

    unconfirmed = False

    def live(process: Any) -> bool:
        nonlocal unconfirmed
        try:
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
        except psutil.AccessDenied:
            # A failed lookup cannot establish process exit for GPU reuse.
            unconfirmed = True
            return False

    def wait(processes: List[Any], timeout: float) -> List[Any]:
        if not wait_for_exit:
            # A deferred retry already spent the grace period on the first
            # attempt. Check again on the next tick without holding up drain.
            return [process for process in processes if live(process)]
        deadline = time.monotonic() + timeout
        while processes and time.monotonic() < deadline:
            processes = [process for process in processes if live(process)]
            if processes:
                time.sleep(0.05)
        return processes

    owned = {process.pid: process for process in processes if live(process)}
    for process in list(owned.values()):
        try:
            # A loading engine may have spawned more ranks since capture.
            owned.update(
                (child.pid, child) for child in process.children(recursive=True)
            )
        except psutil.AccessDenied:
            unconfirmed = True
        except psutil.NoSuchProcess:
            continue
    for process in owned.values():
        try:
            process.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    alive = wait(list(owned.values()), 3)
    for process in alive:
        try:
            # psutil retains creation time and checks PID reuse before kill.
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    alive = wait(alive, 5)
    if alive:
        logger.warning("Engine children did not exit: %s", [p.pid for p in alive])
        # Remember late descendants even if their original parent has exited.
        processes.extend(p for p in alive if p not in processes)
    return not alive and not unconfirmed


def _process_or_ancestor_has_uid(proc: Any, uid_lower: str) -> bool:
    """Return True if proc or any of its ancestors has uid_lower in cmdline."""
    current = proc
    while current is not None:
        try:
            cmd = " ".join(current.cmdline()).lower()
            if uid_lower in cmd:
                return True
            current = current.parent()
        except Exception:
            return False
    return False


async def _kill_orphan_gpu_pids(
    device_indices: list,
    pre_pids: set,
    model_uid: str = "",
    grace: float = 2.0,
):
    """Snapshot current GPU PIDs, kill orphans not in pre_pids.

    An orphan is a PID present on the GPU that was not in pre_pids (the set
    of PIDs known to belong to other models or the worker itself).

    Requires model_uid in the process cmdline (or in an ancestor's cmdline)
    to avoid killing unrelated processes on shared GPUs.
    """
    post_pids = _snapshot_gpu_occupying_pids(device_indices)
    orphan_pids = [pid for pid in post_pids if pid not in pre_pids]
    if not orphan_pids:
        return []

    import psutil

    killed = []
    uid_lower = model_uid.lower() if model_uid else ""
    for pid in orphan_pids:
        try:
            p = psutil.Process(pid)
            if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:
                continue
            cmd = " ".join(p.cmdline()).lower()
            if uid_lower:
                if uid_lower not in cmd and not _process_or_ancestor_has_uid(
                    p, uid_lower
                ):
                    continue
            if not any(k in cmd for k in ("vllm", "enginecore", "python")):
                continue
            p.kill()
            killed.append(pid)
        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            ProcessLookupError,
            PermissionError,
        ):
            continue
        except Exception:
            pass
    if killed:
        await asyncio.sleep(grace)
    return killed


def _nvml_init_with_timeout(timeout: int = _NVML_INIT_TIMEOUT) -> bool:
    """Initialize pynvml with a timeout guard.

    nvmlInit is a blocking C call that asyncio.wait_for cannot cancel. On
    Unix we use SIGALRM to bound it so a stuck GPU driver cannot hang worker
    startup. On Windows SIGALRM is unavailable; we call nvmlInit directly
    (Windows rarely runs vLLM, and the no-lock degradation is acceptable).
    signal.signal also requires the main thread; in background-thread
    contexts (some test setups, customized deployments) we fall back to a
    direct nvmlInit rather than raising ValueError.

    Returns True on success, False on failure or timeout (caller degrades
    gracefully). The original SIGALRM handler is always restored.
    """
    import threading

    if (
        sys.platform == "win32"
        or threading.current_thread() is not threading.main_thread()
    ):
        try:
            import pynvml

            pynvml.nvmlInit()
            return True
        except Exception:
            return False

    import pynvml

    def _alarm_handler(signum, frame):
        raise TimeoutError("nvmlInit timed out")

    _old_handler = signal.getsignal(signal.SIGALRM)
    try:
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(timeout)
        try:
            pynvml.nvmlInit()
            return True
        except Exception:
            return False
        finally:
            signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, _old_handler)


async def _kill_gpu_orphans_by_ppid(
    device_indices: list,
    model_uid: str = "",
    protected_pids: Optional[Set[int]] = None,
) -> List[int]:
    """Reap GPU orphans adopted by init or this Worker's service host.

    Used at worker startup (H1) and pre-launch VRAM recheck (H2). Unlike
    _kill_orphan_gpu_pids (which uses post - pre diff and would mis-kill
    other workers' vLLM processes on shared GPUs), this only targets true
    orphans reparented to init or the service host, excluding retained pools.

    A process is killed only if ALL hold:
      1. occupies GPU memory on one of device_indices (per NVML)
      2. parent is init or the host, and PID is not a retained model pool
      3. cmdline contains vllm / enginecore / start_sub_pool
         (prevents PID-reuse misidentification of unrelated processes)

    cmdline is re-checked immediately before SIGKILL to defend against PID
    reuse between the snapshot and the kill. SIGTERM is sent first, then
    after a 1s grace, SIGKILL is applied to survivors. psutil.Process
    objects are retained across the grace sleep so is_running() detects
    PID reuse via create_time comparison rather than re-resolving the PID.
    """
    import psutil

    from ..deploy.worker_host import HOST_PID

    orphan_parents = {1}
    host_pid = os.environ.get(HOST_PID)
    if host_pid:
        orphan_parents.add(int(host_pid))

    occupying_pids = _snapshot_gpu_occupying_pids(device_indices)
    orphan_processes: List["psutil.Process"] = []
    for pid in occupying_pids:
        if pid == os.getpid() or pid in (protected_pids or ()):
            continue
        try:
            p = psutil.Process(pid)
            if p.ppid() not in orphan_parents:
                continue
            cmd = " ".join(p.cmdline()).lower()
            if not any(k in cmd for k in ("vllm", "enginecore", "start_sub_pool")):
                continue
            orphan_processes.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not orphan_processes:
        return []

    logger.warning(
        "Found %d vLLM orphan(s) on GPUs %s: %s",
        len(orphan_processes),
        device_indices,
        sorted(p.pid for p in orphan_processes),
    )

    for p in orphan_processes:
        try:
            p.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    await asyncio.sleep(1.0)

    killed: List[int] = []
    for p in orphan_processes:
        try:
            if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:
                continue
            cmd = " ".join(p.cmdline()).lower()
            if not any(k in cmd for k in ("vllm", "enginecore", "start_sub_pool")):
                continue
            # Use psutil.kill() rather than os.kill(pid, signal.SIGKILL):
            # signal.SIGKILL is undefined on Windows, and psutil's kill() is
            # cross-platform (TerminateProcess on Windows).
            p.kill()
            killed.append(p.pid)
            logger.warning("SIGKILL orphan pid %s on GPUs %s", p.pid, device_indices)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        except Exception:
            logger.debug("Kill pid %s failed", p.pid, exc_info=True)
    return killed


@dataclass
class ModelStatus:
    last_error: str = ""
    model_state: str = ""
    drain_instance: str = ""
    registration_id: str = field(
        default_factory=lambda: uuid.uuid4().hex, init=False, compare=False
    )
    cancelled_scale_in_token: str = ""
    scale_in_owner: Optional[ControllerSession] = None
    scale_in_ticket: Optional[Tuple[str, int]] = None
    settled_scale_in_ticket: Optional[Tuple[str, int]] = None
    inference_capabilities: Optional[frozenset[InferenceFeature]] = None
    capability_revision: int = 0
    capability_refresh_pending: bool = False


@dataclass
class _ScaleInDrain:
    # Process handles belong to the Worker and must not travel in ModelStatus.
    pools: Dict[str, Any]
    children: List[Any] = field(default_factory=list)
    handoff: Optional[Tuple[Any, str]] = None
    renewal: Optional[asyncio.Task] = None

    def can_rollback(self, pool) -> bool:
        """A live actor alone cannot vouch for the captured ranks."""
        import psutil

        if any(p.returncode is not None for p in self.pools.values()):
            return False
        if any(pool.sub_processes.get(addr) is not p for addr, p in self.pools.items()):
            # Losing a handle proves neither liveness nor exit.
            raise ControlSessionRejected("scale_in_unconfirmed")
        try:
            return all(
                child.is_running() and child.status() != psutil.STATUS_ZOMBIE
                for child in self.children
            )
        except psutil.NoSuchProcess:
            return False
        except psutil.AccessDenied as exc:
            raise ControlSessionRejected("scale_in_unconfirmed") from exc

    async def release_lease(self) -> None:
        if self.handoff is not None:
            cache, lease = self.handoff
            try:
                await xo.wait_for(cache.release_scale_in(lease), 5)
            except Exception:
                logger.warning("Failed to release scale-in lease", exc_info=True)


async def _renew_scale_in_lease(cache, lease: str) -> None:
    task = asyncio.current_task()
    while True:
        # On Python 3.11, asyncio.wait_for inside xo.wait_for can lose a
        # cancellation when the RPC completes in the same event loop turn.
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        await asyncio.sleep(_SCALE_IN_RENEW_INTERVAL)
        try:
            if not await xo.wait_for(cache.renew_scale_in(lease), 5):
                return
        except Exception:
            logger.warning(
                "Could not renew the replica KV handoff lease", exc_info=True
            )


@dataclass
class _ControlFaultModel:
    model_ref: Any
    launch_args: Dict[str, Any]
    recover_count: Optional[int]
    settled_owner: Optional[ControllerSession] = None


@dataclass
class DownloadInfo:
    cancel_event: threading.Event = field(default_factory=threading.Event)
    # downloader, reports progress and cancels the active file transfer
    downloader: Optional[CancellableDownloader] = None
    # Inputs needed to identify the exact Hub repository for safe cleanup.
    payload: Optional[Dict[str, Any]] = None


@dataclass
class LaunchInfo(DownloadInfo):
    # virtualenv manager
    virtual_env_manager: Optional["VirtualEnvManager"] = None
    # sub pools created for the model
    sub_pools: Optional[List[str]] = None


class _CacheDeletionRefused(ValueError):
    """A worker could not safely proceed with cache deletion."""


class WorkerActor(WorkerHandoffMixin, xo.StatelessActor):
    def __init__(
        self,
        supervisor_address: str,
        supervisor_endpoint: Optional[str],
        main_pool: MainActorPoolType,
        gpu_devices: List[int],
        metrics_exporter_host: Optional[str] = None,
        metrics_exporter_port: Optional[int] = None,
        standby: bool = False,
        relaunch_operation_id: Optional[str] = None,
        logging_conf: Optional[dict] = None,
        colocated_metrics: bool = False,
    ):
        super().__init__()
        self._lifecycle = WorkerLifecycle(active=not standby)
        self._control_fence: Optional[WorkerControlFence] = None
        self._initialize_handoff(standby)
        self._relaunch_operation_id = relaunch_operation_id
        self._worker_logging_conf = logging_conf
        self._recovery_address: Optional[str] = None
        # static attrs.
        self._total_gpu_devices = gpu_devices
        self._gpu_numa_nodes: Dict[int, int] = {}
        self._gpu_links: GpuLinks = {}
        self._supervisor_address = supervisor_address
        self._supervisor_endpoint = supervisor_endpoint
        self._colocated_metrics = colocated_metrics
        self._supervisor_ref: Optional[xo.ActorRefType] = None
        self._supervisor_ref_lock = threading.Lock()
        self._supervisor_ref_generation = 0
        self._supervisor_registration_timeout = 0.0
        self._supervisor_ref_address: Optional[str] = None
        self._supervisor_init_lock: Optional[asyncio.Lock] = None
        self._actor_loop: Optional[asyncio.AbstractEventLoop] = None
        self._main_pool = main_pool
        self._main_pool.recover_sub_pool = self._recover_sub_pool_event
        self._status_guard_ref: xo.ActorRefType[
            "StatusGuardActor"
        ] = None  # type: ignore
        self._event_collector_ref: xo.ActorRefType[  # type: ignore
            EventCollectorActor
        ] = None
        self._cache_tracker_ref: xo.ActorRefType[
            CacheTrackerActor
        ] = None  # type: ignore
        self._pending_cache_inventory_ref = None
        self._pending_control_faults: Dict[str, Dict[str, _ControlFaultModel]] = {}
        self._recovering_models_by_pool: Dict[str, Set[str]] = {}
        # An admitted drain owns its target's teardown instead of recovery.
        self._drained_model_terminations: Dict[str, Dict[str, str]] = {}
        self._scale_in_drains: Dict[str, _ScaleInDrain] = {}
        self._scale_in_releases = 0
        self._exited_scale_in_replicas: Dict[str, int] = {}
        self._retrying_control_faults = False
        self._control_fault_task: Optional[asyncio.Task] = None
        self._progress_tracker_ref: Optional[xo.ActorRefType] = None
        self._launch_progressors: Dict[str, "Progressor"] = {}
        # Tracks whether this worker has successfully called supervisor.add_worker().
        # _supervisor_ref being non-None no longer implies registered, because
        # heartbeat() uses add_worker=False and may populate the ref cache before
        # registration completes. This flag is the source of truth for registration
        # state, used by get_supervisor_ref to decide whether add_worker is needed.
        self._registered: bool = False
        # (supervisor ref generation, time.monotonic() of the last successful
        # Supervisor RPC, or of the first transport failure when there was none
        # on this generation). Keyed by generation so time spent failing
        # against an old ref never counts toward the current one.
        self._supervisor_last_contact: Optional[Tuple[int, float]] = None

        # Virtual environment management
        self._virtual_env_manager: XinferenceVirtualEnvManager = None  # type: ignore

        # internal states.
        # temporary placeholder during model launch process:
        self._model_uid_launching_guard: Dict[str, LaunchInfo] = {}
        # download-only operations never register a running model.
        self._cache_uid_to_download_info: Dict[str, DownloadInfo] = {}
        # Serialize repository cleanup with registration of new downloads.  An
        # already-running download is detected through the maps above/below;
        # a new one cannot enter those maps halfway through a deletion.
        self._download_artifact_cleanup_lock = asyncio.Lock()
        # Launch concurrency control
        self._launch_semaphore = asyncio.Semaphore(XINFERENCE_MAX_CONCURRENT_LAUNCHES)
        self._launch_active = 0
        self._launch_waiting = 0
        # attributes maintained after model launched:
        self._model_uid_to_model: Dict[str, xo.ActorRefType["ModelActor"]] = {}
        self._model_uid_to_model_spec: Dict[str, Dict[str, Any]] = {}
        self._model_uid_to_model_status: Dict[str, ModelStatus] = {}
        self._model_uid_to_status_token: Dict[str, str] = {}
        self._gpu_to_model_uids: Dict[int, Set[str]] = defaultdict(set)
        # Dict structure: gpu_index: {(replica_model_uid, model_type)}
        self._user_specified_gpu_to_model_uids: Dict[int, Set[Tuple[str, str]]] = (
            defaultdict(set)
        )
        self._allow_multi_replica_per_gpu = XINFERENCE_ALLOW_MULTI_REPLICA_PER_GPU
        self._exclusive_gpu_to_model_uid: Dict[int, str] = {}
        self._replica_memory_lock = asyncio.Lock()
        self._pending_replica_memory: Dict[str, Tuple[List[int], int]] = {}
        self._model_uid_to_addr: Dict[str, str] = {}
        self._scale_in_directories: Dict[str, tempfile.TemporaryDirectory] = {}
        self._model_uid_to_recover_count: Dict[str, Optional[int]] = {}
        # Weight owners survive model-pool removal and must never be included
        # in the engine rank/generation teardown set.
        self._weight_cache_owners: Dict[str, WeightCacheBinding] = {}
        self._model_uid_to_launch_args: Dict[str, Dict] = {}
        self._pending_recovery_launch_args: Dict[str, Dict] = {}
        self._recovering_gpu_placements: Dict[str, List[int]] = {}
        self._startup_recovery_lock = asyncio.Lock()
        # Replicas that startup recovery claimed, for as long as they run. True
        # once they have loaded.
        self._claimed_replicas: Dict[str, bool] = {}
        self._stop_rejected_lock = asyncio.Lock()
        self._stop_rejected_task: Optional[asyncio.Task] = None
        self._model_uid_to_pid: Dict[str, int] = {}
        # Per-replica sub-pool process PIDs (primary ModelActor pool + per-device
        # vLLM/SGLang rank pools). Used by report_status to attribute NVML GPU
        # memory back to the owning replica deterministically, without reading
        # any process environ.
        self._model_uid_to_subpool_pids: Dict[str, Set[int]] = {}
        # Sub-pool addresses are stable across process restarts and allow the
        # corresponding OS PID ownership snapshot to be refreshed dynamically.
        self._model_uid_to_subpool_addresses: Dict[str, Set[str]] = {}
        self._gpu_memory_collection_fail_count = 0

        self._metrics_exporter_config = (metrics_exporter_host, metrics_exporter_port)
        self._metrics_exporter_endpoint = None
        self._metrics_stop_event = threading.Event()
        self._metrics_started = False
        self._services_started = False

        # Initialize virtual environment manager
        self._virtual_env_manager = XinferenceVirtualEnvManager(self.address)
        self._virtual_env_usages: Dict[str, VirtualEnvUsage] = {}
        self._model_uid_to_virtual_env_path: Dict[str, str] = {}
        self._virtual_env_usage_lock = threading.Lock()

        self._lock = asyncio.Lock()
        self._persist_lock = asyncio.Lock()
        # Serializes MainActorPool.append_sub_pool calls. xoscar's
        # append_sub_pool has no internal lock; concurrent fork+exec under
        # XINFERENCE_MAX_CONCURRENT_LAUNCHES>1 can deadlock on fork+GIL and
        # block the event loop (which also disables the sub-pool creation
        # timeout below). The lock only covers append_sub_pool (milliseconds),
        # not download or model load, so launch throughput is unaffected.
        self._subpool_creation_lock = asyncio.Lock()
        self._persist_launch_args_dirty_uids: Set[str] = set()
        self._persist_retry_count: Dict[str, int] = {}

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        # Private helpers are internal Python calls, outside the public ActorRef
        # contract. This admission gate is not an in-process Python sandbox.
        if (
            not name.startswith("_")
            and name not in READ_ONLY_WORKER_RPCS
            and name not in MODEL_DIAGNOSTIC_RPCS
            and name not in {"install_controller_session", "controller_session_status"}
            and callable(value)
        ):
            return bind_worker_control_method(self, name, value)
        return value

    async def __on_receive__(self, message):
        method, call_method, args, kwargs = message
        if method in {"install_controller_session", "controller_session_status"}:
            return await super().__on_receive__(message)
        fence = getattr(self, "_control_fence", None)
        supplied = kwargs.get(CONTROL_CONTEXT_KEY) if kwargs else None
        if fence is None:
            if supplied is not None:
                raise ControlSessionRejected("authority_not_configured")
            return await super().__on_receive__(message)
        if call_method != 0:
            raise ControlSessionRejected("unsupported_batch")
        kwargs = dict(kwargs)
        kwargs.pop(CONTROL_CONTEXT_KEY, None)
        cleaned = (method, call_method, args, kwargs)
        if method in READ_ONLY_WORKER_RPCS or method in MODEL_DIAGNOSTIC_RPCS:
            return await super().__on_receive__(cleaned)
        if supplied is None:
            raise ControlSessionRejected("missing_context")
        try:
            command = ControlContext.from_dict(supplied)
        except (TypeError, ValueError):
            raise ControlSessionRejected("invalid_context") from None
        async with fence.command(command):
            if method in NATIVE_HANDOFF_RPCS:
                raise ControlSessionRejected("handoff_requires_session_transfer")
            from .control_invocation import ControlInvocation, invoke_control_hook

            parent = super()

            async def execute(args=args, kwargs=kwargs):
                if CONTROL_CONTEXT_KEY in kwargs:
                    raise ControlSessionRejected("caller_control_override")
                return await parent.__on_receive__((method, call_method, args, kwargs))

            return await invoke_control_hook(
                fence.authority,
                "around_control_call",
                ControlInvocation(self.address, method, command, args, kwargs),
                execute,
            )

    def controller_resource_state(self, model_uid, *, include_recovery: bool = False):
        """Current resource references, including unfinished allocation/cleanup."""
        status = self._model_uid_to_model_status.get(model_uid)
        tracked = any(
            model_uid in getattr(self, name, {})
            for name in (
                "_model_uid_to_model",
                "_model_uid_to_model_spec",
                "_model_uid_to_pid",
                "_model_uid_to_subpool_pids",
                "_model_uid_to_subpool_addresses",
                "_model_uid_to_addr",
                "_model_uid_launching_guard",
            )
        )
        tracked = tracked or any(
            model_uid in uids for uids in self._gpu_to_model_uids.values()
        )
        tracked = tracked or any(
            any(uid == model_uid for uid, _ in uids)
            for uids in self._user_specified_gpu_to_model_uids.values()
        )
        if include_recovery:
            # Registration can commit before a replacement has loaded its
            # recovery file. Neither that gap nor a queued recovery proves exit.
            tracked = (
                tracked
                or (self._control_fence is not None and not self._services_started)
                or self._is_model_recovering(model_uid)
                or model_uid in self._pending_recovery_launch_args
                or model_uid in self._drained_model_terminations
                or model_uid in getattr(self, "_scale_in_drains", ())
            )
        return {
            "version": 1,
            "incarnation": self._incarnation,
            "resource": model_uid,
            "present": model_uid in self._model_uid_to_model,
            "ready": bool(status and status.model_state == "ready"),
            "empty": not tracked,
            "pid": self._model_uid_to_pid.get(model_uid),
        }

    async def control_operation_receipt(self, operation_id):
        fence = self._control_fence
        provider = (
            getattr(fence.authority, "operation_receipt", None) if fence else None
        )
        if not callable(provider):
            raise ControlSessionRejected("operation_receipt_unavailable")
        if inspect.iscoroutinefunction(provider):
            return await asyncio.wait_for(provider(operation_id), 10)
        return await asyncio.wait_for(asyncio.to_thread(provider, operation_id), 10)

    async def install_controller_session(
        self, session, timeout=30, supervisor_address=None, custom_models=None
    ):
        """Drain management and settle previous KV handoffs before admission.

        The timeout bounds the management drain. KV settlement then uses its
        own RPC and process timeouts. On scale_in_pending, scale_in_unconfirmed
        or DrainReplicaChanged, the new session stays installed with ready=False
        for retry.

        Caller cancellation cannot roll back an installed term. This does not
        elect or activate a controller. Native Worker/model replacement needs
        separate session-transfer negotiation in authority-enabled mode.
        """
        from .lifecycle import finish_before_cancelling

        fence = getattr(self, "_control_fence", None)
        if fence is None:
            raise ControlSessionRejected("authority_not_configured")
        try:
            parsed = ControllerSession.from_dict(session)
        except (TypeError, ValueError):
            raise ControlSessionRejected("invalid_context") from None
        if supervisor_address is not None:
            if (
                not isinstance(supervisor_address, str)
                or not re.fullmatch(
                    r"[A-Za-z0-9_.:\[\]-]{1,500}:[0-9]{1,5}", supervisor_address
                )
                or not 1 <= int(supervisor_address.rsplit(":", 1)[1]) <= 65535
            ):
                raise ValueError("Expected a Supervisor actor host:port address")
        return await finish_before_cancelling(
            self._install_controller_session(
                parsed, timeout, supervisor_address, custom_models
            )
        )

    async def _install_controller_session(
        self, parsed, timeout, supervisor_address=None, custom_models=None
    ):
        fence = self._control_fence

        def retiring():
            return any(
                len(tokens) == 1 for tokens in self._drained_model_terminations.values()
            ) or any(
                self._scale_in_drains.keys() & active
                for active in self._recovering_models_by_pool.values()
            )

        # An admitted retirement can outlive its drain budget. Keep its
        # original cleanup owner and allow a fresh, fully validated install
        # even if the claim disappears just as the drain times out.
        was_retiring = retiring()
        try:
            result = await fence.install(
                parsed,
                timeout,
                before_ready=lambda: self._settle_previous_drains(parsed),
            )
        except asyncio.TimeoutError:
            if (
                fence.session == parsed
                and not fence.ready
                and (was_retiring or retiring() or self._scale_in_releases)
            ):
                raise ControlSessionRejected("scale_in_pending") from None
            raise
        if custom_models is not None:
            from .worker_handoff import CustomModelState

            try:
                # install() has validated this session. Do not yield between its
                # ready publication and synchronous catalog replacement.
                with fence.local_scope(ControlContext(parsed, uuid.uuid4().hex)):
                    fence.check_local()
                    with fence.lifecycle.sync_operation():
                        CustomModelState.restore(self, custom_models, replace=True)
            except BaseException:
                if fence.session == parsed:
                    fence.ready = False
                raise
        if supervisor_address is not None:
            await fence._validate(parsed, ("fencing", "reconciling", "active"))
            if fence.session != parsed or not fence.ready:
                raise ControlSessionRejected("stale_session")
            if self._supervisor_address != supervisor_address:
                self._supervisor_address = supervisor_address
                self._supervisor_endpoint = None
                self._clear_supervisor_refs()
                # A liveness-only handshake may still hold the previous lock
                # while waiting for a suspended controller's cancellation ACK.
                # New authority must not wait for that obsolete connection.
                self._supervisor_init_lock = asyncio.Lock()
                self._pending_cache_inventory_ref = None
        if (
            self._pending_recovery_launch_args
            or self._pending_cache_inventory_ref
            or self._pending_control_faults
        ):
            # Installing during fencing must still acknowledge the drain. A
            # retry of this same RPC after activation resumes pending recovery.
            try:
                async with fence.command(ControlContext(parsed, uuid.uuid4().hex)):
                    # An add_worker callback already holds the lookup lock
                    # needed by cold recovery. The next report retries it.
                    lock = getattr(self, "_supervisor_init_lock", None)
                    if lock is None or not lock.locked():
                        await self._retry_control_faults()
                    if self._pending_cache_inventory_ref is not None:
                        await self._record_model_versions_best_effort(
                            self._pending_cache_inventory_ref
                        )
                    await self._resume_pending_recovery(
                        ControlContext(parsed, uuid.uuid4().hex)
                    )
            except ControlSessionRejected:
                logger.info(
                    "Worker maintenance is waiting for an active control session"
                )
        return result

    async def _settle_scale_in_drain(
        self,
        uid: str,
        status: ModelStatus,
        *,
        fault: bool = False,
        release_claim: Optional[Dict[str, str]] = None,
    ) -> None:
        """Settle the same donor on explicit release, takeover or process loss."""
        model = self._model_uid_to_model.get(uid)
        ticket = status.scale_in_ticket
        drain = self._scale_in_drains.get(uid)
        if drain is None or ticket is None:
            raise DrainReplicaChanged()
        pools = drain.pools
        primary = self._model_uid_to_addr.get(uid, "")
        process = pools.get(primary)
        pending = self._pending_control_faults.get(primary, {}).get(uid)

        def check_registration():
            if release_claim is not None:
                claim = self._drained_model_terminations.get(uid)
                if (
                    status.model_state != "ready"
                    or (claim is not None and claim is not release_claim)
                    or self._is_model_recovering(uid)
                ):
                    raise ControlSessionRejected("scale_in_pending")
            if fault:
                self._control_fence.check_cleanup()
            if (
                self._model_uid_to_model_status.get(uid) is not status
                or self._model_uid_to_model.get(uid) is not model
                or self._scale_in_drains.get(uid) is not drain
                or status.scale_in_ticket != ticket
                or self._model_uid_to_addr.get(uid, "") != primary
                or self._pending_control_faults.get(primary, {}).get(uid) is not pending
                or any(
                    uid in active and not (fault and addr == primary)
                    for addr, active in self._recovering_models_by_pool.items()
                )
                or any(
                    uid in faults and (addr != primary or faults[uid] is not pending)
                    for addr, faults in self._pending_control_faults.items()
                )
                or (pending is not None and pending.model_ref is not model)
            ):
                raise DrainReplicaChanged()
            # The old monitor may have detached this exact pool and
            # lost authority at its next checkpoint. Deferred intent is
            # consumable only after the captured handle confirms exit.
            if fault and pending is None:
                raise DrainReplicaChanged()
            if pending is not None and (process is None or process.returncode is None):
                raise ControlSessionRejected("scale_in_unconfirmed")

        def can_rollback() -> bool:
            return status.model_state == "ready" and drain.can_rollback(self._main_pool)

        check_registration()
        # A delayed termination must be fenced before the actor can resume.
        # The ticket still identifies the donor for same-session exit retries.
        if release_claim is not None and status.drain_instance:
            status.cancelled_scale_in_token = status.drain_instance
            status.drain_instance = ""
        rollback = can_rollback()
        try:
            if rollback:
                if model is None or not await xo.wait_for(
                    model.settle_scale_in_drain(ticket), 130
                ):
                    raise DrainReplicaChanged()
                # Export can take minutes. Never reopen the actor on the
                # strength of the process check made before that wait.
                check_registration()
                rollback = can_rollback()
                if rollback and not await xo.wait_for(
                    model.resume_scale_in_drain(ticket), 5
                ):
                    raise DrainReplicaChanged()
        except (DrainReplicaChanged, ControlSessionRejected):
            # A refusal invalidates this attempt. A retry can prove exit
            # independently from the captured handles.
            raise
        except Exception as exc:
            # A closed actor connection can precede process reaping.
            # Neither a timeout nor an absent pool is exit evidence.
            check_registration()
            if process is None or (
                release_claim is not None and process.returncode is None
            ):
                raise
            if process.returncode is None:
                raise ControlSessionRejected("scale_in_unconfirmed") from exc
        check_registration()
        # A stopped actor cannot acknowledge rollback. A rank may also
        # have exited while the actor was waiting for export to finish.
        if not rollback or not can_rollback():
            if process is None:
                raise ControlSessionRejected("scale_in_unconfirmed")
            addresses = {
                primary,
                *self._model_uid_to_subpool_addresses.get(uid, ()),
            }
            # Rank recovery can forget an address. Still require exit of every
            # captured handle and reject additions that the ticket never owned.
            if not addresses.issubset(pools):
                raise DrainReplicaChanged()
            # Only one release may retire the group and release its lease.
            if release_claim is not None:
                self._drained_model_terminations[uid] = release_claim
            await self._remove_scale_in_pools(uid, pools, wait=False)
            check_registration()
            if drain.children and not await asyncio.to_thread(
                _stop_reload_children, drain.children
            ):
                raise ControlSessionRejected("scale_in_pending")
            check_registration()
            shard = self._model_uid_to_launch_args[uid].get("shard", 0)
            owner = weight_owners(self).get(uid)
            if owner is not None:
                await stop_owner(self, uid, owner)
                check_registration()
            self._release_virtual_env_usage(uid)
            handoff_dir = self._scale_in_directories.pop(uid, None)
            if handoff_dir is not None:
                with suppress(OSError):
                    handoff_dir.cleanup()
            self._discard_model_registration(
                uid, pre_ready=not fault and release_claim is None
            )
            self._model_uid_to_model_status.pop(uid, None)
            if fault and pending is not None:
                # The ranks are gone, but the same session still owes a
                # relaunch. Keep its launch snapshot across authority checks.
                pending.settled_owner = status.scale_in_owner
            elif pending is not None:
                faults = self._pending_control_faults[primary]
                del faults[uid]
                if not faults:
                    del self._pending_control_faults[primary]
            self._exited_scale_in_replicas[uid] = shard
            # As on live rollback, detach before the cache RPC so a cancelled
            # reply cannot let a retry release the same lease a second time.
            if drain.handoff is not None:
                await finish_before_cancelling(drain.release_lease())
            return
        await self._finish_scale_in_reservation(uid, status)

    async def _settle_previous_drains(self, session: ControllerSession) -> None:
        # Management has drained, so no previous termination can still claim
        # this registration. An export runs independently on the ModelActor.
        for address, faults in list(self._pending_control_faults.items()):
            for uid, fault in list(faults.items()):
                if fault.settled_owner is not None and fault.settled_owner != session:
                    del faults[uid]
            if not faults:
                del self._pending_control_faults[address]
        pending = [
            self._settle_scale_in_drain(uid, status)
            for uid, status in self._model_uid_to_model_status.items()
            if status.scale_in_owner is not None and status.scale_in_owner != session
        ]
        if pending:
            self._settling_scale_in = True
            try:
                results = await asyncio.gather(*pending, return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
            finally:
                self._settling_scale_in = False
        for uid in self._scale_in_drains:
            status = self._model_uid_to_model_status.get(uid)
            if status is None or status.scale_in_owner != session:
                raise ControlSessionRejected("scale_in_pending")

    async def _resume_pending_recovery(self, command=None):
        if not getattr(self, "_pending_recovery_launch_args", None):
            return
        lock = getattr(self, "_supervisor_init_lock", None)
        if lock is not None and lock.locked():
            return  # Registration callbacks cannot recover under this lock.
        fence = self._control_fence
        try:
            async with fence.command(command or fence.capture()):
                async with self._startup_recovery_lock:
                    await self._try_recover_models()
        except ControlSessionRejected:
            logger.info("Startup recovery is waiting for active control")

    def controller_session_status(self):
        fence = getattr(self, "_control_fence", None)
        if fence is None:
            return {"version": 1, "configured": False}
        result = {"configured": True, **fence.status()}
        # Reservation tracks unsettled ownership even before export or after
        # lease expiry. A stopped renewer does not prove donor or rank exit.
        if getattr(self, "_scale_in_drains", None):
            result["scale_in_reserved"] = True
        if getattr(self, "_settling_scale_in", False):
            result["settling_scale_in"] = True
        return result

    @management_operation
    async def create_runtime_actor(self, actor_class, args, kwargs, uid):
        return await xo.create_actor(
            actor_class, *args, **kwargs, address=self.address, uid=uid
        )

    @management_operation
    async def destroy_runtime_actor(self, uid):
        ref = await xo.actor_ref(address=self.address, uid=uid)
        await xo.destroy_actor(ref)

    def controller_catalog(self):
        from .worker_handoff import CustomModelState

        return CustomModelState.capture(self)

    def controller_inventory(self, include_services=False):
        """Live facts for controlled reconciliation, never an execution replay."""
        fence = getattr(self, "_control_fence", None)
        include_services = include_services or bool(
            fence is not None
            and getattr(fence.authority, "include_model_services", False) is True
        )
        replicas = self._get_running_replica_states(include_services=include_services)
        unsupported = [
            uid
            for uid, args in self._model_uid_to_launch_args.items()
            if not include_services
            and (
                args.get("_nixl_config")
                or args.get("_xavier_cache_config")
                or args.get("xavier_config")
                or args.get("n_worker", 1) != 1
            )
        ]
        unsupported.extend(
            uid
            for uid, status in self._model_uid_to_model_status.items()
            if uid in self._model_uid_to_model and status.model_state != "ready"
        )
        result = {
            "version": 1,
            "incarnation": self._incarnation,
            "replicas": replicas,
            "models": list(self._model_uid_to_model_spec),
            "unsupported": sorted(set(unsupported)),
            "control_capabilities": (
                dict(getattr(self._control_fence.authority, "capabilities", {}))
                if self._control_fence
                else {}
            ),
        }
        if include_services:
            # A restarted replica can reuse its UID, address and launch time
            # without changing the Worker's incarnation.
            for row in replicas:
                uid = row["replica_model_uid"]
                try:
                    status = self._get_ready_drain_replica(uid)
                except DrainReplicaChanged:
                    continue
                row["registration_id"] = status.registration_id
            # Keep GPU visibility and extension metadata in the same
            # incarnation-bound snapshot as the surviving replicas.
            result["extension_resources"] = self.get_extension_resources()
            result["coordinators"] = sorted(
                uid for uid in self._model_uid_to_model if uid.endswith("-rank0")
            )
            if self._exited_scale_in_replicas:
                result["exited_scale_in_replicas"] = {
                    uid: shard
                    for uid, shard in self._exited_scale_in_replicas.items()
                    if not self._is_model_recovering(uid)
                    and self.controller_resource_state(uid)["empty"]
                }
        return result

    async def _recover_sub_pool_event(self, address):
        fence = self._control_fence
        if fence is None:
            return await self.recover_sub_pool(address)
        if asyncio.current_task() is not getattr(
            self._main_pool, "_monitor_task", None
        ):
            raise ControlSessionRejected("untrusted_recovery_event")
        # Xoscar's monitor is long-lived and can inherit the first launch's
        # context. Each newly observed fault is a separate admitted event.
        captured = fence.capture_event()
        try:
            async with fence.command(captured):
                return await self.recover_sub_pool(address)
        except ControlSessionRejected:
            # remove_sub_pool may already have removed the native monitor's
            # entry. Keep our intent until an active session can finish it.
            logger.info("Process recovery is waiting for an active control session")

    async def _retry_control_faults(self):
        if self._retrying_control_faults:
            return
        self._retrying_control_faults = True
        try:
            for address in list(self._pending_control_faults):
                try:
                    await self.recover_sub_pool(address)
                except ControlSessionRejected as exc:
                    if exc.reason not in {"scale_in_pending", "scale_in_unconfirmed"}:
                        raise
                    # A retained rank blocks its own placement, not status
                    # reporting or recovery of the next pool in this term.
                    await check_control_session(self)
        finally:
            self._retrying_control_faults = False

    @management_operation
    async def recover_sub_pool(self, address):
        recovering = self.__dict__.setdefault("_recovering_models_by_pool", {})
        if address in recovering:
            return
        # A single-token claim is a cache handoff. Only its teardown owner
        # may remove the donor pools, even if stop() triggers the monitor.
        for uid, tokens in getattr(self, "_drained_model_terminations", {}).items():
            if len(tokens) == 1 and (
                self._model_uid_to_addr.get(uid) == address
                or address in self._model_uid_to_subpool_addresses.get(uid, ())
            ):
                return
        pending = getattr(self, "_pending_control_faults", {}).get(address, {})
        # Teardown drops the model and address mappings before relaunch can
        # install its launch guard. Keep the affected UIDs visible throughout.
        recovering[address] = (
            {
                uid
                for uid, current in self._model_uid_to_addr.items()
                if current == address
            }
            | {
                uid
                for uid, addresses in self._model_uid_to_subpool_addresses.items()
                if address in addresses
            }
            | pending.keys()
        )
        replay = recovering[address].intersection(getattr(self, "_scale_in_drains", ()))
        replay.update(uid for uid, fault in pending.items() if fault.settled_owner)
        try:
            # A pool can exit after DELETE has already claimed the replica.
            # An interrupted recovery, on the other hand, has a saved fault.
            for uid in recovering[address] - pending.keys():
                status = self.__dict__.get("_model_uid_to_model_status", {}).get(uid)
                if status is not None and status.model_state == "stopping":
                    return
            return await self._recover_sub_pool(address)
        finally:
            # A donor withheld during settlement needs a fresh report.
            recovering.pop(address)
            if any(
                uid in self._model_uid_to_model and uid not in self._scale_in_drains
                for uid in replay
            ):
                self._registered = False

    def _is_model_recovering(self, model_uid: str) -> bool:
        return any(
            model_uid in uids for uids in self._recovering_models_by_pool.values()
        ) or any(
            model_uid in faults for faults in self._pending_control_faults.values()
        )

    async def _recover_sub_pool(self, address):
        logger.warning("Process %s is down.", address)
        claim = self._recovering_models_by_pool[address]
        fence = getattr(self, "_control_fence", None)
        pending = None
        if fence is not None:
            # Capture before native removal or local termination destroys the
            # lookup needed to retry. This is transient fault intent, not a
            # second persistence store. Retain the exact original registration.
            pending = self._pending_control_faults.setdefault(
                address,
                {
                    uid: _ControlFaultModel(
                        self._model_uid_to_model.get(uid),
                        dict(
                            WorkerActor._recovery_args(
                                self, uid, self._model_uid_to_launch_args[uid]
                            )
                        ),
                        self._model_uid_to_recover_count.get(uid),
                    )
                    for uid, addr in self._model_uid_to_addr.items()
                    if addr == address and uid in self._model_uid_to_launch_args
                },
            )
        # A failed rank has no primary fault record. Bound its sibling
        # sync_config wait without removing a replacement at the same address.
        if not pending or not self._has_scale_in_fault(pending):
            for uid in self._recovering_models_by_pool[address]:
                drain = getattr(self, "_scale_in_drains", {}).get(uid)
                if drain is not None and address in drain.pools:
                    with suppress(Exception):
                        await self._remove_scale_in_pool(
                            address, drain.pools[address], force=False
                        )
                    break
            else:
                with suppress(Exception):
                    await self._main_pool.remove_sub_pool(address)
        await check_control_session(self)
        owners = weight_owners(self)
        for uid, binding in owners.items():
            if binding.ref is not None and binding.ref.address == address:
                # No longer borrowable. Do not confuse the owner pool with a
                # generation exit or revoke a still healthy engine's mappings.
                logger.warning("Weight owner exited for %s", uid)
                binding.directory = None
                binding.ref = None
                if pending is not None and not pending:
                    self._pending_control_faults.pop(address, None)
                return
        failed_generations = set()
        for model_uid, addresses in list(self._model_uid_to_subpool_addresses.items()):
            if (
                address in addresses
                and self._model_uid_to_addr.get(model_uid) != address
            ):
                binding = owners.get(model_uid)
                if binding is not None:
                    try:
                        await asyncio.to_thread(binding.reap, address)
                    except Exception:
                        # Keep the process identities for final cleanup. Still
                        # tell the anchor so that it can restore a live route.
                        logger.exception("Failed to reap generation %s", address)
                try:
                    ref = self._model_uid_to_model.get(model_uid)
                    if ref is not None:
                        try:
                            action = await xo.wait_for(
                                ref.handle_generation_pool_exit(address), timeout=5
                            )
                        except AttributeError:
                            # Models retained from an older package have no
                            # generation children; keep their existing recovery.
                            action = "unpublished"
                        if action == "recover":
                            failed_generations.add(model_uid)
                        elif action == "restored":
                            await self._restore_model_generation_config(model_uid, ref)
                except Exception:
                    logger.exception("Failed to recover generation for %s", model_uid)
                finally:
                    addresses.discard(address)
        models = dict(self._model_uid_to_addr)
        if pending:
            models.update({uid: address for uid in pending})
        for model_uid, addr in list(models.items()):
            if addr == address or model_uid in failed_generations:
                if model_uid not in claim or model_uid in getattr(
                    self, "_drained_model_terminations", ()
                ):
                    # The admitted DELETE owns teardown of this target.
                    if pending is not None:
                        pending.pop(model_uid, None)
                    continue
                saved = pending.get(model_uid) if pending is not None else None
                current_ref = (
                    self._model_uid_to_model.get(model_uid)
                    if saved is not None
                    else None
                )
                if (
                    saved is not None
                    and current_ref is not None
                    and current_ref is not saved.model_ref
                ):
                    pending.pop(model_uid)
                    continue  # A newer registration owns this UID now.
                launch_args = (
                    saved.launch_args
                    if saved is not None
                    else self._model_uid_to_launch_args.get(model_uid)
                )
                if launch_args is None:
                    logger.warning(
                        "Not recreate model because the it is down during launch."
                    )
                else:
                    recover_count = (
                        saved.recover_count
                        if saved is not None
                        else self._model_uid_to_recover_count.get(model_uid)
                    )

                    # Strip test-injected envs from cached launch_args before
                    # passing them to recover_model, so test env vars don't
                    # persist across recover cycles.
                    launch_args, stripped_keys = _strip_test_envs(launch_args)
                    if stripped_keys:
                        logger.warning(
                            "Stripped test envs on recover for %s: stripped=%s, kept=%s",
                            model_uid,
                            sorted(stripped_keys),
                            sorted(launch_args.get("envs", {}).keys()),
                        )
                        self._model_uid_to_launch_args[model_uid] = launch_args
                        try:
                            async with self._persist_lock:
                                self._persist_launch_args()
                                self._persist_launch_args_dirty_uids.discard(model_uid)
                                self._persist_retry_count.pop(model_uid, None)
                        except Exception as e:
                            retry_n = self._persist_retry_count.get(model_uid, 0) + 1
                            self._persist_retry_count[model_uid] = retry_n
                            if retry_n >= _PERSIST_RETRY_MAX:
                                self._persist_launch_args_dirty_uids.discard(model_uid)
                                logger.error(
                                    "Persist cleaned launch_args for %s failed "
                                    "%d times, giving up: %s",
                                    model_uid,
                                    retry_n,
                                    e,
                                )
                            else:
                                self._persist_launch_args_dirty_uids.add(model_uid)
                                logger.warning(
                                    "Failed to persist cleaned launch_args for "
                                    "%s (attempt %d/%d): %s",
                                    model_uid,
                                    retry_n,
                                    _PERSIST_RETRY_MAX,
                                    e,
                                )

                    original_owner = owners.get(model_uid)
                    retained = original_owner
                    if retained is not None:
                        status = self._model_uid_to_model_status.get(model_uid)
                        if (
                            not retained.directory
                            or model_uid in getattr(self, "_scale_in_drains", ())
                            or (recover_count is not None and recover_count <= 0)
                            or model_uid in getattr(self, "_model_reload_active", ())
                            or status is None
                            or (
                                status.model_state != "ready"
                                and not (saved is not None and current_ref is None)
                            )
                        ):
                            retained = None
                        elif not await retained.reusable(model_uid, recovery=True):
                            retained = None
                    if (
                        model_uid not in claim
                        or owners.get(model_uid) is not original_owner
                    ):
                        if pending is not None:
                            pending.pop(model_uid, None)
                        break
                    try:
                        if (
                            current_ref is not None
                            or saved is None
                            or (retained is None and model_uid in owners)
                        ):
                            # Capture the actual automatic allocation before teardown.
                            if saved is None:
                                launch_args = WorkerActor._recovery_args(
                                    self, model_uid, launch_args
                                )
                            if retained is not None:
                                await self._terminate_model(
                                    model_uid,
                                    is_model_die=True,
                                    retain_weights=retained,
                                )
                            else:
                                await self.terminate_model(model_uid, is_model_die=True)
                    except ControlSessionRejected:
                        raise
                    except Exception:
                        if model_uid not in claim:
                            break
                        if original_owner is not None:
                            logger.exception(
                                "Cannot confirm engine teardown for %s", model_uid
                            )
                            await self._evict_replica_from_supervisor(model_uid)
                            if pending is not None:
                                pending.pop(model_uid, None)
                            break
                    await check_control_session(self)

                    # Wait for VRAM reclaim after terminate, then clean up
                    # any orphan GPU processes (e.g. spawn-created EngineCore
                    # that survived subpool removal).
                    _recover_gpu_idx = (
                        [int(d) for d in original_owner.devices]
                        if original_owner is not None
                        else _parse_gpu_indices(launch_args.get("gpu_idx"))
                    )
                    if not _recover_gpu_idx:
                        try:
                            import pynvml

                            pynvml.nvmlInit()
                            try:
                                _recover_gpu_idx = list(
                                    range(pynvml.nvmlDeviceGetCount())
                                )
                            finally:
                                try:
                                    pynvml.nvmlShutdown()
                                except Exception:
                                    pass
                        except Exception:
                            pass
                    if _recover_gpu_idx:
                        try:
                            await asyncio.sleep(1.0)
                            if model_uid not in claim:
                                break
                            _free_ratio = _snapshot_gpu_free_ratio(_recover_gpu_idx)
                            if 0 <= _free_ratio < _VRAM_READY_RATIO:
                                _other_pids: set = {os.getpid()}
                                for (
                                    _uid,
                                    _pids,
                                ) in self._model_uid_to_subpool_pids.items():
                                    _other_pids.update(_pids)
                                _other_pids.update(_descendant_pids(owner_pids(self)))
                                _killed = await _kill_orphan_gpu_pids(
                                    _recover_gpu_idx,
                                    _other_pids,
                                    model_uid=model_uid,
                                )
                                if _killed:
                                    logger.warning(
                                        "Killed %d GPU orphan(s) after "
                                        "recover terminate for %s: %s",
                                        len(_killed),
                                        model_uid,
                                        _killed,
                                    )
                            # Poll the GPUs until they are ready or timeout
                            _vram_deadline = time.monotonic() + _VRAM_RECLAIM_TIMEOUT
                            while time.monotonic() < _vram_deadline:
                                if model_uid not in claim:
                                    break
                                # The device-wide ratio also counts the VRAM
                                # of other models on these GPUs. A GPU that
                                # is left to them alone holds nothing of the
                                # dead replica to wait for. Models can
                                # register during the wait.
                                _other_model_pids = {
                                    _pid
                                    for _uid, _pids in (
                                        self._model_uid_to_subpool_pids.items()
                                    )
                                    if _uid != model_uid
                                    for _pid in _pids
                                }
                                # Other weight ranks legitimately occupy VRAM.
                                _other_model_pids.update(owner_pids(self))
                                _gpus_ready, _free_ratio = await asyncio.to_thread(
                                    _poll_gpus_for_recover,
                                    _recover_gpu_idx,
                                    _other_model_pids,
                                )
                                if _gpus_ready is None:
                                    # NVML is gone, there is nothing to poll.
                                    break
                                if _gpus_ready:
                                    if _free_ratio < _VRAM_READY_RATIO:
                                        logger.info(
                                            "Only other models are left on "
                                            "GPUs %s, recovering %s at "
                                            "free_ratio=%.2f",
                                            _recover_gpu_idx,
                                            model_uid,
                                            _free_ratio,
                                        )
                                    break
                                await asyncio.sleep(1.0)
                            else:
                                logger.warning(
                                    "VRAM reclaim timed out after %.0fs for "
                                    "%s, min_free_ratio=%.2f",
                                    _VRAM_RECLAIM_TIMEOUT,
                                    model_uid,
                                    _free_ratio,
                                )
                        except Exception:
                            logger.debug(
                                "VRAM/orphan cleanup error for %s",
                                model_uid,
                                exc_info=True,
                            )

                    if model_uid not in claim or owners.get(model_uid) is not retained:
                        # An explicit termination superseded this fault.
                        if pending is not None:
                            pending.pop(model_uid, None)
                        break
                    if recover_count is not None and recover_count <= 0:
                        logger.warning("Stop recreating model actor.")
                        await self._evict_replica_from_supervisor(model_uid)
                    else:
                        if recover_count is not None:
                            event_model_uid, _ = parse_replica_model_uid(model_uid)
                            try:
                                if self._event_collector_ref is not None:
                                    await self._event_collector_ref.report_event(
                                        event_model_uid,
                                        Event(
                                            event_type=EventType.WARNING,
                                            event_ts=int(time.time()),
                                            event_content="Recreate model",
                                        ),
                                    )
                            except Exception as e:
                                # Report callback error can be log and ignore, should not interrupt the Process
                                logger.error("report_event error: %s" % (e))
                            finally:
                                del event_model_uid

                            if model_uid not in claim:
                                break
                            self._model_uid_to_recover_count[model_uid] = (
                                recover_count - 1
                            )
                        # Both paths use one budget. A failed recreation leaves
                        # no pool to monitor, so evict rather than retry in a loop.
                        token = _recovery_claim.set(claim)
                        try:
                            logger.warning(
                                "Recreating model actor %s (retained=%s)",
                                model_uid,
                                retained is not None,
                            )
                            await self.recover_model(launch_args)
                        except ControlSessionRejected:
                            raise
                        except Exception:
                            if model_uid not in claim:
                                break
                            logger.warning(
                                "Recreate failed for %s, evicting dead replica from supervisor",
                                model_uid,
                                exc_info=True,
                            )
                            if (
                                retained is not None
                                and owners.get(model_uid) is retained
                                and not retained.cleanup_pending
                            ):
                                try:
                                    await self._terminate_model(
                                        model_uid, is_model_die=True
                                    )
                                except ControlSessionRejected:
                                    raise
                                except Exception:
                                    logger.exception(
                                        "Failed warm launch cleanup for %s", model_uid
                                    )
                            elif (
                                original_owner is not None
                                and model_uid not in self._model_uid_to_model
                            ):
                                # A failed cold fallback has no registration
                                # left to reset the previous attempt's budget.
                                self._model_uid_to_recover_count.pop(model_uid, None)
                            if model_uid in claim:
                                await self._evict_replica_from_supervisor(model_uid)
                        finally:
                            _recovery_claim.reset(token)
                # An ordinary sibling can relaunch after registration has
                # already acknowledged an empty snapshot.
                if (
                    getattr(self, "_control_fence", None) is not None
                    and model_uid in self._model_uid_to_model
                    and uses_replica_handoff(
                        self._model_uid_to_launch_args.get(model_uid, {}).get(
                            "xavier_config"
                        )
                    )
                ):
                    self._registered = False
                if pending is not None:
                    pending.pop(model_uid, None)
                break
        if pending is not None and not pending:
            self._pending_control_faults.pop(address, None)

    def _has_scale_in_fault(self, faults: Dict[str, _ControlFaultModel]) -> bool:
        return any(
            uid in self._scale_in_drains or fault.settled_owner is not None
            for uid, fault in faults.items()
        )

    async def _evict_replica_from_supervisor(self, model_uid: str) -> None:
        """Notify the supervisor to evict a dead replica from round-robin.

        Best-effort: ``get_supervisor_ref`` (``add_worker=False``, no
        re-registration) + ``mark_replica_dead`` are wrapped in a single
        ``xo.wait_for(5s)``. ``get_supervisor_ref`` issues blocking
        ``xo.actor_ref`` calls when the cached ref is missing, so the bound
        must cover both to keep a stalled supervisor from holding up the
        worker's local shutdown. A failure/timeout is non-fatal --
        ``mark_replica_dead`` is idempotent and the next death detection /
        redeploy will reconcile.
        """

        async def _notify_replica_dead():
            supervisor_ref = await self.get_supervisor_ref(add_worker=False)
            await supervisor_ref.mark_replica_dead(model_uid)

        try:
            await xo.wait_for(
                _notify_replica_dead(),
                timeout=5,
            )
        except ControlSessionRejected:
            raise
        except Exception:
            logger.warning(
                "Failed to notify supervisor of dead replica %s",
                model_uid,
                exc_info=True,
            )

    @classmethod
    def default_uid(cls) -> str:
        return "worker"

    def update_system_settings(self, settings: Dict[str, Any]) -> None:
        """Apply settings to download tasks created after this call."""
        from .system_settings_store import SystemSettings, apply_system_settings

        apply_system_settings(SystemSettings.from_legacy_dict(settings))

    def _get_spec_dicts_with_cache_status(
        self, model_family: Any, cache_manager_cls: Type
    ) -> Tuple[List[dict], List[str]]:
        """
        Build model_specs with cache_status and collect download_hubs.
        """

        specs: List[dict] = []
        download_hubs: List[str] = []
        for spec in model_family.model_specs:
            model_hub = spec.model_hub
            if model_hub not in download_hubs:
                download_hubs.append(model_hub)

            family_copy = model_family.copy()
            family_copy.model_specs = [spec]
            cache_manager = cache_manager_cls(family_copy)
            spec_dict = {
                **spec.dict(),
                "cache_status": cache_manager.get_cache_status(),
            }
            if (
                not spec_dict.get("environment_variables")
                or not model_family.is_builtin
            ):
                spec_dict.pop("environment_variables", None)
            if getattr(spec, "draft_model_id", None) or getattr(
                spec, "draft_model_file_name_template", None
            ):
                # the drafter used for speculative decoding is downloaded on
                # demand, report one status per drafter quantization so the UI
                # can tell users which of them costs an extra download.
                # A spec whose drafter fields do not add up is reported as not
                # cached: it cannot be launched either way, and listing every
                # other model must not fail because of one bad registration.
                try:
                    spec_dict["draft_cache_status"] = [
                        cache_manager_cls(
                            family_copy, use_draft_model=True, draft_quantization=quant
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
        return specs, download_hubs

    def _prefer_model_hub(self, model_family: Any, preferred_hub: str = "huggingface"):
        """
        Return a copy of model_family with a single spec, preferring the given hub.
        """
        specs = getattr(model_family, "model_specs", None)
        if not specs:
            return model_family

        target_spec = next(
            (
                spec
                for spec in specs
                if getattr(spec, "model_hub", None) == preferred_hub
            ),
            specs[0],
        )
        family_copy = model_family.copy()
        family_copy.model_specs = [target_spec]
        return family_copy

    async def _cleanup_gpu_orphans_on_startup(self) -> None:
        """Best-effort cleanup of vLLM GPU orphans left by a previous worker.

        vLLM EngineCore / GPU worker processes have no _check_ppid thread, so
        when the worker dies they are reparented to PID 1 and keep holding
        VRAM. The next worker's first sub-pool creation can then deadlock in
        CUDA init. This scans all GPUs at startup and SIGKILLs processes that
        (a) occupy GPU memory, (b) have PPID == 1, and (c) have a vLLM-like
        cmdline. nvmlInit is bounded by _nvml_init_with_timeout so a stuck
        driver cannot block startup. Never raises — failures degrade to a
        warning and rely on H2/C as backstops.
        """
        # This cleanup is NVIDIA-specific.  CPU images still install pynvml as
        # a lightweight runtime dependency, but they do not expose NVML (or any
        # CUDA devices) to the container.  Avoid an unnecessary 10-second
        # nvmlInit timeout and a misleading warning in that environment.  The
        # environment-name check also excludes non-NVIDIA accelerators.
        if (
            get_available_device_env_name() != "CUDA_VISIBLE_DEVICES"
            or gpu_count() == 0
        ):
            logger.debug(
                "Startup GPU orphan cleanup skipped: no NVIDIA GPU devices detected"
            )
            return

        if not _nvml_init_with_timeout():
            logger.warning(
                "Startup GPU orphan cleanup skipped: pynvml init failed or "
                "timed out (%ss). If the previous worker left vLLM orphans, "
                "launch may hang. Manual check: nvidia-smi + "
                "ps -eo pid,ppid,cmd | grep vllm",
                _NVML_INIT_TIMEOUT,
            )
            return

        try:
            import pynvml

            try:
                device_count = pynvml.nvmlDeviceGetCount()
                all_devices = list(range(device_count))
            finally:
                try:
                    pynvml.nvmlShutdown()
                except Exception:
                    pass
        except Exception:
            logger.warning(
                "Startup GPU orphan cleanup: nvmlDeviceGetCount failed",
                exc_info=True,
            )
            return

        if not all_devices:
            return

        # Pre-snapshot for diagnostics: distinguish "GPU empty" from
        # "GPU busy but no orphans". _kill_gpu_orphans_by_ppid re-snapshots
        # internally for the actual kill decision.
        occupying_pids = _snapshot_gpu_occupying_pids(all_devices)
        if not occupying_pids:
            logger.info("Startup GPU orphan cleanup: no GPU-occupying processes found")
            return

        killed = await _kill_gpu_orphans_by_ppid(
            all_devices, protected_pids=self._retained_subpool_pids()
        )
        if not killed:
            logger.info(
                "Startup GPU orphan cleanup: %d GPU-occupying process(es) "
                "found, none are vLLM orphans (all have live parents or "
                "non-matching cmdline)",
                len(occupying_pids),
            )
            return

        try:
            _free_ratio = _snapshot_gpu_free_ratio(all_devices)
            if 0 <= _free_ratio < _VRAM_READY_RATIO:
                _vram_deadline = time.monotonic() + _VRAM_RECLAIM_TIMEOUT
                while time.monotonic() < _vram_deadline:
                    await asyncio.sleep(1.0)
                    _free_ratio = _snapshot_gpu_free_ratio(all_devices)
                    if _free_ratio < 0 or _free_ratio >= _VRAM_READY_RATIO:
                        break
                logger.info(
                    "Startup VRAM reclaim: min_free_ratio=%.2f after orphan " "cleanup",
                    _free_ratio if _free_ratio >= 0 else -1,
                )
        except Exception:
            logger.debug("Startup VRAM poll failed", exc_info=True)

    async def __post_create__(self):
        await self._initialize_worker()
        if not self._standby:
            await self._activate_worker(recover=True)

    async def _initialize_worker(self):
        from ..extensions import (
            WorkerControlAuthorityContext,
            get_extensions,
            resolve_worker_control_authority,
        )

        get_extensions()
        authority = resolve_worker_control_authority(
            WorkerControlAuthorityContext(self.address, self._incarnation)
        )
        if authority is not None:
            self._control_fence = WorkerControlFence(authority, self._lifecycle)
        self._actor_loop = asyncio.get_running_loop()
        if topology_probe_needed(self._total_gpu_devices):
            self._gpu_numa_nodes, self._gpu_links = await asyncio.to_thread(
                discover_gpu_topology, self._total_gpu_devices
            )
        if not self._standby:
            self._start_metrics_service()
        self._supervisor_init_lock = asyncio.Lock()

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
        from ..model.video import (
            CustomVideoModelFamilyV2,
            generate_video_description,
            register_video,
            unregister_video,
        )
        from ..model.world import (
            CustomWorldModelFamilyV1,
            generate_world_description,
            register_world,
            unregister_world,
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
            "video": (
                CustomVideoModelFamilyV2,
                register_video,
                unregister_video,
                generate_video_description,
            ),
            "world": (
                CustomWorldModelFamilyV1,
                register_world,
                unregister_world,
                generate_world_description,
            ),
        }

    def _resolve_metrics_endpoint_host(self, bind_host: str) -> Optional[str]:
        if bind_host not in ("0.0.0.0", "::"):
            return bind_host

        from urllib.parse import urlsplit

        family = socket.AF_INET6 if bind_host == "::" else socket.AF_INET
        actor_host = self.address.rsplit(":", 1)[0].strip("[]")
        if actor_host not in ("0.0.0.0", "::"):
            try:
                addresses = socket.getaddrinfo(
                    actor_host, None, family, socket.SOCK_STREAM
                )
            except OSError:
                pass
            else:
                if addresses:
                    host = addresses[0][4][0]
                    if isinstance(host, str):
                        return host

        supervisor = urlsplit(f"tcp://{self._supervisor_address}")
        api = urlsplit(self._supervisor_endpoint or "")
        for peer in (supervisor, api):
            if peer.hostname in (None, "0.0.0.0", "::"):
                continue
            try:
                with socket.socket(family, socket.SOCK_DGRAM) as sock:
                    # UDP connect selects the local route without sending data.
                    sock.connect((peer.hostname, peer.port or 80))
                    host = sock.getsockname()[0]
                if not isinstance(host, str):
                    continue
                ip = ipaddress.ip_address(host)
                if not (ip.is_unspecified or ip.is_loopback or ip.is_link_local):
                    return host
            except (OSError, ValueError):
                continue
        if self._colocated_metrics:
            return "::1" if family == socket.AF_INET6 else "127.0.0.1"
        logger.warning("No advertised host available for Worker metrics")
        return None

    def _start_metrics_service(self):
        if self._metrics_started:
            return
        metrics_exporter_host, metrics_exporter_port = self._metrics_exporter_config
        if is_metrics_disabled():
            logger.info(
                "Worker metrics is disabled due to the environment XINFERENCE_DISABLE_METRICS=1"
            )
        elif metrics_exporter_host is not None or metrics_exporter_port is not None:
            # metrics export server.
            logger.info(
                f"Starting metrics export server at {metrics_exporter_host}:{metrics_exporter_port}"  # noqa: E231
            )
            q: queue.Queue = queue.Queue()
            self._metrics_thread = threading.Thread(
                name="Metrics Export Server",
                target=launch_metrics_export_server,
                args=(
                    q,
                    metrics_exporter_host,
                    metrics_exporter_port,
                    self._metrics_stop_event,
                ),
                daemon=True,
            )
            self._metrics_thread.start()
            logger.info("Checking metrics export server...")
            host, port = _wait_for_metrics_export_server(self._metrics_thread, q)
            endpoint_host = WorkerActor._resolve_metrics_endpoint_host(self, host)
            if endpoint_host is not None:
                self._metrics_exporter_endpoint = (endpoint_host, port)
            logger.info(
                f"Metrics server is started at: http://{host}:{port}"  # noqa: E231
            )

        self._metrics_started = True

    async def _activate_worker(self, *, recover: bool):
        self._start_metrics_service()
        self._lifecycle.phase = WorkerPhase.ACTIVE
        logger.info("Purge cache directory: %s", XINFERENCE_CACHE_DIR)
        purge_dir(XINFERENCE_CACHE_DIR)

        try:
            await self._get_supervisor_ref_with_generation(add_worker=True)
        except Exception:
            # Do not crash the worker if supervisor is down, auto re-connect later
            logger.error(f"cannot connect to supervisor", exc_info=True)

        # Start before the recovery: loading models can outlast the health check.
        if not XINFERENCE_DISABLE_HEALTH_CHECK and not hasattr(self, "_isolation"):
            from ..isolation import Isolation

            # Run _periodical_report_status() in a dedicated thread.
            self._isolation = Isolation(asyncio.new_event_loop(), threaded=True)
            self._isolation.start()
            self._report_future = asyncio.run_coroutine_threadsafe(
                self._periodical_report_status(), loop=self._isolation.loop
            )

        # §4.3: If connected as fresh worker, try to recover persisted models
        if recover and not self._model_uid_to_launch_args:
            if self._control_fence is not None:
                self._pending_recovery_launch_args = self._load_persisted_launch_args()
                await self._resume_pending_recovery()
            elif self._supervisor_ref is not None:
                try:
                    await self._try_recover_models()
                except Exception:
                    logger.error("Model recovery failed", exc_info=True)

        logger.info(f"Xinference worker {self.address} started")

        # H1: asynchronously clean up vLLM GPU orphans left by a previous
        # worker that died without reaping its sub-pool descendants. vLLM
        # EngineCore / GPU workers have no _check_ppid, so on worker death
        # they are reparented to PID 1 and keep holding VRAM; the next
        # launch's sub-pool then deadlocks in CUDA init. Runs after
        # registration so it never blocks the worker from serving; H2 is the
        # per-launch backstop if an orphan appears later.
        if recover:
            spawn_management_task(self, self._cleanup_gpu_orphans_on_startup())

        # Report build/config info for this worker
        from xinference.constants import XINFERENCE_HOME as _xf_home

        set_build_info(role="worker", worker_address=self.address)
        set_config_info(
            xinference_home=_xf_home,
            role="worker",
            worker_address=self.address,
        )

        # Windows does not have signal handler
        if os.name != "nt":

            async def signal_handler():
                try:
                    if self._lifecycle.phase != WorkerPhase.TRANSFERRED:
                        supervisor_ref = await self.get_supervisor_ref(add_worker=False)
                        await supervisor_ref.remove_worker(
                            self.address, **self._ownership_metadata("remove_worker")
                        )
                except Exception as e:
                    # Ignore the error of rpc, anyway we are exiting
                    logger.exception("remove worker rpc error: %s", e)
                os._exit(0)

            loop = asyncio.get_running_loop()
            loop.add_signal_handler(
                signal.SIGINT, lambda: asyncio.create_task(signal_handler())
            )

        self._services_started = True

    def _stop_worker_services(self):
        if getattr(self, "_services_stopped", False):
            return
        lifecycle = getattr(self, "_lifecycle", None)
        if lifecycle is not None:
            lifecycle.stop_background()
        retirement = getattr(self, "_handoff_retirement", None)
        if retirement is not None:
            retirement.cancel()
        future = getattr(self, "_report_future", None)
        if future is not None:
            future.cancel()
        isolation = getattr(self, "_isolation", None)
        if isolation is not None:
            isolation.stop()
        stop_event = getattr(self, "_metrics_stop_event", None)
        if stop_event is not None:
            stop_event.set()
            metrics_thread = getattr(self, "_metrics_thread", None)
            if metrics_thread is not None:
                metrics_thread.join(timeout=10)
        self._services_stopped = True

    async def __pre_destroy__(self):
        self._cancel_handoff_expiry()
        launcher = getattr(self, "_relaunch_launcher", None)
        if launcher is not None and launcher.preparation is not None:
            launcher.preparation.cancel()
            await asyncio.gather(launcher.preparation, return_exceptions=True)
        self._stop_worker_services()
        self._lifecycle.phase = WorkerPhase.STOPPED

    async def trigger_exit(self) -> bool:
        try:
            os.kill(os.getpid(), signal.SIGINT)
        except Exception as e:
            logger.info(f"trigger exit error: {e}")
            return False
        return True

    async def get_supervisor_ref(self, add_worker: bool = True) -> xo.ActorRefType:
        """
        Try connect to supervisor and return ActorRef. Raise exception on error
        Params:
            add_worker: By default will call supervisor.add_worker after first connect
        """
        supervisor_ref, _ = await self._get_supervisor_ref_with_generation(add_worker)
        return supervisor_ref

    async def _get_supervisor_ref_with_generation(
        self, add_worker: bool = True
    ) -> Tuple[xo.ActorRefType, int]:
        running_loop = asyncio.get_running_loop()
        if self._actor_loop is None:
            # Test/local fallback. Production sets these before the first connect
            # in __post_create__.
            self._actor_loop = running_loop
            self._supervisor_init_lock = asyncio.Lock()

        try:
            if running_loop is self._actor_loop:
                return await self._get_supervisor_ref_on_actor_loop(add_worker)

            future = asyncio.run_coroutine_threadsafe(
                self._get_supervisor_ref_on_actor_loop(add_worker), self._actor_loop
            )
            return await asyncio.wrap_future(future)
        except BaseException:
            # A follower cancelled while waiting for the actor-loop lock must not
            # clear the leader's in-flight initialization.
            self._clear_unregistered_supervisor_refs()
            raise

    async def _run_on_actor_loop(
        self, coroutine_factory: Callable[[], Awaitable[_T]]
    ) -> _T:
        """Run a coroutine factory on the worker actor's event loop."""
        running_loop = asyncio.get_running_loop()
        if self._actor_loop is None:
            # Test/local fallback. Production initializes the actor loop in
            # __post_create__ before starting the status-reporting isolation.
            self._actor_loop = running_loop
            if self._supervisor_init_lock is None:
                self._supervisor_init_lock = asyncio.Lock()

        if running_loop is self._actor_loop:
            return await coroutine_factory()

        async def _invoke() -> _T:
            # Invoke the factory only after execution has moved to the actor
            # loop. This keeps xoscar coroutine/future creation loop-local.
            return await coroutine_factory()

        future = asyncio.run_coroutine_threadsafe(_invoke(), self._actor_loop)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            # Do not leave the actor-loop RPC running after the isolation-loop
            # caller has been cancelled during worker shutdown.
            future.cancel()
            raise

    async def _call_supervisor_on_actor_loop(
        self,
        method_name: str,
        *args: Any,
        add_worker: bool,
    ) -> Any:
        """Execute one complete Supervisor RPC lifecycle on the actor loop."""
        fence = getattr(self, "_control_fence", None)
        if fence is not None and fence.bound_context() is not None and add_worker:
            await fence.checkpoint()
        (
            supervisor_ref,
            supervisor_generation,
        ) = await self._get_supervisor_ref_with_generation(add_worker)
        fence = getattr(self, "_control_fence", None)
        if (
            fence is not None
            and fence.bound_context() is not None
            and (method_name != "receive_heartbeat" or add_worker)
        ):
            await fence.checkpoint()
        try:
            method = getattr(supervisor_ref, method_name)
            result = await _bounded_control_report(
                self,
                method_name,
                lambda: xo.wait_for(
                    method(*args, **self._ownership_metadata(method_name)),
                    XINFERENCE_TCP_REQUEST_TIMEOUT,
                ),
                XINFERENCE_TCP_REQUEST_TIMEOUT,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if isinstance(error, _SUPERVISOR_TRANSPORT_ERRORS):
                # A timeout or connection error says nothing about whether the
                # Supervisor still knows this worker; it is usually a network
                # blip. Re-registering replays every replica, so keep the
                # cached refs until the Supervisor has been unreachable for as
                # long as it waits before declaring this worker dead. Measuring
                # time rather than counting failures treats instant connection
                # errors and full-length timeouts alike. Status reports ride on
                # the heartbeat's verdict. Any other error (e.g.
                # WorkerNotRegisteredError from report_worker_status after a
                # Supervisor restart) still drops the refs immediately.
                if method_name != "receive_heartbeat":
                    raise
                now = time.monotonic()
                last_contact = self._supervisor_last_contact
                if last_contact is None or last_contact[0] != supervisor_generation:
                    last_contact = (supervisor_generation, now)
                    self._supervisor_last_contact = last_contact
                unreachable_for = now - last_contact[1]
                budget = _supervisor_unreachable_budget()
                if unreachable_for < budget:
                    logger.debug(
                        "Supervisor heartbeat failed with %s(%s); unreachable "
                        "for %.1fs of %.1fs, keeping supervisor references",
                        type(error).__name__,
                        error,
                        unreachable_for,
                        budget,
                    )
                    raise
                logger.warning(
                    "Supervisor unreachable for %.1fs (budget %.1fs), last "
                    "heartbeat error %s(%s); dropping supervisor references "
                    "to re-register",
                    unreachable_for,
                    budget,
                    type(error).__name__,
                    error,
                )
            self._supervisor_last_contact = None
            self._clear_supervisor_refs(
                expected_supervisor_ref=supervisor_ref,
                expected_generation=supervisor_generation,
            )
            raise
        self._supervisor_last_contact = (supervisor_generation, time.monotonic())
        return result

    async def _call_supervisor(
        self,
        method_name: str,
        *args: Any,
        add_worker: bool,
    ) -> Any:
        """Call Supervisor without creating xoscar clients on isolation loops."""
        return await self._run_on_actor_loop(
            lambda: self._call_supervisor_on_actor_loop(
                method_name, *args, add_worker=add_worker
            )
        )

    async def _get_supervisor_ref_on_actor_loop(
        self, add_worker: bool
    ) -> Tuple[xo.ActorRefType, int]:
        from .supervisor import SupervisorActor

        if getattr(self, "_lifecycle", None) is not None:
            if self._lifecycle.phase in (WorkerPhase.TRANSFERRED, WorkerPhase.STOPPED):
                raise RuntimeError("Worker no longer owns its models")
        if self._supervisor_init_lock is None:
            self._supervisor_init_lock = asyncio.Lock()

        cache_tracker_ref = None
        replica_states: List[Dict[str, Any]] = []
        async with self._supervisor_init_lock:
            # Cache hit: return immediately only when no registration is required,
            # or the worker has already been registered.
            with self._supervisor_ref_lock:
                if self._supervisor_ref is not None and (
                    not add_worker or self._registered
                ):
                    return self._supervisor_ref, self._supervisor_ref_generation
                supervisor_ref = self._supervisor_ref
                supervisor_address = self._supervisor_ref_address
                generation = self._supervisor_ref_generation
                registration_timeout = getattr(
                    self, "_supervisor_registration_timeout", 0
                )

            async with timeout(_SUPERVISOR_INIT_TIMEOUT) as deadline:
                if supervisor_ref is None:
                    supervisor_address = self._supervisor_address
                    try:
                        supervisor_ref = await _bounded_control_report(
                            self,
                            "supervisor_lookup",
                            lambda: xo.actor_ref(
                                address=supervisor_address,
                                uid=SupervisorActor.default_uid(),
                            ),
                            XINFERENCE_TCP_REQUEST_TIMEOUT,
                        )
                    except Exception:
                        await self._refresh_supervisor_address()
                        supervisor_address = self._supervisor_address
                        supervisor_ref = await _bounded_control_report(
                            self,
                            "supervisor_lookup",
                            lambda: xo.actor_ref(
                                address=supervisor_address,
                                uid=SupervisorActor.default_uid(),
                            ),
                            XINFERENCE_TCP_REQUEST_TIMEOUT,
                        )

                    try:
                        protocol = await _bounded_control_report(
                            self,
                            "worker_handoff_protocol",
                            lambda: supervisor_ref.worker_handoff_protocol(),
                            XINFERENCE_TCP_REQUEST_TIMEOUT,
                        )
                    except AttributeError:
                        protocol = None
                    if supervisor_address != self._supervisor_address:
                        raise RuntimeError(
                            "Supervisor address changed during initialization"
                        )
                    self._supervisor_ownership_supported = (
                        isinstance(protocol, int) and protocol >= 1
                    )

                    bound_ref = supervisor_ref
                    fence = getattr(self, "_control_fence", None)
                    # Registration hooks can be Supervisor-only. Cache their
                    # budget with the endpoint, independently of session binding.
                    registration_timeout = 0
                    if fence is not None or self._supervisor_ownership_supported:
                        try:
                            control_status = await _bounded_control_report(
                                self,
                                "controller_session_status",
                                lambda: supervisor_ref.controller_session_status(),
                                XINFERENCE_TCP_REQUEST_TIMEOUT,
                            )
                        except AttributeError as error:
                            if "controller_session_status" not in str(error):
                                raise
                            control_status = None
                        if isinstance(control_status, dict) and control_status.get(
                            "configured"
                        ):
                            registration_timeout = control_status.get(
                                "worker_registration_timeout", 0
                            )
                            if fence is not None:
                                bound_ref = SessionBoundSupervisorRef(
                                    supervisor_ref, fence
                                )
                    if supervisor_address != self._supervisor_address:
                        raise RuntimeError(
                            "Supervisor address changed during initialization"
                        )

                    with self._supervisor_ref_lock:
                        if self._supervisor_ref is None:
                            self._supervisor_ref = bound_ref
                            self._supervisor_registration_timeout = registration_timeout
                            self._supervisor_ref_address = supervisor_address
                            self._supervisor_ref_generation += 1
                        elif not add_worker or self._registered:
                            return (
                                self._supervisor_ref,
                                self._supervisor_ref_generation,
                            )
                        supervisor_ref = self._supervisor_ref
                        supervisor_address = self._supervisor_ref_address
                        generation = self._supervisor_ref_generation

                assert supervisor_ref is not None
                assert supervisor_address is not None
                if not add_worker:
                    return supervisor_ref, generation

                # Reserve the opted-in hook budget once, leaving the normal
                # initialization allowance for lookup and inventory replay.
                if registration_timeout:
                    deadline.shift(registration_timeout)

                # All registration work runs on the actor loop under one asyncio
                # lock. If the replica set changes while an RPC is in flight,
                # replay serially until the supervisor has the latest snapshot.
                while True:
                    snapshot = WorkerActor._get_registration_snapshot(self)
                    replica_states = snapshot["replica_states"]
                    rejected = await supervisor_ref.add_worker(
                        self.address,
                        **snapshot,
                        **self._ownership_metadata("add_worker"),
                    )
                    status_guard_ref = await xo.actor_ref(
                        address=supervisor_address,
                        uid=StatusGuardActor.default_uid(),
                    )
                    event_collector_ref = await xo.actor_ref(
                        address=supervisor_address,
                        uid=EventCollectorActor.default_uid(),
                    )
                    cache_tracker_ref = await xo.actor_ref(
                        address=supervisor_address,
                        uid=CacheTrackerActor.default_uid(),
                    )
                    if WorkerActor._get_registration_snapshot(self) == snapshot:
                        break

                # No await occurs between the final snapshot check and this
                # publication, so actor-loop model mutations cannot create a
                # stale registered snapshot. Address and generation are checked
                # together to prevent mixing refs from different supervisors.
                with self._supervisor_ref_lock:
                    if (
                        self._supervisor_ref is not supervisor_ref
                        or self._supervisor_ref_generation != generation
                        or self._supervisor_ref_address != supervisor_address
                        or self._supervisor_address != supervisor_address
                    ):
                        raise RuntimeError(
                            "Supervisor reference changed during initialization"
                        )
                    self._status_guard_ref = status_guard_ref
                    self._event_collector_ref = event_collector_ref
                    self._cache_tracker_ref = cache_tracker_ref
                    self._progress_tracker_ref = None
                    self._registered = True
                    self._supervisor_ref_generation += 1
                    generation = self._supervisor_ref_generation

        if replica_states:
            logger.info(
                "Connected to supervisor and replayed %s running model replicas",
                len(replica_states),
            )
        else:
            logger.info("Connected to supervisor as a fresh worker")

        if cache_tracker_ref is not None:
            self._pending_cache_inventory_ref = cache_tracker_ref
            publication = spawn_management_task(
                self, self._record_model_versions_best_effort(cache_tracker_ref)
            )
            if publication is not None:

                def finished(task):
                    if task.cancelled():
                        return
                    try:
                        task.result()
                    except ControlSessionRejected:
                        pass  # The retained intent will be retried under active admission.
                    except Exception:
                        logger.warning(
                            "Cache inventory publication failed", exc_info=True
                        )

                publication.add_done_callback(finished)
        if rejected:
            # In its own task, so that heartbeats go on and no caller cancels it.
            self._stop_rejected_task = spawn_management_task(
                self, self._stop_rejected_replicas(rejected)
            )
        return supervisor_ref, generation

    async def _stop_rejected_replicas(self, replica_uids: List[str]) -> None:
        """Stop recovered replicas that the Supervisor does not take back."""
        async with self._stop_rejected_lock:
            for replica_uid in replica_uids:
                if not self._claimed_replicas.get(replica_uid):
                    # It is gone already. If it is still loading, startup
                    # recovery registers again afterwards.
                    continue
                logger.info(
                    "Supervisor did not take replica %s back, stopping it. "
                    "It may have been deleted or replaced meanwhile",
                    replica_uid,
                )
                model_ref = self._model_uid_to_model[replica_uid]
                try:
                    # Report nothing, the model may run on another worker now.
                    await self._terminate_model(
                        replica_uid, failed_launch_ref=model_ref
                    )
                except Exception:
                    # The next registration tries it again.
                    logger.error(
                        "Failed to stop replica %s", replica_uid, exc_info=True
                    )
                if self._model_uid_to_model.get(replica_uid) is not model_ref:
                    # The Supervisor reserves the model UID until it is told.
                    self._registered = False

    async def _record_model_versions_best_effort(self, cache_tracker_ref):
        try:
            await check_control_session(self)
            if (
                getattr(self, "_control_fence", None) is not None
                and cache_tracker_ref is not self._cache_tracker_ref
            ):
                return
            async with cache_operation_lock(self.address):
                model_version_infos = get_model_version_infos()
                await _bounded_control_report(
                    self,
                    "cache_inventory",
                    lambda: xo.wait_for(
                        cache_tracker_ref.record_model_version(
                            model_version_infos, self.address
                        ),
                        XINFERENCE_TCP_REQUEST_TIMEOUT,
                    ),
                    XINFERENCE_TCP_REQUEST_TIMEOUT,
                )
                await check_control_session(self)
                if (
                    getattr(self, "_pending_cache_inventory_ref", None)
                    is cache_tracker_ref
                ):
                    self._pending_cache_inventory_ref = None
        except asyncio.CancelledError:
            uncertain_cache_workers.add(self.address)
            raise
        except ControlSessionRejected:
            raise
        except Exception:
            uncertain_cache_workers.add(self.address)
            logger.warning(
                "Failed to record model version info to cache tracker; "
                "cache management may be degraded",
                exc_info=True,
            )

    def _clear_unregistered_supervisor_refs(self) -> bool:
        init_lock = self._supervisor_init_lock
        if init_lock is not None and init_lock.locked():
            return False
        with self._supervisor_ref_lock:
            if self._registered:
                return False
            self._supervisor_ref = None
            self._supervisor_ownership_supported = False
            self._supervisor_ref_address = None
            self._status_guard_ref = None  # type: ignore
            self._event_collector_ref = None  # type: ignore
            self._cache_tracker_ref = None  # type: ignore
            self._progress_tracker_ref = None
            self._supervisor_ref_generation += 1
            return True

    def _get_supervisor_ref_generation(
        self, supervisor_ref: xo.ActorRefType
    ) -> Optional[int]:
        with self._supervisor_ref_lock:
            if self._supervisor_ref is supervisor_ref:
                return self._supervisor_ref_generation
            return None

    def _clear_supervisor_refs(
        self,
        expected_supervisor_ref: Optional[xo.ActorRefType] = None,
        expected_generation: Optional[int] = None,
    ) -> bool:
        with self._supervisor_ref_lock:
            if (
                expected_supervisor_ref is not None
                and self._supervisor_ref is not expected_supervisor_ref
            ):
                return False
            if (
                expected_generation is not None
                and self._supervisor_ref_generation != expected_generation
            ):
                return False
            self._supervisor_ref = None
            self._supervisor_ownership_supported = False
            self._supervisor_ref_address = None
            # Reset registration state so the next
            # get_supervisor_ref(add_worker=True) re-runs add_worker. Keep this
            # in sync with _supervisor_ref lifecycle.
            self._registered = False
            self._status_guard_ref = None  # type: ignore
            self._event_collector_ref = None  # type: ignore
            self._cache_tracker_ref = None  # type: ignore
            self._progress_tracker_ref = None
            self._supervisor_ref_generation += 1
            return True

    async def _refresh_supervisor_address(self):
        if self._supervisor_endpoint is None:
            return

        refreshed_address = await asyncio.to_thread(
            lambda: RESTfulClient(
                base_url=self._supervisor_endpoint
            )._get_supervisor_internal_address()
        )
        if refreshed_address != self._supervisor_address:
            logger.info(
                "Refreshed supervisor internal address from %s to %s",
                self._supervisor_address,
                refreshed_address,
            )
        self._supervisor_address = refreshed_address

    def _get_registration_snapshot(self) -> Dict[str, Any]:
        """Tell the Supervisor what runs here, and what is still being recovered."""
        replica_states = self._get_running_replica_states()
        snapshot: Dict[str, Any] = {"replica_states": replica_states}
        running = {state["replica_model_uid"] for state in replica_states}
        recovering = [
            uid for uid in getattr(self, "_claimed_replicas", ()) if uid not in running
        ]
        if recovering:
            # Only Supervisors that grant claims know this argument.
            snapshot["recovering_replica_uids"] = recovering
        return snapshot

    def _get_running_replica_states(
        self, *, include_services=False
    ) -> List[Dict[str, Any]]:
        fence = getattr(self, "_control_fence", None)
        include_services = include_services or bool(
            fence is not None
            and getattr(fence.authority, "include_model_services", False) is True
        )
        replica_states: List[Dict[str, Any]] = []
        for replica_model_uid in sorted(self._model_uid_to_model_spec):
            if replica_model_uid in getattr(
                self, "_scale_in_drains", {}
            ) and self._is_model_recovering(replica_model_uid):
                # The dead donor retains its devices but cannot serve traffic.
                continue
            launch_args = self._model_uid_to_launch_args.get(replica_model_uid, {})
            model_spec = self._model_uid_to_model_spec.get(replica_model_uid, {})
            origin_uid, _ = parse_replica_model_uid(replica_model_uid)
            xavier_config = launch_args.get("xavier_config")
            if not include_services and (
                xavier_config is not None
                or launch_args.get("_nixl_config")
                or launch_args.get("_xavier_cache_config", {}).get("role")
                in ("prefill", "decode")
            ):
                # PD recovery still depends on supervisor-owned routing state,
                # so only replay replicas that the supervisor can reconstruct safely.
                continue
            created_ts = int(launch_args.get("launch_ts") or time.time())
            replica_states.append(
                {
                    "replica_model_uid": replica_model_uid,
                    "n_worker": launch_args.get("n_worker", 1),
                    "shard": launch_args.get("shard", 0),
                    "model_uid": origin_uid,
                    "model_name": model_spec.get(
                        "model_name", launch_args.get("model_name", origin_uid)
                    ),
                    "model_version": model_spec.get(
                        "model_version", launch_args.get("model_version")
                    ),
                    "model_ability": model_spec.get("model_ability", []),
                    "status": LaunchStatus.READY.name,
                    "created_ts": created_ts,
                    "instance_created_ts": created_ts,
                }
            )
            if replica_model_uid in getattr(self, "_claimed_replicas", ()):
                # The Supervisor checks the claim before it publishes the route,
                # every time: its answer can be outdated when it arrives here.
                replica_states[-1]["claimed"] = True
            if self._uses_capability_routing(replica_model_uid):
                status = self._model_uid_to_model_status.get(replica_model_uid)
                replica_states[-1]["inference_capabilities"] = getattr(
                    status, "inference_capabilities", None
                )
            if prefill_routing_enabled(
                launch_args.get("model_engine"), launch_args.get("prefill_admission")
            ):
                replica_states[-1]["prefill_routing"] = True
            policy = launch_args.get(
                "_replica_autoscaling", launch_args.get("_embedding_autoscaling")
            )
            if policy is not None:
                replica_states[-1]["replica_autoscaling"] = policy
                replica_states[-1]["model_type"] = launch_args.get("model_type")
                if "_embedding_autoscaling" in launch_args:
                    replica_states[-1]["embedding_autoscaling"] = policy
        return replica_states

    @staticmethod
    def get_devices_count():
        from ..device_utils import gpu_count

        return gpu_count()

    # §4.3: Worker-side launch_args persistence for auto-recovery.
    def _get_recovery_file_path(self) -> str:
        address = self._recovery_address or self.address
        safe_addr = address.replace(":", "_").replace("/", "_")
        recovery_dir = os.path.join(XINFERENCE_HOME, "worker_recovery", safe_addr)
        return os.path.join(recovery_dir, "models.json")

    def _recovery_args(self, uid: str, args: Dict) -> Dict:
        """Keep the last automatic assignment local to recovery, never scale-up."""
        if args.get("gpu_idx") is not None or (
            uid not in getattr(self, "_recovering_gpu_placements", {})
            and not any(WorkerActor._placement_topology(self))
        ):
            return args
        devices = sorted(
            dev for dev, owners in self._gpu_to_model_uids.items() if uid in owners
        )
        return {**args, "_scheduler_last_gpus": devices} if devices else args

    def _restore_handoff_placements(self) -> None:
        """Reconcile the source's local recovery file with transferred ownership."""
        live = self._model_uid_to_launch_args
        if not live or not self._gpu_to_model_uids:
            return
        saved = self._load_persisted_launch_args()
        if not isinstance(saved, dict):
            return
        # Never import launch arguments from disk. The source's live allocation
        # is authoritative, even when the replacement has no topology data.
        matched = {}
        history: Dict[str, List[int]] = {}
        for uid, record in saved.items():
            args = live.get(uid)
            if (
                not args
                or not isinstance(record, dict)
                or any(
                    args.get(key) != record.get(key)
                    for key in ("model_uid", "model_name", "launch_ts", "gpu_idx")
                )
            ):
                continue
            matched[uid] = args
            previous = record.get("_scheduler_last_gpus")
            if (
                args.get("gpu_idx") is None
                and previous is not None
                and valid_devices(previous)
            ):
                devices = sorted(
                    d for d, owners in self._gpu_to_model_uids.items() if uid in owners
                )
                if devices and devices == sorted(previous):
                    history[uid] = devices
        self._recovering_gpu_placements = history
        # Keep the on-disk pin-first order if the companion file was lost.
        if len(matched) == len(live):
            self._model_uid_to_launch_args = matched

    async def _launch_recovered_model(self, launch_args: Dict):
        """Previously placed replicas can recover without a live topology probe."""
        peft_model_config = launch_args.get("peft_model_config")
        if isinstance(peft_model_config, dict):
            # The recovery file stores the LoRA settings as plain JSON.
            launch_args["peft_model_config"] = PeftModelConfig.from_dict(
                peft_model_config
            )
        devices = launch_args.pop("_scheduler_last_gpus", None)
        launch_args.pop("_scheduler_reserved_gpus", None)
        if launch_args.get("gpu_idx") is not None or not valid_devices(devices):
            return await self.launch_builtin_model(**launch_args)
        uid = launch_args["model_uid"]
        history = self.__dict__.setdefault("_recovering_gpu_placements", {})
        history[uid] = devices
        try:
            return await self.launch_builtin_model(**launch_args)
        except BaseException:
            if history.get(uid) is devices:
                history.pop(uid)
            raise

    def _persist_launch_args(self):
        """Atomically persist current launch_args to disk. Failures are non-blocking."""
        try:
            filepath = self._get_recovery_file_path()
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            # Serialize: filter out non-serializable values
            data = {}
            # A second interruption must not move already replayed replicas
            # behind pending ones and change the next round of automatic picks.
            launch_args = self._model_uid_to_launch_args.copy()
            for uid, args in self._pending_recovery_launch_args.items():
                launch_args.setdefault(uid, args)
            for uid, args in launch_args.items():
                args = WorkerActor._recovery_args(self, uid, args)
                serializable_args = {}
                for k, v in args.items():
                    if isinstance(v, PeftModelConfig):
                        v = v.to_dict()
                    try:
                        json.dumps(v)
                        serializable_args[k] = v
                    except (TypeError, ValueError):
                        serializable_args[k] = str(v)
                data[uid] = serializable_args
            write_recovery(filepath, data)
            logger.debug(
                "Persisted launch_args for %d models to %s", len(data), filepath
            )
        except Exception:
            logger.warning(
                "Failed to persist launch_args, auto-recovery may not work",
                exc_info=True,
            )

    def _remove_persisted_launch_args(self, model_uid: str):
        """Remove a single model from the persisted launch_args file."""
        if model_uid in self._pending_recovery_launch_args:
            self._persist_launch_args()
            return
        try:
            filepath = self._get_recovery_file_path()
            if not os.path.exists(filepath):
                return
            data = read_recovery(filepath)
            if model_uid in data:
                del data[model_uid]
                write_recovery(filepath, data)
        except Exception:
            logger.warning("Failed to update persisted launch_args", exc_info=True)

    def _load_persisted_launch_args(self) -> dict:
        """Load persisted launch_args. Returns empty dict on any error."""
        try:
            filepath = self._get_recovery_file_path()
            if not os.path.exists(filepath):
                return {}
            return read_recovery(filepath)
        except Exception:
            logger.warning(
                "Failed to load persisted launch_args, treating as fresh worker",
                exc_info=True,
            )
            return {}

    async def _try_recover_models(self):
        """
        After connecting to supervisor as a fresh worker, attempt to recover
        previously running models using persisted launch_args.
        Cross-validates with supervisor to avoid rebuilding manually deleted models.
        """
        fence = getattr(self, "_control_fence", None)
        if fence is not None:
            await fence.checkpoint()
            persisted = self._pending_recovery_launch_args.copy()
        else:
            persisted = self._load_persisted_launch_args()
        if not persisted:
            return

        logger.info(
            "Found %d persisted model(s) for recovery, validating with supervisor...",
            len(persisted),
        )
        supervisor_ref = self._supervisor_ref
        if supervisor_ref is None:
            logger.warning("No supervisor ref available, skipping model recovery")
            return

        async def claim(replica_uid: str, args: Dict[str, Any]) -> Optional[bool]:
            """Ask for a replica that went down with the previous process.

            None means that it cannot be claimed.
            """
            if (
                (args.get("n_worker") or 1) > 1
                or args.get("xavier_config")
                or args.get("_xavier_cache_config")
            ):
                # One shard or cache-sharing replica cannot restore a model alone.
                return None
            # A registration that is under way would not report this claim, and
            # the Supervisor would release it again.
            async with getattr(self, "_supervisor_init_lock", None) or asyncio.Lock():
                try:
                    claimed = await xo.wait_for(
                        supervisor_ref.claim_lost_replica(self.address, replica_uid),
                        _SUPERVISOR_INIT_TIMEOUT,
                    )
                except AttributeError:
                    return None  # Older supervisors forget lost models.
                if claimed:
                    self._claimed_replicas[replica_uid] = False
                return claimed

        async def register() -> None:
            # Re-register with supervisor so recovered replicas are added
            # to the routing table. Without this, models recovered on
            # worker restart are invisible to the scheduler and the model
            # disappears when the last pre-existing replica dies.
            try:
                self._registered = False
                await self.get_supervisor_ref(add_worker=True)
                if self._stop_rejected_task is not None:
                    # The next replica may need the devices.
                    await self._stop_rejected_task
                    await self.get_supervisor_ref(add_worker=True)
            except Exception:
                logger.error(
                    "Failed to re-register with supervisor after "
                    "recovering %d model(s)",
                    recovered,
                    exc_info=True,
                )

        recovered = 0
        skipped = 0
        failed = 0
        entries = list(persisted.items())
        has_history = any(
            valid_devices(args.get("_scheduler_last_gpus"))
            for args in persisted.values()
        )
        # Every successful launch persists immediately. Keep unattempted
        # records even for legacy snapshots and missing/damaged placement data.
        if fence is None:
            self._pending_recovery_launch_args = persisted.copy()
        pending = self._pending_recovery_launch_args
        if has_history or any(WorkerActor._placement_topology(self)):
            # Restore hard pins before soft preferences, then legacy auto
            # records. Preserve the original order within each class.
            entries.sort(
                key=lambda item: (
                    item[1].get("gpu_idx") is None,
                    not item[1].get("_scheduler_last_gpus"),
                )
            )
        for saved_uid, saved_args in entries:
            claimed: Optional[bool] = None
            model_ref = None
            model_uid, launch_args = saved_uid, saved_args.copy()
            if fence is not None:
                await fence.checkpoint()
            # Worker restart cannot rebuild the supervisor-owned native PD
            # route. Do not allocate an unregistered replacement replica.
            if launch_args.get("_nixl_config") is not None or launch_args.get(
                "_xavier_cache_config", {}
            ).get("role") in ("prefill", "decode"):
                logger.info(
                    "Skipping native PD replica %s on worker startup", model_uid
                )
                skipped += 1
                pending.pop(saved_uid, None)
                continue
            try:
                # Cross-validate: check if supervisor still knows about this model
                origin_uid, rep_id = parse_replica_model_uid(model_uid)
                try:
                    model_info = await supervisor_ref.describe_model(
                        origin_uid,
                        **({"for_recovery": True} if fence is not None else {}),
                    )
                except ControlSessionRejected:
                    raise
                except TypeError:
                    if fence is not None:
                        raise ControlSessionRejected(
                            "recovery_protocol_unavailable"
                        ) from None
                    model_info = None
                except Exception:
                    model_info = None
                if model_info is None and rep_id == -1:
                    # The recovery file may have been written by a version
                    # that built replica uids as "{uid}-{n}" instead of the
                    # reserved "-rep{n}" suffix. That format is ambiguous
                    # (a bare "llama-2" also matches), so only migrate when
                    # the stripped base uid is a model the supervisor knows.
                    legacy = parse_legacy_replica_model_uid(model_uid)
                    if legacy is not None:
                        try:
                            model_info = await supervisor_ref.describe_model(
                                legacy[0],
                                **({"for_recovery": True} if fence is not None else {}),
                            )
                        except ControlSessionRejected:
                            raise
                        except TypeError:
                            if fence is not None:
                                raise ControlSessionRejected(
                                    "recovery_protocol_unavailable"
                                ) from None
                            model_info = None
                        except Exception:
                            model_info = None
                        if model_info is not None:
                            new_uid = build_replica_model_uid(*legacy)
                            logger.info(
                                "Migrating legacy replica model uid %s -> %s "
                                "for recovery",
                                model_uid,
                                new_uid,
                            )
                            model_uid = new_uid
                            launch_args["model_uid"] = new_uid
                            # A launch persists before wait_for_load. Keep a
                            # single identity even if replay stops in between.
                            pending.pop(saved_uid, None)
                            saved_uid = new_uid
                            pending[saved_uid] = launch_args.copy()
                if fence is not None:
                    await fence.checkpoint()
                else:
                    claimed = True  # Even if the answer gets lost.
                    claimed = await claim(model_uid, launch_args)
                    if claimed and model_info is None:
                        model_info = {}  # It has no replica left.
                if model_info is None:
                    logger.info(
                        "Model %s no longer registered in supervisor, skipping recovery",
                        model_uid,
                    )
                    skipped += 1
                    pending.pop(saved_uid, None)
                    continue

                try:
                    permitted = claimed
                    if claimed is None:
                        permitted = await supervisor_ref.can_recover_model(
                            self.address, model_uid
                        )
                except AttributeError:
                    permitted = (
                        True  # Registration remains compatible with older supervisors.
                    )
                if fence is not None:
                    await fence.checkpoint()
                if not permitted:
                    logger.info(
                        "Model %s is owned by another worker, skipping recovery",
                        model_uid,
                    )
                    skipped += 1
                    pending.pop(saved_uid, None)
                    continue

                logger.info("Recovering model %s ...", model_uid)
                # Remove non-callable keys that may have been serialized
                launch_args.pop("launch_ts", None)
                # Strip test-injected envs from persisted launch_args
                launch_args, _stripped = _strip_test_envs(launch_args)
                _normalize_recovered_placement(launch_args)
                if _stripped:
                    logger.warning(
                        "Stripped test envs on startup recovery for %s: %s",
                        model_uid,
                        sorted(_stripped),
                    )
                if fence is None or model_uid not in self._model_uid_to_model:
                    await WorkerActor._launch_recovered_model(self, launch_args)
                if claimed:
                    model_ref = self._model_uid_to_model.get(model_uid)
                # Mark the recovered replica ready, mirroring the normal launch
                # path. Same gap as recover_model: launch_builtin_model leaves
                # model_state="loading"; without this, models recovered on worker
                # restart stay "loading" forever. Idempotent if the supervisor
                # also reconciles on reconnect.
                await self.wait_for_load(model_uid)
                if fence is not None:
                    await fence.checkpoint()
                recovered += 1
            except ControlSessionRejected:
                # Keep this entry and all unattempted entries. Launch rollback
                # must not delete their saved intent when authority changes.
                self._persist_launch_args()
                raise
            except Exception:
                logger.error(
                    "Failed to recover model %s, continuing with others",
                    model_uid,
                    exc_info=True,
                )
                failed += 1
            pending.pop(saved_uid, None)
            if claimed:
                if (
                    model_ref is not None
                    and self._model_uid_to_model.get(model_uid) is model_ref
                ):
                    self._claimed_replicas[model_uid] = True
                else:
                    # It failed. A new launch may already use the UID.
                    self._claimed_replicas.pop(model_uid, None)
                # Serve the model now, or let others launch it if it failed.
                await register()

        logger.info(
            "Model recovery complete: recovered=%d, skipped=%d, failed=%d",
            recovered,
            skipped,
            failed,
        )
        # Update persisted file to reflect current state
        self._persist_launch_args()

        if recovered > 0:
            await register()

    @log_sync(logger=logger)
    def get_model_count(self) -> int:
        return len(self._model_uid_to_model)

    @log_sync(logger=logger)
    def get_launch_args(self, model_uid: str) -> Optional[Dict]:
        """Return the cached launch args for a given replica model_uid.

        Used by the supervisor to retrieve the original launch parameters
        when adding a new replica to a running model (scale-up).
        """
        return self._model_uid_to_launch_args.get(model_uid)

    async def is_model_vllm_backend(self, model_uid: str) -> bool:
        _model_uid, _ = parse_replica_model_uid(model_uid)
        if getattr(self, "_control_fence", None) is None:
            supervisor_ref = await self.get_supervisor_ref()
        else:
            supervisor_ref, _ = await self._get_supervisor_ref_with_generation(
                add_worker=False
            )
        model_ref = await supervisor_ref.get_model(_model_uid)
        return await model_ref.is_vllm_backend()

    def _exclusive_gpu_allocations(self) -> Dict[int, str]:
        # Handoff restores launch arguments and device allocations. Recover
        # exclusivity from that state without changing the handoff protocol.
        launch_args = getattr(self, "_model_uid_to_launch_args", {})
        exclusive = dict(getattr(self, "_exclusive_gpu_to_model_uid", {}))

        def restore(device: int, model_uid: str, model_type: Optional[str]) -> None:
            policy = launch_args.get(model_uid, {}).get("_replica_autoscaling")
            if (
                policy is not None
                and (model_type or "").lower() == "llm"
                and not policy.get("allow_gpu_sharing", False)
            ):
                exclusive[device] = model_uid

        for index, allocated in self._gpu_to_model_uids.items():
            for model_uid in allocated:
                restore(
                    index, model_uid, launch_args.get(model_uid, {}).get("model_type")
                )
        for index, explicit in self._user_specified_gpu_to_model_uids.items():
            for model_uid, model_type in explicit:
                restore(index, model_uid, model_type)
        # Pending cleanup has no launch arguments. Keep its devices out of
        # new allocations, including shared placements after Worker handoff.
        for uid, owner in weight_owners(self).items():
            if owner.cleanup_pending:
                exclusive.update(dict.fromkeys(map(int, owner.devices), uid))
        return exclusive

    def _placement_topology(self) -> Tuple[Dict[int, int], GpuLinks]:
        """Expose the same opt-in hints to local and Supervisor scheduling.

        A topology cached for process binding alone must stay private.
        Interconnect scoring also uses NUMA as its fallback.
        """
        links_enabled = os.getenv(GPU_TOPOLOGY_ENV) == "1"
        if not links_enabled and os.getenv(NUMA_AWARE_ENV) != "1":
            return {}, {}
        nodes = getattr(self, "_gpu_numa_nodes", {})
        return nodes, getattr(self, "_gpu_links", {}) if links_enabled else {}

    @management_operation
    def allocate_devices(
        self,
        model_uid: str,
        n_gpu: int,
        allowed_devices: Optional[List[int]] = None,
        require_exclusive: bool = False,
    ) -> List[int]:
        total_devices = (
            self._total_gpu_devices if allowed_devices is None else allowed_devices
        )
        exclusive = WorkerActor._exclusive_gpu_allocations(self)
        total_devices = [device for device in total_devices if device not in exclusive]
        numa_nodes, links = WorkerActor._placement_topology(self)
        previous = getattr(self, "_recovering_gpu_placements", {}).get(model_uid)
        use_topology = False
        pending: Dict[int, int] = {}
        if numa_nodes or links:
            launch = self._model_uid_launching_guard.get(model_uid)
            args = (launch.payload if launch else None) or {}
            # An old Supervisor cannot report a sibling's explicit pins.
            # Preserve its order for unnegotiated single-Worker launches.
            # Shards cannot carry per-replica placements.
            negotiated = (
                launch is None
                or "_scheduler_reserved_gpus" in args
                or (args.get("n_worker") or 1) > 1
            )
            use_topology = (
                negotiated
                and n_gpu > 1
                and can_use_numa_topology(
                    args, args.get("envs"), os.getenv("CUDA_DEVICE_ORDER")
                )
            )
            # Compare by replica UID: a parallel launch may already have
            # claimed its pin. Never count both its promise and its live slot.
            reservations = args.get("_scheduler_reserved_gpus") or {}
            if isinstance(reservations, list):
                reservations = {"": reservations}
            for owner, pins in reservations.items():
                for dev in pins:
                    if not any(
                        uid == owner
                        for uid, _ in self._user_specified_gpu_to_model_uids.get(
                            dev, ()
                        )
                    ):
                        pending[dev] = pending.get(dev, 0) + 1
            if pending and (require_exclusive or not self._allow_multi_replica_per_gpu):
                total_devices = [dev for dev in total_devices if dev not in pending]
            previous = previous or args.get("_scheduler_last_gpus")
        preferred = None
        if (
            previous is not None
            and valid_devices(previous)
            and len(previous) == n_gpu
            and all(
                dev in self._total_gpu_devices
                and dev in total_devices
                and dev not in pending
                and not self._gpu_to_model_uids.get(dev)
                and not self._user_specified_gpu_to_model_uids.get(dev)
                for dev in previous
            )
        ):
            preferred = previous
        if n_gpu > len(total_devices):
            raise RuntimeError("Requested GPUs exceed the number of available devices")

        # Exclusive launches and Workers with GPU sharing disabled use idle GPUs.
        if require_exclusive or not self._allow_multi_replica_per_gpu:
            occupied_devices: Set[int] = set()
            for dev, model_uids in self._gpu_to_model_uids.items():
                if model_uids:
                    occupied_devices.add(dev)
            for dev, model_infos in self._user_specified_gpu_to_model_uids.items():
                if model_infos:
                    occupied_devices.add(dev)
            available_devices = [
                dev for dev in total_devices if dev not in occupied_devices
            ]
            if n_gpu > len(available_devices):
                raise RuntimeError("No available slot found for the model")
            selected_devices = available_devices[:n_gpu]
            if preferred:
                selected_devices = preferred
            elif use_topology:
                selected_devices = select_gpu_group(
                    [(0, dev) for dev in available_devices], n_gpu, numa_nodes, links
                ).devices
            for dev in selected_devices:
                self._gpu_to_model_uids[int(dev)].add(model_uid)
            if require_exclusive:
                self._exclusive_gpu_to_model_uid.update(
                    dict.fromkeys(selected_devices, model_uid)
                )
            return sorted(selected_devices)

        # Default: allow multi-tenant GPUs, pick least-loaded devices.
        gpu_loads: List[Tuple[int, int, int]] = []
        for dev in total_devices:
            running_models = len(self._gpu_to_model_uids.get(dev, set()))
            load = running_models + len(
                self._user_specified_gpu_to_model_uids.get(dev, set())
            )
            # Prefer devices with fewer existing model processes when loads tie
            gpu_loads.append((load + pending.get(dev, 0), running_models, dev))

        gpu_loads.sort()
        if preferred:
            devices = preferred
        elif use_topology:
            devices = select_gpu_group(gpu_loads, n_gpu, numa_nodes, links).devices
        else:
            devices = [dev for _, _, dev in gpu_loads[: max(0, n_gpu)]]

        for dev in devices:
            self._gpu_to_model_uids[int(dev)].add(model_uid)

        return sorted(devices)

    @management_operation
    async def allocate_devices_with_gpu_idx(
        self,
        model_uid: str,
        model_type: str,
        gpu_idx: List[int],
        allowed_devices: Optional[List[int]] = None,
        require_exclusive: bool = False,
    ) -> List[int]:
        """
        When user specifies the gpu_idx, allocate models on user-specified GPUs whenever possible
        """
        # must be subset of total devices visible to this worker
        if not set(gpu_idx) <= set(self._total_gpu_devices):
            raise ValueError(
                f"Worker {self.address} cannot use the GPUs with these indexes: {gpu_idx}. "
                f"Worker {self.address} can only see these GPUs: {self._total_gpu_devices}."
            )
        if allowed_devices is not None and not set(gpu_idx) <= set(allowed_devices):
            raise ValueError(
                "Requested GPUs are excluded by the worker resource policy"
            )
        exclusive = WorkerActor._exclusive_gpu_allocations(self)
        for idx in gpu_idx:
            if idx in exclusive:
                raise RuntimeError(f"GPU index {idx} is reserved exclusively")

            existing_model_uids = []
            if idx in self._gpu_to_model_uids:
                for rep_uid in self._gpu_to_model_uids[idx]:
                    existing_model_uids.append(rep_uid)
            if (require_exclusive or not self._allow_multi_replica_per_gpu) and (
                existing_model_uids
                or len(self._user_specified_gpu_to_model_uids.get(idx, set())) > 0
            ):
                reason = (
                    "multi-replica-per-GPU is disabled"
                    if not self._allow_multi_replica_per_gpu
                    else "this allocation requires an exclusive GPU"
                )
                raise RuntimeError(
                    f"GPU index {idx} has been occupied with models: {existing_model_uids}, "
                    f"and {reason}."
                )

            if existing_model_uids:
                logger.warning(
                    f"WARNING!!! GPU index {idx} has been occupied "
                    f"with these models on it: {existing_model_uids}"
                )

        for idx in gpu_idx:
            self._user_specified_gpu_to_model_uids[idx].add((model_uid, model_type))
        if require_exclusive:
            self.__dict__.setdefault("_exclusive_gpu_to_model_uid", {}).update(
                dict.fromkeys(gpu_idx, model_uid)
            )
        return sorted(gpu_idx)

    def get_extension_resources(self) -> Dict[str, Any]:
        from ..extensions import worker_extension_metadata

        return {
            "address": self.address,
            "gpu_devices": list(self._total_gpu_devices),
            "extensions": worker_extension_metadata(),
            "metrics_exporter": self._metrics_exporter_endpoint,
            "worker_id": os.environ.get("XINFERENCE_WORKER_NAME"),
        }

    async def _get_allowed_gpu_devices(self) -> Optional[List[int]]:
        from ..extensions import get_extensions

        if not get_extensions():
            return None
        if getattr(self, "_control_fence", None) is None:
            supervisor = await self.get_supervisor_ref()
        else:
            supervisor, _ = await self._get_supervisor_ref_with_generation(
                add_worker=False
            )
        return await supervisor.get_worker_resource_policy(self.address)

    @log_async(logger=logger)
    async def get_gpu_allocation_status(
        self, include_memory: bool = False
    ) -> Dict[str, Any]:
        """Return current device allocation snapshot for scheduling/diagnostics."""
        allowed = await self._get_allowed_gpu_devices()
        if include_memory:
            from ..device_utils import get_available_device

            memory = await WorkerActor._replica_memory_snapshot(self)
            device = get_available_device()
        else:
            memory, device = None, None
        total = list(self._total_gpu_devices) if allowed is None else allowed
        result = {
            "total": total,
            "models": {int(k): list(v) for k, v in self._gpu_to_model_uids.items()},
            "user_specified": {
                int(k): [list(t) for t in v]
                for k, v in self._user_specified_gpu_to_model_uids.items()
            },
            "allow_multi_replica_per_gpu": self._allow_multi_replica_per_gpu,
            "exclusive": list(WorkerActor._exclusive_gpu_allocations(self)),
        }
        nodes, links = WorkerActor._placement_topology(self)
        topology: Dict[str, Any] = {}
        if links:
            visible = set(total)
            topology["gpu_links"] = {
                dev: {
                    peer: strength for peer, strength in row.items() if peer in visible
                }
                for dev, row in links.items()
                if dev in visible
            }
        if nodes:
            topology["numa_nodes"] = {dev: nodes[dev] for dev in total if dev in nodes}
        if topology:
            topology["cuda_device_order"] = os.getenv("CUDA_DEVICE_ORDER")
            topology["reservation_version"] = GPU_RESERVATION_VERSION
            result["scheduler_topology"] = topology
        if memory is not None:
            result.update(memory=memory, device=device)
        return result

    async def _replica_memory_snapshot(self) -> Dict[str, Any]:
        from .model_recommendation import recommendation_memory_snapshot

        # Keep the full budget until READY or cleanup. The snapshot may already
        # reflect part of a loading process's usage, but it cannot reliably
        # attribute that usage to a reservation, especially on shared devices.
        # Legacy launches without a budget rely on normal engine allocation.
        memory = await asyncio.to_thread(recommendation_memory_snapshot)
        gpu_available = memory.get("gpu_available_mib", {})
        for devices, mib in getattr(self, "_pending_replica_memory", {}).values():
            if not devices and "host_available_mib" in memory:
                memory["host_available_mib"] -= mib
            for device in devices:
                key = f"gpu-{device}"
                if key in gpu_available:
                    gpu_available[key] -= mib
        return memory

    async def resolve_download_hub(
        self, download_hub: Optional[str], model_path: Optional[str] = None
    ) -> Optional[str]:
        """Resolve a launch's hub using this worker's local environment."""
        return resolve_model_download_hub(download_hub, model_path)

    async def resolve_decision_model_version(self, model_version: str) -> Tuple:
        from .utils import parse_model_version

        return parse_model_version(model_version, "decision")

    @management_cleanup
    def release_devices(self, model_uid: str):
        WorkerActor._release_devices(self, model_uid)

    def _release_devices(self, model_uid: str) -> None:
        getattr(self, "_recovering_gpu_placements", {}).pop(model_uid, None)
        getattr(self, "_pending_replica_memory", {}).pop(model_uid, None)
        exclusive = getattr(self, "_exclusive_gpu_to_model_uid", {})
        for device in [index for index, uid in exclusive.items() if uid == model_uid]:
            del exclusive[device]
        for dev, model_uids in list(self._gpu_to_model_uids.items()):
            if model_uid in model_uids:
                model_uids.remove(model_uid)
                if not model_uids:
                    del self._gpu_to_model_uids[dev]

        # check user-specified slots
        for dev in self._user_specified_gpu_to_model_uids:
            model_infos = list(
                filter(
                    lambda x: x[0] == model_uid,
                    self._user_specified_gpu_to_model_uids[dev],
                )
            )
            for model_info in model_infos:
                self._user_specified_gpu_to_model_uids[dev].remove(model_info)

    async def _ensure_subpool_monitor(self):
        # The worker main pool is created with n_process=0, so xoscar's
        # start_monitor() (called once in start()) is a no-op because its guard
        # `and self.sub_processes` is empty at that point; monitor_sub_pools
        # therefore never runs and subprocess deaths (OOM / crash / kill) go
        # undetected and unrecovered. After every append_sub_pool the new
        # subpool is already in sub_processes, so calling start_monitor() again
        # here actually starts the monitor loop. start_monitor has its own
        # `_monitor_task is None` guard, so this is idempotent: at most one
        # monitor task per worker process.
        await self._main_pool.start_monitor()

    def _retained_subpool_pids(self) -> Set[int]:
        return (
            {
                process.pid
                for process in getattr(self._main_pool, "sub_processes", {}).values()
                if process is not None and process.pid is not None
            }
            | {pid for pids in self._model_uid_to_subpool_pids.values() for pid in pids}
            | _descendant_pids(owner_pids(self))
        )

    async def _create_rank_pools(
        self,
        rank_count: int,
        env: Dict[str, str],
        start_python: Optional[str],
        model_uid: str,
        rollback_addresses: List[str],
    ) -> List[str]:
        first_rank = len(rollback_addresses)
        # Pool creation already takes a worker-wide lock. Record each returned
        # address before another await can fail or cancel the launch.
        for local_rank in range(rank_count):
            address = await self._append_sub_pool_protected(
                env=env.copy(),
                start_python=start_python,
                model_uid=model_uid,
                rank=(local_rank, rank_count),
            )
            rollback_addresses.append(address)
        await self._ensure_subpool_monitor()
        return rollback_addresses[first_rank:]

    def _model_numa_node(
        self,
        model_uid: str,
        env: Dict[str, str],
        rank: Optional[Tuple[int, int]] = None,
    ) -> Optional[int]:
        """Resolve a primary model process or an explicitly managed local rank."""
        nodes = getattr(self, "_gpu_numa_nodes", {})
        switch = RANK_NUMA_BIND_ENV if rank is not None else NUMA_BIND_ENV
        if not nodes or os.getenv(switch) != "1":
            return None
        launch = self._model_uid_launching_guard.get(model_uid)
        args = (
            launch.payload if launch else self._model_uid_to_launch_args.get(model_uid)
        )
        if not args or args.get("numa_bind") is not None:
            return None
        order = os.getenv("CUDA_DEVICE_ORDER")
        if not can_use_numa_topology(args, env, order):
            return None
        engine = (args.get("model_engine") or "").strip().lower().replace("_", "-")
        if engine in ("sglang", "vllm-omni", "sglang-omni"):
            return None
        if rank is not None:
            # Only Xoscar-created GPU processes have this rank. Keep the full
            # mask: the executor indexes it with local_rank on each worker.
            local_rank, count = rank
            ids = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if (
                len(ids) != count
                or len(set(ids)) != count
                or not all(i.isdecimal() and int(i) in nodes for i in ids)
                or not can_use_numa_topology(args, args.get("envs"), order)
            ):
                return None
            return nodes[int(ids[local_rank])]
        # Never constrain an engine launcher or its native subprocesses.
        if engine == "vllm" or args.get("n_worker", 1) != 1:
            return None
        # A reload may omit variables identical to the parent environment.
        visible = env.get("CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES", ""))
        if "," not in visible:
            return nodes.get(int(visible)) if visible.isdecimal() else None

        # Transformers can manage several GPUs in one process. Bind only if
        # every visible device has the same known local node, even on reload.
        if engine != "transformers" or not can_use_numa_topology(
            args, args.get("envs"), order
        ):
            return None
        ids = visible.split(",")
        if len(ids) != len(set(ids)):
            return None
        # Match the Worker's canonical CUDA ordinals without rewriting the mask.
        by_id = {str(device): node for device, node in nodes.items()}
        group_nodes = {by_id.get(device) for device in ids}
        return group_nodes.pop() if len(group_nodes) == 1 else None

    async def _append_sub_pool_protected(
        self,
        env: Optional[Dict[str, str]] = None,
        start_python: Optional[str] = None,
        model_uid: str = "",
        external_address: Optional[str] = None,
        rank: Optional[Tuple[int, int]] = None,
    ) -> str:
        """Append a sub-pool under _subpool_creation_lock with a launch timeout.

        All append_sub_pool call sites must route through this helper so they
        are uniformly protected against (H3) concurrent fork+GIL deadlock and
        (C) single-fork CUDA-init hang. The lock serializes only the
        append_sub_pool call (milliseconds), not download/load.

        On timeout, leftover start_sub_pool children (PPID == this worker) are
        SIGKILLed best-effort and asyncio.TimeoutError is re-raised so the
        caller can run its own failure-path cleanup (e.g. release_devices).
        env keys are logged (never values) because env may carry secrets.
        """
        pool_kwargs: Dict[str, Any] = (
            {} if external_address is None else {"external_address": external_address}
        )
        if model_uid:
            # Apply the model process identity to rank and generation subpools
            # as well as to the primary replica.
            env = {**(env or {}), "XINFERENCE_MODEL_UID": model_uid}
            node = WorkerActor._model_numa_node(self, model_uid, env, rank)
            if node is not None:
                # Xoscar imports preloaded modules in the new interpreter before
                # it accepts actors. Never alter the shared Worker's affinity.
                env["_XINFERENCE_NUMA_NODE"] = str(node)
                pool_kwargs["modules"] = ["xinference.core._numa_bootstrap"]
        async with self._subpool_creation_lock:
            # A failed candidate spawn must never reap pools that were already
            # serving before this call, even if their bootstrap command matches.
            protected_pids = {
                process.pid
                for process in getattr(self._main_pool, "sub_processes", {}).values()
                # In-process xoscar test pools do not have OS process handles.
                if process is not None
            }
            try:
                return await xo.wait_for(
                    self._main_pool.append_sub_pool(
                        env=env, start_python=start_python, **pool_kwargs
                    ),
                    timeout=XINFERENCE_SUBPOOL_LAUNCH_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error(
                    "Subpool creation timed out after %ss for model %s "
                    "(likely fork-unsafe state in worker; restart worker to "
                    "recover). start_python=%s, env_keys=%s",
                    XINFERENCE_SUBPOOL_LAUNCH_TIMEOUT,
                    model_uid,
                    start_python,
                    sorted(env.keys()) if env else [],
                )
                # Kill leftover sub_pool child processes. xo.wait_for only
                # cancels the future; the forked child may still be alive
                # holding GPU memory. Match PPID == this worker's pid and
                # cmdline containing start_sub_pool. Best-effort.
                try:
                    import psutil

                    _my_pid = os.getpid()
                    for _p in psutil.process_iter(["pid", "ppid", "cmdline"]):
                        _info = _p.info
                        if _info["ppid"] != _my_pid or _info["pid"] in protected_pids:
                            continue
                        _cmd = " ".join(_info.get("cmdline") or []).lower()
                        if "start_sub_pool" in _cmd:
                            try:
                                _p.kill()
                                logger.warning(
                                    "Killed leftover sub_pool process after "
                                    "timeout: pid=%s",
                                    _info["pid"],
                                )
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                continue
                except Exception:
                    logger.debug(
                        "Failed to kill leftover sub_pool process",
                        exc_info=True,
                    )
                raise

    async def _allocate_subpool_devices(
        self,
        model_uid: str,
        model_type: Optional[str] = None,
        n_gpu: Optional[Union[int, str]] = "auto",
        gpu_idx: Optional[List[int]] = None,
        env: Optional[Dict[str, str]] = None,
        require_exclusive_gpu: bool = False,
    ) -> Tuple[Dict[str, str], List[str]]:
        """Reserve GPU devices for a model launch and build the sub-pool env.

        Split out of _create_subpool so callers can reserve devices before a
        lengthy preparation phase (model download, virtualenv install).
        allocate_devices/allocate_devices_with_gpu_idx record the reservation
        synchronously in self._gpu_to_model_uids /
        self._user_specified_gpu_to_model_uids. Concurrent launches (up to
        XINFERENCE_MAX_CONCURRENT_LAUNCHES) must see that reservation
        immediately for idle-first placement and multi-replica load
        balancing to work; deferring allocation until after preparation lets
        them all race for the same "idle" GPU snapshot instead.
        """
        from ..extensions import get_extensions

        allowed_devices = (
            await self._get_allowed_gpu_devices() if get_extensions() else None
        )
        env = {} if env is None else env
        devices = []
        env_name = get_available_device_env_name() or "CUDA_VISIBLE_DEVICES"
        if gpu_idx is None:
            if isinstance(n_gpu, int) or (n_gpu == "auto" and gpu_count() > 0):
                # Currently, n_gpu=auto means using 1 GPU
                gpu_cnt = n_gpu if isinstance(n_gpu, int) else 1
                devices = self.allocate_devices(
                    model_uid=model_uid,
                    n_gpu=gpu_cnt,
                    allowed_devices=allowed_devices,
                    require_exclusive=require_exclusive_gpu,
                )
                env[env_name] = ",".join([str(dev) for dev in devices])
                logger.debug(f"GPU selected: {devices} for model {model_uid}")
            if n_gpu is None:
                env[env_name] = "-1"
                logger.debug(f"GPU disabled for model {model_uid}")
        else:
            assert isinstance(gpu_idx, list)
            devices = await self.allocate_devices_with_gpu_idx(
                model_uid,
                model_type,  # type: ignore[arg-type]
                gpu_idx,
                allowed_devices=allowed_devices,
                require_exclusive=require_exclusive_gpu,
            )
            env[env_name] = ",".join([str(dev) for dev in devices])

        # Keep the launch identity with the allocated environment.
        env["XINFERENCE_MODEL_UID"] = model_uid

        return env, [str(dev) for dev in devices]

    async def _allocate_replica_with_memory(
        self, model_uid, model_type, n_gpu, gpu_idx, env, require_exclusive, memory_mib
    ) -> Tuple[Dict[str, str], List[str]]:
        """Admit against a budget in MiB for each selected GPU, or for the CPU host.

        Shared replicas must separately configure engine limits such as vLLM
        gpu_memory_utilization and SGLang mem_fraction_static.
        """
        async with self._replica_memory_lock:
            memory = await WorkerActor._replica_memory_snapshot(self)
            if gpu_idx:
                free = memory.get("gpu_available_mib", {})
                available = [free.get(f"gpu-{device}", 0) for device in gpu_idx]
            elif n_gpu is None:
                available = [memory.get("host_available_mib", 0)]
            else:
                raise ValueError(
                    "A memory budget requires a resolved replica placement"
                )
            if any(value < memory_mib for value in available):
                raise RuntimeError("Insufficient available memory for the replica")
            result = await self._allocate_subpool_devices(
                model_uid,
                model_type,
                n_gpu=n_gpu,
                gpu_idx=gpu_idx,
                env=env,
                require_exclusive_gpu=require_exclusive,
            )
            self._pending_replica_memory[model_uid] = (gpu_idx or [], memory_mib)
            return result

    async def _spawn_subpool(
        self,
        model_uid: str,
        env: Dict[str, str],
        devices: List[str],
        start_python: Optional[str] = None,
        external_address: Optional[str] = None,
    ) -> str:
        """Spawn the model sub-pool process for devices already reserved by
        _allocate_subpool_devices."""
        # H2: pre-launch VRAM recheck. _cleanup_gpu_orphans_on_startup runs at
        # worker start, but orphans may appear between startup and this launch
        # (e.g. another worker on the same host died). If free VRAM on the
        # target GPUs is below the ready ratio, scan for PPID==1 vLLM orphans
        # and SIGKILL them, then poll VRAM release. PPID==1 (not the diff
        # heuristic used by _kill_orphan_gpu_pids) avoids mis-killing another
        # live worker's vLLM processes on shared GPUs. Best-effort: any error
        # is logged and the launch proceeds (the timeout below is the backstop).
        _target_device_ints = [int(d) for d in devices] if devices else []
        from ..extensions import get_extensions

        # Preparation/download may outlive the admission snapshot. Revalidate
        # before touching GPUs or spawning; outer launch cleanup releases any
        # reservations if the distribution rejects this operation.
        if get_extensions():
            allowed_devices = await self._get_allowed_gpu_devices()
            if allowed_devices is not None and not set(_target_device_ints) <= set(
                allowed_devices
            ):
                raise ValueError(
                    "Reserved GPUs are excluded by the worker resource policy"
                )
        if _target_device_ints:
            try:
                _free_ratio = _snapshot_gpu_free_ratio(_target_device_ints)
                if 0 <= _free_ratio < _VRAM_READY_RATIO:
                    logger.warning(
                        "Pre-launch VRAM low for model %s on GPUs %s: "
                        "free_ratio=%.2f (target %.2f), scanning for orphans",
                        model_uid,
                        _target_device_ints,
                        _free_ratio,
                        _VRAM_READY_RATIO,
                    )
                    _killed = await _kill_gpu_orphans_by_ppid(
                        _target_device_ints,
                        model_uid=model_uid,
                        protected_pids=self._retained_subpool_pids(),
                    )
                    if _killed:
                        logger.warning(
                            "Pre-launch killed %d GPU orphan(s) for model %s: %s",
                            len(_killed),
                            model_uid,
                            _killed,
                        )
                        _vram_deadline = time.monotonic() + _VRAM_RECLAIM_TIMEOUT
                        while time.monotonic() < _vram_deadline:
                            await asyncio.sleep(1.0)
                            _free_ratio = _snapshot_gpu_free_ratio(_target_device_ints)
                            if _free_ratio < 0 or _free_ratio >= _VRAM_READY_RATIO:
                                break
                        logger.info(
                            "Pre-launch VRAM after cleanup for model %s: "
                            "free_ratio=%.2f",
                            model_uid,
                            _free_ratio,
                        )
            except Exception:
                logger.debug(
                    "Pre-launch VRAM check failed for model %s",
                    model_uid,
                    exc_info=True,
                )

        # VRAM reclamation can await for several seconds; admission may have
        # changed during cleanup, so check again before creating the process.
        if get_extensions():
            allowed_devices = await self._get_allowed_gpu_devices()
            if allowed_devices is not None and not set(_target_device_ints) <= set(
                allowed_devices
            ):
                raise ValueError(
                    "Reserved GPUs are excluded by the worker resource policy"
                )

        # H3 + C: serialize sub-pool creation and bound it with a timeout.
        # H3: append_sub_pool has no internal lock; concurrent fork+exec
        # deadlocks on fork+GIL and blocks the event loop, which also
        # disables the xo.wait_for timeout callback. The asyncio.Lock
        # serializes only append_sub_pool (milliseconds), not download/load.
        # C: a single fork that deadlocks in CUDA init would otherwise hang
        # the actor forever. xo.wait_for raises asyncio.TimeoutError after
        # XINFERENCE_SUBPOOL_LAUNCH_TIMEOUT; we clean up and re-raise so the
        # supervisor's _workers_launching counter decrements.
        logger.debug(
            "Creating subpool for model %s, start_python=%s, env_keys=%s",
            model_uid,
            start_python,
            sorted(env.keys()) if env else [],
        )
        try:
            subpool_address = await self._append_sub_pool_protected(
                env=env,
                start_python=start_python,
                model_uid=model_uid,
                external_address=external_address,
            )
        except asyncio.TimeoutError:
            # Release devices allocated above; otherwise the GPU allocation
            # table leaks and the next launch on the same GPUs reports them
            # as occupied. (Leftover-child kill is handled inside the helper.)
            if model_uid not in weight_owners(self):
                self.release_devices(model_uid=model_uid)
            raise
        await self._ensure_subpool_monitor()
        return subpool_address

    async def _create_subpool(
        self,
        model_uid: str,
        model_type: Optional[str] = None,
        n_gpu: Optional[Union[int, str]] = "auto",
        gpu_idx: Optional[List[int]] = None,
        env: Optional[Dict[str, str]] = None,
        start_python: Optional[str] = None,
    ) -> Tuple[str, List[str]]:
        """Allocate devices and spawn the sub-pool in one call.

        Convenience wrapper combining _allocate_subpool_devices and
        _spawn_subpool for callers that don't need to split allocation from
        spawning (e.g. launch paths with no intervening preparation phase).
        """
        subpool_env, devices = await self._allocate_subpool_devices(
            model_uid, model_type, n_gpu=n_gpu, gpu_idx=gpu_idx, env=env
        )
        subpool_address = await self._spawn_subpool(
            model_uid, subpool_env, devices, start_python=start_python
        )
        return subpool_address, devices

    def _check_model_is_valid(self, model_name: str, model_format: Optional[str]):
        # baichuan-base and baichuan-chat depend on `cpm_kernels` module,
        # but `cpm_kernels` cannot run on Darwin system.
        if platform.system() == "Darwin" and model_format == "pytorch":
            if "baichuan" in model_name:
                raise ValueError(f"{model_name} model can't run on Darwin system.")

    @log_sync(logger=logger)
    @management_operation
    async def register_model(
        self,
        model_type: str,
        model: str,
        persist: bool,
        *,
        registration_id: Optional[str] = None,
    ):
        # TODO: centralized model registrations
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
            # to enable trust_remote_code. This mirrors the same
            # reset in Supervisor.register_model, needed here too
            # since a supervisor forwards raw registrations to a
            # specific worker via worker_ip.
            if hasattr(model_spec, "is_builtin"):
                model_spec.is_builtin = False
            async with cache_operation_lock(self.address):
                try:
                    register_fn(model_spec, persist)
                    await publish_registered_cache(
                        self._cache_tracker_ref,
                        self.address,
                        model_type,
                        model_spec,
                        generate_fn,
                    )
                except (Exception, asyncio.CancelledError):
                    await finish_before_cancelling(
                        unregister_registered_cache(
                            self._cache_tracker_ref,
                            self.address,
                            self._custom_register_type_to_cls,
                            model_type,
                            model_spec.model_name,
                            expected_spec=model_spec,
                            inventory_pending=bool(
                                getattr(self, "_pending_cache_inventory_ref", None)
                            ),
                        )
                    )
                    raise
                if registration_id is not None:
                    if not hasattr(self, "_cache_registration_attempts"):
                        self._cache_registration_attempts = {}
                    self._cache_registration_attempts[
                        (model_type, model_spec.model_name)
                    ] = (
                        registration_id,
                        model_spec,
                    )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    @log_sync(logger=logger)
    @management_operation
    async def unregister_model(
        self, model_type: str, model_name: str, *, registration_id: Optional[str] = None
    ):
        # TODO: centralized model registrations
        if model_type in self._custom_register_type_to_cls:
            async with cache_operation_lock(self.address):
                key = (model_type, model_name)
                attempts = getattr(self, "_cache_registration_attempts", {})
                expected_spec = None
                if registration_id is not None:
                    attempt = attempts.get(key)
                    if attempt is None or attempt[0] != registration_id:
                        return
                    expected_spec = attempt[1]
                try:
                    await finish_before_cancelling(
                        unregister_registered_cache(
                            self._cache_tracker_ref,
                            self.address,
                            self._custom_register_type_to_cls,
                            model_type,
                            model_name,
                            expected_spec=expected_spec,
                            inventory_pending=bool(
                                getattr(self, "_pending_cache_inventory_ref", None)
                            ),
                        )
                    )
                finally:
                    attempts.pop(key, None)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    @log_async(logger=logger, ignore_kwargs=["catalog"])
    @management_operation
    async def update_model_type(
        self,
        model_type: str,
        commit: str,
        *,
        catalog: List[Dict[str, Any]],
        model_name: Optional[str] = None,
    ) -> None:
        """Validate and install the GitHub catalog resolved by the Supervisor."""
        from importlib import import_module

        from .._model_catalog import MODEL_KINDS, model_package_name
        from .exceptions import ModelCatalogUpdateError
        from .model_catalog import github_catalog_path, store_model_catalog

        model_type = model_type.lower()
        if model_type not in MODEL_KINDS:
            raise ValueError(f"Unsupported catalog type: {model_type}")

        module = import_module(f"xinference.model.{model_package_name(model_type)}")
        loop = asyncio.get_running_loop()

        async def publish(reload: Callable[[], None]) -> None:
            reload()

        def reload_on_actor_loop(reload: Callable[[], None]) -> None:
            # The installing thread holds the file lock until the reload
            # returns, so a failed publication can still restore the previous
            # catalog before another process merges against it.
            asyncio.run_coroutine_threadsafe(publish(reload), loop).result()

        def install() -> None:
            store_model_catalog(
                github_catalog_path(model_type),
                catalog,
                model_name=model_name,
                model_type=model_type,
                reload_catalog=module.register_builtin_model,
                run_reload=reload_on_actor_loop,
                github_commit=commit,
            )

        try:
            # Lock waits, validation and file I/O run off the actor loop so
            # unrelated RPCs keep progressing. Only the reload publishes the
            # process-global registries, and it still runs on the loop.
            # A cancelled caller waits for commit or rollback to finish.
            await finish_before_cancelling(asyncio.to_thread(install))
        except Exception as e:
            logger.error(
                "GitHub model catalog installation failed (%s)", type(e).__name__
            )
            raise ModelCatalogUpdateError("Failed to install model catalog") from None

    @log_async(logger=logger)
    async def list_model_registrations(
        self, model_type: str, detailed: bool = False, is_builtin: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        def sort_helper(item):
            assert isinstance(item["model_name"], str)
            return item.get("model_name").lower()

        ret = []

        if model_type == "LLM":
            from ..model.llm import BUILTIN_LLM_FAMILIES, get_user_defined_llm_families
            from ..model.llm.cache_manager import LLMCacheManager

            # Add built-in LLM families
            for family in BUILTIN_LLM_FAMILIES:
                if is_builtin is False:
                    continue
                if detailed:
                    specs, download_hubs = self._get_spec_dicts_with_cache_status(
                        family, LLMCacheManager
                    )
                    ret.append(
                        {
                            **family.dict(),
                            "model_specs": specs,
                            "is_builtin": True,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append({"model_name": family.model_name, "is_builtin": True})

            # Add user-defined LLM families
            for family in get_user_defined_llm_families():
                if is_builtin is True:
                    continue
                if detailed:
                    specs, download_hubs = self._get_spec_dicts_with_cache_status(
                        family, LLMCacheManager
                    )
                    ret.append(
                        {
                            **family.dict(),
                            "model_specs": specs,
                            "is_builtin": False,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append({"model_name": family.model_name, "is_builtin": False})

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "embedding":
            from ..model.embedding import BUILTIN_EMBEDDING_MODELS
            from ..model.embedding.cache_manager import EmbeddingCacheManager
            from ..model.embedding.custom import get_user_defined_embeddings

            # Add built-in embedding models
            for model_name, family_list in BUILTIN_EMBEDDING_MODELS.items():
                if is_builtin is False:
                    continue
                for family in family_list:
                    if detailed:
                        specs, download_hubs = self._get_spec_dicts_with_cache_status(
                            family, EmbeddingCacheManager
                        )
                        ret.append(
                            {
                                **family.dict(),
                                "model_specs": specs,
                                "is_builtin": True,
                                "download_hubs": download_hubs,
                            }
                        )
                    else:
                        ret.append({"model_name": model_name, "is_builtin": True})

            # Add user-defined embedding models
            for model_spec in get_user_defined_embeddings():
                if is_builtin is True:
                    continue
                if detailed:
                    specs, download_hubs = self._get_spec_dicts_with_cache_status(
                        model_spec, EmbeddingCacheManager
                    )
                    ret.append(
                        {
                            **model_spec.dict(),
                            "model_specs": specs,
                            "is_builtin": False,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append(
                        {"model_name": model_spec.model_name, "is_builtin": False}
                    )

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "image":
            from ..model.image import BUILTIN_IMAGE_MODELS
            from ..model.image.core import get_image_registration_specs
            from ..model.image.custom import get_user_defined_images

            # Add built-in image models (BUILTIN_IMAGE_MODELS contains model_name -> families list)
            for model_name, families in BUILTIN_IMAGE_MODELS.items():
                if is_builtin is False:
                    continue
                download_hubs = []
                for family in families:
                    if family.model_hub not in download_hubs:
                        download_hubs.append(family.model_hub)
                for family in families:
                    if detailed:
                        ret.append(
                            {
                                **family.dict(),
                                "model_specs": get_image_registration_specs(family),
                                "is_builtin": True,
                                "download_hubs": download_hubs,
                            }
                        )
                    else:
                        ret.append({"model_name": model_name, "is_builtin": True})

            # Add user-defined image models
            for model_spec in get_user_defined_images():
                if is_builtin is True:
                    continue
                if detailed:
                    ret.append(
                        {
                            **model_spec.dict(),
                            "model_specs": get_image_registration_specs(model_spec),
                            "is_builtin": False,
                            "download_hubs": [model_spec.model_hub],
                        }
                    )
                else:
                    ret.append(
                        {"model_name": model_spec.model_name, "is_builtin": False}
                    )

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "audio":
            from ..model.audio import BUILTIN_AUDIO_MODELS
            from ..model.audio.core import get_audio_cache_manager
            from ..model.audio.custom import get_user_defined_audios

            # Add built-in audio models (BUILTIN_AUDIO_MODELS contains model_name -> families list)
            for model_name, families in BUILTIN_AUDIO_MODELS.items():
                if is_builtin is False:
                    continue
                if not families:
                    continue
                download_hubs = []
                for family in families:
                    if family.model_hub not in download_hubs:
                        download_hubs.append(family.model_hub)

                if detailed:
                    model_specs = []
                    for family in families:
                        audio_cache_manager = get_audio_cache_manager(family)
                        model_specs.append(
                            {
                                "model_format": family.model_format or "pytorch",
                                "model_engine": family.engine,
                                "quantization": family.quantization or "none",
                                "model_hub": family.model_hub,
                                "model_id": family.model_id,
                                "cache_name": family.cache_name,
                                "cache_status": audio_cache_manager.get_cache_status(),
                            }
                        )
                    representative = next(
                        (
                            family
                            for family in families
                            if family.model_hub == "huggingface"
                            and (family.engine or "").lower() != "mlx"
                        ),
                        families[0],
                    )
                    ret.append(
                        {
                            **representative.dict(),
                            "model_specs": model_specs,
                            "is_builtin": True,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append({"model_name": model_name, "is_builtin": True})

            # Add user-defined audio models
            for model_spec in get_user_defined_audios():
                if is_builtin is True:
                    continue
                if detailed:
                    audio_cache_manager = get_audio_cache_manager(model_spec)
                    model_specs = [
                        {
                            "model_format": "pytorch",
                            "model_hub": model_spec.model_hub,
                            "model_id": model_spec.model_id,
                            "cache_status": audio_cache_manager.get_cache_status(),
                        }
                    ]
                    ret.append(
                        {
                            **model_spec.dict(),
                            "model_specs": model_specs,
                            "is_builtin": False,
                            "download_hubs": [model_spec.model_hub],
                        }
                    )
                else:
                    ret.append(
                        {"model_name": model_spec.model_name, "is_builtin": False}
                    )

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "video":
            from ..model.video import BUILTIN_VIDEO_MODELS
            from ..model.video.cache_manager import VideoCacheManager
            from ..model.video.core import VIDEO_REGISTRY_LOCK

            # Add one catalog entry per model and retain each engine/hub source
            # as a launchable specification.
            with VIDEO_REGISTRY_LOCK:
                video_models = [
                    (model_name, list(families))
                    for model_name, families in BUILTIN_VIDEO_MODELS.items()
                ]
            for model_name, families in video_models:
                if is_builtin is False:
                    continue
                if not families:
                    continue
                download_hubs = []
                for family in families:
                    if family.model_hub not in download_hubs:
                        download_hubs.append(family.model_hub)
                if detailed:
                    model_specs = []
                    for family in families:
                        video_cache_manager = VideoCacheManager(family)
                        model_specs.append(
                            {
                                "model_format": family.model_format or "diffusers",
                                "model_engine": family.engine or "diffusers",
                                "model_hub": family.model_hub,
                                "model_id": family.model_id,
                                "cache_name": family.cache_name,
                                "cache_status": video_cache_manager.get_cache_status(),
                                "gguf_model_id": family.gguf_model_id,
                                "gguf_quantizations": family.gguf_quantizations,
                                "gguf_model_file_name_template": (
                                    family.gguf_model_file_name_template
                                ),
                            }
                        )
                    representative = next(
                        (
                            family
                            for family in families
                            if family.model_hub == "huggingface"
                            and (family.engine or "diffusers").lower() == "diffusers"
                        ),
                        families[0],
                    )
                    ret.append(
                        {
                            **representative.dict(),
                            "model_specs": model_specs,
                            "is_builtin": True,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append({"model_name": model_name, "is_builtin": True})

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "world":
            from ..model.cache_manager import CacheManager
            from ..model.world import BUILTIN_WORLD_MODELS

            for model_name, families in BUILTIN_WORLD_MODELS.items():
                if is_builtin is False:
                    continue
                if not families:
                    continue
                if detailed:
                    model_specs = []
                    download_hubs = []
                    for family in families:
                        if family.model_hub not in download_hubs:
                            download_hubs.append(family.model_hub)
                        world_cache_manager = CacheManager(family)
                        model_specs.append(
                            {
                                "model_format": family.model_format,
                                "model_hub": family.model_hub,
                                "model_id": family.model_id,
                                "cache_status": world_cache_manager.get_cache_status(),
                            }
                        )
                    ret.append(
                        {
                            **families[0].dict(),
                            "model_specs": model_specs,
                            "is_builtin": True,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append({"model_name": model_name, "is_builtin": True})

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "decision":
            from ..model.decision.core import BUILTIN_DECISION_MODELS, DecisionFamily
            from ..model.decision.custom import registry

            # List by registry membership. A refreshed catalog family can have
            # is_builtin=False for runtime trust checks.
            decision_models: List[Tuple[DecisionFamily, bool]] = []
            if is_builtin is not False:
                decision_models.extend(
                    (items[0], True) for items in BUILTIN_DECISION_MODELS.values()
                )
            if is_builtin is not True:
                decision_models.extend(
                    (model, False) for model in registry.get_custom_models()
                )
            for model, builtin in decision_models:
                row = (
                    model.registration()
                    if detailed
                    else {"model_name": model.model_name}
                )
                row["is_builtin"] = builtin
                ret.append(row)
            return sorted(ret, key=lambda row: row["model_name"])
        elif model_type == "3d":
            from ..model.three_d.core import BUILTIN_THREE_D_MODELS, REGISTRY_LOCK
            from ..model.three_d.engine import create_three_d_cache_manager

            with REGISTRY_LOCK:
                three_d_models = [
                    (model_name, list(families))
                    for model_name, families in BUILTIN_THREE_D_MODELS.items()
                ]
            for model_name, families in three_d_models:
                if is_builtin is False:
                    continue
                if not families:
                    continue
                if detailed:
                    model_specs = []
                    download_hubs = []
                    for family in families:
                        if family.model_hub not in download_hubs:
                            download_hubs.append(family.model_hub)
                        three_d_cache_manager = create_three_d_cache_manager(family)
                        model_specs.append(
                            {
                                "model_format": family.model_format,
                                "model_hub": family.model_hub,
                                "model_id": family.model_id,
                                "cache_status": three_d_cache_manager.get_cache_status(),
                            }
                        )
                    ret.append(
                        {
                            **families[0].dict(),
                            "model_specs": model_specs,
                            "is_builtin": True,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append({"model_name": model_name, "is_builtin": True})

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "rerank":
            from ..model.rerank import BUILTIN_RERANK_MODELS
            from ..model.rerank.cache_manager import RerankCacheManager
            from ..model.rerank.custom import get_user_defined_reranks

            # Add built-in rerank models (BUILTIN_RERANK_MODELS contains model_name -> family_list list)
            for model_name, family_list in BUILTIN_RERANK_MODELS.items():
                if is_builtin is False:
                    continue
                for family in family_list:
                    if detailed:
                        specs, download_hubs = self._get_spec_dicts_with_cache_status(
                            family, RerankCacheManager
                        )
                        ret.append(
                            {
                                **family.dict(),
                                "model_specs": specs,
                                "is_builtin": True,
                                "download_hubs": download_hubs,
                            }
                        )
                    else:
                        ret.append({"model_name": model_name, "is_builtin": True})

            # Add user-defined rerank models
            for model_spec in get_user_defined_reranks():
                if is_builtin is True:
                    continue
                if detailed:
                    specs, download_hubs = self._get_spec_dicts_with_cache_status(
                        model_spec, RerankCacheManager
                    )
                    ret.append(
                        {
                            **model_spec.dict(),
                            "model_specs": specs,
                            "is_builtin": False,
                            "download_hubs": download_hubs,
                        }
                    )
                else:
                    ret.append(
                        {"model_name": model_spec.model_name, "is_builtin": False}
                    )

            ret.sort(key=sort_helper)
            return ret
        elif model_type == "flexible":
            from ..model.flexible.custom import get_flexible_models

            ret = []

            for model_spec in get_flexible_models():
                if is_builtin is True:
                    continue
                if detailed:
                    ret.append(
                        {
                            **model_spec.dict(),
                            "cache_status": True,
                            "is_builtin": False,
                        }
                    )
                else:
                    ret.append(
                        {"model_name": model_spec.model_name, "is_builtin": False}
                    )

            ret.sort(key=sort_helper)
            return ret
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    @log_sync(logger=logger)
    async def get_model_registration(self, model_type: str, model_name: str) -> Any:
        if model_type == "LLM":
            from ..model.llm import BUILTIN_LLM_FAMILIES, get_user_defined_llm_families

            # Check built-in LLM families
            for f in BUILTIN_LLM_FAMILIES:
                if f.model_name == model_name:
                    return f

            # Check user-defined LLM families
            for f in get_user_defined_llm_families():
                if f.model_name == model_name:
                    return f
        elif model_type == "embedding":
            from ..model.embedding import BUILTIN_EMBEDDING_MODELS
            from ..model.embedding.custom import get_user_defined_embeddings

            # Check built-in embedding models
            for builtin_model_name, family_list in BUILTIN_EMBEDDING_MODELS.items():
                if builtin_model_name != model_name:
                    continue
                for family in family_list:
                    return self._prefer_model_hub(family)

            # Check user-defined embedding models
            for f in get_user_defined_embeddings():
                if f.model_name == model_name:
                    return self._prefer_model_hub(f)
        elif model_type == "image":
            from ..model.image import BUILTIN_IMAGE_MODELS
            from ..model.image.custom import get_user_defined_images

            # Check built-in image models
            if model_name in BUILTIN_IMAGE_MODELS:
                families = BUILTIN_IMAGE_MODELS[model_name]
                for f in families:
                    if f.model_hub == "huggingface":
                        return f

            # Check user-defined image models
            for f in get_user_defined_images():
                if f.model_name == model_name:
                    return f
        elif model_type == "audio":
            from ..model.audio import BUILTIN_AUDIO_MODELS
            from ..model.audio.custom import get_user_defined_audios

            # Check built-in audio models
            if model_name in BUILTIN_AUDIO_MODELS:
                families = BUILTIN_AUDIO_MODELS[model_name]
                for f in families:
                    if f.model_hub == "huggingface":
                        return f
                if families:
                    return families[0]

            # Check user-defined audio models
            for f in get_user_defined_audios():
                if f.model_name == model_name:
                    return f
        elif model_type == "video":
            from ..model.video import BUILTIN_VIDEO_MODELS
            from ..model.video.core import VIDEO_REGISTRY_LOCK

            # Check built-in video models
            with VIDEO_REGISTRY_LOCK:
                families = list(BUILTIN_VIDEO_MODELS.get(model_name, []))
            for f in families:
                if f.model_hub == "huggingface":
                    return f
            return None
        elif model_type == "decision":
            from ..model.decision.core import get_decision_family

            return get_decision_family(model_name)
        elif model_type == "3d":
            from ..model.three_d.core import BUILTIN_THREE_D_MODELS, REGISTRY_LOCK

            with REGISTRY_LOCK:
                three_d_families = BUILTIN_THREE_D_MODELS.get(model_name, [])
                return next(
                    (
                        family
                        for family in three_d_families
                        if family.model_hub == "huggingface"
                    ),
                    three_d_families[0] if three_d_families else None,
                )
        elif model_type == "world":
            from ..model.world import BUILTIN_WORLD_MODELS

            if model_name in BUILTIN_WORLD_MODELS:
                families = BUILTIN_WORLD_MODELS[model_name]
                return next(
                    (f for f in families if f.model_hub == "huggingface"),
                    families[0],
                )
            return None
        elif model_type == "rerank":
            from ..model.rerank import BUILTIN_RERANK_MODELS
            from ..model.rerank.custom import get_user_defined_reranks

            # Check built-in rerank models
            if model_name in BUILTIN_RERANK_MODELS:
                family_list = BUILTIN_RERANK_MODELS[model_name]
                for f in family_list:
                    return self._prefer_model_hub(f)

            # Check user-defined rerank models
            for f in get_user_defined_reranks():
                if f.model_name == model_name:
                    return self._prefer_model_hub(f)
        elif model_type == "flexible":
            from ..model.flexible import get_flexible_models

            for f in get_flexible_models():
                if f.model_name == model_name:
                    return f
        return None

    @log_async(logger=logger)
    async def query_engines_by_model_name(
        self,
        model_name: str,
        model_type: Optional[str] = None,
        enable_virtual_env: Optional[bool] = None,
    ):
        if enable_virtual_env is None:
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

    async def get_model_recommendation_info(
        self,
        model_name: str,
        enable_virtual_env: Optional[bool] = None,
        model_type: str = "LLM",
        memory_options: Optional[dict] = None,
    ) -> dict:
        """Worker-local discovery only; never prepare environments or allocate GPUs."""
        from ..device_utils import get_available_device

        family = await self.get_model_registration(model_type, model_name)
        if family is None:
            return {"model_exists": False}
        effective_venv = (
            XINFERENCE_ENABLE_VIRTUAL_ENV
            if enable_virtual_env is None
            else enable_virtual_env
        )
        installed = await self.query_engines_by_model_name(
            model_name, model_type, False
        )
        engines = (
            await self.query_engines_by_model_name(model_name, model_type, True)
            if effective_venv
            else installed
        )
        if model_type != "LLM":
            from .model_recommendation import non_llm_candidates

            return {
                "model_exists": True,
                "platform": platform.system(),
                "device": get_available_device(),
                "gpu_indices": list(self._total_gpu_devices),
                "gpu_count": gpu_count(),
                "enable_virtual_env": effective_venv,
                "candidates": non_llm_candidates(
                    model_type, model_name, engines or {}, installed or {}
                ),
            }
        from ..model.llm.cache_manager import LLMCacheManager
        from ..model.llm.llm_family import convert_model_size_to_float, match_llm
        from ..model.llm.memory import ModelLayersInfo, estimate_llm_gpu_memory_details
        from .model_recommendation import (
            recommendation_context_length,
            recommendation_memory_snapshot,
            spec_key,
        )

        launch_specs, cached_specs = set(), set()
        memory_estimates, engine_memory_estimates = {}, {}
        model_context_lengths = {}
        strata_placements = {}
        strata_specs = {}
        options = dict(memory_options or {})
        requested_context = options.pop("context_length", None)
        device = get_available_device()
        for engine, params in (engines or {}).items():
            if not isinstance(params, list):
                continue
            for param in params:
                for quant in param["quantizations"]:
                    # Resolve the same default hub and exact spec as launch.
                    matched = match_llm(
                        model_name,
                        param["model_format"],
                        param["model_size_in_billions"],
                        quant,
                    )
                    if matched is None:
                        continue
                    key = spec_key(param, quant)
                    if param["model_format"] == "strata":
                        strata_specs[key] = matched
                        continue
                    launch_specs.add(key)
                    model_max = getattr(matched, "context_length", None)
                    model_context_lengths[key] = model_max
                    context_length = recommendation_context_length(
                        requested_context, model_max, options.get("vision_tokens", 0)
                    )
                    metadata = getattr(matched.model_specs[0], "model_metadata", None)
                    if metadata is not None and context_length is not None:
                        try:
                            info = ModelLayersInfo.from_metadata(metadata)
                            arguments = (
                                info,
                                convert_model_size_to_float(
                                    param["model_size_in_billions"]
                                ),
                                quant,
                                context_length,
                                param["model_format"],
                            )
                            if key not in memory_estimates:
                                memory_estimates[key] = estimate_llm_gpu_memory_details(
                                    *arguments, **options
                                ).total
                            # Fused CUDA kernels do not describe other backends
                            # (e.g. NPU attention masks). Keep their eager bound.
                            profile = (
                                "eager"
                                if engine.lower() in ("vllm", "sglang")
                                and device != "cuda"
                                else engine
                            )
                            engine_memory_estimates[(engine, key)] = (
                                estimate_llm_gpu_memory_details(
                                    *arguments, engine=profile, **options
                                ).total
                            )
                        except (KeyError, ValueError, AssertionError, ArithmeticError):
                            # Unsupported quantizations remain compatible candidates,
                            # but must not be represented as a verified memory fit.
                            pass
                    path = LLMCacheManager.get_cache_dir_for_spec(
                        model_name, matched.model_specs[0]
                    )
                    # Launch reuses this exact format/size/quantization path.
                    # Do not instantiate CacheManager: its constructor mkdirs.
                    if os.path.exists(path):
                        cached_specs.add(key)
        if strata_specs:
            from ..model.llm.strata.core import get_strata_recommendation_placements

            strata_placements = await asyncio.to_thread(
                get_strata_recommendation_placements,
                strata_specs,
                device,
                get_available_device_env_name(),
                (
                    _model_virtual_env_path(model_name, "strata")
                    if effective_venv
                    else None
                ),
            )
            launch_specs.update(strata_placements)
        return {
            "model_exists": True,
            "platform": platform.system(),
            "device": get_available_device(),
            "gpu_indices": list(self._total_gpu_devices),
            "gpu_count": gpu_count(),
            "enable_virtual_env": effective_venv,
            "installed_engines": installed or {},
            "model_context_lengths": model_context_lengths,
            "strata_placements": strata_placements,
            "engines": engines or {},
            "launch_specs": launch_specs,
            "cached_specs": cached_specs,
            "memory_estimates": memory_estimates,
            "engine_memory_estimates": engine_memory_estimates,
            "memory": recommendation_memory_snapshot(),
        }

    async def _get_model_ability(self, model: Any, model_type: str) -> List[str]:
        from ..model.llm.core import LLM

        model_family = getattr(model, "model_family", None)
        model_ability = getattr(model_family, "model_ability", None) or []
        ability_map = {
            "embedding": [
                "embed",
                *model_ability,
            ],
            "rerank": [
                "rerank",
                *model_ability,
            ],
            "flexible": ["flexible"],
            "decision": ["decision", "vision"],
        }
        if model_type in ability_map:
            return ability_map[model_type]
        if model_type in {"image", "audio", "video", "world", "3d"}:
            return model.model_ability
        assert model_type == "LLM"
        assert isinstance(model, LLM)
        return [ability for ability in model_ability if ability != "decision"]

    @management_operation
    async def update_cache_status(
        self, model_name: str, version_info: Any, model_type: Optional[str] = None
    ):
        # Defensive: _cache_tracker_ref may be None if get_supervisor_ref's core
        # init failed and cleared all refs. Skip instead of raising AttributeError
        # (which would fail model launch). See list_cached_models.
        if self._cache_tracker_ref is None:
            uncertain_cache_workers.add(self.address)
            logger.warning(
                "cache_tracker_ref is None, skipping cache status update for %s",
                model_name,
            )
            return
        async with cache_operation_lock(self.address):
            is_batch = isinstance(version_info, list)
            versions = version_info if is_batch else [version_info]
            typed = []
            try:
                for version in versions:
                    if version.get("model_format") == "strata":
                        # Strata owns these local artifacts outside the Xinference cache.
                        continue
                    if (
                        is_batch
                        and model_type in (None, "image")
                        and (version.get("quantization") or version.get("model_hub"))
                        and not version["cache_status"]
                    ):
                        continue
                    kind = model_type or version.get("model_type")
                    if kind:
                        typed.append(
                            {**version, "model_type": kind, "cache_status": True}
                        )
                    else:
                        await self._cache_tracker_ref.update_cache_status(
                            self.address,
                            model_name,
                            version["model_version"],
                            version["model_file_location"],
                        )
                if typed:
                    await self._cache_tracker_ref.record_model_version(
                        {model_name: typed}, self.address
                    )
            except (Exception, asyncio.CancelledError):
                uncertain_cache_workers.add(self.address)
                raise

    @classmethod
    def _create_virtual_env_manager(
        cls,
        enable_virtual_env: Optional[bool],
        virtual_env_name: Optional[str],
        env_path: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[VirtualEnvManager]:
        if enable_virtual_env is None:
            enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV

        if not enable_virtual_env:
            # skip preparing virtualenv
            return None

        from xoscar.virtualenv import get_virtual_env_manager

        with _exclusive_venv_path_lock(env_path, cancel_event):
            virtual_env_manager: VirtualEnvManager = get_virtual_env_manager(
                virtual_env_name or "uv", env_path
            )
            # create env
            python_path = None
            if not hasattr(sys, "_MEIPASS"):
                # not in pyinstaller
                # we specify python_path explicitly
                # sometimes uv would find other versions.
                python_path = pathlib.Path(sys.executable)
            if (
                cancel_event is not None
                and type(virtual_env_manager) is UVVirtualEnvManager
            ):
                if not virtual_env_manager.exists_env():
                    # xoscar tracks dependency installs, but uv venv is synchronous.
                    command = [
                        virtual_env_manager._get_uv_path(),
                        "venv",
                        env_path,
                        "--system-site-packages",
                    ]
                    python_selector = (
                        str(python_path)
                        if python_path is not None
                        else ".".join(map(str, sys.version_info[:3]))
                    )
                    command.extend(["--python", python_selector])
                    env_exists = os.path.lexists(env_path)
                    if env_exists:
                        command.append("--allow-existing")
                    with subprocess.Popen(command) as process:
                        while process.poll() is None:
                            if cancel_event.wait(0.1):
                                process.kill()
                                process.wait()
                                break
                        if cancel_event.is_set():
                            if not env_exists:
                                virtual_env_manager.remove_env()
                            elif process.returncode:
                                # exists_env() treats pyvenv.cfg as proof of creation.
                                # Invalidate the partial env while preserving its directory.
                                (pathlib.Path(env_path) / "pyvenv.cfg").unlink(
                                    missing_ok=True
                                )
                            raise RuntimeError(
                                "Launch cancelled during virtual environment creation"
                            )
                        if process.returncode:
                            raise subprocess.CalledProcessError(
                                process.returncode, command
                            )
            else:
                virtual_env_manager.create_env(python_path=python_path)

            if (
                os.name == "posix"
                and cancel_event is not None
                and type(virtual_env_manager) is UVVirtualEnvManager
                and hasattr(UVVirtualEnvManager, "_tracked_install_process")
                and hasattr(UVVirtualEnvManager, "dependency_operations")
            ):
                virtual_env_manager = ProcessGroupUVVirtualEnvManager(
                    virtual_env_manager.env_path
                )

            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(
                    "Launch cancelled during virtual environment creation"
                )

            import site as _site
            import sysconfig as _sysconfig

            if not hasattr(sys, "_MEIPASS"):
                # Normal execution (pip, venv, conda, source, Docker).
                # Process parent site-packages as a site directory, including its
                # .pth files: editable installs register their import finders there.
                # The parent environment is trusted: all its .pth import hooks run
                # in model subprocesses, not only editable-install hooks.
                # addsitedir appends paths after child site-packages, preserving
                # precedence for packages installed in the model environment.
                parent_site_packages = _sysconfig.get_paths()["purelib"]

                # Warn if xinference appears to be user-installed — child venvs
                # cannot see user site-packages (~/.local/lib/...) by design.
                user_site = (
                    _site.getusersitepackages()
                    if hasattr(_site, "getusersitepackages")
                    else None
                )
                if (
                    user_site
                    and not os.path.exists(
                        os.path.join(parent_site_packages, "xinference")
                    )
                    and os.path.exists(os.path.join(user_site, "xinference"))
                ):
                    logger.warning(
                        "xinference is installed in user site-packages (%s) which is "
                        "not visible to child venvs. Re-install inside a virtual "
                        "environment.",
                        user_site,
                    )

                if os.path.exists(parent_site_packages):
                    child_site_packages = pathlib.Path(
                        virtual_env_manager.get_lib_path()
                    )
                    child_site_packages.mkdir(parents=True, exist_ok=True)
                    pth_file = child_site_packages / "_xinference_parent.pth"
                    desired_content = (
                        f"import site; site.addsitedir({parent_site_packages!r})\n"
                    )
                    # Avoid truncate race when multiple replicas write the
                    # same .pth concurrently: skip if content already correct,
                    # otherwise atomic-write via a temp file + os.replace.
                    needs_write = True
                    try:
                        if (
                            pth_file.exists()
                            and pth_file.read_text() == desired_content
                        ):
                            needs_write = False
                    except OSError:
                        pass
                    if needs_write:
                        tmp_file = pth_file.with_suffix(".pth.tmp")
                        try:
                            tmp_file.write_text(desired_content)
                            os.replace(str(tmp_file), str(pth_file))
                        except OSError:
                            # Fallback: direct write (still better than no .pth)
                            pth_file.write_text(desired_content)
                        logger.debug(
                            "Injected parent site-packages into child venv "
                            "via %s -> %s",
                            pth_file,
                            parent_site_packages,
                        )
                    else:
                        logger.debug(
                            "Skipped .pth write (content unchanged): %s",
                            pth_file,
                        )
                else:
                    logger.warning(
                        "Parent site-packages path does not exist: %s — child venv "
                        "may not be able to import xinference or xoscar.",
                        parent_site_packages,
                    )
            else:
                # PyInstaller bundle: sys._MEIPASS is a private temp directory
                # belonging to the bundle process. The child venv runs an external
                # Python interpreter that has no access to that directory.
                # Skip .pth injection entirely — xinference in bundle mode manages
                # its own package visibility through the bundle mechanism.
                logger.debug(
                    "Running inside PyInstaller bundle — skipping parent site-packages "
                    "injection into child venv."
                )

            return virtual_env_manager

    @staticmethod
    def _is_cuda_device_available() -> bool:
        """
        Whether a usable CUDA device is actually present.

        ``get_cuda_version()`` reports ``torch.version.cuda`` (the version the
        installed PyTorch was built against), which is set even on a CPU-only
        host with a CUDA-built torch. Selecting a GPU wheel off that alone
        installs a wheel whose ``libcuda.so.1`` cannot be loaded at import time.
        Gate the GPU path on real device availability instead.
        """
        try:
            from xoscar.virtualenv.platform import check_cuda_available

            return bool(check_cuda_available())
        except Exception:
            try:
                import torch

                return bool(torch.cuda.is_available())
            except Exception:
                return False

    @staticmethod
    def _uninstall_venv_package(
        virtual_env_manager: "VirtualEnvManager",
        package: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """
        Uninstall a package from the virtual environment, if present.

        Used to force a fresh install of a package whose currently-installed
        build must be replaced (e.g. swapping a CPU xllamacpp wheel for the GPU
        wheel, which shares the same version number). Failures are logged and
        swallowed so a missing package or uninstall hiccup does not abort the
        launch.
        """

        from .virtual_env_manager import (
            PostInstallCancelled,
            _run_post_install_command,
            resolve_virtualenv_python_path,
        )

        venv_python = resolve_virtualenv_python_path(virtual_env_manager)
        if not venv_python:
            return
        try:
            _run_post_install_command(
                [venv_python, "-m", "pip", "uninstall", "-y", package],
                cancel_event,
            )
        except PostInstallCancelled:
            raise
        except Exception as e:  # pragma: no cover - best effort cleanup
            logger.warning("Failed to uninstall %s from virtual env: %s", package, e)

    @staticmethod
    def _resolve_virtualenv_model_format(
        model: Any, requested_model_format: Optional[str]
    ) -> Optional[str]:
        """Return the concrete format selected while creating ``model``."""
        model_family = getattr(model, "model_family", None)
        model_specs = getattr(model_family, "model_specs", None)
        if model_specs:
            resolved_model_format = getattr(model_specs[0], "model_format", None)
            if resolved_model_format:
                return resolved_model_format

        model_spec = getattr(model, "model_spec", None)
        resolved_model_format = getattr(model_spec, "model_format", None)
        return resolved_model_format or requested_model_format

    def _reserve_virtual_env_usage(
        self,
        env_path: str,
        fingerprint: str,
        model_uid: str,
        setup_required: bool = False,
    ) -> None:
        real_path = os.path.realpath(os.path.normpath(env_path))
        with self._virtual_env_usage_lock:
            existing_path = self._model_uid_to_virtual_env_path.get(model_uid)
            if existing_path is not None and existing_path != real_path:
                raise VirtualEnvConflictError(
                    f"Model {model_uid} is already associated with virtual "
                    f"environment {existing_path}, cannot also use {real_path}"
                )

            usage = self._virtual_env_usages.get(real_path)
            users = (
                sorted(usage.active_model_uids | usage.preparing_model_uids)
                if usage is not None
                else []
            )
            if usage is not None and usage.fingerprint != fingerprint:
                if users:
                    raise VirtualEnvConflictError(
                        "Virtual environment is in use with a different setup "
                        f"fingerprint: path={real_path}, active_model_uids={users}, "
                        f"current_fingerprint={usage.fingerprint}, "
                        f"requested_fingerprint={fingerprint}. Unload all models "
                        "using this environment before changing dependencies."
                    )
                usage.fingerprint = fingerprint
            elif usage is not None and users and setup_required:
                raise VirtualEnvConflictError(
                    "Virtual environment setup marker does not match while the "
                    "environment is in use; refusing to mutate an active "
                    f"environment: path={real_path}, active_model_uids={users}"
                )
            elif usage is None:
                usage = VirtualEnvUsage(
                    env_path=real_path,
                    fingerprint=fingerprint,
                )
                self._virtual_env_usages[real_path] = usage

            usage.preparing_model_uids.add(model_uid)
            self._model_uid_to_virtual_env_path[model_uid] = real_path

    def _activate_virtual_env_usage(
        self, env_path: str, fingerprint: str, model_uid: str
    ) -> None:
        real_path = os.path.realpath(os.path.normpath(env_path))
        with self._virtual_env_usage_lock:
            usage = self._virtual_env_usages.get(real_path)
            if usage is None or usage.fingerprint != fingerprint:
                raise VirtualEnvConflictError(
                    "Virtual environment usage reservation disappeared or changed "
                    f"during setup: path={real_path}, model_uid={model_uid}"
                )
            usage.preparing_model_uids.discard(model_uid)
            usage.active_model_uids.add(model_uid)

    def _release_virtual_env_usage(
        self, model_uid: str, env_path: Optional[str] = None
    ) -> None:
        with self._virtual_env_usage_lock:
            real_path = (
                os.path.realpath(os.path.normpath(env_path))
                if env_path is not None
                else self._model_uid_to_virtual_env_path.get(model_uid)
            )
            if real_path is None:
                return
            usage = self._virtual_env_usages.get(real_path)
            if usage is not None:
                usage.preparing_model_uids.discard(model_uid)
                usage.active_model_uids.discard(model_uid)
                if not usage.preparing_model_uids and not usage.active_model_uids:
                    self._virtual_env_usages.pop(real_path, None)
            if self._model_uid_to_virtual_env_path.get(model_uid) == real_path:
                self._model_uid_to_virtual_env_path.pop(model_uid, None)

    @classmethod
    def _prepare_virtual_env(
        cls,
        virtual_env_manager: "VirtualEnvManager",
        settings: Optional[VirtualEnvSettings],
        virtual_env_packages: Optional[List[str]],
        model_engine: Optional[str],
        model_name: Optional[str] = None,
        architectures: Optional[List[str]] = None,
        model_format: Optional[str] = None,
        virtual_env_find_links: Optional[List[str]] = None,
        virtual_env_index_url: Optional[str] = None,
        virtual_env_extra_index_urls: Optional[List[str]] = None,
        model_uid: Optional[str] = None,
        reserve_usage: Optional[Callable[[str, str, str, bool], None]] = None,
        release_usage: Optional[Callable[[str, Optional[str]], None]] = None,
        report_install_stage: Optional[Callable[[str], None]] = None,
        report_install_progress: Optional[Callable[[int, int, List[str]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[str]:
        def check_install_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(
                    f"Launch cancelled during dependency setup: {model_uid}"
                )

        check_install_cancelled()
        engine_defaults = get_engine_model_format_virtualenv_packages(
            model_engine, model_format
        )
        if (model_engine or "").lower() == "trt-llm":
            engine_defaults = (
                get_engine_virtualenv_packages(model_engine) + engine_defaults
            )
        if (
            (not settings or not settings.packages)
            and not virtual_env_packages
            and not engine_defaults
        ):
            # no settings or no packages
            venv_path = str(virtual_env_manager.env_path)
            python_version = pathlib.Path(venv_path).name
            fingerprint = _make_fingerprint(
                [],
                {},
                {},
                architectures,
                model_name=model_name,
                model_engine=model_engine,
                python_version=python_version,
            )
            with _exclusive_venv_path_lock(venv_path, cancel_event):
                if reserve_usage is not None and model_uid is not None:
                    reserve_usage(venv_path, fingerprint, model_uid, False)
            return fingerprint

        if settings is None:
            settings = VirtualEnvSettings(packages=virtual_env_packages or [])
        else:
            # Model families may share their VirtualEnvSettings instance. Keep all
            # launch-time mutations, including request-level package sources,
            # isolated from the registered model configuration.
            if hasattr(settings, "model_copy"):
                settings = settings.model_copy(deep=True)
            else:
                settings = settings.copy(deep=True)

        assert settings is not None  # for mypy type narrowing

        online_recipe = (settings.online_only_engines or {}).get(
            (model_engine or "").lower()
        )

        if model_engine and model_engine.lower() not in (
            "vllm",
            "sglang",
            "diffusers",
            "pytorch",
        ):
            settings.extra_index_url = None
            settings.index_strategy = None

        if settings.inherit_pip_config:
            # inherit pip config
            pip_config = get_pip_config_args()
            for k, v in pip_config.items():
                if hasattr(settings, k) and not getattr(settings, k):
                    setattr(settings, k, v)

        from .virtual_env_manager import apply_requested_virtualenv_indexes

        apply_requested_virtualenv_indexes(
            settings, virtual_env_index_url, virtual_env_extra_index_urls
        )

        if (
            online_recipe
            and online_recipe.find_links
            and not XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL
        ):
            settings.find_links = merge_virtual_env_find_links(
                settings.find_links, online_recipe.find_links
            )

        if virtual_env_find_links is not None:
            requested_find_links = validate_virtual_env_find_links(
                virtual_env_find_links
            )
            settings.find_links = merge_virtual_env_find_links(
                settings.find_links, requested_find_links
            )

        # An extra index present at this point was configured explicitly — by
        # the model spec or inherited pip config (e.g. an offline/private
        # mirror) — as opposed to the engine defaults applied below.
        user_configured_extra_index = settings.extra_index_url is not None

        apply_engine_virtualenv_settings(settings, model_engine)

        base_packages = engine_defaults
        if settings.packages:
            base_packages = base_packages + settings.packages.copy()
        base_packages = expand_engine_dependency_placeholders(
            base_packages, model_engine
        )
        packages = merge_virtual_env_packages(base_packages, virtual_env_packages)

        try:
            from xoscar.virtualenv.platform import get_cuda_version

            cuda_version = get_cuda_version()
        except Exception:
            cuda_version = None

        # Auto-configure PyTorch wheel URL based on system packages
        # Check if packages contain PyTorch system markers (#system_torch#, etc.)
        # If so, detect CUDA version from system and configure wheel URL
        # Note: markers are kept as-is and resolved later by xoscar's process_packages
        from .virtual_env_manager import PYTORCH_CUDA_WHEEL_URLS, PYTORCH_PACKAGES

        # Only consider markers that actually apply to the current engine/CUDA/
        # platform. Built-in embedding/rerank specs carry an engine-guarded entry
        # such as '#system_torchvision# ; #engine# == "sentence_transformers"';
        # evaluating it for a non-matching engine (e.g. flag/vllm) would otherwise
        # auto-configure the PyTorch CUDA index from an inactive marker (issue
        # #5156). filter_virtualenv_packages_by_markers drops non-applicable
        # entries and strips the guard from the ones that remain.
        active_packages = filter_virtualenv_packages_by_markers(
            packages, model_engine, cuda_version
        )

        system_cuda_urls = None
        for pkg in active_packages:
            marker_head = pkg.split(";", 1)[0].strip()
            if marker_head.startswith("#system_") and marker_head.endswith("#"):
                # Extract package name from marker
                marker_pkg = marker_head[len("#system_") : -1].lower()
                if marker_pkg in PYTORCH_PACKAGES:
                    try:
                        import importlib.metadata

                        version = importlib.metadata.version(marker_pkg)
                        # Extract CUDA version from version string (e.g., "2.5.0+cu121" -> "cu121")
                        if "+" in version:
                            _, suffix = version.split("+", 1)
                            if suffix.startswith("cu") or suffix.startswith("rocm"):
                                wheel_url = PYTORCH_CUDA_WHEEL_URLS.get(suffix)
                                if wheel_url:
                                    system_cuda_urls = [wheel_url]
                                    logger.info(
                                        f"Auto-configuring PyTorch wheel URL for CUDA {suffix}: {wheel_url}"
                                    )
                                    break
                    except importlib.metadata.PackageNotFoundError:
                        # Package not installed, skip - will be resolved during install
                        pass

        # Add PyTorch wheel URL if detected from system packages
        if system_cuda_urls:
            if settings.extra_index_url is None:
                settings.extra_index_url = system_cuda_urls
            elif user_configured_extra_index:
                # An explicitly configured extra index (model spec or inherited
                # pip config, e.g. an offline/private mirror) stays
                # authoritative: uv treats an unreachable extra index as fatal
                # instead of falling back, so forcing the public CUDA wheel
                # index here would break air-gapped deployments even when the
                # wheels exist on the private index.
                logger.info(
                    "Skipping auto-configured PyTorch wheel URL %s: explicitly "
                    "configured extra index takes precedence: %s",
                    system_cuda_urls,
                    settings.extra_index_url,
                )
            else:
                # Merge with existing extra_index_url, system URLs first for priority
                existing_urls = (
                    settings.extra_index_url
                    if isinstance(settings.extra_index_url, list)
                    else [settings.extra_index_url]
                )
                settings.extra_index_url = system_cuda_urls + [
                    u for u in existing_urls if u not in system_cuda_urls
                ]

        # Filter each CUDA-specific index independently so shared sources such
        # as FlashInfer remain available. Omni can use older CUDA wheels.
        extra_indexes = settings.extra_index_url
        if isinstance(extra_indexes, str):
            extra_indexes = [extra_indexes]
        if extra_indexes:
            allow_older_cuda = (model_engine or "").lower() == "sglang-omni"
            compatible_indexes = [
                url
                for url in extra_indexes
                if is_cuda_compatible(
                    url, cuda_version, allow_older_cuda=allow_older_cuda
                )
            ]
            if len(compatible_indexes) != len(extra_indexes):
                logger.debug(
                    "Dropped %d CUDA-specific package indexes for worker CUDA %s",
                    len(extra_indexes) - len(compatible_indexes),
                    cuda_version,
                )
                settings.extra_index_url = compatible_indexes or None
                if not compatible_indexes:
                    settings.index_strategy = None

        # For the llama.cpp engine, xllamacpp ships CPU wheels on PyPI and GPU
        # wheels on a self-hosted per-CUDA index. When a compatible CUDA runtime
        # is detected, install from the matching GPU index so the GPU build is
        # pulled instead of the default CPU build.
        #
        # The GPU index is used exclusively: it becomes the sole index_url and
        # any inherited index/extra-index/find-links (e.g. a Tencent/Tsinghua
        # PyPI mirror pulled in via inherit_pip_config) is dropped for this
        # install. This is required for correctness: PyPI (and its mirrors)
        # only carry the CPU build of xllamacpp, and the CPU and GPU wheels
        # share the same version number, so leaving a mirror in the resolution
        # set lets the resolver satisfy "xllamacpp" with the CPU wheel -- the
        # user then gets a CPU runtime while believing the GPU build was
        # installed. Restricting to the GPU index guarantees the GPU wheel (or a
        # visible failure). xllamacpp GPU wheels are self-contained abi3 wheels
        # with no required runtime dependencies, so an exclusive index does not
        # break resolution.
        force_reinstall_xllamacpp = False
        requested_indexes = bool(
            (virtual_env_index_url and virtual_env_index_url.strip())
            or virtual_env_extra_index_urls
        )
        # Native llama.cpp adapters such as R2T2 use their own extension and
        # need the normal package indexes for their Python dependencies.
        if (model_engine or "").lower() == "llama.cpp" and any(
            re.match(r"xllamacpp(?![\w.-])", pkg.strip(), re.I)
            for pkg in active_packages
        ):
            from .virtual_env_manager import get_xllamacpp_cuda_index_url

            xllamacpp_index_url = get_xllamacpp_cuda_index_url(cuda_version)
            # Only switch to the GPU wheel when a CUDA device is actually usable.
            # cuda_version reflects the PyTorch build, not device availability,
            # so a CPU-only host with a CUDA-built torch would otherwise get a
            # GPU wheel that fails to import (missing libcuda.so.1). In that
            # case keep the default CPU index and behavior.
            cuda_device_available = bool(
                xllamacpp_index_url and cls._is_cuda_device_available()
            )
            if XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL and cuda_device_available:
                logger.warning(
                    "Explicit offline-install mode cannot use the xllamacpp "
                    "GPU wheel index %s; installing the CPU build from the "
                    "configured private index instead. Preinstall the matching "
                    "GPU wheel in a custom runtime image to retain llama.cpp "
                    "GPU acceleration offline.",
                    xllamacpp_index_url,
                )
            elif xllamacpp_index_url and cuda_device_available:
                if not requested_indexes:
                    logger.info(
                        "Detected CUDA %s, installing GPU build of xllamacpp "
                        "exclusively from %s",
                        cuda_version,
                        xllamacpp_index_url,
                    )
                    settings.index_url = xllamacpp_index_url
                    settings.extra_index_url = None
                    settings.find_links = None
                    settings.index_strategy = None
                # Explicit sources control resolution, but must not bypass
                # replacing a satisfying CPU wheel on a usable CUDA worker.
                # A CPU build of xllamacpp may already satisfy the
                # "xllamacpp>=..." requirement (e.g. inherited from the parent
                # env, or installed on a previous CPU-only launch). Because the
                # CPU and GPU wheels share the same version, the skip-installed
                # filter would drop the requirement before uv ever sees the GPU
                # index, leaving the CPU build in place. Uninstall it first and
                # force this install so the GPU wheel actually replaces it.
                force_reinstall_xllamacpp = True

        # Reuse the engine/CUDA/platform-filtered list computed above for the
        # PyTorch index decision — same inputs, so the result is identical.
        packages = active_packages
        packages, modern_sglang_kernel = normalize_sglang_kernel_packages(packages)

        critical_specs = get_engine_critical_dependency_specs(model_engine, packages)
        if critical_specs:
            logger.info(
                "Engine %s will be inherited from the parent environment whose "
                "copies of its critical dependencies do not satisfy the "
                "engine's declared requirements; installing %s into the venv",
                model_engine,
                critical_specs,
            )
            packages = packages + critical_specs

        # Engine/CUDA filtering may remove incompatible model defaults. Restore
        # explicit request sources so these never silently disappear.
        apply_requested_virtualenv_indexes(
            settings, virtual_env_index_url, virtual_env_extra_index_urls
        )

        if XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL:
            if online_recipe:
                recipe_packages = filter_virtualenv_packages_by_markers(
                    expand_engine_dependency_placeholders(
                        settings.packages, model_engine
                    ),
                    model_engine,
                    cuda_version,
                )
                # A request can replace the built-in recipe with local wheels.
                if not virtual_env_packages or set(recipe_packages).intersection(
                    active_packages
                ):
                    raise ValueError(
                        f"The virtualenv recipe for {model_name} with {model_engine} "
                        f"requires online installation: {online_recipe.reason} "
                        "Supply compatible local wheels or disable virtualenv "
                        "installation for a preinstalled engine."
                    )
            if not settings.index_url:
                raise ValueError(
                    "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL=1 requires a "
                    "private index_url (configure the offline pip.conf)"
                )
            # This explicit flag distinguishes the bundled offline mirror from
            # an ordinary user-configured PyPI proxy. Rewriting merely because
            # index_url is present breaks online users whose mirror does not
            # carry the direct wheel.
            packages = rewrite_direct_url_packages_for_index(packages)
            direct_references = find_remote_direct_reference_packages(packages)
            if direct_references:
                raise ValueError(
                    "Offline virtualenv installation does not support "
                    "non-wheel direct references; preinstall or replace these "
                    f"requirements: {direct_references}"
                )

        # Keep torch aligned with any system-pinned torch companion package
        # (torchvision/torchaudio/torchcodec). Without this, the resolver may
        # upgrade torch in the child venv while the companion stays at the system
        # version, and the ABI mismatch crashes the model subprocess on relaunch
        # (issue #5156).
        packages = ensure_system_torch_pin(packages)
        packages = pin_sentence_transformers_numpy_abi(packages, model_engine)

        conf = dict(settings)
        conf.pop("packages", None)
        conf.pop("inherit_pip_config", None)
        conf.pop("online_only_engines", None)
        if XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED:
            conf["skip_installed"] = XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED
        direct_references = find_direct_reference_packages(packages)
        if direct_references and conf.get("skip_installed"):
            # xoscar's skip-installed optimization reconstructs an install list
            # from ``uv pip install --dry-run`` output.  Direct references are
            # reported as ``name @ URL`` rather than ``name==version`` and are
            # therefore omitted from that reconstructed list, leaving only
            # their dependencies installed.  Let uv handle the original
            # requirements directly so the top-level package is installed too.
            logger.info(
                "Disabling skip-installed optimization for direct-reference "
                "packages: %s",
                direct_references,
            )
            conf["skip_installed"] = False
        if force_reinstall_xllamacpp:
            # Bypass the satisfied-package filter so uv is actually invoked with
            # the GPU index even when a same-version CPU wheel is already
            # present.
            conf["skip_installed"] = False
        if (model_engine or "").lower() == "mlx" and any(
            re.match(r"torchvision(?![\w.-])", pkg.strip(), re.I) for pkg in packages
        ):
            # mlx-vlm can install Torch in the venv. Resolve torchvision with it
            # to avoid leaving an incompatible host torchvision in use.
            conf["skip_installed"] = False
        if modern_sglang_kernel:
            # The recipe pins a coherent SGLang release stack.  Re-run its
            # resolver even when the top-level packages are cached so exact
            # transitive pins such as Transformers and Torch are repaired too.
            conf["skip_installed"] = False
        variables = {}
        if model_engine:
            engine_value = model_engine.lower()
            variables["engine"] = engine_value
            variables["model_engine"] = engine_value

        setup_packages = packages.copy()
        flash_attn_packages = [
            package
            for package in setup_packages
            if is_model_find_links_only_requirement(model_name, package)
        ]
        regular_packages = [
            package
            for package in setup_packages
            if not is_model_find_links_only_requirement(model_name, package)
        ]
        # The upstream 5.5 vocoder distribution also pins incompatible
        # Pillow/librosa versions. Resolve its runtime deps in the model spec
        # and install just the vocoder code under the same setup lock.
        vocoder = "minicpmo-utils==2.0.2"
        install_vocoder = (
            (model_engine or "").lower() == "vllm-omni"
            and vocoder in active_packages
            and (model_name == "MiniCPM-o-5.5" or "MiniCPMO" in (architectures or []))
        )
        if install_vocoder:
            regular_packages.remove(vocoder)
        flash_attn_cuda_available = bool(flash_attn_packages) and (
            cls._is_cuda_device_available()
        )

        logger.info(
            "Installing packages %s in virtual env %s, with settings(%s)",
            setup_packages,
            virtual_env_manager.env_path,
            ", ".join([f"{k}={v}" for k, v in conf.items() if v]),
        )
        venv_path = str(virtual_env_manager.env_path)
        python_version = pathlib.Path(venv_path).name
        with _exclusive_venv_path_lock(venv_path, cancel_event):
            check_install_cancelled()
            fingerprint = _make_fingerprint(
                setup_packages,
                conf,
                variables,
                architectures,
                model_name=model_name,
                model_engine=model_engine,
                python_version=python_version,
            )
            setup_matches = _should_skip_venv_setup(
                venv_path,
                setup_packages,
                conf,
                variables,
                architectures,
                model_name=model_name,
                model_engine=model_engine,
                python_version=python_version,
            )
            usage_reserved = False
            try:
                if reserve_usage is not None and model_uid is not None:
                    reserve_usage(venv_path, fingerprint, model_uid, not setup_matches)
                    usage_reserved = True
                if not setup_matches:
                    if report_install_stage is not None:
                        report_install_stage("installing_dependencies")
                    check_install_cancelled()
                    # An interrupted reconfiguration can leave a partially changed env.
                    (pathlib.Path(venv_path) / ".xinference_setup_done").unlink(
                        missing_ok=True
                    )
                    _venv_setup_done.pop(venv_path, None)
                    if modern_sglang_kernel:
                        # SGLang 0.5.11 renamed the distribution while retaining the
                        # same import package.  Remove the cached legacy owner before
                        # the new wheel writes those files.
                        cls._uninstall_venv_package(
                            virtual_env_manager, "sgl-kernel", cancel_event
                        )
                    if force_reinstall_xllamacpp:
                        cls._uninstall_venv_package(
                            virtual_env_manager, "xllamacpp", cancel_event
                        )
                    from .virtual_env_manager import (
                        observe_dependency_install,
                        resolve_dependency_install_plan,
                    )

                    plan = (
                        resolve_dependency_install_plan(
                            virtual_env_manager, regular_packages, conf, variables
                        )
                        if report_install_progress is not None
                        else None
                    )
                    check_install_cancelled()
                    observer = None
                    if plan is not None and report_install_progress is not None:
                        plan_labels = [f"{name}=={version}" for name, version in plan]
                        report_install_progress(0, len(plan), plan_labels)
                        if plan:
                            try:
                                observer = observe_dependency_install(
                                    virtual_env_manager,
                                    plan,
                                    lambda completed, total: report_install_progress(
                                        completed, total, plan_labels
                                    ),
                                )
                            except Exception:
                                logger.debug(
                                    "Could not observe dependency installation",
                                    exc_info=True,
                                )
                    try:
                        with _sglang_source_build_environment(regular_packages):
                            check_install_cancelled()
                            virtual_env_manager.install_packages(
                                regular_packages, **conf, **variables
                            )
                    finally:
                        if observer is not None:
                            stopped, thread = observer
                            stopped.set()
                            thread.join(timeout=1)
                    check_install_cancelled()
                    if install_vocoder:
                        from .virtual_env_manager import install_minicpmo_vocoder

                        install_minicpmo_vocoder(
                            virtual_env_manager, vocoder, conf, cancel_event
                        )
                    if plan is not None and report_install_progress is not None:
                        report_install_progress(len(plan), len(plan), plan_labels)

                    from .virtual_env_manager import apply_flash_attn_wheel_post_install

                    apply_flash_attn_wheel_post_install(
                        model_name,
                        flash_attn_packages,
                        virtual_env_manager,
                        conf,
                        flash_attn_cuda_available,
                        cancel_event=cancel_event,
                    )

                    # deepdoc-lib[gpu] currently depends on both onnxruntime (base)
                    # and onnxruntime-gpu (extra). They install the same Python module,
                    # so a resolver may leave the CPU files in place even though the
                    # GPU distribution is present. Remove both distributions and put
                    # back only the GPU build after dependency resolution.
                    if model_name == "DeepDoc" and cls._is_cuda_device_available():
                        cls._uninstall_venv_package(
                            virtual_env_manager, "onnxruntime", cancel_event
                        )
                        cls._uninstall_venv_package(
                            virtual_env_manager, "onnxruntime-gpu", cancel_event
                        )
                        check_install_cancelled()
                        gpu_conf = conf.copy()
                        gpu_conf["skip_installed"] = False
                        virtual_env_manager.install_packages(
                            ["onnxruntime-gpu>=1.19.2"], **gpu_conf, **variables
                        )

                    # Post-install: flashinfer AOT workaround for sm_120 Blackwell.
                    # vllm 0.21.0 hard-pins flashinfer-cubin==0.6.8.post1 which has JIT
                    # compilation failure on sm_120. Force-upgrade to AOT versions.
                    # Run under the same lock — uv pip install mutates the venv and
                    # must stay serialized with install_packages() and other AOT
                    # upgrades when multiple replicas/workers share this venv.
                    # See optimize/20260702/2026070209.md
                    from .virtual_env_manager import (
                        apply_flashinfer_aot_post_install,
                        ensure_flashinfer_cubin_matches_post_install,
                        ensure_sglang_inherited_packages_compatible_post_install,
                    )

                    ensure_sglang_inherited_packages_compatible_post_install(
                        model_engine,
                        virtual_env_manager,
                        cancel_event=cancel_event,
                    )
                    allow_public_install = not XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL
                    apply_flashinfer_aot_post_install(
                        model_engine,
                        architectures,
                        virtual_env_manager,
                        conf,
                        cuda_version,
                        allow_public_install=allow_public_install,
                        cancel_event=cancel_event,
                    )
                    ensure_flashinfer_cubin_matches_post_install(
                        model_engine,
                        virtual_env_manager,
                        allow_public_install=allow_public_install,
                        cancel_event=cancel_event,
                        conf=conf,
                    )

                    # Apply engine-specific post-install patches.  These mutate files
                    # inside the shared virtualenv, so they must stay under the same
                    # lock and deduplication as install_packages and post-install
                    # hooks to avoid race conditions when multiple replicas share
                    # this venv.
                    if model_engine and model_engine.lower() == "vllm":
                        try:
                            from xinference.model.llm.vllm.patches import (
                                apply_vllm_patches,
                            )
                        except ImportError:
                            pass
                        else:
                            apply_vllm_patches(
                                env_path=venv_path,
                                model_name=model_name,
                                architectures=architectures,
                            )

                    check_install_cancelled()
                    _mark_venv_setup_done(
                        venv_path,
                        setup_packages,
                        conf,
                        variables,
                        architectures,
                        model_name=model_name,
                        model_engine=model_engine,
                        python_version=python_version,
                    )
                else:
                    logger.info(
                        "Virtual env %s already matches setup fingerprint %s; "
                        "skipping install_packages and post-install hooks",
                        venv_path,
                        fingerprint,
                    )
            except BaseException:
                if (
                    usage_reserved
                    and release_usage is not None
                    and model_uid is not None
                ):
                    release_usage(model_uid, venv_path)
                raise
            return fingerprint

    async def _get_progressor(
        self,
        request_id: str,
        initial_info: str = "Start to launch model",
        launch: bool = False,
    ):
        from .progress_tracker import Progressor, ProgressTrackerActor

        progress_tracker_ref = self._progress_tracker_ref
        if progress_tracker_ref is None:
            progress_tracker_ref = self._progress_tracker_ref = await xo.actor_ref(
                address=self._supervisor_address, uid=ProgressTrackerActor.default_uid()
            )

        progressor = Progressor(
            request_id,
            progress_tracker_ref,
            asyncio.get_running_loop(),
            generation=uuid.uuid4().hex if launch else None,
        )
        await progressor.start()
        progressor.set_progress(0.0, initial_info)
        if launch:
            self.__dict__.setdefault("_launch_progressors", {})[
                request_id.removeprefix("launching-")
            ] = progressor
        return progressor

    async def _finish_launch_progress(
        self, model_uid: str, success: bool, progressor: Optional["Progressor"] = None
    ) -> None:
        progressors = getattr(self, "_launch_progressors", {})
        current = progressors.get(model_uid)
        if current is None or (progressor is not None and current is not progressor):
            return
        progressors.pop(model_uid, None)
        try:
            await xo.wait_for(current.finish_launch(success), timeout=5)
        except Exception:
            # Progress reporting must not turn a ready model into a failed
            # launch, nor prevent resource cleanup after an engine failure.
            logger.warning(
                "Failed to finish launch progress for %s", model_uid, exc_info=True
            )

    @classmethod
    def _upload_download_progress(
        cls,
        progressor: "Progressor",
        downloader: CancellableDownloader,
        completion_stage: str = "loading",
        succeeded_event: Optional[threading.Event] = None,
    ):
        while not downloader.done:
            # A live download must not look terminal to polling clients even if
            # a third-party tqdm layout briefly yields a saturated estimate.
            progress = min(downloader.get_progress(), 0.99)
            progressor.set_progress(
                progress,
                "Downloading model files",
                {
                    "stage": "downloading",
                    "download_files": downloader.get_download_progress_details(),
                    "updated_at": time.time(),
                },
            )
            downloader.wait(1)

        cancelled = downloader.cancelled
        failed = succeeded_event is not None and not succeeded_event.is_set()
        progressor.set_progress(
            1.0,
            (
                "Download cancelled"
                if cancelled
                else (
                    "Model download failed"
                    if failed
                    else (
                        "Model download completed"
                        if completion_stage == "completed"
                        else "Start to load model"
                    )
                )
            ),
            {
                "stage": (
                    "cancelled"
                    if cancelled
                    else ("failed" if failed else completion_stage)
                ),
                "download_files": [],
                "updated_at": time.time(),
            },
        )

    async def _download_model_files(
        self,
        operation_uid: str,
        request_id: str,
        download_info: DownloadInfo,
        progressor: "Progressor",
        model_type: str,
        model_name: str,
        model_engine: Optional[str],
        model_format: Optional[str],
        model_size_in_billions: Optional[Union[int, str]],
        quantization: Optional[str],
        peft_model_config: Optional[PeftModelConfig],
        download_hub: Optional[
            Literal["auto", "huggingface", "modelscope", "openmind_hub", "csghub"]
        ],
        model_path: Optional[str],
        model_kwargs: Dict[str, Any],
        completion_stage: str,
        model_python_executable: Optional[str] = None,
        model_env: Optional[Dict[str, str]] = None,
        recovery_python_executable: Optional[str] = None,
    ) -> Tuple[Any, CancellableDownloader]:
        """Download/cache model artifacts for launch and cache-only operations.

        ``create_model_instance`` is the existing family dispatcher that owns
        every model-specific cache step (including draft, projector, ControlNet,
        GGUF, and lightning artifacts).  This helper deliberately stops before
        virtualenv preparation, sub-pool creation, actor creation, and ``load``.
        """
        address = getattr(self, "address", None)
        llm_selection_failed = False

        @contextmanager
        def llm_selection() -> Iterator[None]:
            nonlocal llm_selection_failed
            try:
                yield
            except (Exception, asyncio.CancelledError):
                llm_selection_failed = True
                raise

        if model_type.lower() == "audio":
            # Derive startup context here, overriding any client-supplied
            # kwargs. Only the trusted selected interpreter may be probed.
            model_kwargs = {
                **model_kwargs,
                "_xinference_cache_only": completion_stage == "completed",
                "_xinference_model_python_executable": model_python_executable,
                "_xinference_model_env": model_env,
            }
        elif model_type.lower() == "image":
            model_kwargs = {
                **model_kwargs,
                "_xinference_model_python_executable": model_python_executable,
            }
        elif model_type.lower() == "embedding":
            # Only the interpreter selected by recovery may be inspected here.
            # A managed environment has not installed its dependencies yet.
            model_kwargs = {
                **model_kwargs,
                "_xinference_cache_only": completion_stage == "completed",
                "_xinference_model_python_executable": recovery_python_executable,
                "_xinference_model_env": model_env,
            }
        elif model_type == "LLM":
            model_kwargs = {
                **model_kwargs,
                "_xinference_llm_selection": llm_selection(),
            }
            if (model_engine or "").lower() == "strata":
                # Preparation runs here, before the allocated replica process exists.
                model_kwargs["_xinference_model_env"] = model_env
        upload_progress_task: Optional[asyncio.Task] = None
        succeeded_event = threading.Event()
        downloader = CancellableDownloader(cancelled_event=download_info.cancel_event)
        try:
            with downloader:
                download_info.downloader = downloader
                upload_progress_task = asyncio.create_task(
                    asyncio.to_thread(
                        self._upload_download_progress,
                        progressor,
                        downloader,
                        completion_stage,
                        succeeded_event,
                    )
                )
                with progressor:
                    # Limit hf_hub download concurrency to reduce GIL
                    # contention that starves the event loop.
                    original_hf_workers = os.environ.get("HF_HUB_DOWNLOAD_WORKERS")
                    os.environ["HF_HUB_DOWNLOAD_WORKERS"] = str(
                        XINFERENCE_MODEL_DOWNLOAD_WORKERS
                    )
                    try:
                        if not XINFERENCE_LOG_CONSOLE:
                            from ..deploy.utils import redirect_streams_to_logger

                            def _create_with_redirect():
                                with redirect_streams_to_logger(
                                    XINFERENCE_LOG_DOWNLOAD_PROGRESS
                                ):
                                    return create_model_instance(
                                        operation_uid,
                                        model_type,
                                        model_name,
                                        model_engine,
                                        model_format,
                                        model_size_in_billions,
                                        quantization,
                                        peft_model_config,
                                        download_hub,
                                        model_path,
                                        **model_kwargs,
                                    )

                            create = asyncio.to_thread(_create_with_redirect)
                        else:
                            create = asyncio.to_thread(
                                create_model_instance,
                                operation_uid,
                                model_type,
                                model_name,
                                model_engine,
                                model_format,
                                model_size_in_billions,
                                quantization,
                                peft_model_config,
                                download_hub,
                                model_path,
                                **model_kwargs,
                            )
                        # Keep the admission entry until the file-producing
                        # thread exits, even when its caller is cancelled.
                        model = await finish_before_cancelling(create)
                        succeeded_event.set()
                    finally:
                        if original_hf_workers is not None:
                            os.environ["HF_HUB_DOWNLOAD_WORKERS"] = original_hf_workers
                        else:
                            os.environ.pop("HF_HUB_DOWNLOAD_WORKERS", None)
            # Publish while the producer is still admitted, even if the
            # independent progress reporter has already failed.
            family = model.model_family
            projector = model_kwargs.get("multimodal_projector")
            default_projector = getattr(family, "multimodal_projector", None)
            if projector is not None:
                family.multimodal_projector = projector
            if model_type == "LLM" and getattr(
                family.model_specs[0], "multimodal_projectors", None
            ):
                from ..model.llm.core import generate_llm_version_info

                # Match startup inventory. An external projector or model path
                # does not complete a missing file in the managed cache.
                version_info = [
                    row
                    for row in generate_llm_version_info(family)[family.model_name]
                    if row["cache_status"]
                ]
            else:
                selected_version = family.to_version_info()
                if model_type == "LLM" and projector != default_projector:
                    version_info = [
                        {**selected_version, "multimodal_projector": default_projector}
                    ]
                else:
                    version_info = selected_version
            await self.update_cache_status(
                model_name, version_info, model_type=model_type
            )
        except (Exception, asyncio.CancelledError):
            if address is not None and not llm_selection_failed:
                uncertain_cache_workers.add(address)
            raise
        finally:
            # Exiting CancellableDownloader signals this reporter to finish.
            if upload_progress_task is not None:
                try:
                    await upload_progress_task
                except (Exception, asyncio.CancelledError):
                    # A Flexible launcher can write outside its reported model_uri.
                    if model_type == "flexible" and address is not None:
                        uncertain_cache_workers.add(address)
                    raise
        logger.debug(
            "Model files prepared: request_id=%s, operation_uid=%s",
            request_id,
            operation_uid,
        )
        return model, downloader

    @staticmethod
    def _cancel_download(download_info: DownloadInfo) -> None:
        download_info.cancel_event.set()
        if download_info.downloader is not None:
            download_info.downloader.cancel()

    @log_async(logger=logger, level=logging.INFO)
    @management_operation
    async def cache_builtin_model(
        self,
        cache_uid: str,
        model_name: str,
        model_size_in_billions: Optional[Union[int, str]],
        model_format: Optional[str],
        quantization: Optional[str],
        model_engine: Optional[str],
        model_type: str = "LLM",
        peft_model_config: Optional[PeftModelConfig] = None,
        download_hub: Optional[
            Literal["auto", "huggingface", "modelscope", "openmind_hub", "csghub"]
        ] = None,
        model_path: Optional[str] = None,
        enable_virtual_env: Optional[bool] = None,
        virtual_env_packages: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Cache model artifacts without reserving devices or loading a model."""
        if model_type.lower() == "audio":
            from ..model.audio.core import resolve_audio_model_name_and_engine

            model_name, model_engine = resolve_audio_model_name_and_engine(
                model_name, model_engine, use_default_engine=True
            )
        elif model_type.lower() == "image":
            from ..model.image.core import resolve_image_model_engine

            model_engine = resolve_image_model_engine(
                model_name,
                model_engine,
                model_format=model_format,
                gguf_quantization=kwargs.get("gguf_quantization"),
                gguf_model_path=kwargs.get("gguf_model_path"),
            )
        elif model_type.lower() == "video":
            from ..model.video.core import resolve_video_model_name_and_engine

            model_name, model_engine = resolve_video_model_name_and_engine(
                model_name, model_engine, use_default_engine=True
            )
        elif model_type.lower() == "world":
            from ..model.world.core import resolve_world_model_engine

            model_engine = resolve_world_model_engine(model_name, model_engine)
        elif model_type.lower() == "decision":
            from ..model.decision.core import match_decision_spec

            model_engine = match_decision_spec(
                model_name,
                model_engine,
                model_format,
                quantization,
                download_hub=(
                    resolve_model_download_hub(download_hub)
                    if model_path is None
                    else None
                ),
                cpu_only=kwargs.get("device") == "cpu",
            ).model_engine
        elif model_type.lower() == "3d":
            from ..model.three_d.core import resolve_three_d_model_engine

            model_engine = resolve_three_d_model_engine(model_name, model_engine)

        if model_path is not None and not os.path.exists(model_path):
            raise ValueError(
                f"Invalid input. `model_path`: {model_path} File or directory does not exist."
            )
        self._check_model_is_valid(model_name, model_format)
        download_payload = {
            "model_name": model_name,
            "model_size_in_billions": model_size_in_billions,
            "model_format": model_format,
            "quantization": quantization,
            "model_engine": model_engine,
            "model_type": model_type,
            "download_hub": download_hub,
            "model_path": model_path,
            **kwargs,
        }
        async with self._download_artifact_cleanup_lock:
            if cache_uid in self._cache_uid_to_download_info:
                raise ValueError(f"Cache operation {cache_uid} is already running")
            download_info = DownloadInfo(payload=download_payload)
            self._cache_uid_to_download_info[cache_uid] = download_info
        try:
            async with self._launch_semaphore:
                if download_info.cancel_event.is_set():
                    raise asyncio.CancelledError(
                        f"Download cancelled while waiting in queue: {cache_uid}"
                    )

                model_kwargs = kwargs.copy()
                model_kwargs["enable_virtual_env"] = enable_virtual_env
                if model_type == "LLM":
                    model_kwargs["_xinference_cache_only"] = True
                if model_type.lower() == "image":
                    # Cache-only operations intentionally require no runnable
                    # image runtime or allocated accelerator.
                    model_kwargs["_xinference_skip_runtime_preflight"] = True
                if (
                    model_type.lower() == "video"
                    and model_engine
                    and model_engine.lower() == "mlx"
                ):
                    model_kwargs["_xinference_virtual_env_packages"] = (
                        virtual_env_packages
                    )

                request_id = "caching-" + cache_uid
                progressor = await self._get_progressor(
                    request_id, "Start to download model"
                )
                model, downloader = await self._download_model_files(
                    operation_uid=cache_uid,
                    request_id=request_id,
                    download_info=download_info,
                    progressor=progressor,
                    model_type=model_type,
                    model_name=model_name,
                    model_engine=model_engine,
                    model_format=model_format,
                    model_size_in_billions=model_size_in_billions,
                    quantization=quantization,
                    peft_model_config=peft_model_config,
                    download_hub=download_hub,
                    model_path=model_path,
                    model_kwargs=model_kwargs,
                    completion_stage="completed",
                )
                if downloader.cancelled:
                    downloader.raise_error(error_msg="Download cancelled")

                return {
                    "cache_uid": cache_uid,
                    "model_name": model_name,
                    "model_engine": model_engine,
                    "worker_address": self.address,
                    "version_info": model.model_family.to_version_info(),
                }
        finally:
            self._cache_uid_to_download_info.pop(cache_uid, None)

    @log_async(logger=logger, level=logging.INFO)
    @management_operation
    async def launch_builtin_model(
        self,
        model_uid: str,
        model_name: str,
        model_size_in_billions: Optional[Union[int, str]],
        model_format: Optional[str],
        quantization: Optional[str],
        model_engine: Optional[str],
        model_type: str = "LLM",
        n_gpu: Optional[Union[int, str]] = "auto",
        n_worker: Optional[int] = 1,
        shard: Optional[int] = 0,
        driver_info: Optional[dict] = None,
        peft_model_config: Optional[PeftModelConfig] = None,
        request_limits: Optional[int] = None,
        gpu_idx: Optional[Union[int, List[int]]] = None,
        download_hub: Optional[
            Literal["auto", "huggingface", "modelscope", "openmind_hub", "csghub"]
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
        if model_type == "LLM":
            if model_format is not None and not isinstance(model_format, str):
                raise ValueError(
                    f"model_format must be a string, got {type(model_format).__name__}"
                )
            if model_format:
                # LLM spec formats are lowercase; normalize before any format check.
                model_format = model_format.lower()
        # !!! Note that The following code must be placed at the very beginning of this function,
        # or there will be problems with auto-recovery.
        # Because `locals()` will collect all the local parameters of this function and pass to this function again.
        launch_args = locals()
        launch_args.pop("self")
        launch_args.pop("kwargs")
        # Private hints belong only to the reservation phase. Do not forward
        # them to model constructors or cache them in get_launch_args().
        placement_hints = {
            key: kwargs.pop(key)
            for key in ("_scheduler_reserved_gpus", "_scheduler_last_gpus")
            if key in kwargs
        }
        launch_args.update(kwargs)
        launch_args["launch_ts"] = int(time.time())
        if is_cpu_only_model(model_type, model_name):
            validate_cpu_only_placement(
                model_name, n_gpu, gpu_idx, kwargs.get("device")
            )
            n_gpu = launch_args["n_gpu"] = None
            gpu_idx = launch_args["gpu_idx"] = None
        # Keep provenance in the persisted replica launch without sending it to the engine.
        assistant_setup_id = kwargs.pop("_assistant_setup_id", None)
        autoscaling = kwargs.pop(
            "_replica_autoscaling", kwargs.pop("_embedding_autoscaling", None)
        )
        if autoscaling is not None and n_worker != 1:
            raise ValueError("Automatic replica changes require one worker per replica")
        from ..model.llm.context_length import validate_context_length_launch

        validate_context_length_launch(model_type, model_engine, kwargs)
        if model_type.lower() == "audio":
            from ..model.audio.core import resolve_audio_model_name_and_engine

            model_name, model_engine = resolve_audio_model_name_and_engine(
                model_name, model_engine, use_default_engine=True
            )
            launch_args["model_name"] = model_name
            launch_args["model_engine"] = model_engine
        elif model_type.lower() == "image":
            from ..model.image.core import resolve_image_model_engine

            model_engine = resolve_image_model_engine(
                model_name,
                model_engine,
                model_format=model_format,
                gguf_quantization=kwargs.get("gguf_quantization"),
                gguf_model_path=kwargs.get("gguf_model_path"),
            )
            launch_args["model_engine"] = model_engine
        elif model_type.lower() == "video":
            from ..model.video.core import resolve_video_model_name_and_engine

            model_name, model_engine = resolve_video_model_name_and_engine(
                model_name, model_engine, use_default_engine=True
            )
            launch_args["model_name"] = model_name
            launch_args["model_engine"] = model_engine
        elif model_type.lower() in ("embedding", "rerank"):
            if model_engine is None:
                # Resolve before naming the virtualenv and selecting its packages.
                model_engine = await asyncio.to_thread(
                    _resolve_default_embedding_rerank_engine,
                    model_type,
                    model_name,
                    model_format,
                    quantization,
                    download_hub,
                    model_path,
                )
                launch_args["model_engine"] = model_engine
            if model_type.lower() == "embedding":
                from ..model.embedding.wemm_omni import is_wemm_omni_model

                if is_wemm_omni_model(model_name):
                    from ..model.embedding.wemm_gguf.core import (
                        validate_wemm_gguf_launch_host,
                    )

                    validate_wemm_gguf_launch_host(model_engine)
        elif model_type.lower() == "world":
            from ..model.world.core import (
                check_world_model_host,
                resolve_world_model_engine,
            )

            model_engine = resolve_world_model_engine(model_name, model_engine)
            launch_args["model_engine"] = model_engine
            # Host requirements (notably CUDA) are knowable from the registry.
            # Reject before virtualenv creation, downloads, GPU reservation, or
            # subpool startup can leave launch side effects behind.
            check_world_model_host(
                model_name,
                model_engine,
                download_hub=download_hub,
                enable_virtual_env=enable_virtual_env,
            )
        elif model_type.lower() == "decision":
            from ..model.decision.core import decision_engine_error, match_decision_spec

            decision_spec = match_decision_spec(
                model_name,
                model_engine,
                model_format,
                quantization,
                download_hub=(
                    resolve_model_download_hub(download_hub)
                    if model_path is None
                    else None
                ),
                model_version=kwargs.get("_xinference_decision_version"),
                cpu_only=(n_gpu is None and gpu_idx is None)
                or kwargs.get("device") == "cpu",
            )
            model_engine = decision_spec.model_engine
            assert model_engine is not None
            uses_default_python = kwargs.get("model_python_executable") is None
            error = decision_engine_error(
                model_engine,
                decision_spec,
                check_package=not (
                    XINFERENCE_ENABLE_VIRTUAL_ENV
                    if enable_virtual_env is None
                    else enable_virtual_env
                )
                and uses_default_python,
                check_python=uses_default_python,
            )
            if error is not None:
                raise ValueError(error)
            if n_worker != 1:
                raise ValueError("Decision replicas require one worker.")
            if model_engine in {"vLLM", "SGLang"} and (
                (n_gpu is None and gpu_idx is None)
                or (isinstance(n_gpu, int) and n_gpu != 1 and gpu_idx is None)
                or (isinstance(gpu_idx, list) and len(gpu_idx) != 1)
            ):
                raise ValueError(
                    f"Decision models on {model_engine} require one GPU per replica."
                )
            # The engines run each joint-schema forward pass on one GPU.
            if (
                model_engine in {"vLLM", "SGLang"}
                and n_gpu == "auto"
                and gpu_idx is None
            ):
                n_gpu = 1
            if (
                n_gpu is None
                and gpu_idx is None
                and model_engine in {"llama.cpp", "Transformers"}
            ):
                kwargs.setdefault("device", "cpu")
            launch_args.update(model_engine=model_engine, n_gpu=n_gpu)
        elif model_type.lower() == "3d":
            from ..model.three_d.core import prepare_three_d_model_launch

            model_engine, request_limits = prepare_three_d_model_launch(
                model_name,
                model_engine,
                download_hub,
                n_worker=n_worker,
                n_gpu=n_gpu,
                gpu_idx=gpu_idx,
                device=kwargs.get("device"),
                request_limits=request_limits,
            )
            launch_args["model_engine"] = model_engine
            launch_args["request_limits"] = request_limits
        envs = _inject_jina_v3_allocator_env(model_type, model_name, envs, launch_args)

        try:
            origin_uid, _ = parse_replica_model_uid(model_uid)
        except Exception as e:
            logger.exception(e)
            raise
        try:
            _ = await self.get_supervisor_ref()
            if self._event_collector_ref is not None:
                await self._event_collector_ref.report_event(
                    origin_uid,
                    Event(
                        event_type=EventType.INFO,
                        event_ts=int(time.time()),
                        event_content="Launch model",
                    ),
                )
        except Exception as e:
            # Report callback error can be log and ignore, should not interrupt the Process
            logger.error("report_event error: %s" % (e), exc_info=True)

        if gpu_idx is not None:
            logger.info(
                f"You specify to launch the model: {model_name} on GPU index: {gpu_idx} "
                f"of the worker: {self.address}, "
                f"xinference will automatically ignore the `n_gpu` option."
            )
            if isinstance(gpu_idx, int):
                gpu_idx = [gpu_idx]
            assert isinstance(gpu_idx, list)

        if n_gpu is not None:
            if isinstance(n_gpu, int) and (n_gpu <= 0 or n_gpu > gpu_count()):
                raise ValueError(
                    f"The parameter `n_gpu` must be greater than 0 and "
                    f"not greater than the number of GPUs: {gpu_count()} on the machine."
                )
            if isinstance(n_gpu, str) and n_gpu != "auto":
                raise ValueError("Currently `n_gpu` only supports `auto`.")

        device = kwargs.get("device")
        if device and device.lower().startswith("cpu"):
            n_gpu = None

        if peft_model_config is not None:
            if model_type in ("embedding", "rerank"):
                raise ValueError(
                    f"PEFT adaptors cannot be applied to embedding or rerank models."
                )
            if model_type == "LLM" and model_format in ("ggufv2",):
                raise ValueError(
                    f"PEFT adaptors can only be applied to pytorch-like models"
                )
        if model_path is not None:
            if not os.path.exists(model_path):
                raise ValueError(
                    f"Invalid input. `model_path`: {model_path} File or directory does not exist."
                )

        retained = weight_owners(self).get(model_uid)
        claim = _recovery_claim.get()
        assert model_uid not in self._model_uid_to_model
        self._check_model_is_valid(model_name, model_format)

        _was_queued = False
        launch_info = None
        try:
            cleanup_lock = getattr(self, "_download_artifact_cleanup_lock", None)
            if cleanup_lock is None:
                cleanup_lock = self._download_artifact_cleanup_lock = asyncio.Lock()
            async with cleanup_lock:
                if self.get_model_launch_status(model_uid) is not None:
                    raise ValueError(f"{model_uid} is running")
                # Another launch may have failed while this request waited for
                # the lock. Its outstanding cleanup still owns the reservation.
                current = weight_owners(self).get(model_uid)
                if current is not None and current.cleanup_pending:
                    raise RuntimeError(f"GPU cleanup is still pending for {model_uid}")
                if current is not retained or (
                    claim is not None and model_uid not in claim
                ):
                    raise RuntimeError("Replica recovery was superseded")
                if claim is None:
                    if retained is not None:
                        raise ValueError(f"{model_uid} is recovering")
                    for active in self.__dict__.get(
                        "_recovering_models_by_pool", {}
                    ).values():
                        active.discard(model_uid)
                self._model_uid_launching_guard[model_uid] = launch_info = LaunchInfo(
                    payload=(
                        {**launch_args, **placement_hints}
                        if placement_hints
                        else launch_args
                    )
                )

            # Launch concurrency control: queue if semaphore is full
            if self._launch_semaphore.locked():
                self._launch_waiting += 1
                logger.info(
                    "Launch queued: model_name=%s, model_uid=%s (active: %d/%d, queued: %d)",
                    model_name,
                    model_uid,
                    self._launch_active,
                    XINFERENCE_MAX_CONCURRENT_LAUNCHES,
                    self._launch_waiting,
                )
                _was_queued = True

            async with self._launch_semaphore:
                if _was_queued:
                    self._launch_waiting -= 1
                    _was_queued = False
                self._launch_active += 1
                logger.info(
                    "Launch started: model_name=%s, model_uid=%s (active: %d/%d, queued: %d)",
                    model_name,
                    model_uid,
                    self._launch_active,
                    XINFERENCE_MAX_CONCURRENT_LAUNCHES,
                    self._launch_waiting,
                )
                try:
                    # Check if cancelled while waiting in queue
                    if launch_info.cancel_event.is_set():
                        raise RuntimeError(
                            f"Launch cancelled while waiting in queue: {model_uid}"
                        )

                    # Video engine host/tuple/hub checks are side-effect-free.
                    # Run them before even creating a same-interpreter venv so
                    # incompatible Apple-Silicon/Python/source requests leave no
                    # cache or virtualenv artifacts behind.
                    if model_type.lower() == "video" and model_engine:
                        from ..model.video.core import match_diffusion
                        from ..model.video.engine_family import (
                            check_engine_by_model_name_and_engine_with_virtual_env,
                        )

                        video_model_spec = match_diffusion(
                            model_name,
                            download_hub,
                            model_engine=model_engine,
                        )
                        check_engine_by_model_name_and_engine_with_virtual_env(
                            model_engine,
                            model_name,
                            model_format,
                            quantization,
                            model_family=video_model_spec,
                        )

                    # virtualenv
                    model_python_executable = kwargs.pop(
                        "model_python_executable", None
                    )
                    if model_python_executable is not None:
                        from .worker_relaunch import validate_relaunch_options

                        validate_relaunch_options(model_python_executable)
                        enable_virtual_env = False
                    virtual_env_name = kwargs.pop("virtual_env_name", None)
                    engine_name = (model_engine or "default").lower()
                    virtual_env_path = _model_virtual_env_path(model_name, engine_name)
                    create_task = asyncio.create_task(
                        asyncio.to_thread(
                            self._create_virtual_env_manager,
                            enable_virtual_env,
                            virtual_env_name,
                            virtual_env_path,
                            launch_info.cancel_event,
                        )
                    )
                    try:
                        virtual_env_manager = await asyncio.shield(create_task)
                    except asyncio.CancelledError:
                        launch_info.cancel_event.set()
                        await _wait_for_launch_cleanup(
                            asyncio.gather(create_task, return_exceptions=True)
                        )
                        raise
                    subpool_python_path = (
                        model_python_executable
                        or resolve_virtualenv_python_path(virtual_env_manager)
                    )
                    subpool_envs = build_subpool_envs_for_virtual_env(
                        envs,
                        enable_virtual_env,
                        virtual_env_manager,
                        model_engine,
                    )
                    if model_python_executable is not None:
                        from .utils import build_subpool_envs_for_python

                        subpool_envs = build_subpool_envs_for_python(
                            subpool_envs, model_python_executable
                        )
                    if kwargs.get("_nixl_config") is not None:
                        from ..model.llm.vllm.pd import configure_nixl_environment

                        configure_nixl_environment(subpool_envs, self.address)
                    # Auxiliary model downloads may run later in ModelActor.load,
                    # after the worker's download-phase environment has been
                    # restored. Propagate the same effective worker count to the
                    # model subprocess so those snapshot downloads are limited too.
                    subpool_envs["HF_HUB_DOWNLOAD_WORKERS"] = str(
                        XINFERENCE_MODEL_DOWNLOAD_WORKERS
                    )
                    # Reserve devices now (before download/virtualenv
                    # install): allocate_devices/allocate_devices_with_gpu_idx
                    # record the reservation synchronously, so concurrent
                    # launches (up to XINFERENCE_MAX_CONCURRENT_LAUNCHES) see
                    # each other's picks for idle-first placement and
                    # multi-replica load balancing instead of all racing to
                    # allocate off the same stale snapshot once their prep
                    # phase finishes.
                    llm_admission = autoscaling if model_type.lower() == "llm" else None
                    exclusive_gpu = llm_admission is not None and not llm_admission.get(
                        "allow_gpu_sharing", False
                    )
                    memory_mib = (
                        llm_admission.get("memory_per_replica_mib")
                        if llm_admission is not None
                        else None
                    )
                    if retained is not None:
                        # Keep the original reservation, including implicit GPU
                        # placement. _spawn_subpool still rechecks resource policy.
                        if self._weight_cache_owners.get(model_uid) is not retained:
                            raise RuntimeError("Weight owner changed during recovery")
                        devices = list(retained.devices)
                        subpool_alloc_env = dict(subpool_envs)
                        device_key = (
                            get_available_device_env_name() or "CUDA_VISIBLE_DEVICES"
                        )
                        subpool_alloc_env[device_key] = ",".join(devices)
                        subpool_alloc_env["XINFERENCE_MODEL_UID"] = model_uid
                    elif memory_mib is None:
                        subpool_alloc_env, devices = (
                            await self._allocate_subpool_devices(
                                model_uid,
                                model_type,
                                n_gpu=n_gpu,
                                gpu_idx=gpu_idx,
                                env=subpool_envs,
                                require_exclusive_gpu=exclusive_gpu,
                            )
                        )
                    else:
                        subpool_alloc_env, devices = (
                            await self._allocate_replica_with_memory(
                                model_uid,
                                model_type,
                                n_gpu,
                                gpu_idx,
                                subpool_envs,
                                exclusive_gpu,
                                memory_mib,
                            )
                        )
                    # The model subprocess itself must not be spawned before
                    # the virtualenv is populated: the subprocess boots on
                    # the venv's python, and base libraries imported during
                    # its bootstrap (numpy, and torch via xinference's own
                    # import chain) are cached in sys.modules from whatever
                    # is visible at that moment — packages installed
                    # afterwards cannot replace them. Spawning before install
                    # therefore made the first launch after a venv (re)build
                    # fail with host/venv version mixes (e.g. venv numba vs
                    # host numpy, venv torchvision vs host torch).
                    # Single-worker launches defer only the spawn (not the
                    # device reservation above) until after
                    # _prepare_virtual_env; sharded multi-worker launches
                    # need the subpool address inside model_kwargs before
                    # model instantiation, so they still spawn immediately.
                    subpool_address: Optional[str] = None
                    all_subpool_addresses: List[str] = []
                    binding = retained
                    handoff_dir = None
                    try:
                        # Multi-worker/sharded launches spawn the subpool up
                        # front (the address is needed in model_kwargs before
                        # model instantiation). Keep it inside the try so a
                        # failure here is caught below and release_devices +
                        # subpool cleanup run, avoiding GPU/subpool leaks.
                        if n_worker > 1:  # type: ignore
                            subpool_address = await self._spawn_subpool(
                                model_uid,
                                subpool_alloc_env,
                                devices,
                                start_python=subpool_python_path,
                            )
                            all_subpool_addresses.append(subpool_address)
                        xavier_config: Optional[Dict] = kwargs.pop(
                            "xavier_config", None
                        )
                        model_kwargs = kwargs.copy()
                        model_kwargs["enable_virtual_env"] = enable_virtual_env
                        if model_type == "LLM" and engine_name == "strata":
                            # The native installer runs on the worker before model
                            # download. Never take its destination from launch args.
                            model_kwargs["_xinference_strata_venv"] = (
                                str(virtual_env_manager.env_path)
                                if virtual_env_manager is not None
                                else None
                            )
                        if (
                            model_type.lower() == "video"
                            and model_engine
                            and model_engine.lower() == "mlx"
                        ):
                            model_kwargs["_xinference_virtual_env_packages"] = (
                                virtual_env_packages
                            )
                        if n_worker > 1:  # type: ignore
                            # for model across workers,
                            # add a few kwargs
                            model_kwargs.update(
                                dict(
                                    address=subpool_address,
                                    n_worker=n_worker,
                                    shard=shard,
                                    driver_info=driver_info,
                                )
                            )

                        dependency_install_details: Dict[str, Any] = {}
                        virtual_env_fingerprint = None

                        async def prepare_model_environment(
                            family, resolved_model_format
                        ):
                            nonlocal virtual_env_fingerprint
                            if virtual_env_manager:
                                progressor.set_progress(
                                    0.0,
                                    "Waiting to prepare model dependencies",
                                    {
                                        "stage": "waiting_for_dependencies",
                                        "updated_at": time.time(),
                                    },
                                )

                                def report_install_stage(stage: str) -> None:
                                    dependency_install_details[
                                        "dependency_install_status"
                                    ] = "performed"
                                    progressor.set_progress(
                                        0.0,
                                        "Installing model dependencies",
                                        {"stage": stage, "updated_at": time.time()},
                                    )

                                def report_install_progress(
                                    completed: int, total: int, plan: List[str]
                                ) -> None:
                                    dependency_install_details.update(
                                        dependency_install_completed=completed,
                                        dependency_install_total=total,
                                        dependency_install_plan=plan,
                                    )
                                    progressor.set_progress(
                                        0.0,
                                        "Installing model dependencies",
                                        {
                                            "stage": "installing_dependencies",
                                            "dependency_install_completed": completed,
                                            "dependency_install_total": total,
                                            "dependency_install_plan": plan,
                                            "updated_at": time.time(),
                                        },
                                    )

                                launch_info.virtual_env_manager = virtual_env_manager

                                def prepare_dependencies(*args, **kwargs):
                                    scope = getattr(
                                        type(virtual_env_manager),
                                        "dependency_operations",
                                        None,
                                    )
                                    manager_scope = (
                                        scope(virtual_env_manager)
                                        if scope
                                        else nullcontext()
                                    )
                                    with manager_scope:
                                        return self._prepare_virtual_env(
                                            *args, **kwargs
                                        )

                                prepare_task = asyncio.create_task(
                                    asyncio.to_thread(
                                        prepare_dependencies,
                                        virtual_env_manager,
                                        family.virtualenv,
                                        virtual_env_packages,
                                        model_engine,
                                        model_name=model_name,
                                        architectures=getattr(
                                            family,
                                            "_resolve_architectures",
                                            lambda: None,
                                        )(),
                                        model_format=resolved_model_format,
                                        virtual_env_find_links=virtual_env_find_links,
                                        virtual_env_index_url=virtual_env_index_url,
                                        virtual_env_extra_index_urls=virtual_env_extra_index_urls,
                                        model_uid=model_uid,
                                        reserve_usage=self._reserve_virtual_env_usage,
                                        release_usage=self._release_virtual_env_usage,
                                        report_install_stage=report_install_stage,
                                        report_install_progress=report_install_progress,
                                        cancel_event=launch_info.cancel_event,
                                    )
                                )
                                try:
                                    virtual_env_fingerprint = await asyncio.shield(
                                        prepare_task
                                    )
                                except asyncio.CancelledError:
                                    # asyncio.to_thread cannot stop the underlying
                                    # installer. Wait for it to leave the path lock
                                    # before releasing the usage reservation.
                                    launch_info.cancel_event.set()

                                    async def stop_preparation():
                                        try:
                                            await _cancel_dependency_install(
                                                virtual_env_manager
                                            )
                                        except Exception:
                                            logger.warning(
                                                "Failed to interrupt dependency setup for %s",
                                                model_uid,
                                                exc_info=True,
                                            )
                                        await asyncio.gather(
                                            prepare_task, return_exceptions=True
                                        )

                                    await _wait_for_launch_cleanup(
                                        asyncio.create_task(stop_preparation())
                                    )
                                    raise
                                assert virtual_env_fingerprint is not None
                                if (
                                    "dependency_install_status"
                                    not in dependency_install_details
                                ):
                                    dependency_install_details[
                                        "dependency_install_status"
                                    ] = "skipped"
                                self._activate_virtual_env_usage(
                                    virtual_env_path,
                                    virtual_env_fingerprint,
                                    model_uid,
                                )

                        progressor = await self._get_progressor(
                            "launching-" + model_uid, launch=True
                        )
                        # split into download and launch
                        progressor.split_stages(2, stage_weight=[0, 0.8, 1.0])
                        if model_type.lower() == "image":
                            model_kwargs.pop("_xinference_skip_runtime_preflight", None)
                            from ..model.image.core import (
                                match_diffusion as match_image_diffusion,
                            )
                            from ..model.image.engine_family import IMAGE_ENGINES

                            image_params: List[Dict[str, Any]] = next(
                                (
                                    params
                                    for engine, params in IMAGE_ENGINES.get(
                                        model_name, {}
                                    ).items()
                                    if engine.lower()
                                    == (model_engine or "diffusers").lower()
                                ),
                                [],
                            )
                            preflight_class = next(
                                (
                                    param["image_class"]
                                    for param in image_params
                                    if callable(
                                        getattr(param["image_class"], "preflight", None)
                                    )
                                ),
                                None,
                            )
                            if preflight_class is not None:
                                image_hub = cast(
                                    Optional[
                                        Literal[
                                            "huggingface",
                                            "modelscope",
                                            "openmind_hub",
                                            "csghub",
                                        ]
                                    ],
                                    resolve_model_download_hub(
                                        download_hub, model_path
                                    ),
                                )
                                family = match_image_diffusion(
                                    model_name, image_hub, quantization=quantization
                                )
                                await prepare_model_environment(
                                    family, preflight_class.engine_model_format
                                )
                                if launch_info.cancel_event.is_set():
                                    raise RuntimeError(
                                        f"Launch cancelled before runtime preflight: {model_uid}"
                                    )
                                preflight_config = (
                                    family.default_model_config or {}
                                ).copy()
                                preflight_config.update(kwargs)
                                await asyncio.to_thread(
                                    preflight_class.preflight,
                                    python_executable=subpool_python_path
                                    or sys.executable,
                                    env=subpool_alloc_env,
                                    quantization=getattr(family, "quantization", None),
                                    device=preflight_config.get("device"),
                                    cpu_offload=preflight_config.get(
                                        "cpu_offload", True
                                    ),
                                )
                                # The target environment was checked above. The
                                # factory runs on the worker and must not repeat
                                # this check against its unrelated dependencies.
                                model_kwargs["_xinference_skip_runtime_preflight"] = (
                                    True
                                )

                        if launch_info.cancel_event.is_set():
                            raise RuntimeError(
                                f"Launch cancelled before model download: {model_uid}"
                            )
                        model, downloader = await self._download_model_files(
                            operation_uid=model_uid,
                            request_id="launching-" + model_uid,
                            download_info=launch_info,
                            progressor=progressor,
                            model_type=model_type,
                            model_name=model_name,
                            model_engine=model_engine,
                            model_format=model_format,
                            model_size_in_billions=model_size_in_billions,
                            quantization=quantization,
                            peft_model_config=peft_model_config,
                            download_hub=download_hub,
                            model_path=model_path,
                            model_kwargs=model_kwargs,
                            completion_stage="loading",
                            model_python_executable=subpool_python_path,
                            model_env=subpool_alloc_env,
                            recovery_python_executable=model_python_executable,
                        )

                        context_env = getattr(model, "_auto_yarn_env", None)
                        if context_env:
                            envs = _inject_auto_yarn_env(model, envs, launch_args)
                            assert envs is not None
                            subpool_alloc_env[context_env] = envs[context_env]

                        def check_cancel():
                            # check downloader first, sometimes download finished
                            # cancelled already
                            if downloader.cancelled:
                                with progressor:
                                    # just report progress
                                    pass
                                downloader.raise_error(error_msg="Launch cancelled")

                        # check cancel before prepare virtual env
                        check_cancel()

                        progressor.activate_stage()
                        if virtual_env_fingerprint is None:
                            await prepare_model_environment(
                                model.model_family,
                                self._resolve_virtualenv_model_format(
                                    model, model_format
                                ),
                            )

                        progressor.set_progress(
                            0.1,
                            "Loading model",
                            {
                                "stage": "loading",
                                "updated_at": time.time(),
                                **dependency_install_details,
                            },
                        )

                        # check before creating subpool and model actor
                        check_cancel()

                        if subpool_address is None:
                            # Devices were already reserved above; only spawn
                            # the subprocess now that the virtualenv (if any)
                            # is installed.
                            if model_type == "LLM" and engine_name == "mlx":
                                _apply_model_environment_defaults(
                                    model, model_path, subpool_alloc_env
                                )
                            pool_kwargs = {}
                            if xavier_config is not None:
                                gpu_budget = xavier_config.get("gpu_cache_bytes")
                                use_live_shards = (
                                    gpu_budget is None
                                    and (model_engine or "").lower() == "vllm"
                                    and sys.platform == "linux"
                                    and bool(
                                        subpool_alloc_env.get("CUDA_VISIBLE_DEVICES")
                                    )
                                    and len(devices) > 1
                                    and int(
                                        model_kwargs.get("pipeline_parallel_size") or 1
                                    )
                                    == 1
                                    and int(
                                        model_kwargs.get("tensor_parallel_size")
                                        or len(devices)
                                    )
                                    > 1
                                    and (xavier_config.get("world_size") or 0) > 2
                                    and xavier_config.get("role")
                                    not in ("prefill", "decode")
                                    and not xavier_config.get("cpu_prefix_cache")
                                )
                                if gpu_budget is not None or use_live_shards:
                                    from ..model.llm.vllm.xavier.transport import (
                                        gpu_pool_options,
                                        model_has_no_recurrent_cache,
                                        model_supports_live_shards,
                                        standalone_zero_budget,
                                    )

                                    try:
                                        if (
                                            use_live_shards
                                            and not await asyncio.to_thread(
                                                model_supports_live_shards,
                                                subpool_python_path or sys.executable,
                                                subpool_alloc_env,
                                            )
                                        ):
                                            raise RuntimeError(
                                                "The model environment needs "
                                                "vLLM >= 0.34.0 and xoscar[nixl] >= 0.11.1"
                                            )
                                        ordinary_single = (
                                            (model_engine or "").lower() == "vllm"
                                            and standalone_zero_budget(xavier_config)
                                            and await asyncio.to_thread(
                                                model_has_no_recurrent_cache,
                                                subpool_python_path or sys.executable,
                                                subpool_alloc_env,
                                                getattr(model, "model_path", None),
                                                model_kwargs,
                                            )
                                        )
                                        if not ordinary_single:
                                            pool_kwargs = gpu_pool_options(
                                                self.address, subpool_alloc_env
                                            )
                                    except (RuntimeError, ValueError) as error:
                                        if not use_live_shards:
                                            raise
                                        logger.info(
                                            "Xavier TP GPU transport unavailable: %s",
                                            error,
                                        )
                            subpool_address = await self._spawn_subpool(
                                model_uid,
                                subpool_alloc_env,
                                devices,
                                start_python=subpool_python_path,
                                **pool_kwargs,
                            )
                            all_subpool_addresses.append(subpool_address)
                        if xavier_config is not None:
                            xavier_config["rank_address"] = subpool_address
                            if uses_replica_handoff(xavier_config):
                                # The Worker survives forced model exits. Never
                                # persist or reuse a previous launch's path.
                                handoff_dir = tempfile.TemporaryDirectory(
                                    prefix="xinference-scale-in-"
                                )
                                xavier_config = dict(
                                    xavier_config,
                                    scale_in_path=os.path.join(
                                        handoff_dir.name, "handoff"
                                    ),
                                )
                        model.model_family.address = subpool_address
                        model.model_family.accelerators = devices

                        status_token = (
                            uuid.uuid4().hex
                            if getattr(self, "_control_fence", None) is not None
                            else None
                        )
                        model_ref = await xo.create_actor(
                            ModelActor,
                            address=subpool_address,
                            uid=model_uid,
                            supervisor_address=self._supervisor_address,
                            worker_address=self.address,
                            replica_model_uid=model_uid,
                            model=model,
                            request_limits=request_limits,
                            xavier_config=xavier_config,
                            n_worker=n_worker,
                            shard=shard,
                            driver_info=driver_info,
                            model_engine=model_engine,
                            model_python_executable=model_python_executable,
                            replica_admission=autoscaling,
                            **(
                                {"assistant_setup_id": assistant_setup_id}
                                if assistant_setup_id is not None
                                else {}
                            ),
                            **(
                                {"worker_status_token": status_token}
                                if status_token is not None
                                else {}
                            ),
                        )
                        if await model_ref.need_create_pools() and (
                            len(devices) > 1 or n_worker > 1  # type: ignore
                        ):
                            env_name = (
                                get_available_device_env_name()
                                or "CUDA_VISIBLE_DEVICES"
                            )
                            env_value = ",".join(devices)
                            rank_env = {env_name: env_value}
                            if context_env:
                                rank_env[context_env] = subpool_alloc_env[context_env]
                            pool_addresses = await self._create_rank_pools(
                                len(devices),
                                rank_env,
                                subpool_python_path,
                                model_uid,
                                all_subpool_addresses,
                            )
                            await model_ref.set_pool_addresses(pool_addresses)

                        # check before loading
                        check_cancel()

                        # set all subpool addresses
                        # when cancelled, all subpool addresses need to be destroyed
                        launch_info.sub_pools = all_subpool_addresses

                        managed = False
                        if (
                            devices
                            and getattr(model, "_weight_cache_option", None)
                            is not False
                            and getattr(model, "_weight_cache_engine", None)
                            in ("vllm", "sglang")
                        ):
                            try:
                                managed = await model_ref.needs_weight_cache_owner()
                            except AttributeError:
                                # An older model environment owns its own daemon.
                                managed = False
                            if managed and binding is None:
                                binding = await start_owner(
                                    self,
                                    model_uid,
                                    devices,
                                    subpool_alloc_env,
                                    subpool_python_path,
                                )
                        if binding is not None and not managed:
                            raise RuntimeError(
                                "Recovered engine cannot attach the original weight cache"
                            )
                        check_cancel()
                        with progressor:
                            try:
                                _load_start = time.time()
                                if binding is not None:
                                    binding.directory = await model_ref.load(
                                        binding.ref, binding.directory
                                    )
                                else:
                                    await model_ref.load()
                                await check_control_session(self)
                                _load_duration = time.time() - _load_start
                                from .metrics import model_last_load_duration_seconds

                                model_last_load_duration_seconds.set(
                                    {
                                        "model_name": model_name,
                                        "model_type": model_type,
                                        "worker_address": self.address,
                                    },
                                    _load_duration,
                                )
                            except xo.ServerClosed:
                                check_cancel()
                                raise
                    # CancelledError is a BaseException: skipping it leaks the
                    # devices reserved before the download.
                    except (Exception, asyncio.CancelledError):
                        logger.error(f"Failed to load model {model_uid}", exc_info=True)
                        await self._update_model_state(model_uid, "error")
                        for addr in all_subpool_addresses:
                            try:
                                if binding is not None:
                                    await _remove_unpublished_generation_pool(
                                        self, model_uid, addr
                                    )
                                else:
                                    await self._main_pool.remove_sub_pool(addr)
                            except KeyError:
                                continue
                            except Exception:
                                logger.exception(
                                    "Failed to remove launch pool %s", addr
                                )
                        # A failed warm launch is finalized by the recovery
                        # owner, including its persisted state and retry budget.
                        if retained is None and await cleanup_weights(
                            self, model_uid, binding
                        ):
                            self._release_virtual_env_usage(model_uid)
                            self.release_devices(model_uid=model_uid)
                        if handoff_dir is not None:
                            with suppress(OSError):
                                handoff_dir.cleanup()
                        raise
                    if handoff_dir is not None:
                        self._scale_in_directories[model_uid] = handoff_dir
                    self._model_uid_to_model[model_uid] = model_ref
                    try:
                        self._model_uid_to_pid[model_uid] = await model_ref.get_pid()
                    except Exception:
                        pass
                    # Deterministic provenance: register all sub-pool process PIDs for
                    # this replica (primary ModelActor pool + per-device vLLM/SGLang rank
                    # pools). report_status maps NVML PIDs back to the owning replica via
                    # this table, without reading any process environ.
                    subpool_pids: Set[int] = set()
                    for _addr in all_subpool_addresses:
                        try:
                            _proc = self._main_pool.sub_processes.get(_addr)
                            if _proc is not None and _proc.pid is not None:
                                subpool_pids.add(_proc.pid)
                        except Exception:
                            continue
                    self._model_uid_to_subpool_addresses[model_uid] = set(
                        all_subpool_addresses
                    )
                    self._model_uid_to_subpool_pids[model_uid] = subpool_pids
                    model_spec = model.model_family.to_description()
                    # ``to_description`` is derived from the model family alone and
                    # therefore does not know which engine was selected at launch.
                    # Surface it here so ``/v1/models`` can report the running
                    # engine (shown in the Web UI running-model detail view).
                    if model_engine is not None:
                        model_spec["model_engine"] = model_engine
                    if model_type == "LLM":
                        model_spec["model_ability"] = [
                            ability
                            for ability in model_spec.get("model_ability", [])
                            if ability != "decision"
                        ]
                    self._model_uid_to_model_spec[model_uid] = model_spec
                    self._model_uid_to_model_status[model_uid] = ModelStatus(
                        model_state="loading"
                    )
                    if status_token is not None:
                        self._model_uid_to_status_token[model_uid] = status_token
                    self._model_uid_to_addr[model_uid] = subpool_address
                    self._model_uid_to_recover_count.setdefault(
                        model_uid, XINFERENCE_MODEL_ACTOR_AUTO_RECOVER_LIMIT
                    )
                    self._model_uid_to_launch_args[model_uid] = launch_args
                    # §4.3: Persist for auto-recovery on restart
                    self._persist_launch_args()
                finally:
                    self._launch_active -= 1
                    logger.info(
                        "Launch finished: model_name=%s, model_uid=%s (active: %d/%d, queued: %d)",
                        model_name,
                        model_uid,
                        self._launch_active,
                        XINFERENCE_MAX_CONCURRENT_LAUNCHES,
                        self._launch_waiting,
                    )
        finally:
            if launch_info is not None and sys.exc_info()[0] is not None:
                await WorkerActor._finish_launch_progress(self, model_uid, False)
            if _was_queued:
                self._launch_waiting -= 1
            if self._model_uid_launching_guard.get(model_uid) is launch_info:
                self._model_uid_launching_guard.pop(model_uid, None)

        # Record virtual environment information if applicable
        if virtual_env_manager is not None and virtual_env_path is not None:
            try:
                # Get package information from virtual environment settings
                packages: List[str] = []
                package_info: Dict[str, Any] = {}
                if (
                    model_spec
                    and hasattr(model_spec, "virtualenv")
                    and model_spec.virtualenv
                ):
                    packages = model_spec.virtualenv.packages or []

                # Virtual environment tracking is no longer needed
                logger.info(
                    f"Virtual environment created for model: {model.model_family.model_name}"
                )
            except Exception as e:
                logger.warning(f"Failed to handle virtual environment info: {e}")

        if model_uid in getattr(self, "_claimed_replicas", ()):
            # The next registration reports it. The Supervisor may be away now.
            return subpool_address
        try:
            # update status to READY
            abilities = await self._get_model_ability(model, model_type)
            _ = await self.get_supervisor_ref(add_worker=False)

            if self._status_guard_ref is None:
                _ = await self.get_supervisor_ref()
            assert self._status_guard_ref is not None
            await check_control_session(self)
            await self._status_guard_ref.update_instance_info(
                origin_uid,
                {"model_ability": abilities, "status": LaunchStatus.READY.name},
            )
            if n_worker > 1 and shard == 0:  # type: ignore
                return subpool_address, await model_ref.get_driver_info()
            else:
                return subpool_address
        except Exception:
            logger.error(
                f"Failed to finalize launch of model {model_uid}", exc_info=True
            )
            await self._clean_up_failed_launch(model_uid, model_ref, progressor)
            raise

    async def _clean_up_failed_launch(
        self,
        model_uid: str,
        model_ref=None,
        progressor: Optional["Progressor"] = None,
    ):
        """Roll back the state registered by ``launch_builtin_model`` when the
        launch fails after registration (e.g. an engine that loads
        asynchronously crashes at init and the error only surfaces in
        ``wait_for_load``). Without this, the stale ``_model_uid_to_model``
        entry makes relaunching the same model_uid fail on the registration
        assert until the whole service is restarted."""
        # Only finish the generation captured by the failing launch. Recovery
        # may already have registered a new progressor for the same UID.
        if progressor is not None:
            await WorkerActor._finish_launch_progress(
                self, model_uid, False, progressor
            )
        fence = getattr(self, "_control_fence", None)
        try:
            if fence is None:
                # Only the unfenced path terminates by UID. Fenced cleanup
                # checks the exact failed launch reference in _terminate_model.
                if (
                    model_ref is not None
                    and self._model_uid_to_model.get(model_uid) is not model_ref
                ):
                    return
                await self.terminate_model(model_uid, is_model_die=True)
            else:
                fence.check_cleanup()
                if model_ref is None:
                    raise ControlSessionRejected("cleanup_not_admitted")
                await self._terminate_model(
                    model_uid, is_model_die=True, failed_launch_ref=model_ref
                )
        except Exception:
            logger.error(
                "Failed to clean up worker state after failed launch, model uid: %s",
                model_uid,
                exc_info=True,
            )
        finally:
            # terminate_model(is_model_die=True) keeps _model_uid_to_model_status
            # for the auto-recovery path, which relaunches the same model_uid;
            # a failed launch has no relaunch, so drop it here to avoid leaking
            # a stale "loading" entry.
            current = self._model_uid_to_model.get(model_uid)
            if current is None or (fence is None and current is model_ref):
                self._model_uid_to_model_status.pop(model_uid, None)

    def _uses_capability_routing(self, model_uid: str) -> bool:
        args = getattr(self, "_model_uid_to_launch_args", {}).get(model_uid, {})
        return bool((args.get("_xavier_cache_config") or {}).get("shared_prefix"))

    async def _read_inference_capabilities(
        self, model_uid: str, model_ref
    ) -> frozenset[InferenceFeature]:
        status = self._model_uid_to_model_status[model_uid]
        revision = status.capability_revision
        features = await read_actor_capabilities(
            model_ref, getattr(self, "_model_uid_to_model_spec", {}).get(model_uid, {})
        )
        if (
            status.capability_revision != revision
            or self._model_uid_to_model.get(model_uid) is not model_ref
            or self._model_uid_to_model_status.get(model_uid) is not status
        ):
            raise RuntimeError("Model changed while reading inference capabilities")
        status.inference_capabilities = frozenset(features)
        return status.inference_capabilities

    @log_async(logger=logger, level=logging.INFO)
    @management_operation
    async def wait_for_load(self, model_uid: str):
        model_ref = self._model_uid_to_model[model_uid]
        capabilities = None
        progressor = getattr(self, "_launch_progressors", {}).get(model_uid)
        owner = weight_owners(self).get(model_uid)
        try:
            supports_decision = await model_ref.wait_for_load()
            if self._model_uid_to_model.get(model_uid) is not model_ref:
                raise RuntimeError("Model changed while waiting for load")
            if WorkerActor._uses_capability_routing(self, model_uid):
                capabilities = await self._read_inference_capabilities(
                    model_uid, model_ref
                )
            if owner is not None:
                if not owner.directory or not await owner.reusable(model_uid):
                    raise RuntimeError("Weight cache changed during engine startup")
                process = self._main_pool.sub_processes[model_ref.address]
                await asyncio.to_thread(owner.track, process, model_ref.address)
                if self._model_uid_to_model.get(model_uid) is not model_ref:
                    raise RuntimeError(
                        "Model changed while registering weight borrowers"
                    )
        except Exception:
            logger.error(f"Failed to load model {model_uid}", exc_info=True)
            await self._clean_up_failed_launch(model_uid, model_ref, progressor)
            raise
        try:
            description = getattr(self, "_model_uid_to_model_spec", {}).get(model_uid)
            if (
                supports_decision
                and description
                and description.get("model_type") == "LLM"
            ):
                abilities = list(
                    dict.fromkeys([*description["model_ability"], "decision"])
                )
                description["model_ability"] = abilities
                if self._status_guard_ref is not None and model_uid not in getattr(
                    self, "_claimed_replicas", ()
                ):
                    await self._status_guard_ref.update_instance_info(
                        parse_replica_model_uid(model_uid)[0],
                        {"model_ability": abilities},
                    )
            await self._update_model_state(model_uid, "ready")
            # Exit evidence lives on this Worker until a replacement is
            # ready. A failed launch or a stale load reply cannot consume it.
            if self._model_uid_to_model.get(model_uid) is model_ref:
                getattr(self, "_exited_scale_in_replicas", {}).pop(model_uid, None)
            getattr(self, "_pending_replica_memory", {}).pop(model_uid, None)
        except Exception:
            await WorkerActor._finish_launch_progress(
                self, model_uid, False, progressor
            )
            raise
        if progressor is not None:
            await WorkerActor._finish_launch_progress(self, model_uid, True, progressor)
        return capabilities

    @log_sync(logger=logger, level=logging.INFO)
    @management_operation
    async def cancel_launch_model(self, model_uid: str):
        try:
            launch_info = self._model_uid_launching_guard[model_uid]

            # The event also covers cancellation before the downloader starts.
            self._cancel_download(launch_info)
            if launch_info.virtual_env_manager:
                await _cancel_dependency_install(launch_info.virtual_env_manager)
            if launch_info.sub_pools:
                logger.debug("Try to stop sub pools: %s", launch_info.sub_pools)
                coros = []
                for addr in launch_info.sub_pools:
                    if model_uid in weight_owners(self):
                        coros.append(
                            _remove_unpublished_generation_pool(self, model_uid, addr)
                        )
                    else:
                        coros.append(self._main_pool.remove_sub_pool(addr, force=True))
                await asyncio.gather(*coros)
            if self._status_guard_ref is not None:
                await self._status_guard_ref.update_instance_info(
                    parse_replica_model_uid(model_uid)[0],
                    {"status": LaunchStatus.ERROR.name},
                )
        except KeyError:
            logger.error("Fail to cancel launching", exc_info=True)
            raise RuntimeError(
                "Model is not launching, may have launched or not launched yet"
            )

        # The launch coroutine keeps the guard until it has finished unwinding
        # (download abort, sub-pool teardown), so returning before that makes an
        # immediate relaunch fail with "<uid> is running".
        deadline = time.monotonic() + XINFERENCE_CANCEL_LAUNCH_TIMEOUT
        reported = False
        while self._model_uid_launching_guard.get(model_uid) is launch_info:
            if not reported and time.monotonic() >= deadline:
                reported = True
                logger.warning(
                    "Launch of %s still unwinding after %ss",
                    model_uid,
                    XINFERENCE_CANCEL_LAUNCH_TIMEOUT,
                )
            await asyncio.sleep(0.1)

    @log_async(logger=logger, level=logging.INFO)
    @management_operation
    async def cancel_cache_model(self, cache_uid: str):
        try:
            download_info = self._cache_uid_to_download_info[cache_uid]
        except KeyError:
            raise RuntimeError(f"Cache operation {cache_uid} is not running")

        self._cancel_download(download_info)

        deadline = time.monotonic() + XINFERENCE_CANCEL_LAUNCH_TIMEOUT
        while (
            cache_uid in self._cache_uid_to_download_info
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.1)
        if cache_uid in self._cache_uid_to_download_info:
            raise RuntimeError(
                f"Cache operation {cache_uid} is still running after "
                f"{XINFERENCE_CANCEL_LAUNCH_TIMEOUT}s"
            )

    @staticmethod
    def _resolve_model_download_repositories(
        payload: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        """Resolve every Hub repository used while preparing this model."""
        persisted = payload.get("_download_repositories")
        if isinstance(persisted, list):
            # Even an empty persisted list is authoritative: it records that
            # this task owns no Hub repository (for example, a local model).
            return [
                {
                    "model_hub": str(item["model_hub"]),
                    "model_id": str(item["model_id"]),
                }
                for item in persisted
                if isinstance(item, dict)
                and item.get("model_hub")
                and item.get("model_id")
            ]

        repositories: List[Dict[str, str]] = []

        def add_repository(
            model_hub: Any, model_id: Any, model_uri: Any = None
        ) -> None:
            if model_uri or not model_hub or not model_id:
                return
            repository = {
                "model_hub": str(model_hub),
                "model_id": str(model_id),
            }
            if repository not in repositories:
                repositories.append(repository)

        def add_spec(repository_spec: Any) -> None:
            add_repository(
                getattr(repository_spec, "model_hub", None),
                getattr(repository_spec, "model_id", None),
                getattr(repository_spec, "model_uri", None),
            )

        model_type = str(payload.get("model_type") or "LLM").lower()
        model_name = str(payload.get("model_name") or "")
        model_engine = payload.get("model_engine")
        model_format = payload.get("model_format")
        quantization = payload.get("quantization")
        download_hub = payload.get("download_hub")

        if model_type == "llm":
            from ..model.llm.llm_family import get_llm_family_by_name, match_llm

            model_size_in_billions = payload.get("model_size_in_billions")
            family = match_llm(
                model_name,
                model_format,
                model_size_in_billions,
                quantization,
                download_hub,
                payload.get("model_path"),
            )
            if family is None:
                if get_llm_family_by_name(model_name) is None:
                    raise ValueError(f"Model {model_name} is no longer registered")
                raise ValueError(
                    f"Model {model_name} has no matching spec for "
                    f"model_format={model_format!r}, "
                    f"model_size_in_billions={model_size_in_billions!r}, "
                    f"quantization={quantization!r}, download_hub={download_hub!r}."
                )
            spec = family.model_specs[0]
        elif model_type == "embedding":
            from ..model.embedding.embed_family import match_embedding

            spec = match_embedding(
                model_name, model_format, quantization, download_hub
            ).model_specs[0]
        elif model_type == "rerank":
            from ..model.rerank.rerank_family import match_rerank

            spec = match_rerank(
                model_name, model_format, quantization, download_hub
            ).model_specs[0]
        elif model_type == "image":
            from ..model.image.core import _select_ocr_model_family, match_diffusion

            spec = match_diffusion(model_name, download_hub, quantization=quantization)
            if "ocr" in (spec.model_ability or []):
                spec = _select_ocr_model_family(
                    model_name,
                    model_engine or "transformers",
                    download_hub,
                    model_format=model_format,
                    quantization=quantization,
                )
        elif model_type == "audio":
            from ..model.audio.core import match_audio

            spec = match_audio(
                model_name,
                download_hub,
                model_engine=model_engine,
                quantization=quantization,
            )
        elif model_type == "video":
            from ..model.video.core import match_diffusion as match_video
            from ..model.video.core import resolve_video_model_name_and_engine

            model_name, model_engine = resolve_video_model_name_and_engine(
                model_name, model_engine, use_default_engine=True
            )
            spec = match_video(model_name, download_hub, model_engine=model_engine)
        elif model_type == "world":
            from ..model.world.core import match_world_model

            spec = match_world_model(model_name, download_hub)
        elif model_type == "decision":
            from ..model.decision.core import match_decision_spec

            spec = match_decision_spec(
                model_name,
                model_engine,
                model_format,
                quantization,
                download_hub=(
                    download_hub if download_hub not in ("auto", "none") else None
                ),
                model_version=payload.get("_xinference_decision_version"),
                cpu_only=payload.get("device") == "cpu",
            )
        elif model_type == "3d":
            from ..model.three_d.core import match_three_d_model

            spec = match_three_d_model(model_name, download_hub)
        elif model_type == "flexible":
            return []
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        # A user-supplied primary path is not task-owned. Auxiliary models may
        # still be downloaded and therefore must remain in the cleanup set.
        if not payload.get("model_path"):
            add_spec(spec)

        if model_type == "audio":
            from ..model.audio.confucius4_r2t2_cache import (
                GGUF_MODEL,
                PROCESSOR_REPO,
                local_processor,
            )

            if (
                model_name == GGUF_MODEL
                and local_processor(
                    payload.get("model_path"), payload.get("processor_path")
                )
                is None
            ):
                add_repository(spec.model_hub, PROCESSOR_REPO)

        if model_type == "llm":
            from ..model.llm.core import parse_bool_launch_arg

            if model_name == "MiniCPM-o-5.5":
                from ..model.llm.omni.minicpmo55 import rtn_processor_spec

                add_spec(rtn_processor_spec(family, payload.get("processor_path")))

            if parse_bool_launch_arg(
                payload.get("enable_mtp", False)
            ) and not payload.get("draft_model_path"):
                draft_model_id = getattr(spec, "draft_model_id", None)
                draft_template = getattr(spec, "draft_model_file_name_template", None)
                if not draft_model_id and draft_template:
                    # GGUF drafters can be files in the primary repository.
                    draft_model_id = getattr(spec, "model_id", None)
                if draft_model_id:
                    draft_quantization = payload.get("draft_quantization")
                    draft_quantizations = (
                        getattr(spec, "draft_quantizations", None) or []
                    )
                    if draft_quantization is None and draft_quantizations:
                        draft_quantization = draft_quantizations[0]
                    if (
                        "{draft_quantization}" in draft_model_id
                        and not draft_quantization
                    ):
                        raise ValueError(
                            f"Model {model_name} declares the templated drafter "
                            f"{draft_model_id!r} but no `draft_quantizations`."
                        )
                    try:
                        draft_model_id = draft_model_id.format(
                            draft_quantization=draft_quantization
                        )
                    except (KeyError, IndexError) as exc:
                        raise ValueError(
                            f"Invalid draft_model_id {draft_model_id!r}: {exc!r}"
                        ) from exc
                    add_repository(getattr(spec, "model_hub", None), draft_model_id)

        if model_type == "image" and "ocr" not in (
            getattr(spec, "model_ability", None) or []
        ):
            image_options = (getattr(spec, "default_model_config", None) or {}).copy()
            image_options.update(payload)
            controlnet = image_options.get("controlnet")
            if isinstance(controlnet, str):
                controlnet_names = [controlnet]
            elif isinstance(controlnet, (list, tuple)):
                controlnet_names = list(controlnet)
            else:
                controlnet_names = []
            for controlnet_name in controlnet_names:
                for controlnet_spec in getattr(spec, "controlnet", None) or []:
                    if getattr(controlnet_spec, "model_name", None) == controlnet_name:
                        add_spec(controlnet_spec)
                        break

        if model_type in {"image", "video"}:
            model_hub = getattr(spec, "model_hub", None)
            if payload.get("gguf_quantization") and not payload.get("gguf_model_path"):
                add_repository(model_hub, getattr(spec, "gguf_model_id", None))
            if payload.get("lightning_version") and not payload.get(
                "lightning_model_path"
            ):
                add_repository(model_hub, getattr(spec, "lightning_model_id", None))

        if (
            model_type == "video"
            and spec.model_family == "Phai-M1"
            and payload.get("base_model_path") is None
        ):
            from ..model.video.ltx25_checkpoint import LTX25_MODEL_SOURCES

            base_model_id, _ = LTX25_MODEL_SOURCES[spec.model_hub]
            add_repository(spec.model_hub, base_model_id)

        return repositories

    async def resolve_model_download_repositories(
        self, payload: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        return self._resolve_model_download_repositories(payload)

    @classmethod
    def _download_repository_paths(cls, payload: Dict[str, Any]) -> Set[str]:
        roots = cls._download_cache_roots_by_hub()
        paths: Set[str] = set()
        for repository in cls._resolve_model_download_repositories(payload):
            model_hub = repository["model_hub"]
            model_id = repository["model_id"].strip("/")
            root = roots.get(model_hub)
            parts = model_id.split("/")
            if (
                root is None
                or not model_id
                or "\\" in model_id
                or any(part in ("", ".", "..") for part in parts)
            ):
                raise ValueError(f"Unsafe download repository: {model_hub}/{model_id}")
            safe_id = "--".join(parts)
            directory_names: Tuple[str, ...]
            if model_hub == "modelscope":
                if len(parts) != 2 or parts[0] == "._____temp":
                    raise ValueError(
                        f"Unsafe download repository: {model_hub}/{model_id}"
                    )
                owner, name = parts
                # Older SDKs escape dots in the final directory, but stage
                # downloads under the original repository name.
                directory_names = (
                    safe_id,
                    os.path.join(owner, name.replace(".", "___")),
                    os.path.join(owner, name),
                    os.path.join("._____temp", owner, name),
                )
            else:
                directory_names = (f"models--{safe_id}",)

            for directory_name in directory_names:
                repository_path = os.path.abspath(os.path.join(root, directory_name))
                if repository_path == root or not cls._is_path_within(
                    repository_path, root
                ):
                    raise ValueError(
                        f"Refusing to resolve repository outside Hub cache: "
                        f"{repository_path}"
                    )
                paths.add(repository_path)
        return paths

    @classmethod
    def _repository_has_cache_reference(cls, repository_path: str) -> bool:
        referenced = cls._collect_symlink_file_targets(
            XINFERENCE_CACHE_DIR,
            follow_directory_links=True,
            include_regular_files=True,
        )
        referenced.update(
            cls._collect_cache_source_manifest_targets(XINFERENCE_CACHE_DIR)
        )
        return any(cls._is_path_within(path, repository_path) for path in referenced)

    @staticmethod
    def _path_size(path: str) -> int:
        if os.path.isfile(path) and not os.path.islink(path):
            try:
                return os.path.getsize(path)
            except OSError:
                return 0
        total = 0
        for root, _dirs, files in os.walk(path, followlinks=False):
            for name in files:
                file_path = os.path.join(root, name)
                if os.path.islink(file_path):
                    continue
                try:
                    total += os.path.getsize(file_path)
                except OSError:
                    pass
        return total

    @classmethod
    def _modelscope_compatibility_link_target(
        cls, path: str, modelscope_root: str, target_paths: Set[str]
    ) -> Optional[str]:
        if not cls._is_path_within(path, modelscope_root):
            return None
        parts = pathlib.Path(os.path.relpath(path, modelscope_root)).parts
        if len(parts) != 2:
            return None
        owner, name = parts
        target = os.path.realpath(path)
        masked_path = os.path.join(modelscope_root, owner, name.replace(".", "___"))
        if (
            masked_path != path
            and target == masked_path
            and masked_path in target_paths
        ):
            return masked_path
        flat_path = os.path.join(modelscope_root, f"{owner}--{name}")
        snapshots = os.path.join(flat_path, "snapshots")
        if (
            flat_path in target_paths
            and target != snapshots
            and cls._is_path_within(target, snapshots)
        ):
            return flat_path
        return None

    @classmethod
    def _remove_download_repository_paths(
        cls, target_paths: Set[str], protected_paths: Set[str]
    ) -> Dict[str, Any]:
        overlapping = {
            path
            for path in target_paths
            if any(
                cls._is_path_within(path, protected)
                or cls._is_path_within(protected, path)
                for protected in protected_paths
            )
        }
        if overlapping:
            raise RuntimeError(
                "Cannot delete download files while another download task uses "
                f"the same repository: {', '.join(sorted(overlapping))}"
            )

        removed_bytes = 0
        removed_repositories: List[str] = []
        preserved_repositories: List[str] = []
        partial_suffixes = (".incomplete", ".partial", ".part", ".tmp")
        modelscope_root = cls._download_cache_roots_by_hub()["modelscope"]
        repositories: List[str] = []
        aliases: Dict[str, str] = {}

        for repository_path in sorted(target_paths):
            root = cls._download_cache_root_for_path(repository_path)
            if root is None or not cls._is_path_within(repository_path, root):
                raise ValueError(
                    f"Refusing to delete unmanaged Hub repository: {repository_path}"
                )
            if not os.path.lexists(repository_path):
                continue
            parent = pathlib.Path(repository_path).parent
            if parent.resolve() != parent:
                raise ValueError(f"Refusing symlinked Hub repository parent: {parent}")
            if os.path.islink(repository_path):
                alias_target = cls._modelscope_compatibility_link_target(
                    repository_path, modelscope_root, target_paths
                )
                if alias_target is not None:
                    aliases[repository_path] = alias_target
                    continue
            if os.path.islink(repository_path) or not os.path.isdir(repository_path):
                raise ValueError(
                    f"Refusing to delete unexpected Hub repository path: "
                    f"{repository_path}"
                )
            repositories.append(repository_path)

        for repository_path in repositories:
            if not cls._repository_has_cache_reference(repository_path):
                removed_bytes += cls._path_size(repository_path)
                shutil.rmtree(repository_path)
                removed_repositories.append(repository_path)
                continue

            # A completed Xinference cache still references this repository.
            # Preserve usable files and remove only SDK download fragments.
            preserved_repositories.append(repository_path)
            for current_root, dirs, files in os.walk(
                repository_path, topdown=False, followlinks=False
            ):
                for name in files:
                    if not name.lower().endswith(partial_suffixes):
                        continue
                    partial_path = os.path.join(current_root, name)
                    if os.path.islink(partial_path):
                        continue
                    removed_bytes += cls._path_size(partial_path)
                    try:
                        os.remove(partial_path)
                    except FileNotFoundError:
                        pass
                for name in dirs:
                    directory = os.path.join(current_root, name)
                    if os.path.islink(directory):
                        continue
                    try:
                        os.rmdir(directory)
                    except OSError:
                        pass

        for alias, target in aliases.items():
            if not os.path.lexists(target):
                with suppress(FileNotFoundError):
                    os.unlink(alias)

        return {
            "removed_bytes": removed_bytes,
            "removed_repositories": removed_repositories,
            "preserved_repositories": preserved_repositories,
        }

    @log_async(logger=logger, level=logging.INFO)
    @management_operation
    async def delete_cache_model_artifacts(
        self,
        payload: Dict[str, Any],
        protected_payloads: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        protected_payloads = list(protected_payloads or [])
        lock = getattr(self, "_download_artifact_cleanup_lock", None)
        if lock is None:
            lock = self._download_artifact_cleanup_lock = asyncio.Lock()

        async with lock:
            for download_info in self._cache_uid_to_download_info.values():
                if download_info.payload:
                    protected_payloads.append(download_info.payload)
            for launch_info in self._model_uid_launching_guard.values():
                if launch_info.payload:
                    protected_payloads.append(launch_info.payload)

            target_paths = self._download_repository_paths(payload)
            protected_paths: Set[str] = set()
            for protected_payload in protected_payloads:
                protected_paths.update(
                    self._download_repository_paths(protected_payload)
                )
            return await asyncio.to_thread(
                self._remove_download_repository_paths,
                target_paths,
                protected_paths,
            )

    @log_async(logger=logger, level=logging.INFO)
    @management_operation
    async def terminate_model(self, model_uid: str, is_model_die=False):
        if not is_model_die and model_uid in weight_owners(self):
            # A disconnected caller must not strand the reservation between
            # removing a pool and recording its cleanup. As for scale-in, the
            # shielded task needs its own admission for controller fencing.
            async def terminate():
                async with self._lifecycle.operation():
                    await self._terminate_model(model_uid)

            return await finish_before_cancelling(terminate())
        return await self._terminate_model(model_uid, is_model_die)

    def _get_ready_drain_replica(self, model_uid: str) -> ModelStatus:
        status = self._model_uid_to_model_status.get(model_uid)
        if (
            model_uid not in self._model_uid_to_model
            or model_uid in self._model_uid_launching_guard
            or status is None
            or status.model_state != "ready"
            or bool(status.last_error)
            or self._is_model_recovering(model_uid)
        ):
            raise DrainReplicaChanged()
        return status

    async def reserve_scale_in_drain(
        self,
        model_uid: str,
        expected_model: xo.ActorRefType,
        expected_registration: str,
    ) -> Tuple[str, int]:
        """Require the registration observed when selecting the donor.

        An ActorRef only identifies an address and UID. Retries must keep
        the original registration even if the address has been reused.
        """
        fence = self._control_fence
        if fence is None:
            raise ControlSessionRejected("authority_not_configured")
        command = fence.check_local()
        status = self._get_ready_drain_replica(model_uid)
        model = self._model_uid_to_model[model_uid]
        if model != expected_model:
            raise DrainReplicaChanged()
        registration = await xo.wait_for(model.scale_in_registration(), 3)
        if (
            registration != expected_registration
            or self._get_ready_drain_replica(model_uid) is not status
            or fence.session != command.session
            or not fence.ready
        ):
            raise DrainReplicaChanged()
        # Capture process identity while the actor is still live. Addresses
        # and UIDs alone can be reused before the next authority takes over.
        addresses = set(self._model_uid_to_subpool_addresses.get(model_uid, ()))
        if primary := self._model_uid_to_addr.get(model_uid):
            addresses.add(primary)
        try:
            pools = {addr: self._main_pool.sub_processes[addr] for addr in addresses}
        except KeyError as exc:
            raise DrainReplicaChanged() from exc
        children = []
        if primary:
            # A crash can occur before prepare_scale_in_handoff. Never
            # publish a ticket with an unobserved native process tree.
            children = await asyncio.to_thread(_scale_in_children, pools[primary])
            fence.check_local()
            if (
                self._get_ready_drain_replica(model_uid) is not status
                or self._model_uid_to_model.get(model_uid) is not model
                or self._model_uid_to_addr.get(model_uid) != primary
                or any(
                    self._main_pool.sub_processes.get(addr) is not handle
                    or handle.returncode is not None
                    for addr, handle in pools.items()
                )
            ):
                raise DrainReplicaChanged()
        # Registration and process capture yield. A competing reservation may
        # now own the donor, its process handles and the lease renewer.
        if status.scale_in_ticket is not None or model_uid in self._scale_in_drains:
            raise DrainReplicaChanged()
        previous = status.settled_scale_in_ticket
        serial = previous[1] if previous else 0
        self._scale_in_drains[model_uid] = _ScaleInDrain(pools, children)
        status.scale_in_owner = command.session
        status.scale_in_ticket = (registration, serial + 1)
        status.drain_instance = uuid.uuid4().hex
        return status.scale_in_ticket

    def _forget_scale_in_drain(self, model_uid: str) -> None:
        drain = getattr(self, "_scale_in_drains", {}).pop(model_uid, None)
        if drain is not None and drain.renewal is not None:
            drain.renewal.cancel()

    async def _finish_scale_in_reservation(
        self, model_uid: str, status: ModelStatus
    ) -> None:
        drain = self._scale_in_drains[model_uid]
        status.settled_scale_in_ticket = status.scale_in_ticket
        status.scale_in_ticket = None
        status.drain_instance = ""
        status.scale_in_owner = None
        self._forget_scale_in_drain(model_uid)
        # Preparation can succeed without export ever reaching the actor.
        # Detach the settled ticket before waiting on its own cache RPC.
        if drain.handoff is not None:
            await finish_before_cancelling(drain.release_lease())

    @management_operation
    async def release_scale_in_drain(
        self, model_uid: str, model, ticket: Tuple[str, int]
    ) -> None:
        """Fence delayed teardown and settle the donor before retiring its ticket."""
        status = self._model_uid_to_model_status.get(model_uid)
        donor = self._model_uid_to_model.get(model_uid)
        if (
            status is None
            or donor is None
            or donor != model
            or ticket is None
            or status.scale_in_ticket != ticket
        ):
            return
        if model_uid not in self._scale_in_drains:
            raise ControlSessionRejected("scale_in_unconfirmed")
        claim = {model_uid: status.drain_instance or status.cancelled_scale_in_token}
        self._scale_in_releases += 1
        try:
            await self._settle_scale_in_drain(model_uid, status, release_claim=claim)
        except DrainReplicaChanged:
            # A competing release may have settled this exact ticket.
            if status.settled_scale_in_ticket != ticket:
                raise
        finally:
            if self._drained_model_terminations.get(model_uid) is claim:
                self._drained_model_terminations.pop(model_uid)
            self._scale_in_releases -= 1

    async def prepare_scale_in_handoff(
        self, model_uid: str, model, ticket: Tuple[str, int], cache, lease: str
    ) -> str:
        """Keep the lease and native children reachable if the exporter dies."""
        fence = self._control_fence
        if fence is None:
            raise ControlSessionRejected("authority_not_configured")
        owner = fence.check_local().session
        status = self._get_ready_drain_replica(model_uid)
        if status.scale_in_owner != owner or status.scale_in_ticket != ticket:
            raise DrainReplicaChanged()
        drain = self._scale_in_drains[model_uid]
        if drain.handoff is not None:
            raise DrainReplicaChanged()
        primary = drain.pools.get(self._model_uid_to_addr.get(model_uid, ""))
        children = []
        if primary is not None:
            children = await asyncio.to_thread(_scale_in_children, primary)
        fence.check_local()
        if (
            self._scale_in_drains.get(model_uid) is not drain
            or drain.handoff is not None
            or (primary is not None and primary.returncode is not None)
        ):
            raise DrainReplicaChanged()
        token = self.get_drain_replica_tokens({model_uid: model}, drain_ticket=ticket)[
            model_uid
        ]
        drain.children.extend(
            child for child in children if child not in drain.children
        )
        drain.handoff = (cache, lease)
        # Keep ownership across loss of the exporter or its Supervisor,
        # including the interval between successive install attempts.
        drain.renewal = asyncio.create_task(_renew_scale_in_lease(cache, lease))
        return token

    def get_drain_replica_tokens(
        self,
        expected_replicas: Dict[str, xo.ActorRefType],
        *,
        drain_ticket: Optional[Tuple[str, int]] = None,
        validate_only: bool = False,
    ) -> Dict[str, str]:
        """Identify ready registrations even when actor addresses are reused."""
        tokens = {}
        for uid, ref in expected_replicas.items():
            status = self._get_ready_drain_replica(uid)
            ticket = status.scale_in_ticket
            if validate_only and ticket is None:
                ticket = status.settled_scale_in_ticket
            if self._model_uid_to_model[uid] != ref or (
                drain_ticket is not None and ticket != drain_ticket
            ):
                raise DrainReplicaChanged()
            if validate_only:
                # Losing the validation reply must leave the cancelled token
                # recognizable on the next reconciliation attempt.
                continue
            if not status.drain_instance:
                if status.scale_in_ticket is not None:
                    # Rollback already fenced this ticket's teardown.
                    raise DrainReplicaChanged()
                status.drain_instance = uuid.uuid4().hex
            tokens[uid] = status.drain_instance
        return tokens

    def _check_drain_replica_tokens(self, tokens: Dict[str, str]) -> None:
        for uid, token in tokens.items():
            if self._get_ready_drain_replica(uid).drain_instance != token:
                raise DrainReplicaChanged()

    @management_operation
    async def terminate_drained_model(
        self, model_uid: str, tokens: Dict[str, str]
    ) -> None:
        if len(tokens) != 2 or model_uid not in tokens:
            raise DrainReplicaChanged()
        await self._terminate_confirmed_replica(model_uid, dict(tokens))

    async def terminate_scaled_in_model(
        self,
        model_uid: str,
        token: str,
        cache_address: str,
        cache_uid: bytes,
        lease: str,
    ) -> None:
        await self._terminate_confirmed_replica(
            model_uid,
            {model_uid: token},
            cache_identity=(cache_address, cache_uid, lease),
        )

    @management_operation
    async def reconcile_scaled_in_model(self, model_uid: str, token: str) -> str:
        claim = self._drained_model_terminations.get(model_uid)
        if claim or self._is_model_recovering(model_uid):
            return "retiring"
        state = self.controller_resource_state(model_uid)
        if state["empty"]:
            return "retired"
        status = self._model_uid_to_model_status.get(model_uid)
        if (
            status is not None
            and status.model_state == "stopping"
            and status.drain_instance == token
        ):
            return "retiring"
        if (
            state["ready"]
            and status is not None
            and (status.drain_instance or status.cancelled_scale_in_token) == token
        ):
            drain = self._scale_in_drains.get(model_uid)
            if drain is not None and not drain.can_rollback(self._main_pool):
                raise ControlSessionRejected("scale_in_unconfirmed")
            # A delayed termination RPC must fail its token check before we
            # let the Supervisor return the original replica to admission.
            status.drain_instance = ""
            status.cancelled_scale_in_token = token
            return "ready"
        if state["ready"] and state["present"] and status is not None:
            # The ready registration cannot accept the old token, and no
            # termination owns it. Never reopen admission on its behalf.
            return "fenced"
        return "changed"

    async def _terminate_confirmed_replica(
        self,
        model_uid: str,
        tokens: Dict[str, str],
        *,
        cache_identity: Optional[Tuple[str, bytes, str]] = None,
    ) -> None:
        try:
            await self._run_confirmed_termination(model_uid, tokens, cache_identity)
        except Exception as exc:
            # Only this exact invocation's claim proves that teardown began.
            # Keep it through shielded cleanup, including any failure there.
            if (
                cache_identity is not None
                and model_uid not in self._drained_model_terminations
            ):
                raise ScaleInNotStarted(
                    f"Scale-in rejected for {model_uid}: {exc}"
                ) from exc
            raise
        finally:
            if self._drained_model_terminations.get(model_uid) is tokens:
                self._drained_model_terminations.pop(model_uid)

    @management_operation
    async def _run_confirmed_termination(
        self,
        model_uid: str,
        tokens: Dict[str, str],
        cache_identity: Optional[Tuple[str, bytes, str]],
    ) -> None:
        cache_handoff = None
        if cache_identity is not None:
            cache_address, cache_uid, lease = cache_identity
            cache = await xo.wait_for(
                xo.actor_ref(address=cache_address, uid=cache_uid), 5
            )
            cache_handoff = (cache, lease)

        async def terminate() -> None:
            # The shielded task must have its own lifecycle admission for
            # the control-session teardown checkpoints.
            drain = self._scale_in_drains.get(model_uid)
            renewal = None
            if cache_handoff is not None and not (
                drain and drain.renewal and drain.handoff == cache_handoff
            ):
                renewal = asyncio.create_task(_renew_scale_in_lease(*cache_handoff))
            try:
                async with self._lifecycle.operation():
                    await self._terminate_model(
                        model_uid,
                        drain_replica_tokens=tokens,
                        cache_handoff=cache_handoff,
                    )
            finally:
                if cache_handoff is not None:
                    cache, lease = cache_handoff
                    if renewal is not None:
                        renewal.cancel()
                    if (
                        self._drained_model_terminations.get(model_uid) is tokens
                        and model_uid not in self._model_uid_to_addr
                    ):
                        try:
                            await xo.wait_for(cache.release_scale_in(lease), timeout=5)
                        except Exception:
                            logger.warning(
                                "Could not release the replica KV handoff lease",
                                exc_info=True,
                            )

        await finish_before_cancelling(terminate())

    async def _remove_scale_in_pool(
        self, address: str, process: Any, *, force: bool
    ) -> None:
        async def remove() -> None:
            # Check in the scheduled task, immediately before Xoscar detaches
            # the handle. A replacement at the same address is unrelated.
            if self._main_pool.sub_processes.get(address) is process:
                await self._main_pool.remove_sub_pool(address, force=force)

        await xo.wait_for(remove(), _SCALE_IN_POOL_TIMEOUT)

    async def _remove_scale_in_pools(
        self, model_uid: str, processes: Dict[str, Any], *, wait: bool
    ) -> None:
        # Xoscar drops the handle, kills the process, then waits for sibling
        # sync_config replies. A missing address alone does not prove exit.
        pool = self._main_pool
        results = await asyncio.gather(
            *(
                self._remove_scale_in_pool(addr, process, force=True)
                for addr, process in processes.items()
            ),
            return_exceptions=True,
        )
        for addr, result in zip(processes, results):
            if isinstance(result, BaseException):
                logger.warning(
                    "Scale-in pool %s removal did not acknowledge: %r", addr, result
                )
        for addr, process in processes.items():
            # The monitor no longer owns a removed process. Keep the shielded
            # retirement and lease renewal alive until each captured handle
            # confirms exit. A new process can already be using the address.
            if process.returncode is None:
                logger.warning(
                    "Waiting for scale-in donor %s at %s to exit", model_uid, addr
                )
            while process.returncode is None or pool.sub_processes.get(addr) is process:
                if not wait:
                    # Release the install lock between attempts. The fence
                    # stays closed and the same ticket still owns all ranks.
                    raise ControlSessionRejected("scale_in_pending")
                await asyncio.sleep(0.2)

    def _discard_model_registration(
        self,
        model_uid: str,
        *,
        keep_pending: bool = False,
        pre_ready: bool = False,
        keep_devices: bool = False,
        keep_recovery: bool = False,
    ) -> None:
        """Forget a stopped registration without issuing controller callbacks."""
        if self._model_uid_to_model.pop(model_uid, None) is not None:
            getattr(self, "_claimed_replicas", {}).pop(model_uid, None)
        if getattr(self, "_control_fence", None) is not None:
            self._model_uid_to_status_token.pop(model_uid, None)
        self._forget_scale_in_drain(model_uid)
        self._model_uid_to_model_spec.pop(model_uid, None)
        if pre_ready:
            # The installation fence owns cleanup before command admission.
            self._release_devices(model_uid)
        elif not keep_devices:
            self.release_devices(model_uid)
        self._model_uid_to_addr.pop(model_uid, None)
        base_uid, replica_index = parse_replica_model_uid(model_uid)
        clear_vllm_scheduler_gauges(base_uid, replica_index, self.address)
        clear_replica_request_gauges(base_uid, replica_index, self.address)
        if not keep_recovery:
            self._model_uid_to_recover_count.pop(model_uid, None)
            self._model_uid_to_launch_args.pop(model_uid, None)
        self._model_uid_to_pid.pop(model_uid, None)
        self._model_uid_to_subpool_pids.pop(model_uid, None)
        self._model_uid_to_subpool_addresses.pop(model_uid, None)
        if not keep_pending:
            self._pending_recovery_launch_args.pop(model_uid, None)
        if not keep_recovery:
            self._remove_persisted_launch_args(model_uid)
        self._persist_launch_args_dirty_uids.discard(model_uid)
        self._persist_retry_count.pop(model_uid, None)

    async def _terminate_model(
        self,
        model_uid: str,
        is_model_die=False,
        *,
        failed_launch_ref=None,
        retain_weights: Optional[WeightCacheBinding] = None,
        drain_replica_tokens: Optional[Dict[str, str]] = None,
        cache_handoff: Optional[Tuple[xo.ActorRefType, str]] = None,
    ):
        fence = getattr(self, "_control_fence", None)
        cleanup_ref = failed_launch_ref
        owner = weight_owners(self).get(model_uid)
        if owner is not None and owner.cleanup_pending:
            raise RuntimeError(f"GPU cleanup is still pending for {model_uid}")

        async def checkpoint():
            if (
                retain_weights is not None
                and self._weight_cache_owners.get(model_uid) is not retain_weights
            ):
                raise RuntimeError("Weight cache ownership changed during recovery")
            if fence is None or cleanup_ref is None:
                await check_control_session(self)
            else:
                # Only an admitted task may finish teardown of this exact
                # registration. Drain waits for it; new stale calls still fail.
                fence.check_cleanup()
                if self._model_uid_to_model.get(model_uid) is not cleanup_ref:
                    if (
                        drain_replica_tokens is not None
                        and self._drained_model_terminations.get(model_uid)
                        is not drain_replica_tokens
                    ):
                        raise DrainReplicaChanged()
                    raise ControlSessionRejected("cleanup_resource_changed")

        def can_report():
            # The Supervisor removes the replica row and updates the remaining
            # instance after scale-in. Reporting whole-model termination here
            # can overwrite that state or stall the claim and cache release.
            if (
                retain_weights is not None
                or failed_launch_ref is not None
                or cache_handoff is not None
            ):
                return False
            if fence is not None:
                try:
                    fence.check_local()
                except ControlSessionRejected:
                    return False
            return True

        await checkpoint()
        drains = getattr(self, "_scale_in_drains", {})
        if model_uid in drains and not is_model_die:
            # Before the termination claim, only the prepared handoff may
            # stop this donor. Ordinary deletion cannot settle its lease.
            if cache_handoff is None or cache_handoff != drains[model_uid].handoff:
                raise DrainReplicaChanged()
        if (
            len(getattr(self, "_drained_model_terminations", {}).get(model_uid, ()))
            == 1
        ):
            # A concurrent delete must not release devices behind the owner
            # that is still waiting for the donor processes to exit.
            raise DrainReplicaChanged()
        if drain_replica_tokens is not None:
            self._check_drain_replica_tokens(drain_replica_tokens)
        # Terminate model while its launching is not allow
        if model_uid in self._model_uid_launching_guard:
            raise ValueError(f"{model_uid} is launching")
        if fence is not None and failed_launch_ref is None:
            cleanup_ref = self._model_uid_to_model.get(model_uid)
        if not is_model_die and drain_replica_tokens is None:
            # Both cold and warm restarts can be between teardown and launch.
            for active in self.__dict__.get("_recovering_models_by_pool", {}).values():
                active.discard(model_uid)
            for records in self.__dict__.get("_pending_control_faults", {}).values():
                records.pop(model_uid, None)
        model_status = self._model_uid_to_model_status.get(model_uid)
        if is_model_die and model_uid in drains:
            # Ordinary fault cleanup would drop the ticket and its renewal
            # before the native ranks have exited. Keep it retryable instead.
            if model_status is None:
                raise ControlSessionRejected("scale_in_unconfirmed")
            try:
                await self._settle_scale_in_drain(model_uid, model_status, fault=True)
            except ControlSessionRejected:
                raise
            except Exception as exc:
                raise ControlSessionRejected("scale_in_pending") from exc
            return
        handoff_dir = getattr(self, "_scale_in_directories", {}).get(model_uid)
        was_reloading = (
            model_status is not None and model_status.model_state == "reloading"
        ) or model_uid in self.__dict__.get("_model_reload_active", ())
        if failed_launch_ref is None and drain_replica_tokens is None:
            await self._update_model_state(
                model_uid, "loading" if retain_weights else "stopping"
            )
        # In special cases, if the suffix is `-rank0`, this is the Xavier's rank 0 model actor.
        if model_uid.endswith("-rank0"):
            origin_uid = model_uid.removesuffix("-rank0")
        else:
            origin_uid, _ = parse_replica_model_uid(model_uid)
        try:
            if can_report():
                _ = await self.get_supervisor_ref()
            if can_report() and self._event_collector_ref is not None:
                await self._event_collector_ref.report_event(
                    origin_uid,
                    Event(
                        event_type=EventType.INFO,
                        event_ts=int(time.time()),
                        event_content="Terminate model",
                    ),
                )
        except Exception as e:
            # Report callback error can be log and ignore, should not interrupt the Process
            logger.error("report_event error: %s" % (e))

        if (
            drain_replica_tokens is None
            and can_report()
            and self._status_guard_ref is not None
        ):
            try:
                await self._status_guard_ref.update_instance_info(
                    origin_uid, {"status": LaunchStatus.TERMINATING.name}
                )
            except Exception:
                # Status reporting must not block the local map/resource
                # cleanup below, e.g. when terminating precisely because the
                # status guard became unavailable during launch finalization.
                logger.warning(
                    "Failed to report TERMINATING status for %s, "
                    "continuing with local cleanup",
                    model_uid,
                    exc_info=True,
                )
        model_ref = self._model_uid_to_model.get(model_uid, None)
        if model_ref is None:
            logger.debug("Model not found, uid: %s", model_uid)

        # Keep rank pools reachable for cleanup after the ModelActor has died.
        # Removing only its primary pool would sync config to a surviving rank
        # that may be blocked in NCCL and cannot acknowledge the update.
        pool_addresses = list(self._model_uid_to_subpool_addresses.get(model_uid, ()))
        if not pool_addresses and model_ref is not None and not was_reloading:
            try:
                # pool addresses if model.need_create_pools()
                if cache_handoff is None and owner is None:
                    pool_addresses = await model_ref.get_pool_addresses()
                else:
                    pool_addresses = await xo.wait_for(
                        model_ref.get_pool_addresses(), 5
                    )
            except Exception as e:
                # process may disappear, we just ignore it.
                logger.debug("Fail to get pool addresses, error: %s", e)

        reload_children = []
        reload_parents = []
        # Async engine initialization can fail before wait_for_load records
        # the native ranks. Keep their identities across model pool removal.
        if owner is not None and not was_reloading:
            import psutil

            for addr in pool_addresses:
                process = self._main_pool.sub_processes.get(addr)
                if addr not in owner.children and process is not None:
                    with suppress(psutil.NoSuchProcess):
                        await asyncio.to_thread(owner.track, process, addr)
        if was_reloading:
            import psutil

            # Capture before killing the pool: reparented SGLang/native-MP
            # children cannot reliably be found by model UID in their cmdline.
            primary_address = self._model_uid_to_addr.get(model_uid)
            addresses = {primary_address, *pool_addresses}
            for address in addresses:
                process = self._main_pool.sub_processes.get(address)
                if process is not None and process.pid is not None:
                    try:
                        parent = psutil.Process(process.pid)
                        reload_parents.append(parent)
                        if owner is not None:
                            owner.remember(address, [parent])
                        # Freeze each generation before capturing native
                        # children, so preparation cannot fork another engine.
                        parent.suspend()
                        reload_children.extend(parent.children(recursive=True))
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

        # Resolve GPU indices for terminate-path orphan cleanup.
        # Prefer launch_args["gpu_idx"] (user-specified), but fall back to
        # model_spec["accelerators"] (allocated devices when gpu_idx=None
        # and _create_subpool() auto-selected GPUs).
        _gpu_indices_for_terminate: list = []
        # PIDs of this replica, captured before the bookkeeping below is
        # dropped, so the VRAM wait can tell its leftovers from other users
        # of the same GPU.
        _replica_pids_for_terminate: set = set()
        if not is_model_die:
            _replica_pids_for_terminate.update(
                self._model_uid_to_subpool_pids.get(model_uid, ())
            )
            _replica_pid = self._model_uid_to_pid.get(model_uid)
            if _replica_pid is not None:
                _replica_pids_for_terminate.add(_replica_pid)
            _launch_args = self._model_uid_to_launch_args.get(model_uid)
            if _launch_args:
                _gpu_indices_for_terminate = _parse_gpu_indices(
                    _launch_args.get("gpu_idx")
                )
            if not _gpu_indices_for_terminate:
                _model_spec = self._model_uid_to_model_spec.get(model_uid)
                if _model_spec and _model_spec.get("accelerators"):
                    _gpu_indices_for_terminate = [
                        int(dev) for dev in _model_spec["accelerators"]
                    ]
            if _gpu_indices_for_terminate and _replica_pids_for_terminate:
                # A GPU-owning child can outlive the replica and get
                # reparented, so it has to be recorded before the teardown.
                try:
                    _replica_pids_for_terminate |= await asyncio.to_thread(
                        _snapshot_replica_gpu_children,
                        set(_replica_pids_for_terminate),
                        _gpu_indices_for_terminate,
                    )
                except Exception:
                    logger.debug(
                        "Failed to snapshot GPU children of %s",
                        model_uid,
                        exc_info=True,
                    )

        native_children = []
        processes: Dict[str, Any] = {}
        primary = self._model_uid_to_addr.get(model_uid, "")
        if cache_handoff is not None and primary:
            drain = self._scale_in_drains.get(model_uid)
            if drain is not None and drain.handoff is not None:
                native_children = drain.children
                processes = drain.pools
            else:
                # Without a controller there is no export ticket. Capture the
                # donor's processes before stop can orphan the engine ranks.
                try:
                    processes = {
                        addr: self._main_pool.sub_processes[addr]
                        for addr in (primary, *(pool_addresses or []))
                    }
                except KeyError as exc:
                    raise DrainReplicaChanged() from exc
                native_children = await asyncio.to_thread(
                    _scale_in_children, processes[primary]
                )

        def owns_primary() -> bool:
            return (
                primary in processes
                and self._model_uid_to_addr.get(model_uid) == primary
                and self._main_pool.sub_processes.get(primary) is processes[primary]
            )

        if cache_handoff is not None:
            # Preparation may outlive the lease. Require a fresh acknowledgement
            # before the final registration check and synchronous claim.
            cache, lease = cache_handoff
            if await xo.wait_for(cache.renew_scale_in(lease), 5) is not True:
                raise RuntimeError("Replica KV handoff lease is no longer active")

        try:
            await checkpoint()
            if drain_replica_tokens is not None:
                # Preparation yields to Worker recovery and control RPCs.
                # Claim the exact target immediately before stopping it.
                self._check_drain_replica_tokens(drain_replica_tokens)
                if cache_handoff is not None and (
                    not owns_primary()
                    or not set(
                        self._model_uid_to_subpool_addresses.get(model_uid, ())
                    ).issubset(processes)
                ):
                    raise DrainReplicaChanged()
                self._drained_model_terminations[model_uid] = drain_replica_tokens
                self._model_uid_to_model_status[model_uid].model_state = "stopping"
                for records in self._pending_control_faults.values():
                    records.pop(model_uid, None)
            logger.debug("Start to destroy model actor: %s", model_ref)
            if model_ref is not None and not was_reloading:
                try:
                    if cache_handoff is None and owner is None:
                        await model_ref.stop()
                    else:
                        await xo.wait_for(model_ref.stop(), 30)
                except Exception as e:
                    logger.debug(
                        "Stop model actor failed, model uid: %s, error: %s",
                        model_uid,
                        e,
                    )
                await checkpoint()
                # stop() may have outlived the captured pool. Never send
                # destroy to a replacement that reused the actor address.
                if cache_handoff is None or owns_primary():
                    # Xoscar bounds cancellation even when the pool hangs.
                    await xo.wait_for(xo.destroy_actor(model_ref), timeout=5)
        except (ControlSessionRejected, DrainReplicaChanged):
            raise
        except Exception as e:
            if (
                drain_replica_tokens is not None
                and self._drained_model_terminations.get(model_uid)
                is not drain_replica_tokens
            ):
                # A failed final admission check must not fall through into
                # forced pool removal.
                raise
            logger.debug(
                "Destroy model actor failed, model uid: %s, error: %s", model_uid, e
            )

        def removal_addresses():
            return list(
                dict.fromkeys(
                    [self._model_uid_to_addr[model_uid], *(pool_addresses or [])]
                )
            )

        if cache_handoff is not None:
            # Confirm process exit before entering the unconditional local
            # cleanup used by ordinary deletion and recovery.
            await self._remove_scale_in_pools(model_uid, processes, wait=True)
            # Keep the claim, device allocation and lease renewer until the
            # entire native engine has exited, including orphaned TP/PP ranks.
            while native_children and not await asyncio.to_thread(
                _stop_reload_children, native_children
            ):
                await asyncio.sleep(0.2)
            if (
                self._model_uid_to_model_status.get(model_uid) is not model_status
                or self._model_uid_to_model.get(model_uid) is not model_ref
                or self._drained_model_terminations.get(model_uid)
                is not drain_replica_tokens
            ):
                raise DrainReplicaChanged()
        try:
            if cache_handoff is None:
                # A dead replica can already be between teardown and
                # recreation when deletion or a failed warm load gets here.
                remove_addresses = (
                    removal_addresses() if model_uid in self._model_uid_to_addr else []
                )
                if owner is not None:
                    remove_addresses = [
                        addr
                        for addr in remove_addresses
                        if addr in self._main_pool.sub_processes
                    ]
                logger.debug("Remove sub pools: %s", remove_addresses)
                await asyncio.gather(
                    *(
                        self._main_pool.remove_sub_pool(addr, force=True)
                        for addr in remove_addresses
                    )
                )
        except Exception as e:
            logger.debug(
                "Remove sub pool failed, model uid: %s, error: %s", model_uid, e
            )
        finally:
            for parent in reload_parents:
                try:
                    parent.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if reload_children:
                confirmed = await asyncio.to_thread(
                    _stop_reload_children, reload_children
                )
                if not confirmed and owner is not None and primary_address is not None:
                    owner.remember(primary_address, reload_children)
            if (
                handoff_dir is not None
                and self._scale_in_directories.get(model_uid) is handoff_dir
            ):
                del self._scale_in_directories[model_uid]
                with suppress(OSError):
                    handoff_dir.cleanup()
            cleanup_done = await cleanup_weights(
                self, model_uid, owner, retain=retain_weights is not None
            )
            if cleanup_done and retain_weights is None:
                self._release_virtual_env_usage(model_uid)
            await WorkerActor._finish_launch_progress(self, model_uid, False)

            WorkerActor._discard_model_registration(
                self,
                model_uid,
                keep_pending=failed_launch_ref is not None,
                keep_devices=not cleanup_done or retain_weights is not None,
                keep_recovery=cleanup_done and retain_weights is not None,
            )
            if not cleanup_done:
                self._model_uid_to_model_status.pop(model_uid, None)
                raise RuntimeError(f"GPU cleanup is still pending for {model_uid}")

            if is_model_die:
                status = LaunchStatus.ERROR.name
            else:
                status = LaunchStatus.TERMINATED.name
                if can_report():
                    await self._update_model_state(model_uid, "stopped")
                self._model_uid_to_model_status.pop(model_uid, None)

            try:
                if can_report():
                    if self._status_guard_ref is None:
                        _ = await self.get_supervisor_ref()
                    assert self._status_guard_ref is not None
                    await self._status_guard_ref.update_instance_info(
                        origin_uid, {"status": status}
                    )
            except Exception:
                # Local cleanup already happened above; a status guard or
                # supervisor outage must not fail the terminate itself.
                logger.warning(
                    "Failed to report %s status for %s after cleanup",
                    status,
                    model_uid,
                    exc_info=True,
                )

        # Terminate-path orphan cleanup for TP=1 spawn EngineCore.
        # When is_model_die=False (normal terminate), spawn-created EngineCore
        # may survive stop() + remove_sub_pool as an orphan, holding VRAM.
        # Scan current GPU pids and SIGKILL those whose cmdline matches
        # vllm/enginecore (same identity check as the is_model_die=True path).
        try:
            if not is_model_die and _gpu_indices_for_terminate:
                await asyncio.sleep(1.0)
                _free_ratio = _snapshot_gpu_free_ratio(_gpu_indices_for_terminate)
                if 0 <= _free_ratio < _VRAM_READY_RATIO:
                    _exclude_pids: set = {os.getpid()}
                    for _uid, _pids in self._model_uid_to_subpool_pids.items():
                        _exclude_pids.update(_pids)
                    _exclude_pids.update(_descendant_pids(owner_pids(self)))
                    _killed = await _kill_orphan_gpu_pids(
                        _gpu_indices_for_terminate,
                        _exclude_pids,
                        model_uid=model_uid,
                    )
                    if _killed:
                        logger.warning(
                            "Killed %d GPU-occupying orphan(s) for %s: %s",
                            len(_killed),
                            model_uid,
                            _killed,
                        )
                    # Wait for VRAM reclaim, but only while a process of this
                    # replica (or an orphan killed above) can still release it.
                    await _wait_vram_reclaim_after_terminate(
                        _gpu_indices_for_terminate,
                        (_replica_pids_for_terminate | set(_killed)) - _exclude_pids,
                        model_uid=model_uid,
                    )
        except Exception:
            logger.warning("Orphan cleanup failed for %s", model_uid, exc_info=True)

    # Provide an interface for future version of supervisor to call
    def get_model_launch_status(self, model_uid: str) -> Optional[str]:
        """
        returns:
            CREATING: model is launching
            RREADY: model is running
            None: model is not running (launch error might have happened)
        """

        if model_uid in self._model_uid_launching_guard:
            return LaunchStatus.CREATING.name
        if model_uid in self._model_uid_to_model:
            return LaunchStatus.READY.name
        return None

    def get_replica_drain_status(self, model_uid: str) -> Optional[str]:
        """Report launch status across the entire replica recovery."""
        if self._is_model_recovering(model_uid):
            return LaunchStatus.CREATING.name
        return self.get_model_launch_status(model_uid)

    @log_async(logger=logger)
    async def list_models(self) -> Dict[str, Dict[str, Any]]:
        return {k: v for k, v in self._model_uid_to_model_spec.items()}

    @log_async(logger=logger)
    async def _update_model_state(self, model_uid: str, state: str):
        """Update ModelStatus.model_state and sync to StatusGuard."""
        ms = self._model_uid_to_model_status.get(model_uid)
        if ms is None:
            ms = ModelStatus()
            self._model_uid_to_model_status[model_uid] = ms
        ms.model_state = state
        status_map = {
            "registering": LaunchStatus.CREATING.name,
            "loading": LaunchStatus.LOADING.name,
            "reloading": LaunchStatus.UPDATING.name,
            "ready": LaunchStatus.READY.name,
            "error": LaunchStatus.ERROR.name,
            "stopping": LaunchStatus.TERMINATING.name,
            "stopped": LaunchStatus.TERMINATED.name,
        }
        # The next registration reports a claimed replica that is still loading.
        if self._status_guard_ref is not None and getattr(
            self, "_claimed_replicas", {}
        ).get(model_uid, True):
            try:
                origin_uid, rank_suffix = parse_replica_model_uid(model_uid)
                replica_id = rank_suffix if rank_suffix >= 0 else 0
                await self._status_guard_ref.update_replica_status(
                    origin_uid,
                    replica_id,
                    {
                        "status": status_map.get(state, LaunchStatus.CREATING.name),
                        "model_state": state,
                    },
                )
            except Exception:
                logger.debug(
                    "Failed to sync model_state to StatusGuard for %s",
                    model_uid,
                    exc_info=True,
                )

    async def get_model_reload_config(self, model_uid: str) -> Dict[str, Any]:
        from .model_generation import ModelGenerationMixin
        from .model_reload import normalize_reload_config

        config = await self._model_uid_to_model[model_uid].get_reload_config()
        owner = weight_owners(self).get(model_uid)
        # The actual replacement validates the checkpoint and physical GPUs.
        if owner is not None and not owner.directory:
            config["enabled"] = False
        return normalize_reload_config(
            config,
            worker_protocol=ModelGenerationMixin.kv_protocol_for(
                config.get("engine", "")
            ),
        )

    async def _restore_model_generation_config(self, model_uid, ref):
        snapshot = await ref.export_model_generation({})
        status = await ref.get_reload_status()
        if self._model_uid_to_model.get(model_uid) is not ref or not status.get(
            "restored"
        ):
            return
        config = {
            **snapshot["config"],
            "model_python_executable": snapshot.get("model_python_executable"),
        }
        binding = weight_owners(self).get(model_uid)
        if binding is not None:
            binding.directory = snapshot["cache"]["directory"]
        launch_args = self._model_uid_to_launch_args[model_uid]
        launch_args.update(config)
        if config["model_python_executable"] is None:
            launch_args.pop("model_python_executable", None)
        self._persist_launch_args()
        supervisor = await self.get_supervisor_ref()
        if self._uses_capability_routing(model_uid):
            await self._invalidate_capabilities(supervisor, model_uid)
            await self._publish_reloaded_capabilities(supervisor, model_uid, ref)
        await supervisor.restore_model_reload_config(model_uid, config, status)

    async def _invalidate_capabilities(self, supervisor, uid: str) -> None:
        status = self._model_uid_to_model_status[uid]
        status.capability_revision += 1
        status.inference_capabilities = None
        await self._notify_capabilities(supervisor, uid, invalidating=True)

    async def _notify_capabilities(
        self, supervisor, uid: str, *, invalidating: bool = False
    ) -> None:
        status = self._model_uid_to_model_status[uid]
        revision = status.capability_revision
        if not invalidating:
            status.capability_refresh_pending = True
        for attempt in range(2):
            if (
                self._model_uid_to_model_status.get(uid) is not status
                or status.capability_revision != revision
            ):
                return
            try:
                async with asyncio.timeout(5):
                    accepted = await supervisor.update_replica_capabilities(
                        uid, self.address, status.registration_id
                    )
            except AttributeError as exc:
                # During a rolling upgrade the old Supervisor still routes
                # without snapshots. Its replacement rebuilds from live actors.
                if "update_replica_capabilities" not in str(exc):
                    raise
                accepted = True
            except Exception:
                if attempt == 0:
                    await asyncio.sleep(0.05)
                    continue
                if invalidating:
                    raise
                logger.warning(
                    "Will retry capability publication for %s", uid, exc_info=True
                )
                return
            if accepted and status.capability_revision == revision:
                status.capability_refresh_pending = False
            return

    async def _publish_reloaded_capabilities(self, supervisor, model_uid, model_ref):
        status = self._model_uid_to_model_status[model_uid]
        status.capability_refresh_pending = True
        try:
            if status.inference_capabilities is None:
                await self._read_inference_capabilities(model_uid, model_ref)
            await self._notify_capabilities(supervisor, model_uid)
        except Exception:
            # A committed reload remains committed. Retry on the next report.
            logger.warning(
                "Cannot refresh capabilities for %s", model_uid, exc_info=True
            )

    async def _retry_pending_capabilities(self) -> None:
        for uid, status in list(
            getattr(self, "_model_uid_to_model_status", {}).items()
        ):
            if (
                not getattr(status, "capability_refresh_pending", False)
                or status.model_state != "ready"
            ):
                continue
            if uid in getattr(self, "_model_reload_active", set()):
                continue
            ref = self._model_uid_to_model.get(uid)
            if ref is not None:
                supervisor = await self.get_supervisor_ref(add_worker=False)
                if self._model_uid_to_model_status.get(uid) is status:
                    await self._publish_reloaded_capabilities(supervisor, uid, ref)

    async def get_model_reload_status(self, model_uid: str) -> Dict[str, Any]:
        return await self._model_uid_to_model[model_uid].get_reload_status()

    async def validate_model_reload(self, model_uid: str, config: Dict[str, Any]):
        if model_uid in self.__dict__.get("_model_reload_active", set()):
            raise ModelReloadInProgress("This model already has a reload in progress")
        return await self._model_uid_to_model[model_uid].validate_reload(config)

    @management_operation
    async def preflight_model_reload(
        self,
        model_uid: str,
        python_executable: Optional[str],
        *,
        patch: Optional[Dict[str, Any]] = None,
    ) -> None:
        from .model_generation import preflight_model_generation

        if model_uid in self.__dict__.get("_model_reload_active", set()):
            raise ModelReloadInProgress("This model already has a reload in progress")
        await preflight_model_generation(
            self, model_uid, python_executable, patch=patch
        )

    async def _replace_model_generation(
        self,
        model_uid,
        config,
        python_executable=None,
        operation_id=None,
        drain_timeout=300,
    ):
        from .model_generation import replace_model_generation

        return await replace_model_generation(
            self, model_uid, config, python_executable, operation_id, drain_timeout
        )

    @management_operation
    async def retire_model_generation_pool(self, model_uid: str, address: str):
        if address == self._model_uid_to_addr.get(model_uid):
            raise ValueError("Cannot retire the public model actor")
        addresses = self._model_uid_to_subpool_addresses.get(model_uid, set())
        if address in addresses:
            with suppress(KeyError):
                await self._main_pool.remove_sub_pool(address, force=True)
            owner = weight_owners(self).get(model_uid)
            if owner is not None:
                await asyncio.to_thread(owner.reap, address)
            addresses.discard(address)

    @management_operation
    async def reload_model(
        self,
        model_uid: str,
        config: Dict[str, Any],
        drain_timeout: float,
        python_executable: Optional[str] = None,
        operation_id: Optional[str] = None,
    ) -> Union[bool, Dict[str, Any]]:
        from ..model.llm.weight_cache import HOT_RELOAD_FIELDS, ModelReloadError

        model_ref = self._model_uid_to_model[model_uid]
        active = self.__dict__.setdefault("_model_reload_active", set())
        if model_uid in active:
            raise ModelReloadInProgress("This model already has a reload in progress")
        active.add(model_uid)
        capability_supervisor = None
        try:
            if self._uses_capability_routing(model_uid):
                capability_supervisor = await self.get_supervisor_ref(add_worker=False)
                await self._invalidate_capabilities(capability_supervisor, model_uid)
            replacing = (
                python_executable is not None
                or not set(config) <= HOT_RELOAD_FIELDS.keys()
            )
            if replacing:
                if operation_id is None:
                    raise ValueError(
                        "Seamless replacement requires a supporting Supervisor and REST server; upgrade them first"
                    )
                weights_reused = await self._replace_model_generation(
                    model_uid, config, python_executable, operation_id, drain_timeout
                )
            else:
                # Parser-only updates do not need another engine. New calls
                # wait at admission while existing requests drain.
                metadata = await model_ref.get_reload_config()
                if operation_id is not None and metadata.get(
                    "supports_reload_operation_id",
                    metadata.get("reload_operation_id", False),
                ):
                    weights_reused = await model_ref.reload(
                        config, drain_timeout, operation_id=operation_id
                    )
                else:
                    # ModelActors retained from an older release use two args.
                    weights_reused = await model_ref.reload(config, drain_timeout)
            if self._model_uid_to_model.get(model_uid) is not model_ref:
                raise ModelReloadError(
                    "Model was terminated or recovered during reload"
                )
            result: Union[bool, Dict[str, Any]] = weights_reused
            if replacing:
                observed = await model_ref.get_reload_status()
                if self._model_uid_to_model.get(model_uid) is not model_ref:
                    raise ModelReloadError(
                        "Model was terminated or recovered during reload"
                    )
                if (
                    observed.get("operation_id") == operation_id
                    and observed.get("restored")
                    and observed.get("status") == "error"
                ):
                    raise ModelReloadError(
                        observed.get("error", "Replacement engine exited"),
                        restored=True,
                    )
                # Recovery can replace this actor before the first status poll.
                # Keep the boolean reply for ordinary reloads and older actors.
                if (
                    observed.get("operation_id") == operation_id
                    and observed.get("status") == "ready"
                    and "kv_cache_reused_blocks" in observed
                    and "kv_cache_ranks" in observed
                ):
                    result = {
                        "weights_reused": weights_reused,
                        "kv_cache_reused_blocks": observed["kv_cache_reused_blocks"],
                        "kv_cache_ranks": observed["kv_cache_ranks"],
                    }
                if model_uid in weight_owners(self):
                    # The managed generation committed its launch args with
                    # the owner directory, before the status RPC above.
                    return result
            self._model_uid_to_launch_args[model_uid].update(config)
            if python_executable is not None:
                self._model_uid_to_launch_args[model_uid][
                    "model_python_executable"
                ] = python_executable
            self._persist_launch_args()
            return result
        except ModelReloadError as exc:
            if (
                not exc.restored
                and self._model_uid_to_model.get(model_uid) is model_ref
            ):
                status = self._model_uid_to_model_status.get(model_uid)
                if status is not None and status.model_state == "ready":
                    await self._update_model_state(model_uid, "error")
            raise
        finally:
            try:
                if (
                    capability_supervisor is not None
                    and self._model_uid_to_model.get(model_uid) is model_ref
                    and self._model_uid_to_model_status[model_uid].model_state
                    == "ready"
                ):
                    await self._publish_reloaded_capabilities(
                        capability_supervisor, model_uid, model_ref
                    )
            finally:
                active.discard(model_uid)

    @log_sync(logger=logger)
    def get_model_for_abort(self, model_uid: str) -> xo.ActorRefType["ModelActor"]:
        status = self._model_uid_to_model_status.get(model_uid)
        if status is not None and status.model_state == "reloading":
            # Drain keeps existing streams alive; they must remain cancellable.
            return self._model_uid_to_model[model_uid]
        return self.get_model(model_uid)

    @log_sync(logger=logger)
    def get_model(self, model_uid: str) -> xo.ActorRefType["ModelActor"]:
        # A controlled route can be published while a peer is still being
        # probed. Skip this registration throughout teardown and relaunch,
        # including the interval when no ModelStatus exists.
        if getattr(
            self, "_control_fence", None
        ) is not None and self._is_model_recovering(model_uid):
            raise ModelNotReadyError(f"Model {model_uid} is recovering")
        model_status = self._model_uid_to_model_status.get(model_uid)
        if model_status:
            if model_status.model_state in ("registering", "loading"):
                raise ModelNotReadyError(
                    f"Model {model_uid} is {model_status.model_state}"
                )
            if model_status.model_state in ("error", "stopping", "stopped"):
                raise RuntimeError(
                    f"Model {model_uid} is in {model_status.model_state} state"
                )
            if model_status.last_error:
                raise Exception(model_status.last_error)
        model_ref = self._model_uid_to_model.get(model_uid, None)
        if model_ref is None:
            raise ValueError(f"Model not found, uid: {model_uid}")
        return model_ref

    @log_sync(logger=logger)
    def describe_model(self, model_uid: str) -> Dict[str, Any]:
        model_desc = self._model_uid_to_model_spec.get(model_uid, None)
        if model_desc is None:
            raise ValueError(f"Model not found in the model list, uid: {model_uid}")
        return {
            **model_desc,
            "n_worker": self._model_uid_to_launch_args.get(model_uid, {}).get(
                "n_worker", 1
            ),
        }

    def _refresh_model_subpool_pids(self) -> None:
        """Refresh model PID ownership from stable sub-pool addresses.

        If any expected address cannot be resolved, keep all prior PID snapshots
        and fail the collection. Publishing a partial snapshot would otherwise
        make the supervisor discard valid GPU-memory data for the unresolved
        replica.
        """
        address_mapping = self._model_uid_to_subpool_addresses
        refreshed_by_model: Dict[str, Set[int]] = {}
        unresolved: List[Tuple[str, str]] = []

        for model_uid, addresses in address_mapping.items():
            refreshed: Set[int] = set()
            for address in addresses:
                try:
                    process = self._main_pool.sub_processes.get(address)
                    if process is None or process.pid is None:
                        unresolved.append((model_uid, address))
                    else:
                        refreshed.add(process.pid)
                except Exception:
                    unresolved.append((model_uid, address))
                    logger.debug(
                        "Failed to resolve model sub-pool PID: model_uid=%s "
                        "subpool_address=%s",
                        model_uid,
                        address,
                        exc_info=True,
                    )
            refreshed_by_model[model_uid] = refreshed

        if unresolved:
            logger.debug(
                "Expected model sub-pool addresses could not be resolved: %s",
                unresolved,
            )
            raise RuntimeError(
                f"model sub-pool PID ownership is incomplete: {unresolved}"
            )

        for model_uid, refreshed in refreshed_by_model.items():
            previous = self._model_uid_to_subpool_pids.get(model_uid, set())
            if refreshed != previous:
                logger.info(
                    "Refreshed model sub-pool PIDs: model_uid=%s old=%s new=%s",
                    model_uid,
                    sorted(previous),
                    sorted(refreshed),
                )
                self._model_uid_to_subpool_pids[model_uid] = refreshed

    async def _collect_model_gpu_memory(self) -> Dict[str, Dict[int, int]]:
        """Collect a complete and unambiguous per-model GPU-memory snapshot."""
        import psutil

        from ..device_utils import get_per_process_gpu_memory

        self._refresh_model_subpool_pids()
        gpu_mem = await asyncio.to_thread(get_per_process_gpu_memory, strict=True)

        candidate_pids: Dict[str, Set[int]] = {}
        model_uids = (
            set(self._model_uid_to_pid)
            | set(self._model_uid_to_subpool_pids)
            | set(self._model_uid_to_subpool_addresses)
            | set(weight_owners(self))
        )
        process_errors = (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess,
        )
        for model_uid in model_uids:
            pids = {
                pid
                for pid in self._model_uid_to_subpool_pids.get(model_uid, set())
                if pid is not None
            }
            pids.update(owner_pids(self, model_uid))
            own_pid = self._model_uid_to_pid.get(model_uid)
            if own_pid is not None:
                pids.add(own_pid)
            for base_pid in list(pids):
                try:
                    pids.update(
                        child.pid
                        for child in psutil.Process(base_pid).children(recursive=True)
                    )
                except process_errors:
                    continue
            candidate_pids[model_uid] = pids

        pid_owners: Dict[int, Set[str]] = {}
        for model_uid, pids in candidate_pids.items():
            for pid in pids:
                pid_owners.setdefault(pid, set()).add(model_uid)
        ambiguous = {
            pid: owners for pid, owners in pid_owners.items() if len(owners) > 1
        }
        if ambiguous:
            details = {pid: sorted(owners) for pid, owners in ambiguous.items()}
            logger.debug("Ambiguous model GPU process ownership: %s", details)
            raise RuntimeError(f"ambiguous model GPU process ownership: {details}")

        model_gpu_memory: Dict[str, Dict[int, int]] = {}
        for model_uid, pids in candidate_pids.items():
            per_gpu: Dict[int, int] = {}
            for pid in pids:
                for gpu_idx, memory in gpu_mem.get(pid, {}).items():
                    per_gpu[gpu_idx] = per_gpu.get(gpu_idx, 0) + memory
            if per_gpu:
                model_gpu_memory[model_uid] = per_gpu
        return model_gpu_memory

    async def report_status(self):
        if getattr(self, "_control_fence", None) is not None:
            # Settlement can lead to a cold relaunch. Keep the serial
            # heartbeat loop free while the admitted recovery owns the fault.
            task = self._control_fault_task
            if self._pending_control_faults and (task is None or task.done()):
                if any(
                    self._has_scale_in_fault(faults)
                    for faults in self._pending_control_faults.values()
                ):
                    task = self._control_fault_task = spawn_management_task(
                        self, self._retry_control_faults()
                    )
                    if task is not None:
                        task.add_done_callback(self._fault_retry_done)
                else:
                    await self._retry_control_faults()
        if (
            getattr(self, "_control_fence", None) is not None
            and self._pending_cache_inventory_ref is not None
        ):
            await self._record_model_versions_best_effort(
                self._pending_cache_inventory_ref
            )
        status = dict()
        try:
            # Use configurable timeout for status gathering
            async with timeout(XINFERENCE_STATUS_GATHER_TIMEOUT):
                status = await asyncio.to_thread(gather_node_info)

                # Collect a complete snapshot. Field absence means the sample
                # failed; explicit {} means success with no model-owned GPU use.
                if self._total_gpu_devices:
                    try:
                        status["model_gpu_memory"] = (
                            await self._collect_model_gpu_memory()
                        )
                    except Exception:
                        self._gpu_memory_collection_fail_count += 1
                        logger.warning(
                            "Failed to collect per-model GPU memory "
                            "(consecutive failures: %s)",
                            self._gpu_memory_collection_fail_count,
                            exc_info=(
                                self._gpu_memory_collection_fail_count == 1
                                or self._gpu_memory_collection_fail_count % 10 == 0
                            ),
                        )
                    else:
                        if self._gpu_memory_collection_fail_count:
                            logger.info(
                                "Per-model GPU memory collection recovered after "
                                "%s consecutive failure(s)",
                                self._gpu_memory_collection_fail_count,
                            )
                        self._gpu_memory_collection_fail_count = 0
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Report status got error.")
        try:
            await self._call_supervisor(
                "report_worker_status",
                self.address,
                status,
                add_worker=True,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Failed to report worker status, retrying after supervisor "
                "re-registration",
                exc_info=True,
            )
            await self._call_supervisor(
                "report_worker_status",
                self.address,
                status,
                add_worker=True,
            )
        if (
            getattr(self, "_control_fence", None) is not None
            # Heartbeats go on while the models of a restarted Worker load.
            and not self._startup_recovery_lock.locked()
        ):
            await WorkerActor._resume_pending_recovery(self)
        await WorkerActor._retry_pending_capabilities(self)

    async def ping(self) -> bool:
        """Lightweight liveness probe for supervisor reverse-channel check."""
        return True

    @staticmethod
    def _fault_retry_done(task: asyncio.Task) -> None:
        if not task.cancelled():
            try:
                task.result()
            except ControlSessionRejected:
                pass  # Intent remains pending for the next active session.
            except Exception:
                logger.warning("Worker recovery retry failed", exc_info=True)

    async def heartbeat(self):
        """
        Lightweight heartbeat for liveness detection.
        Only sends address to supervisor without collecting resource info.
        Uses add_worker=False to avoid triggering reconnect initialization
        (add_worker + record_model_version). Registry recovery is driven solely
        by report_status -> report_worker_status path, per supervisor's
        receive_heartbeat design contract (supervisor.py).

        Once transport failures have left the Supervisor unreachable for as
        long as it waits before declaring this worker dead (see
        _supervisor_unreachable_budget), the cached supervisor references are
        invalidated so a later registration can refresh a supervisor whose
        internal address changed after a restart. A shorter network blip keeps
        the references (and the registration), so it does not trigger a full
        replica replay.
        """
        await self._call_supervisor(
            "receive_heartbeat",
            self.address,
            add_worker=False,
        )

    async def _periodical_report_status(self):
        """Periodically send independent heartbeat and full status reports."""
        report_count = 0
        heartbeat_fail_count = 0
        status_fail_count = 0
        while True:
            report_due = report_count % XINFERENCE_STATUS_REPORT_MULTIPLIER == 0

            try:
                # Liveness must continue before installation and during drain.
                # heartbeat's non-registering RPC already moves to the actor loop.
                await self.heartbeat()
            except asyncio.CancelledError:  # pragma: no cover
                break
            except Exception as ex:  # pragma: no cover
                heartbeat_fail_count += 1
                logger.error(
                    "Failed to upload worker heartbeat: %s(%s)",
                    type(ex).__name__,
                    str(ex) or "(empty message)",
                    exc_info=(
                        heartbeat_fail_count == 1 or heartbeat_fail_count % 10 == 0
                    ),
                )
            else:
                if heartbeat_fail_count:
                    logger.info(
                        "Worker heartbeat upload recovered after %s consecutive "
                        "failure(s)",
                        heartbeat_fail_count,
                    )
                heartbeat_fail_count = 0

            if report_due:
                try:
                    await run_worker_control_callback(self, self.report_status)
                except asyncio.CancelledError:  # pragma: no cover
                    break
                except Exception as ex:  # pragma: no cover
                    status_fail_count += 1
                    logger.error(
                        "Failed to collect or upload full worker status: %s(%s)",
                        type(ex).__name__,
                        str(ex) or "(empty message)",
                        exc_info=(
                            status_fail_count == 1 or status_fail_count % 10 == 0
                        ),
                    )
                else:
                    if status_fail_count:
                        logger.info(
                            "Full worker status reporting recovered after %s "
                            "consecutive failure(s)",
                            status_fail_count,
                        )
                    status_fail_count = 0

            # Keep the full-status cadence independent from heartbeat failures.
            report_count += 1
            try:
                await asyncio.sleep(XINFERENCE_HEALTH_CHECK_INTERVAL)
            except asyncio.CancelledError:  # pragma: no cover
                break

    async def list_cached_models(
        self, model_name: Optional[str] = None
    ) -> List[Dict[Any, Any]]:
        # Defensive: _cache_tracker_ref may be None if get_supervisor_ref's core
        # init failed and cleared all refs. Return empty list instead of raising
        # AttributeError (which would surface as HTTP 500 to the user).
        if self._cache_tracker_ref is None:
            logger.warning(
                "cache_tracker_ref is None, returning empty cached model list"
            )
            return []
        lists = await self._cache_tracker_ref.list_cached_models(
            self.address, model_name
        )
        cached_models = []
        llm_locations = set()
        engine_metadata: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}
        discover_engines = (
            get_engine_params_by_name_with_virtual_env
            if XINFERENCE_ENABLE_VIRTUAL_ENV
            else get_engine_params_by_name
        )
        for item in lists:
            model_name = item.get("model_name")
            model_type = item.get("model_type")
            path = item.get("model_file_location")
            if model_type == "LLM":
                # The cache API lists directories shared by text and projector rows.
                location = (model_name, item["model_version"], path)
                if location in llm_locations:
                    continue
                llm_locations.add(location)
            model_engine = None
            if model_name and model_type in (
                "LLM",
                "embedding",
                "rerank",
                "image",
                "audio",
                "video",
                "world",
                "3d",
                "decision",
            ):
                key = (model_name, model_type)
                if key not in engine_metadata:
                    try:
                        engine_metadata[key] = await asyncio.to_thread(
                            discover_engines,
                            model_type,
                            model_name,
                            enable_virtual_env=XINFERENCE_ENABLE_VIRTUAL_ENV,
                        )
                    except Exception:
                        engine_metadata[key] = None
                        logger.warning(
                            "Failed to discover engines for cached model %s",
                            model_name,
                            exc_info=True,
                        )
                try:
                    match_args = (
                        model_name,
                        model_type,
                        item["model_version"],
                        engine_metadata[key],
                    )
                    if model_type == "decision":
                        model_engine = await asyncio.to_thread(
                            get_cached_model_engines,
                            model_name,
                            model_type,
                            item["model_version"],
                            engine_metadata[key],
                            enable_virtual_env=XINFERENCE_ENABLE_VIRTUAL_ENV,
                        )
                    else:
                        model_engine = get_cached_model_engines(*match_args)
                except Exception:
                    logger.warning(
                        "Failed to match engine metadata for cached model %s",
                        model_name,
                        exc_info=True,
                    )
            cached_model = {
                "model_name": model_name,
                "model_type": model_type,
                "model_engine": model_engine,
                "model_size_in_billions": item.get("model_size_in_billions"),
                "model_format": item.get("model_format"),
                "quantization": item.get("quantization"),
                "model_version": item.get("model_version"),
            }
            if "model_hub" in item:
                cached_model["model_hub"] = item["model_hub"]
            if "model_revision" in item:
                cached_model["model_revision"] = item["model_revision"]
            cached_model["path"] = path
            real_path = get_real_path(path)
            if real_path:
                cached_model["real_path"] = real_path
            cached_model["actor_ip_address"] = self.address
            cached_models.append(cached_model)
        sizes = await asyncio.gather(
            *[
                asyncio.to_thread(
                    get_path_size,
                    cached_model["path"],
                    follow_file_symlinks=True,
                )
                for cached_model in cached_models
            ]
        )
        for cached_model, size in zip(cached_models, sizes):
            cached_model["size_bytes"] = size
        return cached_models

    @staticmethod
    def _is_path_within(path: str, directory: str) -> bool:
        path = os.path.abspath(path)
        directory = os.path.abspath(directory)
        try:
            return os.path.commonpath([path, directory]) == directory
        except ValueError:
            # Different drives on Windows, for example.
            return False

    @classmethod
    def _collect_symlink_file_targets(
        cls,
        root: str,
        excluded_root: Optional[str] = None,
        follow_directory_links: bool = False,
        include_regular_files: bool = False,
    ) -> Set[str]:
        """Collect canonical files reachable from a cache tree."""
        if not os.path.isdir(root) or (
            os.path.islink(root) and not follow_directory_links
        ):
            return set()

        excluded_root = os.path.abspath(excluded_root) if excluded_root else None
        targets: Set[str] = set()
        visited_roots: Set[str] = set()
        for current_root, dirs, files in os.walk(
            root, followlinks=follow_directory_links
        ):
            if excluded_root and cls._is_path_within(current_root, excluded_root):
                dirs[:] = []
                continue

            # Directory links may form cycles. Canonical-directory deduplication
            # makes read-only reference discovery safe when following model_uri.
            real_current_root = os.path.normcase(os.path.realpath(current_root))
            if real_current_root in visited_roots:
                dirs[:] = []
                continue
            visited_roots.add(real_current_root)

            dirs[:] = [
                name
                for name in dirs
                if (
                    follow_directory_links
                    or not os.path.islink(os.path.join(current_root, name))
                )
                and not (
                    excluded_root
                    and cls._is_path_within(
                        os.path.join(current_root, name), excluded_root
                    )
                )
            ]
            for name in files:
                link_path = os.path.join(current_root, name)
                if excluded_root and cls._is_path_within(link_path, excluded_root):
                    continue
                if name == CACHE_SOURCE_MANIFEST:
                    continue
                if not os.path.islink(link_path) and not include_regular_files:
                    continue
                target = os.path.realpath(link_path)
                if os.path.isfile(target):
                    targets.add(target)
        return targets

    @classmethod
    def _collect_cache_source_manifest_targets(
        cls, root: str, excluded_root: Optional[str] = None
    ) -> Set[str]:
        """Collect source paths recorded by other normal cache entries."""
        if not os.path.isdir(root) or os.path.islink(root):
            return set()

        excluded_root = os.path.abspath(excluded_root) if excluded_root else None
        targets: Set[str] = set()
        for current_root, dirs, files in os.walk(root, followlinks=False):
            if excluded_root and cls._is_path_within(current_root, excluded_root):
                dirs[:] = []
                continue
            dirs[:] = [
                name
                for name in dirs
                if not os.path.islink(os.path.join(current_root, name))
                and not (
                    excluded_root
                    and cls._is_path_within(
                        os.path.join(current_root, name), excluded_root
                    )
                )
            ]
            if CACHE_SOURCE_MANIFEST in files:
                targets.update(cls._managed_cache_source_paths(current_root))
        return targets

    @staticmethod
    def _download_cache_roots_by_hub() -> Dict[str, str]:
        huggingface_root = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.path.join(
            XINFERENCE_HOME, "huggingface"
        )
        modelscope_root = os.path.join(
            os.environ.get("MODELSCOPE_CACHE")
            or os.path.join(XINFERENCE_HOME, "modelscope"),
            "models",
        )
        openmind_cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            XINFERENCE_HOME, "openmind_hub"
        )
        # openmind_hub follows the XDG base-directory convention and keeps
        # model data below ``$XDG_CACHE_HOME/openmind/hub``.
        openmind_root = os.path.join(openmind_cache_home, "openmind", "hub")
        csghub_root = os.environ.get("CSGHUB_CACHE") or os.path.join(
            os.path.expanduser("~"), ".cache", "csg", "hub"
        )
        return {
            hub: os.path.realpath(root)
            for hub, root in (
                ("huggingface", huggingface_root),
                ("modelscope", modelscope_root),
                ("openmind_hub", openmind_root),
                ("csghub", csghub_root),
            )
        }

    @classmethod
    def _download_cache_roots(cls) -> Tuple[str, ...]:
        """Return managed Hub roots that may have empty directories pruned."""
        return tuple(dict.fromkeys(cls._download_cache_roots_by_hub().values()))

    @classmethod
    def _download_cache_root_for_path(cls, path: str) -> Optional[str]:
        path = os.path.realpath(path)
        matching_roots = [
            root
            for root in cls._download_cache_roots()
            if path != root and cls._is_path_within(path, root)
        ]
        if not matching_roots:
            return None
        return max(matching_roots, key=len)

    @classmethod
    def _managed_cache_source_paths(cls, cache_dir: str) -> Set[str]:
        """Return recorded source files confined to managed Hub roots."""
        targets: Set[str] = set()
        for target in get_cache_source_paths(cache_dir):
            if cls._download_cache_root_for_path(target) is None:
                logger.warning(
                    "Ignoring cache source path outside managed Hub roots: %s", target
                )
                continue
            if os.path.isfile(target):
                targets.add(target)
        return targets

    @classmethod
    def _prune_empty_download_dirs(cls, parent_dirs: Set[Tuple[str, str]]) -> bool:
        """Remove empty parents below a managed Hub root, never the root itself."""
        for parent_dir, download_root in sorted(
            parent_dirs, key=lambda item: item[0].count(os.sep), reverse=True
        ):
            current = os.path.realpath(parent_dir)
            download_root = os.path.realpath(download_root)
            while current != download_root and cls._is_path_within(
                current, download_root
            ):
                next_parent = os.path.dirname(current)
                try:
                    os.rmdir(current)
                except FileNotFoundError:
                    # Another starting point or concurrent cleanup removed it.
                    pass
                except OSError as exc:
                    if exc.errno in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                        break
                    # Parent pruning is best-effort. Model files and their
                    # Xinference cache entry were already removed, so failing
                    # the operation here would leave the cache tracker stale.
                    logger.warning(
                        f"Fail to remove empty download directory {current} "
                        f"with error:{exc}."
                    )
                    break
                current = next_parent
        return True

    async def list_deletable_models(
        self,
        model_version: str,
        *,
        expected_target: Optional[CacheDeletionTarget] = None,
    ) -> List[str]:
        if expected_target is None or expected_target[2] != model_version:
            raise ValueError("Cache preview requires an expected owner and path.")
        async with WorkerActor._cache_removal_plan(
            self, expected_target, preview=True
        ) as (paths, _):
            return paths

    @staticmethod
    def _is_cache_junction(path: str) -> bool:
        if os.name != "nt":
            return False
        try:
            return getattr(os.lstat(path), "st_reparse_tag", 0) == _JUNCTION_TAG
        except (FileNotFoundError, NotADirectoryError):
            return False

    @staticmethod
    def _cache_removal_entry(path: str) -> str:
        path = os.path.abspath(path)
        cache_root = os.path.abspath(XINFERENCE_CACHE_DIR)
        real_root = os.path.normcase(os.path.realpath(cache_root))
        entry = os.path.normcase(
            os.path.join(
                os.path.realpath(os.path.dirname(path)), os.path.basename(path)
            )
        )
        if (
            entry == real_root
            or not WorkerActor._is_path_within(entry, real_root)
            or not WorkerActor._is_path_within(path, cache_root)
        ):
            raise _CacheDeletionRefused(
                f"Refusing to delete model path outside the Xinference cache "
                f"directory: {path}"
            )
        return path

    @staticmethod
    def _discover_cache_removal_paths(model_version: str, path: str) -> List[str]:
        paths: Set[str] = set()
        path = WorkerActor._cache_removal_entry(path)

        # A root link represents a user-provided ``model_uri``. Remove only the
        # cache entry; deleting its target would destroy the user's source model.
        if os.path.islink(path) or WorkerActor._is_cache_junction(path):
            paths.add(path)
        elif os.path.isfile(path):
            paths.add(path)
        elif os.path.isdir(path):
            paths.add(path)

            # Hub snapshots contain nested checkpoint files. Resolve links at
            # every level to find the downloaded files this cache references.
            targets = WorkerActor._collect_symlink_file_targets(path)
            targets.update(WorkerActor._managed_cache_source_paths(path))

            # Different model versions may link to the same Hub blob/snapshot
            # file. Keep targets still referenced by another Xinference cache,
            # including a user-provided model_uri directory link. This traversal
            # is read-only; the cache entry being deleted remains excluded by its
            # lexical path before any directory link is resolved.
            shared_targets = WorkerActor._collect_symlink_file_targets(
                XINFERENCE_CACHE_DIR,
                excluded_root=path,
                follow_directory_links=True,
                include_regular_files=True,
            )
            shared_targets.update(
                WorkerActor._collect_cache_source_manifest_targets(
                    XINFERENCE_CACHE_DIR, excluded_root=path
                )
            )
            paths.update(targets - shared_targets)

            # get tensorizer path
            from ..model.llm.transformers.tensorizer_utils import get_tensorizer_dir

            tensorizer_path = get_tensorizer_dir(path)
            if os.path.isdir(tensorizer_path):
                paths.add(tensorizer_path)

            # get the drafters cached for speculative decoding, so that they are
            # removed along with the model they belong to instead of being
            # orphaned, e.g. Gemma 4 MTP's ``*-it-assistant``. One model may have
            # several, one per drafter quantization: ``<cache_dir>-draft-<quant>``.
            #
            # Only the entries under our own cache dir are removed here, never
            # what they resolve to: unlike a model file, one drafter is shared by
            # every quantization of its target, so all their `-draft-<quant>`
            # directories link to the same download. Deleting the download would
            # leave the sibling quantizations reporting a cached drafter that no
            # longer loads. The hub cache keeps the blob; its own tooling
            # reclaims it.
            draft_prefix = f"{os.path.basename(path)}-draft"
            parent_dir = os.path.dirname(path)
            for entry in os.listdir(parent_dir) if os.path.isdir(parent_dir) else []:
                if not entry.startswith(draft_prefix):
                    continue
                draft_path = os.path.join(parent_dir, entry)
                paths.add(draft_path)
                if os.path.islink(draft_path) or WorkerActor._is_cache_junction(
                    draft_path
                ):
                    # a snapshot-style drafter: the link itself is all we own
                    continue
                for root, _dirs, files in os.walk(draft_path):
                    paths.update(os.path.join(root, name) for name in files)

        # MLX video converts official Wan checkpoints beside the registered
        # cache entry. Keep this name-based and confined to the validated
        # Xinference cache parent so a model_uri target is never traversed or
        # removed. Known Wan MLX entries always include the lock path, even if
        # it does not exist yet, closing the discovery-to-acquisition window.
        conversion_lock_path = WorkerActor._wan_conversion_lock_path(
            model_version, path
        )
        if conversion_lock_path:
            converted_path = conversion_lock_path[: -len(".lock")]
            if os.path.lexists(converted_path):
                paths.add(converted_path)
            paths.add(conversion_lock_path)

        return list(paths)

    @staticmethod
    def _wan_conversion_lock_path(model_version: str, path: str) -> Optional[str]:
        converted_path = f"{path}.mlx-video"
        conversion_lock_path = f"{converted_path}.lock"
        is_wan_mlx_cache = model_version.lower().startswith(
            "wan"
        ) and model_version.lower().endswith("-mlx")
        if (
            WorkerActor._is_path_within(converted_path, XINFERENCE_CACHE_DIR)
            and WorkerActor._is_path_within(conversion_lock_path, XINFERENCE_CACHE_DIR)
            and (
                is_wan_mlx_cache
                or os.path.lexists(converted_path)
                or os.path.lexists(conversion_lock_path)
            )
        ):
            return conversion_lock_path
        return None

    @asynccontextmanager
    async def _cache_deletion_guard(self, model_version: str) -> AsyncIterator[None]:
        guard = cache_operation_lock(self.address)
        admission = (
            getattr(self, "_download_artifact_cleanup_lock", None) or asyncio.Lock()
        )
        if guard.locked() or admission.locked():
            raise _CacheDeletionRefused(
                f"Cache operations are active on {self.address}."
            )
        async with admission, guard:
            if getattr(self, "_cache_uid_to_download_info", None) or getattr(
                self, "_model_uid_launching_guard", None
            ):
                raise _CacheDeletionRefused(
                    f"Cache producers are active on {self.address}."
                )
            if (
                self.address in uncertain_cache_workers
                or getattr(self, "_pending_cache_inventory_ref", None)
                or self._cache_tracker_ref is None
            ):
                raise _CacheDeletionRefused(
                    f"Cache ownership for {model_version!r} is uncertain on {self.address}."
                )
            yield

    @staticmethod
    def _cache_path_dependencies(path: pathlib.Path) -> Iterator[pathlib.Path]:
        """Yield each link traversed by a cache path and the final entry."""
        resolved = pathlib.Path(path.anchor)
        remaining = path.parts[1:]
        followed: Set[Tuple[str, Tuple[str, ...]]] = set()
        while remaining:
            component, *tail = remaining
            remaining = tuple(tail)
            if component == "..":
                resolved = resolved.parent
                continue
            entry = resolved / component
            try:
                info = entry.lstat()
            except (FileNotFoundError, NotADirectoryError):
                resolved = entry
                continue
            if (
                stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_reparse_tag", 0) == _JUNCTION_TAG
            ):
                state = (str(entry), remaining)
                if state in followed or len(followed) >= 40:
                    raise OSError(f"Cannot resolve cache link {entry}")
                followed.add(state)
                yield entry
                target = entry.parent / entry.readlink()
                resolved = pathlib.Path(target.anchor)
                remaining = target.parts[1:] + remaining
            else:
                resolved = entry
        yield resolved

    @staticmethod
    def _cache_paths_overlap(paths: List[str], others: List[str]) -> bool:
        if not others:
            return False

        def identity(path: pathlib.Path):
            try:
                info = path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                return str(path)
            if info.st_ino and (info.st_nlink == 1 or stat.S_ISDIR(info.st_mode)):
                return info.st_dev, info.st_ino

            # A hard link shares its inode with other names. The filesystem
            # lookup above establishes that this spelling resolves to an entry.
            # Prefer the actual enumerated name, including on case-sensitive
            # directories that contain two spellings of the same file.
            parent = path.parent.stat()
            with os.scandir(path.parent) as entries:
                names = [
                    entry.name for entry in entries if entry.inode() == info.st_ino
                ]
            if path.name in names:
                name = path.name
            else:
                aliases = [
                    name for name in names if name.casefold() == path.name.casefold()
                ]
                candidates = aliases or names
                if len(candidates) != 1:
                    raise OSError(f"Cannot identify cache directory entry {path}")
                name = candidates[0]
            return parent.st_dev, parent.st_ino, name

        # Resolve parents, but use the identity of each entry we actually unlink.
        # Independent links to one source are safe to remove independently.
        entries = [
            pathlib.Path(os.path.realpath(os.path.dirname(p))) / os.path.basename(p)
            for p in paths
        ]
        removing = {identity(entry) for entry in entries}
        affected = removing | {
            identity(parent) for entry in entries for parent in entry.parents
        }
        for path in others:
            for entry in WorkerActor._cache_path_dependencies(
                pathlib.Path(path).absolute()
            ):
                if identity(entry) in affected or any(
                    identity(parent) in removing for parent in entry.parents
                ):
                    return True
        return False

    async def _check_cache_ownership(
        self, target: CacheDeletionTarget, paths: List[str]
    ):
        try:
            others = await self._cache_tracker_ref.get_other_cache_paths(
                self.address, target
            )
        except ValueError as exc:
            raise _CacheDeletionRefused(str(exc)) from exc
        except AttributeError as exc:
            if "has no attribute 'get_other_cache_paths'" not in str(exc):
                raise
            raise _CacheDeletionRefused(
                "The cache tracker cannot verify cache ownership."
            ) from exc
        try:
            declared_paths = get_other_custom_cache_paths(
                getattr(self, "_custom_register_type_to_cls", {}), target[0], target[1]
            )
            shared = WorkerActor._cache_paths_overlap(
                [target[3], *paths], [*others, *declared_paths]
            )
        except (OSError, ValueError) as exc:
            raise _CacheDeletionRefused(
                f"Cannot verify cache paths on {self.address}: {exc}"
            ) from exc
        if shared:
            raise _CacheDeletionRefused(
                f"Cache files for {target[2]!r} have another owner on {self.address}."
            )

    @asynccontextmanager
    async def _cache_removal_plan(
        self,
        target: CacheDeletionTarget,
        *,
        preview: bool,
    ) -> AsyncIterator[Tuple[List[str], Set[str]]]:
        from filelock import lock_descriptor

        from ..model.video.cache_manager import PHAI_M1_VARIANTS, phai_m1_base_lock_path

        model_version = target[2]
        async with WorkerActor._cache_deletion_guard(self, model_version):
            path = WorkerActor._cache_removal_entry(target[3])
            locks: Set[str] = set()
            if model_version in {f"Phai-M1-{variant}" for variant in PHAI_M1_VARIANTS}:
                from ..model.video.ltx25_checkpoint import LTX25_MODEL_SOURCES

                cache_root = pathlib.Path(XINFERENCE_CACHE_DIR) / "v2"
                locks.update(
                    str(phai_m1_base_lock_path(cache_root, hub))
                    for hub in LTX25_MODEL_SOURCES
                )
            conversion_lock = WorkerActor._wan_conversion_lock_path(model_version, path)
            if conversion_lock:
                locks.add(conversion_lock)

            # Match the producer's native file lock. Preview leaves even the
            # contents of an existing lock untouched. Removal creates missing
            # locks without truncating them and retains their directory entries.
            flags = (
                os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            )
            with ExitStack() as stack:
                for lock_path in sorted(locks):
                    try:
                        if not preview:
                            os.makedirs(os.path.dirname(lock_path), exist_ok=True)
                        try:
                            info = os.lstat(lock_path)
                        except FileNotFoundError:
                            if preview:
                                continue
                            fd = os.open(
                                lock_path, flags | os.O_CREAT | os.O_EXCL, 0o644
                            )
                        else:
                            reparse_tag: int = getattr(info, "st_reparse_tag", 0)
                            if not stat.S_ISREG(info.st_mode) or reparse_tag:
                                raise _CacheDeletionRefused(
                                    f"Invalid cache producer lock: {lock_path}"
                                )
                            fd = os.open(lock_path, flags)
                        stack.callback(os.close, fd)
                        if not os.path.samestat(os.fstat(fd), os.lstat(lock_path)):
                            raise _CacheDeletionRefused(
                                f"Cache producer lock changed: {lock_path}"
                            )
                        acquired = lock_descriptor(fd, blocking=False)
                    except OSError as exc:
                        raise _CacheDeletionRefused(
                            f"Cannot verify cache producer locks on {self.address}: {exc}"
                        ) from exc
                    if not acquired:
                        raise _CacheDeletionRefused(
                            f"Cache producers are active on {self.address}."
                        )
                paths = WorkerActor._discover_cache_removal_paths(model_version, path)
                if conversion_lock is None and f"{path}.mlx-video.lock" in paths:
                    raise _CacheDeletionRefused(
                        f"Cache producers are active on {self.address}."
                    )
                await WorkerActor._check_cache_ownership(self, target, paths)
                yield paths, locks

    @management_operation
    async def confirm_and_remove_model(
        self,
        model_version: str,
        *,
        expected_target: Optional[CacheDeletionTarget] = None,
    ) -> bool:
        if expected_target is None or expected_target[2] != model_version:
            logger.warning("Cache deletion requires an expected owner and path")
            return False
        try:
            async with WorkerActor._cache_removal_plan(
                self, expected_target, preview=False
            ) as (paths, locks):
                return await WorkerActor._confirm_and_remove_model_files(
                    self, expected_target, [path for path in paths if path not in locks]
                )
        except _CacheDeletionRefused as exc:
            logger.warning("%s", exc)
            return False

    async def _confirm_and_remove_model_files(
        self, target: CacheDeletionTarget, paths: List[str]
    ) -> bool:
        # Remember managed download parents before deleting their files. They are
        # pruned with ``rmdir`` afterwards, so non-empty/shared directories stop
        # the walk naturally and each Hub root itself is always preserved.
        download_parent_dirs: Set[Tuple[str, str]] = set()
        for path in paths:
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            download_root = WorkerActor._download_cache_root_for_path(path)
            if download_root:
                download_parent_dirs.add(
                    (os.path.dirname(os.path.realpath(path)), download_root)
                )

        # Remove external linked files before their cache tree. For directories,
        # delete deepest first so overlapping drafter/cache paths are harmless.
        def _deletion_order(path: str) -> Tuple[bool, int]:
            is_directory = not os.path.islink(path) and os.path.isdir(path)
            return is_directory, -path.count(os.sep)

        for path in sorted(paths, key=_deletion_order):
            try:
                if os.path.islink(path):
                    os.unlink(path)
                elif WorkerActor._is_cache_junction(path):
                    os.rmdir(path)
                elif os.path.isfile(path):
                    os.remove(path)
                elif os.path.isdir(path):
                    path_abs = os.path.abspath(path)
                    managed_roots = (
                        os.path.abspath(XINFERENCE_CACHE_DIR),
                        os.path.abspath(XINFERENCE_TENSORIZER_DIR),
                    )
                    if any(path_abs == root for root in managed_roots) or not any(
                        WorkerActor._is_path_within(path_abs, root)
                        for root in managed_roots
                    ):
                        logger.error(f"Refusing to delete unmanaged directory: {path}")
                        return False
                    shutil.rmtree(path)
                else:
                    logger.debug(f"{path} is not a valid path.")
            except FileNotFoundError:
                # A parent directory or a concurrent cleanup already removed it.
                continue
            except Exception as e:
                logger.error(f"Fail to delete {path} with error:{e}.")  # noqa: E231
                return False
        if not WorkerActor._prune_empty_download_dirs(download_parent_dirs):
            return False

        await finish_before_cancelling(
            self._cache_tracker_ref.remove_cache_location(self.address, target)
        )
        return True

    # Virtual environment management methods
    async def list_virtual_envs(
        self, model_name: Optional[str] = None, model_engine: Optional[str] = None
    ) -> List[Dict[Any, Any]]:
        """List all virtual environments or filter by model name."""
        try:
            result = self._virtual_env_manager.list_virtual_envs(
                model_name, model_engine
            )
            # Add IP address to each virtual environment, same as cache implementation
            virtual_envs: List[Dict[str, Any]] = []
            for env in result:
                virtual_env = {
                    "model_name": env.get("model_name"),
                    "model_engine": env.get("model_engine"),
                    "path": env.get("path"),
                    "real_path": env.get("real_path"),
                    "python_version": env.get("python_version"),
                    "actor_ip_address": self.address,
                }
                virtual_envs.append(virtual_env)

            sizes = await asyncio.gather(
                *[
                    asyncio.to_thread(get_path_size, virtual_env["path"])
                    for virtual_env in virtual_envs
                ]
            )
            for virtual_env, size in zip(virtual_envs, sizes):
                virtual_env["size_bytes"] = size

            return virtual_envs
        except Exception as e:
            logger.error(f"Error in list_virtual_envs: {e}")
            raise

    async def list_virtual_env_packages(
        self, model_name: str, model_engine: str, python_version: str
    ) -> Dict[str, Any]:
        """List packages installed directly in one virtual environment."""
        return await asyncio.to_thread(
            self._virtual_env_manager.list_virtual_env_packages,
            model_name,
            model_engine,
            python_version,
        )

    @management_operation
    async def remove_virtual_env(
        self,
        model_name: str,
        model_engine: Optional[str] = None,
        python_version: Optional[str] = None,
    ) -> bool:
        """Remove virtual environments without racing concurrent setup."""
        if python_version and not self._virtual_env_manager._is_valid_python_version(
            python_version
        ):
            return self._virtual_env_manager.remove_virtual_env(
                model_name, model_engine, python_version
            )

        model_engine = model_engine.lower() if model_engine else None
        target_envs = [
            env
            for env in self._virtual_env_manager.list_virtual_envs(
                model_name, model_engine
            )
            if python_version is None or env["python_version"] == python_version
        ]

        target_envs_by_path: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for env in target_envs:
            path = os.path.realpath(os.path.normpath(env["path"]))
            target_envs_by_path[path].append(env)
        ordered_paths = sorted(target_envs_by_path)

        # Launch/setup takes locks in path -> usage order. Use the same order
        # here and keep every target path locked through both the usage check
        # and deletion so no reservation can appear between them.
        with ExitStack() as stack:
            for path in ordered_paths:
                stack.enter_context(_exclusive_venv_path_lock(path))

            with self._virtual_env_usage_lock:
                for path in ordered_paths:
                    usage = self._virtual_env_usages.get(path)
                    model_uids = (
                        sorted(usage.active_model_uids | usage.preparing_model_uids)
                        if usage is not None
                        else []
                    )
                    if model_uids:
                        raise VirtualEnvConflictError(
                            "Virtual environment cannot be removed while models "
                            f"are using it: path={path}, "
                            f"active_model_uids={model_uids}"
                        )

            # Delete concrete leaves instead of recursively deleting an engine or
            # model parent, which could remove a newly created, unenumerated child.
            result = True
            for path in ordered_paths:
                for env in target_envs_by_path[path]:
                    result = (
                        self._virtual_env_manager.remove_virtual_env(
                            env["model_name"],
                            env["model_engine"],
                            env["python_version"],
                            active_model_uids_by_path={},
                        )
                        and result
                    )
            return result

    async def get_node_metadata(self) -> Dict[str, Any]:
        """Return lightweight, static metadata describing this worker node."""
        return {"software_version": __version__}

    async def get_workers_info(self) -> Dict[str, Any]:
        ret = {
            "work-ip": self.address,
            "models": await self.list_models(),
        }
        return ret

    async def read_runtime_logs(self, cursor: str = "") -> Dict[str, object]:
        from .runtime_logs import read_runtime_log

        return await asyncio.to_thread(read_runtime_log, cursor)

    def report_model_oom(self, model_uid: str, token: str, message: str) -> bool:
        """Accept diagnostic text only from the still-current launched model."""
        expected = self._model_uid_to_status_token.get(model_uid)
        status = self._model_uid_to_model_status.get(model_uid)
        if (
            self._lifecycle.phase in (WorkerPhase.TRANSFERRED, WorkerPhase.STOPPED)
            or model_uid not in self._model_uid_to_model
            or expected is None
            or type(token) is not str
            or len(token) != 32
            or not token.isascii()
            or not hmac.compare_digest(token, expected)
            or type(message) is not str
            or status is None
        ):
            return False
        status.last_error = message
        return True

    def update_model_status(self, model_uid: str, **kwargs):
        model_status = self._model_uid_to_model_status.get(model_uid)
        if model_status is not None:
            for k, v in kwargs.items():
                setattr(model_status, k, v)

    def get_model_status(self, model_uid: str):
        return self._model_uid_to_model_status.get(model_uid)

    @staticmethod
    def record_metrics(name, op, kwargs):
        record_metrics(name, op, kwargs)

    def record_vllm_scheduler_gauges(
        self,
        replica_model_uid: str,
        model_address: str,
        model_pid: int,
        labels: Dict[str, str],
        values: Dict[str, Any],
    ) -> None:
        # Pool removal can race with delivery of a report already sent by
        # that process. Only the current replica registration may publish.
        if self._model_uid_to_addr.get(replica_model_uid) != model_address:
            return
        registered_pid = self._model_uid_to_pid.get(replica_model_uid)
        if registered_pid is not None and registered_pid != model_pid:
            return
        set_vllm_scheduler_gauges(labels, values)

    async def start_transfer_for_vllm(
        self, rep_model_uid: str, rank_addresses: List[str]
    ):
        model_ref = self._model_uid_to_model[rep_model_uid]
        await model_ref.start_transfer_for_vllm(rank_addresses)

    @log_async(logger=logger, level=logging.INFO)
    @management_operation
    async def launch_rank0_model(
        self, rep_model_uid: str, xavier_config: Dict[str, Any]
    ) -> Tuple[str, int]:
        from ..model.llm.vllm.xavier.collective_manager import Rank0ModelActor
        from ..model.llm.xavier.transport import get_transport_host

        subpool_address = await self._append_sub_pool_protected(model_uid=rep_model_uid)
        await self._ensure_subpool_monitor()

        store_address = get_transport_host(subpool_address)
        # Note that `store_port` needs to be generated on the worker,
        # as the TCP store is on rank 0, not on the supervisor.
        store_port = xo.utils.get_next_port()
        self._model_uid_launching_guard[rep_model_uid] = LaunchInfo()
        try:
            try:
                xavier_config["rank_address"] = subpool_address
                xavier_config["store_address"] = store_address
                xavier_config["store_port"] = store_port
                model_ref = await xo.create_actor(
                    Rank0ModelActor,
                    address=subpool_address,
                    uid=rep_model_uid,
                    xavier_config=xavier_config,
                )
            except Exception:
                await self._main_pool.remove_sub_pool(subpool_address)
                raise
            self._model_uid_to_model[rep_model_uid] = model_ref
            self._model_uid_to_addr[rep_model_uid] = subpool_address
        finally:
            del self._model_uid_launching_guard[rep_model_uid]
        return subpool_address, store_port

    @no_type_check
    @management_operation
    async def recover_model(self, launch_args: Dict[str, Any]):
        # `launch_ts` is an internal timestamp stamped onto the launch snapshot at
        # the entry of `launch_builtin_model` (see the `launch_args["launch_ts"]`
        # assignment); it is not a model construction parameter. recover_model
        # splats the whole snapshot back via `launch_builtin_model(**launch_args)`,
        # so `launch_ts` would land in that call's `**kwargs` and sink into the
        # model's `self._kwargs`. Models that forward the full `self._kwargs` into a
        # strict constructor (e.g. jina-reranker-v3 ->
        # `AutoModelForCausalLM.from_pretrained(**model_kwargs)`) then crash with
        # `TypeError: ... unexpected keyword argument 'launch_ts'`. The cross-session
        # recovery path (`recover_models_on_startup`) already pops it before
        # relaunch; do the same here. Copy first so the cached snapshot in
        # `self._model_uid_to_launch_args` keeps its `launch_ts` (used as created_ts).
        launch_args = dict(launch_args)
        launch_args.pop("launch_ts", None)
        _normalize_recovered_placement(launch_args)
        rep_model_uid = launch_args.get("model_uid")
        origin_uid, _ = parse_replica_model_uid(rep_model_uid)
        xavier_config: Optional[Dict[str, Any]] = launch_args.get("xavier_config", None)
        uses_xavier_collective = xavier_config is not None and (
            not xavier_config.get("cpu_prefix_cache")
            or xavier_config.get("gpu_cache_bytes") is not None
        )
        cache_config = launch_args.get("_xavier_cache_config") or {}
        cache_role = cache_config.get("role")
        is_cache_pd = cache_role in ("prefill", "decode")
        supervisor_ref = await self.get_supervisor_ref(add_worker=False)
        if uses_xavier_collective:
            rank = xavier_config.get("rank")
            await supervisor_ref.call_collective_manager(
                origin_uid, "unregister_rank", rank
            )
        elif launch_args.get("_nixl_config") or is_cache_pd:
            await supervisor_ref.unregister_pd_replica(origin_uid, rep_model_uid)
            if is_cache_pd and "rank" in cache_config:
                directory = await xo.actor_ref(
                    address=cache_config["address"], uid=cache_config["uid"]
                )
                await directory.unregister_peer(cache_config["rank"])
        if cache_config.get("shared_prefix"):
            await self._invalidate_capabilities(supervisor_ref, rep_model_uid)
        subpool_address = await WorkerActor._launch_recovered_model(self, launch_args)
        if uses_xavier_collective:
            model_ref = self._model_uid_to_model[rep_model_uid]
            await model_ref.start_transfer_for_vllm([])
            rank = xavier_config.get("rank")
            await supervisor_ref.call_collective_manager(
                origin_uid, "register_rank", rank, subpool_address, update=True
            )
        # Mark the recreated replica ready, mirroring the normal launch path
        # (supervisor calls wait_for_load after launch). Without this the worker
        # keeps model_state="loading" forever (set in launch_builtin_model), so
        # get_model raises ModelNotReadyError and the recreated replica is a
        # permanent "loading" zombie -- the original 33% symptom. launch_builtin_model
        # already awaited model_ref.load(), so wait_for_load is near-instant here.
        await self.wait_for_load(rep_model_uid)
        if cache_config.get("shared_prefix"):
            await self._notify_capabilities(supervisor_ref, rep_model_uid)
        if (
            (
                uses_xavier_collective
                and xavier_config.get("role") in ("prefill", "decode")
            )
            or launch_args.get("_nixl_config")
            or is_cache_pd
        ):
            model_ref = self._model_uid_to_model[rep_model_uid]
            model_engine = launch_args.get("model_engine")
            # Mixed routers need the source engine to release TRT-LLM requests.
            if (
                cache_config.get("heterogeneous")
                and cache_role == "prefill"
                and model_engine
            ):
                try:
                    await supervisor_ref.register_pd_replica(
                        origin_uid, rep_model_uid, model_ref, model_engine=model_engine
                    )
                    return
                except TypeError as exc:
                    # Workers upgrade before the supervisor.
                    if "unexpected keyword argument 'model_engine'" not in str(exc):
                        raise
            await supervisor_ref.register_pd_replica(
                origin_uid, rep_model_uid, model_ref
            )
