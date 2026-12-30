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
import inspect
import logging
import os
import platform
import random
import re
import string
import sys
import uuid
import weakref
from enum import Enum
from typing import Any, Callable, Dict, Generator, List, Optional, Set, Tuple, Union

import orjson
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from .._compat import BaseModel
from ..cache_isolation import redact_cache_salt
from ..constants import (
    XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
    XINFERENCE_LOG_ARG_MAX_LENGTH,
)
from .exceptions import RequestIdConflictError
from .rpc_context import (
    _reset_rpc_metadata,
    get_current_rpc_metadata,
    pop_rpc_metadata,
    wrap_async_iterator,
)

logger = logging.getLogger(__name__)


class _ExecutionHandleConflictError(RuntimeError):
    """Internal-only execution-handle conflict; never a public request-id 409."""


class AbortRequestMessage(Enum):
    NOT_FOUND = 1
    DONE = 2
    NO_OP = 3


def truncate_log_arg(arg) -> str:
    s = str(redact_cache_salt(arg))
    if len(s) > XINFERENCE_LOG_ARG_MAX_LENGTH:
        s = s[0:XINFERENCE_LOG_ARG_MAX_LENGTH] + "..."
    return s


def normalize_n_worker(value: Any) -> int:
    """Normalize the distributed worker count from RPC/JSON launch arguments."""
    if value is None:
        return 1
    if isinstance(value, (bool, float)):
        raise ValueError("n_worker must be a positive integer.")
    try:
        n_worker = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("n_worker must be a positive integer.") from None
    if n_worker < 1:
        raise ValueError("n_worker must be a positive integer.")
    return n_worker


def is_cpu_only_model(model_type: Optional[str], model_name: str) -> bool:
    return (model_type or "").lower() == "image" and model_name == "OCRia-nano-1"


def validate_cpu_only_placement(
    model_name: str,
    n_gpu: Optional[Union[int, str]],
    gpu_idx: Optional[Union[int, List[int]]],
    device: Optional[str] = None,
) -> None:
    if (
        (n_gpu not in (None, "auto") and (type(n_gpu) is not int or n_gpu != 0))
        or gpu_idx not in (None, [])
        or device not in (None, "cpu")
    ):
        raise ValueError(f"{model_name} is CPU-only and cannot use GPU placement")


def get_path_size(path: str, follow_file_symlinks: bool = False) -> int:
    """Return disk space allocated to files under *path*.

    Directory symlinks are never traversed. File symlinks may be followed for
    model caches, whose payload files commonly link to Hub-managed blobs.
    """

    if not path:
        return 0
    if os.path.islink(path):
        if os.path.isdir(path) or (follow_file_symlinks and os.path.isfile(path)):
            path = os.path.realpath(path)
        else:
            return 0

    seen_inodes: Set[Tuple[int, int]] = set()

    def get_file_size(file_path: str) -> int:
        if os.path.islink(file_path) and not follow_file_symlinks:
            return 0
        try:
            file_stat = os.stat(file_path)
        except OSError:
            return 0

        inode = (file_stat.st_dev, file_stat.st_ino)
        if inode in seen_inodes:
            return 0
        seen_inodes.add(inode)

        blocks = getattr(file_stat, "st_blocks", 0)
        return blocks * 512 if blocks else file_stat.st_size

    if os.path.isfile(path):
        return get_file_size(path)

    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [
            name for name in dirs if not os.path.islink(os.path.join(root, name))
        ]
        for name in files:
            total += get_file_size(os.path.join(root, name))
    return total


def log_async(
    logger,
    level=logging.DEBUG,
    ignore_kwargs: Optional[List[str]] = None,
    log_exception=True,
    wrap_result: bool = True,
    own_result: bool = False,
    is_expected_exception: Optional[Callable[..., bool]] = None,
):
    # ``is_expected_exception(exc, *args, **kwargs)`` is called with the
    # exception and the arguments of the decorated call. Exceptions it
    # accepts are logged at ``level`` without a traceback because the caller
    # treats them as a normal outcome, such as a lookup miss that the REST
    # layer maps to a 404. The exception itself is re-raised unchanged so it
    # crosses RPC as-is. Other exceptions keep the ``log_exception``
    # behaviour.
    import time
    from functools import wraps
    from inspect import signature

    def decorator(func):
        func_name = func.__name__
        sig = signature(func)

        @wraps(func)
        async def wrapped(*args, **kwargs):
            operation_request_id = kwargs.get("request_id")
            if not operation_request_id:
                try:
                    bound_args = sig.bind_partial(*args, **kwargs)
                    operation_request_id = bound_args.arguments.get("request_id", "")
                except TypeError:
                    operation_request_id = ""

            metadata, context_token = pop_rpc_metadata(kwargs, operation_request_id)
            correlation_id = metadata.correlation_id if metadata else None
            request_id = correlation_id or operation_request_id
            if not request_id:
                request_id = uuid.uuid1()
                if func_name == "text_to_image":
                    kwargs["request_id"] = request_id

            # Keep untrusted IDs from injecting control characters into text logs.
            request_id_text = "".join(
                char if ord(char) >= 32 and ord(char) != 127 else "?"
                for char in str(request_id)[:256]
            )
            request_prefix = f"[request {request_id_text}]"
            positional_param_names = [
                name
                for name, param in sig.parameters.items()
                if param.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            formatted_args = ",".join(
                truncate_log_arg(arg)
                for idx, arg in enumerate(args)
                if idx >= len(positional_param_names)
                or positional_param_names[idx]
                not in ("execution_handle", "inference_execution_handle")
            )
            formatted_kwargs = ",".join(
                [
                    "%s=%s" % (key, truncate_log_arg(value))
                    for key, value in kwargs.items()
                    if (ignore_kwargs is None or key not in ignore_kwargs)
                    and key
                    not in (
                        "execution_handle",
                        "inference_execution_handle",
                    )
                ]
            )
            fields = {
                "request_id": request_id_text,
                "correlation_id": correlation_id or "",
                "operation_request_id": (
                    metadata.operation_request_id
                    if metadata and metadata.operation_request_id
                    else str(operation_request_id) if operation_request_id else ""
                ),
                "actor_call_id": metadata.actor_call_id if metadata else "",
                "parent_call_id": metadata.parent_call_id if metadata else "",
                "operation": func_name,
            }
            logger.log(
                level,
                f"{request_prefix} Enter {func_name}, args: {formatted_args}, kwargs: {formatted_kwargs}",
                extra={"xinference_fields": {**fields, "phase": "enter"}},
            )
            start_time = time.perf_counter()
            try:
                ret = await func(*args, **kwargs)
                if wrap_result:
                    wrapped_ret = wrap_async_iterator(
                        ret, get_current_rpc_metadata(), owned=own_result
                    )
                    if own_result and wrapped_ret is not ret:
                        await wrapped_ret.__anext__()
                    ret = wrapped_ret
                elapsed = time.perf_counter() - start_time
                logger.log(
                    level,
                    f"{request_prefix} Leave {func_name}, elapsed time: {int(elapsed)} s",
                    extra={
                        "xinference_fields": {
                            **fields,
                            "phase": "leave",
                            "elapsed_ms": round(elapsed * 1000, 3),
                        }
                    },
                )
                return ret
            except Exception as e:
                elapsed = time.perf_counter() - start_time
                message = (
                    f"{request_prefix} Leave {func_name}, error: {e}, "
                    f"elapsed time: {int(elapsed)} s"
                )
                error_fields = {
                    **fields,
                    "phase": "error",
                    "elapsed_ms": round(elapsed * 1000, 3),
                    "error_type": type(e).__name__,
                }
                if log_exception and not (
                    is_expected_exception and is_expected_exception(e, *args, **kwargs)
                ):
                    logger.error(
                        message,
                        exc_info=True,
                        extra={"xinference_fields": error_fields},
                    )
                else:
                    logger.log(
                        level,
                        message,
                        extra={"xinference_fields": error_fields},
                    )
                raise
            finally:
                _reset_rpc_metadata(context_token)

        return wrapped

    return decorator


def log_sync(logger, level=logging.DEBUG, log_exception=True):
    import time
    from functools import wraps
    from inspect import signature

    def decorator(func):
        sig = signature(func)

        @wraps(func)
        def wrapped(*args, **kwargs):
            operation_request_id = kwargs.get("request_id")
            if not operation_request_id:
                try:
                    bound_args = sig.bind_partial(*args, **kwargs)
                    operation_request_id = bound_args.arguments.get("request_id", "")
                except TypeError:
                    operation_request_id = ""
            metadata, context_token = pop_rpc_metadata(kwargs, operation_request_id)
            correlation_id = metadata.correlation_id if metadata else None
            display_id = correlation_id or operation_request_id
            request_id_text = None
            if display_id:
                # Keep untrusted IDs from injecting control characters into text logs.
                request_id_text = "".join(
                    char if ord(char) >= 32 and ord(char) != 127 else "?"
                    for char in str(display_id)[:256]
                )
            request_prefix = f"[request {request_id_text}] " if request_id_text else ""
            formatted_args = ",".join(map(truncate_log_arg, args))
            formatted_kwargs = ",".join(
                [
                    "%s=%s" % (key, truncate_log_arg(value))
                    for key, value in kwargs.items()
                ]
            )
            fields = {
                "correlation_id": correlation_id or "",
                "operation_request_id": (
                    metadata.operation_request_id
                    if metadata and metadata.operation_request_id
                    else str(operation_request_id) if operation_request_id else ""
                ),
                "actor_call_id": metadata.actor_call_id if metadata else "",
                "parent_call_id": metadata.parent_call_id if metadata else "",
                "operation": func.__name__,
            }
            if request_id_text:
                fields["request_id"] = request_id_text
            logger.log(
                level,
                f"{request_prefix}Enter {func.__name__}, args: {formatted_args}, kwargs: {formatted_kwargs}",
                extra={"xinference_fields": {**fields, "phase": "enter"}},
            )
            start = time.perf_counter()
            try:
                ret = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                logger.log(
                    level,
                    f"{request_prefix}Leave {func.__name__}, elapsed time: {int(elapsed)} s",
                    extra={
                        "xinference_fields": {
                            **fields,
                            "phase": "leave",
                            "elapsed_ms": round(elapsed * 1000, 3),
                        }
                    },
                )
                return ret
            except Exception as e:
                elapsed = time.perf_counter() - start
                message = (
                    f"{request_prefix}Leave {func.__name__}, error: {e}, "
                    f"elapsed time: {int(elapsed)} s"
                )
                error_fields = {
                    **fields,
                    "phase": "error",
                    "elapsed_ms": round(elapsed * 1000, 3),
                    "error_type": type(e).__name__,
                }
                if log_exception:
                    logger.error(
                        message,
                        exc_info=True,
                        extra={"xinference_fields": error_fields},
                    )
                else:
                    logger.log(
                        level,
                        message,
                        extra={"xinference_fields": error_fields},
                    )
                raise
            finally:
                _reset_rpc_metadata(context_token)

        return wrapped

    return decorator


def prefill_routing_enabled(model_engine: Optional[str], policy: Any) -> bool:
    # CLI launch arguments can still contain a JSON-encoded boolean.
    return (model_engine or "").lower() in {
        "vllm",
        "sglang",
        "trt-llm",
        "mlx",
    } and not (
        policy is False or (isinstance(policy, str) and policy.strip() == "false")
    )


# Replica suffix must not collide with bare model names that end in
# "-<digits>" (llama-2, phi-2, gpt-2, ...). See #5198.
_REPLICA_MODEL_UID_SEP = "-rep"
_REPLICA_MODEL_UID_RE = re.compile(
    rf"^(?P<uid>.+){_REPLICA_MODEL_UID_SEP}(?P<rep>\d+)$"
)


def iter_replica_model_uid(model_uid: str, replica: int) -> Generator[str, None, None]:
    """
    Generates all the replica model uids.
    """
    replica = int(replica)
    for rep_id in range(replica):
        yield build_replica_model_uid(model_uid, rep_id)


def build_replica_model_uid(model_uid: str, rep_id: int) -> str:
    """
    Build a replica model uid.

    Uses a reserved ``-rep{n}`` suffix so bare model names that themselves
    end in ``-<digits>`` (e.g. ``llama-2``) are not ambiguous with a replica
    index.
    """
    return f"{model_uid}{_REPLICA_MODEL_UID_SEP}{int(rep_id)}"


def parse_replica_model_uid(replica_model_uid: str) -> Tuple[str, int]:
    """
    Parse replica model uid to model uid and rep id.

    Returns ``(model_uid, -1)`` when the input has no replica suffix.
    """
    match = _REPLICA_MODEL_UID_RE.match(replica_model_uid)
    if match:
        return match.group("uid"), int(match.group("rep"))
    # No reserved suffix: treat as bare model uid. Do NOT fall back to the
    # legacy "-{n}" split here — that mis-parses real model names like
    # "llama-2" as ("llama", 2). UIDs built by the old builder therefore no
    # longer parse as replicas; migration paths that may still see them
    # (e.g. worker recovery files written by an older version) must handle
    # the legacy format explicitly via parse_legacy_replica_model_uid.
    return replica_model_uid, -1


_LEGACY_REPLICA_MODEL_UID_RE = re.compile(r"^(?P<uid>.+)-(?P<rep>\d+)$")


def parse_legacy_replica_model_uid(
    replica_model_uid: str,
) -> Optional[Tuple[str, int]]:
    """
    Parse the legacy ``{model_uid}-{n}`` replica format used before the
    reserved ``-rep{n}`` suffix was introduced.

    Only intended for migration paths (e.g. worker recovery files written
    by an older version). The legacy format is ambiguous by design — a bare
    model name like ``llama-2`` also matches — so callers must verify that
    the returned base uid actually refers to a known model before trusting
    the result. Returns ``None`` when the input does not match the legacy
    pattern.
    """
    match = _LEGACY_REPLICA_MODEL_UID_RE.match(replica_model_uid)
    if match:
        return match.group("uid"), int(match.group("rep"))
    return None


def is_valid_model_uid(model_uid: str) -> bool:
    model_uid = model_uid.strip()
    if not model_uid or len(model_uid) > 100:
        return False
    # UIDs are used as URL path segments.
    if model_uid in (".", ".."):
        return False
    # Forbid user-supplied uids that look like a replica suffix so they
    # cannot collide with build_replica_model_uid output.
    if _REPLICA_MODEL_UID_RE.match(model_uid):
        return False
    return True


def gen_random_string(length: int) -> str:
    return "".join(random.sample(string.ascii_letters + string.digits, length))


def json_dumps(o):
    def _default(obj):
        if isinstance(obj, BaseModel):
            return obj.dict()
        raise TypeError

    return orjson.dumps(o, default=_default)


def purge_dir(d):
    if not os.path.exists(d) or not os.path.isdir(d):
        return
    for name in os.listdir(d):
        subdir = os.path.join(d, name)
        try:
            if (os.path.islink(subdir) and not os.path.exists(subdir)) or (
                len(os.listdir(subdir)) == 0
            ):
                logger.info("Remove empty directory: %s", subdir)
                os.rmdir(subdir)
        except Exception:
            pass


def parse_model_version(model_version: str, model_type: str) -> Tuple:
    if model_type == "decision":
        from ..model.decision.core import get_decision_spec_by_version

        spec = get_decision_spec_by_version(model_version)
        result = (spec.model_name, spec.model_format, spec.quantization)
        if spec.custom_registration or spec.model_hub != "huggingface":
            return (*result, spec.model_hub)
        return result

    results: List[str] = model_version.split("--")
    if model_type == "LLM":
        if len(results) != 4:
            raise ValueError(
                f"LLM model_version parses failed! model_version: {model_version}"
            )
        model_name = results[0]
        size = results[1]
        if not size.endswith("B"):
            raise ValueError(f"Cannot parse model_size_in_billions: {size}")
        size = size.rstrip("B")
        size_in_billions: Union[int, str] = size if "_" in size else int(size)
        model_format = results[2]
        quantization = results[3]
        return model_name, size_in_billions, model_format, quantization
    elif model_type == "embedding":
        assert len(results) > 0, "Embedding model_version parses failed!"
        return (results[0],)
    elif model_type == "rerank":
        assert len(results) > 0, "Rerank model_version parses failed!"
        return (results[0],)
    elif model_type == "image":
        if len(results) >= 3:
            from ..model.image import BUILTIN_IMAGE_MODELS
            from ..model.image.utils import OCRIA_MODEL_NAMES, get_model_version

            if results[0] in OCRIA_MODEL_NAMES:
                if any(
                    get_model_version(spec, None) == model_version
                    for spec in BUILTIN_IMAGE_MODELS.get(results[0], [])
                ):
                    return tuple(results)
                raise ValueError(f"Invalid OCRia model version: {model_version}")
        assert 2 >= len(results) >= 1, "Image model_version parses failed!"
        return tuple(results)
    elif model_type == "world":
        assert len(results) > 0, "World model_version parses failed!"
        return (results[0],)
    elif model_type == "3d":
        if len(results) != 2 or results[1] not in ("huggingface", "modelscope"):
            raise ValueError(f"Invalid 3D model version: {model_version}")
        return tuple(results)
    else:
        raise ValueError(f"Not supported model_type: {model_type}")


def merge_virtual_env_packages(
    base_packages: List[str], extra_packages: Optional[List[str]]
) -> List[str]:
    """
    Merge default virtualenv packages with user provided ones. Packages with the
    same name and engine condition are deduplicated. Requirements for different
    engines coexist when both are conditional, while a marked model requirement
    replaces an unmarked default. A user-supplied package still overrides every
    base variant with that name.
    """

    def get_key(package: str) -> str:
        pkg_name = package.split(";", 1)[0].strip()
        if pkg_name.startswith("#system_") and pkg_name.endswith("#"):
            return canonicalize_name(pkg_name[len("#system_") : -1])
        if pkg_name.startswith("#"):
            return pkg_name
        try:
            return canonicalize_name(Requirement(package).name)
        except Exception:
            # fallback: strip version/url markers best effort
            for sep in ["@", "==", ">=", "<=", "~=", "!=", "[", " "]:
                if sep in pkg_name:
                    pkg_name = pkg_name.split(sep, 1)[0].strip()
                    break
            # Only project names can be canonicalized; opaque references stay distinct.
            if re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", pkg_name):
                return canonicalize_name(pkg_name)
            return pkg_name.lower()

    def get_engine_condition(package: str) -> Optional[str]:
        _, separator, marker = package.partition(";")
        if not separator:
            return None
        normalized_marker = marker.strip().lower()
        if "#engine#" in normalized_marker or "#model_engine#" in normalized_marker:
            return normalized_marker
        return None

    base_merged: List[Optional[str]] = []
    index_map: Dict[str, int] = {}
    engine_keys: Dict[str, Set[str]] = {}
    for pkg in base_packages:
        canonical_key = get_key(pkg)
        pkg_name, separator, marker = pkg.partition(";")
        normalized_marker = marker.strip().lower()
        engine_condition = get_engine_condition(pkg)
        is_conditional_system_package = separator and pkg_name.strip().startswith(
            "#system_"
        )

        if is_conditional_system_package:
            key = f"{canonical_key}; {normalized_marker}"
        elif engine_condition:
            key = f"{canonical_key}; {engine_condition}"
            if canonical_key in index_map:
                index = index_map.pop(canonical_key)
                base_merged[index] = pkg
                index_map[key] = index
                engine_keys.setdefault(canonical_key, set()).add(key)
                continue
            engine_keys.setdefault(canonical_key, set()).add(key)
        else:
            conditional_keys = engine_keys.pop(canonical_key, set())
            if conditional_keys:
                indexes = sorted(index_map.pop(key) for key in conditional_keys)
                index_map[canonical_key] = indexes[0]
                base_merged[indexes[0]] = pkg
                for index in indexes[1:]:
                    base_merged[index] = None
                continue
            key = canonical_key

        if key in index_map:
            base_merged[index_map[key]] = pkg
        else:
            index_map[key] = len(base_merged)
            base_merged.append(pkg)

    merged = [pkg for pkg in base_merged if pkg is not None]

    if extra_packages:
        for pkg in extra_packages:
            key = get_key(pkg)
            matching_indexes = [
                index
                for index, base_pkg in enumerate(merged)
                if get_key(base_pkg) == key
            ]
            if matching_indexes:
                merged[matching_indexes[0]] = pkg
                for index in reversed(matching_indexes[1:]):
                    merged.pop(index)
            else:
                merged.append(pkg)

    return merged


def normalize_sglang_kernel_packages(
    packages: List[str],
) -> Tuple[List[str], bool]:
    """Drop the legacy kernel distribution when a recipe selects its successor.

    SGLang 0.5.11 renamed the ``sgl-kernel`` distribution to
    ``sglang-kernel`` while keeping the same ``sgl_kernel`` import package.
    Installing both distributions into one cached virtualenv leaves two owners
    for the same files.  Model recipes that explicitly select the new
    distribution therefore supersede the legacy engine default.

    Returns the normalized package list and whether the modern kernel was
    selected.  Callers use the latter to migrate cached environments and force
    dependency reconciliation for the renamed distribution.
    """

    def _requirement_name(package: str) -> Optional[str]:
        head = package.split(";", 1)[0].strip()
        try:
            return canonicalize_name(Requirement(head).name)
        except Exception:
            # Bare wheel URLs are not valid ``Requirement`` instances.  The
            # legacy CUDA 13 engine dependency uses exactly this form.
            lowered = head.lower()
            if re.search(r"(?:^|/)sgl[_-]kernel-", lowered):
                return "sgl-kernel"
            return None

    package_names = [_requirement_name(package) for package in packages]
    modern_kernel_selected = "sglang-kernel" in package_names
    if not modern_kernel_selected:
        return packages, False

    normalized = [
        package
        for package, package_name in zip(packages, package_names)
        if package_name != "sgl-kernel"
    ]
    return normalized, True


def build_subpool_envs_for_python(
    envs: Dict[str, str], python_executable: str
) -> Dict[str, str]:
    """Prevent an inherited interpreter environment from overriding the target.

    Xoscar merges these overrides with its parent environment, so removal is
    insufficient: explicitly empty Python/activation variables instead.
    """
    result = dict(envs)
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
    ):
        result[name] = ""
    # Both the environment probe (-c) and Xoscar (-m) otherwise prepend
    # the Worker's current directory even with an empty PYTHONPATH. A
    # source checkout there can shadow the selected environment's wheel.
    result["PYTHONSAFEPATH"] = "1"
    result["PATH"] = os.pathsep.join(
        [
            os.path.dirname(python_executable),
            result.get("PATH") or os.environ.get("PATH", "") or "",
        ]
    )
    return result


def build_subpool_envs_for_virtual_env(
    envs: Optional[Dict[str, str]],
    enable_virtual_env: Optional[bool],
    virtual_env_manager: Any,
    model_engine: Optional[str] = None,
) -> Dict[str, str]:
    subpool_envs = {} if envs is None else envs.copy()
    if bool(enable_virtual_env) and virtual_env_manager is not None:
        from .virtual_env_manager import resolve_virtualenv_python_path

        venv_python = resolve_virtualenv_python_path(virtual_env_manager)
        if not venv_python:
            return subpool_envs
        venv_bin = os.path.dirname(venv_python)
        venv_path = os.path.dirname(venv_bin)
        current_path = subpool_envs.get("PATH") or os.environ.get("PATH", "")
        subpool_envs["PATH"] = os.pathsep.join([venv_bin, current_path or ""])
        subpool_envs["VIRTUAL_ENV"] = venv_path
        subpool_envs.setdefault(
            "FLASHINFER_NINJA_PATH", os.path.join(venv_bin, "ninja")
        )
        if sys.platform == "linux" and (model_engine or "").lower() in (
            "sglang",
            "vllm",
        ):
            import sysconfig

            # PyTorch CUDA wheels load NVIDIA runtime libraries from Python
            # packages.  The actor subprocess is exec'd directly instead of
            # through virtualenv activation, so make both the child and
            # inherited parent locations visible to the dynamic linker.  CUDA
            # 13 packages use either the legacy per-library layout or the
            # consolidated nvidia/cu13/lib layout, depending on the wheel.
            child_site_packages = virtual_env_manager.get_lib_path()
            parent_site_packages = sysconfig.get_path("purelib")
            nvidia_lib_paths = []
            for site_packages in (child_site_packages, parent_site_packages):
                for directory in ("cusparselt", "cudnn", "cu13"):
                    path = os.path.join(site_packages, "nvidia", directory, "lib")
                    if path not in nvidia_lib_paths:
                        nvidia_lib_paths.append(path)
            current_ld_library_path = subpool_envs.get(
                "LD_LIBRARY_PATH"
            ) or os.environ.get("LD_LIBRARY_PATH", "")
            if current_ld_library_path:
                nvidia_lib_paths.append(current_ld_library_path)
            subpool_envs["LD_LIBRARY_PATH"] = os.pathsep.join(nvidia_lib_paths)
    return subpool_envs


def apply_engine_virtualenv_settings(
    settings: Any,
    model_engine: Optional[str],
) -> None:
    """
    Apply engine-specific virtualenv settings (extra indexes, strategies).
    """
    if not model_engine:
        return
    from .virtual_env_manager import (
        get_engine_virtualenv_extra_index_urls,
        get_engine_virtualenv_index_strategy,
    )

    engine_extra_index_urls = get_engine_virtualenv_extra_index_urls(model_engine)
    engine_index_strategy = get_engine_virtualenv_index_strategy(model_engine)
    if settings.extra_index_url is None and engine_extra_index_urls:
        settings.extra_index_url = engine_extra_index_urls
    if settings.index_strategy is None and engine_index_strategy:
        settings.index_strategy = engine_index_strategy


def filter_virtualenv_packages_by_markers(
    packages: List[str],
    model_engine: Optional[str],
    cuda_version: Optional[str],
    target_sys_platform: Optional[str] = None,
) -> List[str]:
    """
    Filter virtualenv packages using custom markers and system placeholders.

    This keeps #system_*# entries intact while evaluating engine/cuda/platform
    markers for other packages.
    """
    if not packages:
        return []
    effective_sys_platform = target_sys_platform or sys.platform
    system_markers = {
        "#system_torch#",
        "#system_torchaudio#",
        "#system_torchvision#",
        "#system_torchcodec#",
        "#system_numpy#",
        "#system_pandas#",
    }

    def _marker_allows(marker: str) -> bool:
        marker = marker.strip().lower()
        if "#engine#" in marker or "#model_engine#" in marker:
            if not model_engine:
                return False
            engine_value = model_engine.lower()
            if (
                f'#engine# == "{engine_value}"' not in marker
                and f'#model_engine# == "{engine_value}"' not in marker
                and f"#model_engine# == '{engine_value}'" not in marker
            ):
                return False

        if op_versions := re.findall(
            r"\bcuda_version\b\s*([<>=!~]+)\s*['\"]([^'\"]+)['\"]", marker
        ):
            if not cuda_version:
                return False
            if not all(
                check_marker(op_version, "cuda_version", cuda_version)
                for op_version in op_versions
            ):
                return False
        for operator, expected in re.findall(
            r"\bsys_platform\b\s*(==|!=)\s*['\"]([^'\"]+)['\"]", marker
        ):
            if operator == "==" and effective_sys_platform != expected:
                return False
            if operator == "!=" and effective_sys_platform == expected:
                return False
        if (
            'platform_machine == "x86_64"' in marker
            and platform.machine().lower() != "x86_64"
        ):
            return False
        if (
            'platform_machine == "aarch64"' in marker
            and platform.machine().lower() != "aarch64"
        ):
            return False
        return True

    def _has_custom_marker(marker: str) -> bool:
        marker = marker.lower()
        return (
            "#engine#" in marker
            or "#model_engine#" in marker
            or "cuda_version" in marker
        )

    resolved_packages: List[str] = []
    for pkg in packages:
        if ";" in pkg:
            req, marker = pkg.split(";", 1)
            req = req.strip()
            marker = marker.strip()
            if req in system_markers:
                if _has_custom_marker(marker):
                    if _marker_allows(marker):
                        resolved_packages.append(req)
                    continue
                resolved_packages.append(pkg)
                continue
            if _has_custom_marker(marker):
                if _marker_allows(marker):
                    resolved_packages.append(req)
                continue
        resolved_packages.append(pkg)
    return resolved_packages


def rewrite_direct_url_packages_for_index(packages: List[str]) -> List[str]:
    """
    Rewrite direct wheel-URL requirements to ``name==version`` specs.

    When a private index is explicitly configured (e.g. an offline mirror
    inherited from pip.conf via ``inherit_pip_config``), direct wheel URLs
    would bypass the index and hit the public internet, which fails in
    air-gapped deployments. The private index carries these wheels, so
    resolving them as ``name==version`` (keeping any local version segment
    such as ``+cu130``) is equivalent and stays fully offline.

    Non-wheel URLs (git+ sources, sdists) and unparsable entries are
    returned unchanged.
    """
    import posixpath
    from urllib.parse import unquote, urlparse

    rewritten: List[str] = []
    for pkg in packages:
        spec, sep, marker = pkg.partition(";")
        candidate = spec.strip()
        # Accept both "https://…/x.whl" and PEP 508 "name @ https://…/x.whl".
        if candidate.startswith(("http://", "https://")):
            url = candidate
        elif "@" in candidate:
            url = candidate.partition("@")[2].strip()
        else:
            rewritten.append(pkg)
            continue
        if not url.startswith(("http://", "https://")):
            rewritten.append(pkg)
            continue
        filename = unquote(posixpath.basename(urlparse(url).path))
        if not filename.endswith(".whl"):
            rewritten.append(pkg)
            continue
        # PEP 427: {name}-{version}(-{build})?-{python}-{abi}-{platform}.whl,
        # dashes inside name/version are escaped, so the first two fields
        # are exact.
        parts = filename[: -len(".whl")].split("-")
        if len(parts) < 5:
            rewritten.append(pkg)
            continue
        name, version = parts[0], parts[1]
        if not name or not version or not version[0].isdigit():
            rewritten.append(pkg)
            continue
        new_spec = f"{name}=={version}"
        rewritten.append(f"{new_spec} ; {marker.strip()}" if sep else new_spec)
    return rewritten


def find_direct_reference_packages(packages: List[str]) -> List[str]:
    """Return requirements that still bypass package indexes.

    Wheel URLs supported by :func:`rewrite_direct_url_packages_for_index`
    disappear before this helper is called. Remaining HTTP(S), VCS, ``file://``
    and PEP 508 direct references bypass the selected package index, so callers
    must preserve their provenance instead of reconstructing name/version pins.
    """

    direct_references: List[str] = []
    for pkg in packages:
        if _direct_reference_target(pkg) is not None:
            direct_references.append(pkg)
    return direct_references


def find_remote_direct_reference_packages(packages: List[str]) -> List[str]:
    """Return direct references that require a non-index external source."""

    remote_references: List[str] = []
    for pkg in packages:
        target = _direct_reference_target(pkg)
        if target is None:
            continue
        if _is_local_direct_reference(target):
            continue
        remote_references.append(pkg)
    return remote_references


def _is_local_direct_reference(target: str) -> bool:
    lowered = target.lower()
    if lowered.startswith(
        ("file://", "git+file://", "hg+file://", "svn+file://", "bzr+file://")
    ):
        return True
    # PEP 508 also accepts absolute and relative path references without a
    # file:// scheme. Remote direct references always carry a URL/VCS scheme.
    return "://" not in target and not lowered.startswith(
        ("git+", "hg+", "svn+", "bzr+")
    )


def _direct_reference_target(package: str) -> Optional[str]:
    """Extract the URL/VCS target from a PEP 508 or bare direct reference."""

    candidate = package.partition(";")[0].strip()
    try:
        requirement = Requirement(candidate)
    except Exception:
        requirement = None
    if requirement is not None and requirement.url:
        return requirement.url

    direct_prefixes = (
        "http://",
        "https://",
        "file://",
        "git+",
        "hg+",
        "svn+",
        "bzr+",
    )
    if candidate.lower().startswith(direct_prefixes):
        return candidate
    return None


def assign_replica_gpu(
    _replica_model_uid: str, replica: int, gpu_idx: Optional[Union[int, List[int]]]
) -> Optional[List[int]]:
    model_uid, rep_id = parse_replica_model_uid(_replica_model_uid)
    rep_id, replica = int(rep_id), int(replica)
    if isinstance(gpu_idx, int):
        gpu_idx = [gpu_idx]
    if isinstance(gpu_idx, list) and gpu_idx:
        if len(gpu_idx) % replica != 0:
            raise ValueError(
                "gpu_idx length must be a multiple of replica when specifying GPUs."
            )
        num_gpus = len(gpu_idx)
        gpus_per_replica = num_gpus // replica
        start = rep_id * gpus_per_replica
        end = start + gpus_per_replica
        return gpu_idx[start:end]
    return gpu_idx


def _check_execution_handle_conflict(
    actor: Any,
    request_id: Optional[str],
    execution_handle: Optional[str],
) -> None:
    """Raise when another live owner uses the same internal execution handle."""
    if not isinstance(execution_handle, str) or not execution_handle:
        return
    actor_dict = actor.__dict__
    for stream_request_id, stream in actor_dict.get("_request_streams", {}).items():
        if (
            stream_request_id != request_id
            and getattr(stream, "execution_handle", None) == execution_handle
            and not stream.done.is_set()
        ):
            raise _ExecutionHandleConflictError("internal execution handle collision")
    realtime_streams = actor_dict.get("_realtime_file_streams", ())
    if isinstance(realtime_streams, dict):
        realtime_streams = realtime_streams.values()
    for lease in realtime_streams:
        if (
            getattr(lease, "request_id", None) != request_id
            and getattr(lease, "execution_handle", None) == execution_handle
            and not lease.done.done()
        ):
            raise _ExecutionHandleConflictError("internal execution handle collision")
    bound = actor_dict.get("_execution_handles", {}).get(execution_handle)
    if bound is not None:
        bound_request_id, bound_task = bound
        if bound_request_id != request_id and not bound_task.done():
            logger.error("internal execution handle collision")
            raise _ExecutionHandleConflictError("internal execution handle collision")
    for pending_request in actor_dict.get("_kv_requests", {}).values():
        if (
            getattr(pending_request, "request_id", None) != request_id
            and getattr(pending_request, "execution_handle", None) == execution_handle
            and not getattr(pending_request, "cancelled", False)
        ):
            raise _ExecutionHandleConflictError("internal execution handle collision")
    for generation_leases in actor_dict.get("_kv_forwarded", {}).values():
        for forwarded_request in generation_leases.values():
            if (
                getattr(forwarded_request, "request_id", None) != request_id
                and getattr(forwarded_request, "execution_handle", None)
                == execution_handle
                and not getattr(forwarded_request, "cancelled", False)
            ):
                raise _ExecutionHandleConflictError(
                    "internal execution handle collision"
                )
    for stream_lease in actor_dict.get("_kv_stream_leases", {}).values():
        if (
            getattr(stream_lease, "request_id", None) != request_id
            and getattr(stream_lease, "execution_handle", None) == execution_handle
            and not getattr(stream_lease, "cancelled", False)
        ):
            raise _ExecutionHandleConflictError("internal execution handle collision")


class CancelMixin:
    _CANCEL_TASK_NAME = "abort_block"

    def __init__(self):
        self._running_tasks: weakref.WeakValueDictionary[  # type: ignore
            str, asyncio.Task
        ] = weakref.WeakValueDictionary()
        self._request_handles: dict[str, str] = {}
        self._execution_handles: dict[str, tuple[str, asyncio.Task]] = {}

    def _add_running_task(
        self, request_id: Optional[str], execution_handle: Optional[str] = None
    ) -> Optional[str]:
        """Add current asyncio task to the running task.
        :param request_id: The corresponding request id.
        """
        if request_id is None:
            return None
        running_task = self._running_tasks.get(request_id)
        if running_task is not None and not running_task.done():
            if running_task.get_name() == self._CANCEL_TASK_NAME:
                raise RequestIdConflictError(
                    f"The request has been aborted: {request_id}"
                )
            raise RequestIdConflictError(f"Duplicate request id: {request_id}")
        if execution_handle is None:
            import uuid

            execution_handle = uuid.uuid4().hex
        elif not isinstance(execution_handle, str) or not execution_handle:
            logger.error("invalid internal execution handle")
            raise ValueError("invalid internal execution handle")
        else:
            try:
                _check_execution_handle_conflict(self, request_id, execution_handle)
            except TypeError as exc:
                logger.error("invalid internal execution handle")
                raise ValueError("invalid internal execution handle") from exc
        self._invalidate_execution_handle(request_id)
        current_task = asyncio.current_task()
        assert current_task is not None
        self._running_tasks[request_id] = current_task
        self._request_handles[request_id] = execution_handle
        self._execution_handles[execution_handle] = (request_id, current_task)

        def _cleanup_callback(done_task: Any) -> None:
            self._cleanup_execution_handle(request_id, execution_handle, done_task)

        current_task.add_done_callback(_cleanup_callback)
        return execution_handle

    def _invalidate_execution_handle(
        self, request_id: Optional[str], execution_handle: Optional[str] = None
    ):
        if request_id is None:
            return
        current_handle = self._request_handles.get(request_id)
        if current_handle is None:
            return
        if execution_handle is not None and current_handle != execution_handle:
            return
        record = self._execution_handles.get(current_handle)
        if record is None or record[0] != request_id:
            return
        request = self.__dict__.get("_kv_requests", {}).get(request_id)
        if (
            request is not None
            and getattr(request, "target", Ellipsis) is None
            and getattr(request, "execution_handle", None) == current_handle
        ):
            request.execution_handle = None
        self._request_handles.pop(request_id, None)
        self._execution_handles.pop(current_handle, None)

    def _cleanup_execution_handle(
        self, request_id: str, execution_handle: str, task: asyncio.Task
    ):
        try:
            record = self._execution_handles.get(execution_handle)
        except TypeError:
            return False
        if record is not None and record[0] == request_id:
            if record[1] is not task:
                return
            self._execution_handles.pop(execution_handle, None)
        if self._request_handles.get(request_id) == execution_handle:
            self._request_handles.pop(request_id, None)

    def _is_execution_handle_valid(
        self, request_id: Optional[str], execution_handle: Optional[str]
    ) -> bool:
        if (
            request_id is None
            or not isinstance(execution_handle, str)
            or not execution_handle
        ):
            return False
        if self._request_handles.get(request_id) != execution_handle:
            return False
        record = self._execution_handles.get(execution_handle)
        if record is None:
            return False
        handle_request_id, task = record
        if handle_request_id != request_id:
            return False
        running_task = self._running_tasks.get(request_id)
        return running_task is task and not task.done()

    def _cancel_running_task(
        self,
        request_id: Optional[str],
        block_duration: float = XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
        execution_handle: Optional[str] = None,
    ):
        """Cancel the running asyncio task.
        :param request_id: The request id to cancel.
        :param block_duration: The duration seconds to ensure the request can't be executed.
        """
        if execution_handle is not None:
            return self._cancel_running_task_conditional(
                request_id, execution_handle, block_duration=block_duration
            )
        if request_id is None:
            return
        running_task = self._running_tasks.pop(request_id, None)
        self._invalidate_execution_handle(request_id)
        if running_task is not None:
            running_task.cancel()

        async def block_task():
            """This task is for blocking the request for a duration."""
            try:
                await asyncio.sleep(block_duration)
                logger.info("Abort block end for request: %s", request_id)
            except asyncio.CancelledError:
                logger.info("Abort block is cancelled for request: %s", request_id)

        if block_duration > 0:
            logger.info("Abort block start for request: %s", request_id)
            self._running_tasks[request_id] = asyncio.create_task(
                block_task(), name=self._CANCEL_TASK_NAME
            )

    def _cancel_running_task_conditional(
        self,
        request_id: Optional[str],
        execution_handle: Optional[str],
        block_duration: float = XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
    ) -> bool:
        if not self._is_execution_handle_valid(request_id, execution_handle):
            return False
        self._cancel_running_task(request_id, block_duration=block_duration)
        return True


def check_marker(
    op_version: Tuple[str, str], package_name: str, package_version: str
) -> bool:
    try:
        op, version = op_version
        marker_str = f'python_full_version {op} "{version}"'
        env = {"python_full_version": package_version}
        return Marker(marker_str).evaluate(env)
    except Exception as e:
        logger.warning(
            f"Failed to evaluate {package_name} version marker {op_version} against {package_version}: {e}"
        )
        return False


async def list_model_registrations_compat(
    peer: Any,
    model_type: str,
    detailed: bool = False,
    is_builtin: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """List registrations while supporting peers from before selector support."""
    if is_builtin is None:
        return await peer.list_model_registrations(model_type, detailed=detailed)
    try:
        return await peer.list_model_registrations(
            model_type, detailed=detailed, is_builtin=is_builtin
        )
    except TypeError as exc:
        # Retry only a legacy RPC signature rejection, not catalog errors.
        message = str(exc)
        if not (
            "list_model_registrations" in message
            and "unexpected keyword argument 'is_builtin'" in message
        ):
            raise
    # Older peers materialize all details; filter before merging or deduplication.
    rows = await peer.list_model_registrations(model_type, detailed=detailed)
    return [row for row in rows if row.get("is_builtin") is is_builtin]
