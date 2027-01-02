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
import functools
import importlib
import json
import logging
import math
import os
import random
import re
import stat
import sys
import threading
from abc import ABC, abstractmethod
from contextvars import ContextVar
from copy import deepcopy
from fnmatch import fnmatchcase
from json import JSONDecodeError
from numbers import Integral
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
    no_type_check,
)

import huggingface_hub
import numpy as np
import torch
from tqdm.auto import tqdm

from ..constants import (
    XINFERENCE_CACHE_DIR,
    XINFERENCE_DOWNLOAD_MAX_ATTEMPTS,
    XINFERENCE_ENABLE_VIRTUAL_ENV,
    XINFERENCE_ENV_MODEL_SRC,
    XINFERENCE_HUB_DETECT_TIMEOUT,
)
from ..device_utils import get_available_device, is_device_available
from ..utils import dependency_import_guard
from .core import CacheableModelSpec
from .oci_utils import SCHEME as OCI_SCHEME
from .oci_utils import resolve_oci_model

if TYPE_CHECKING:
    from .embedding.core import LlamaCppEmbeddingSpecV1
    from .llm.llm_family import LlamaCppLLMSpecV2

logger = logging.getLogger(__name__)
IS_NEW_HUGGINGFACE_HUB: bool = huggingface_hub.__version__ >= "0.23.0"
CACHE_SOURCE_MANIFEST = "__cache_source_paths.json"
_CACHE_SOURCE_MANIFEST_LOCK = threading.Lock()
_ENGINE_MARKER_RE = re.compile(
    r"#(?:engine|model_engine)#\s*==\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)


def _normalize_match_result(
    result: Any, default_error: str, default_type: str
) -> Tuple[bool, Optional[str], Optional[str], Optional[str]]:
    if result is True:
        return True, None, None, None
    if result is False or result is None:
        return False, default_error, default_type, None

    if isinstance(result, tuple) and len(result) >= 2:
        flag, reason = result[0], result[1]
        if isinstance(flag, bool):
            if flag:
                return True, None, None, None
            reason_str = str(reason) if reason is not None else default_error
            return False, reason_str, default_type, None

    if hasattr(result, "is_match"):
        is_match = bool(getattr(result, "is_match"))
        reason = getattr(result, "reason", None)
        err_type = getattr(result, "error_type", default_type)
        technical_details = getattr(result, "technical_details", None)
        return is_match, reason, err_type, technical_details

    if isinstance(result, str):
        return False, result, default_type, None

    return False, str(result), default_type, None


# Effective virtualenv flag for engine discovery and launch preflight. Entry
# points publish the request-level flag so match_json can honor an explicit
# enable_virtual_env=False even when the process-global default is true. When
# unset (e.g. direct match_json calls outside discovery) it is None and callers
# fall back to the global constant.
virtualenv_discovery_var: ContextVar[Optional[bool]] = ContextVar(
    "virtualenv_discovery_var", default=None
)


def virtual_env_allows_missing_engine() -> bool:
    """Whether virtualenv mode should tolerate a missing engine install.

    When virtualenv is enabled the engine and its runtime are installed on
    demand, so engine listing must not depend on the library (or a specific
    already-installed version) being present locally.

    Uses the effective request-level flag published by discovery or launch
    preflight (virtualenv_discovery_var) when available, so an explicit
    enable_virtual_env=False stays strict; otherwise falls back to the
    process-global default. Read lazily so the flag can be toggled at runtime.
    """
    scoped = virtualenv_discovery_var.get()
    if scoped is not None:
        return bool(scoped)
    try:
        from ..constants import XINFERENCE_ENABLE_VIRTUAL_ENV as flag
    except Exception:
        return False
    return bool(flag)


def neutralize_broken_torchcodec() -> None:
    """Make an unusable ``torchcodec`` install look absent to importers.

    ``sentence-transformers`` >= 5.4 imports ``torchcodec`` at module import
    time (``base/modality_types.py``) for optional audio/video decoding, and
    guards it with ``except (ImportError, OSError)`` so a *missing* torchcodec
    degrades gracefully (``AudioDecoder = None``). However, when torchcodec is
    *present but fails to load its shared libraries* — e.g. a copy leaked from
    the parent/system environment whose version does not match the venv's torch
    (torch 2.9.x needs torchcodec 0.9) — its import raises ``RuntimeError``,
    which escapes that guard and aborts loading of an otherwise text-only model
    (see #5208).

    We probe torchcodec first. If importing it raises anything other than the
    ``ImportError``/``OSError`` that sentence-transformers already tolerates, we
    poison ``sys.modules`` so the subsequent ``from torchcodec.decoders import
    ...`` raises ``ImportError`` and hits the graceful-degradation branch. A
    healthy torchcodec is left untouched; a genuinely absent one already works.
    """
    if "torchcodec" in sys.modules:
        # Already processed in this process (imported successfully, or poisoned
        # to None by a prior call); nothing to do. Returning here also avoids a
        # needless re-import + swallowed ModuleNotFoundError on later model loads.
        return
    try:
        importlib.import_module("torchcodec")
    except (ImportError, OSError):
        # sentence-transformers already handles these; leave as-is so its own
        # guard runs (and a real "not installed" state stays truthful).
        return
    except Exception as e:  # typically RuntimeError from libtorchcodec loading
        logger.warning(
            "torchcodec is installed but failed to load (%s: %s); disabling it "
            "so text-only models can still load. Audio/video features that rely "
            "on torchcodec will be unavailable. Install a torchcodec build that "
            "matches your torch version to enable them.",
            type(e).__name__,
            e,
        )
        # Poison torchcodec and any submodules so importers see ImportError.
        for name in [
            name
            for name in sys.modules
            if name == "torchcodec" or name.startswith("torchcodec.")
        ]:
            sys.modules[name] = None  # type: ignore[assignment]
        sys.modules.setdefault("torchcodec", None)  # type: ignore[arg-type]


def _extract_engine_markers_from_packages(packages: List[str]) -> Set[str]:
    engines: Set[str] = set()
    for pkg in packages:
        for match in _ENGINE_MARKER_RE.finditer(pkg):
            engines.add(match.group(1).lower())
    return engines


def _collect_virtualenv_engine_markers(family: Optional[Any]) -> Set[str]:
    """
    Collect engine markers referenced by a model family.

    This scans both the family-level virtualenv.packages and each spec-level
    virtualenv.packages, extracts marker-based engine names (e.g. #engine# == "vllm"),
    and returns the normalized, lowercase set.

    On non-macOS platforms, the MLX engine marker is dropped because MLX is
    only supported on macOS.
    """
    packages: List[str] = []
    if family is None:
        return set()

    virtualenv = getattr(family, "virtualenv", None)
    if virtualenv and getattr(virtualenv, "packages", None):
        packages.extend(virtualenv.packages)

    for spec in getattr(family, "model_specs", []) or []:
        spec_virtualenv = getattr(spec, "virtualenv", None)
        if spec_virtualenv and getattr(spec_virtualenv, "packages", None):
            packages.extend(spec_virtualenv.packages)

    engines = _extract_engine_markers_from_packages(packages)
    if sys.platform != "darwin":
        engines.discard("mlx")
    return engines


def _collect_virtualenv_installable_engines(family: Optional[Any]) -> Set[str]:
    """Include TRT's architecture support without modifying model settings."""
    from .llm.trt_llm.core import TRTLLMModel

    engines = _collect_virtualenv_engine_markers(family)
    if any(
        TRTLLMModel.match_json(family, spec, spec.quantization) is True
        for spec in getattr(family, "model_specs", []) or []
    ):
        engines.add("trt-llm")
    return engines


def _build_engine_params_from_specs(
    family: Any, specs: List[Any]
) -> List[Dict[str, Any]]:
    engine_param_list: List[Dict[str, Any]] = []
    for spec in specs:
        quantization = getattr(spec, "quantization", None) or "none"
        model_format = getattr(spec, "model_format", None)
        model_size_in_billions = getattr(spec, "model_size_in_billions", None)
        existing = next(
            (
                item
                for item in engine_param_list
                if item.get("model_name") == family.model_name
                and item.get("model_format") == model_format
                and item.get("model_size_in_billions") == model_size_in_billions
            ),
            None,
        )
        if existing:
            if quantization not in existing["quantizations"]:
                existing["quantizations"].append(quantization)
        else:
            new_item = {
                "model_name": family.model_name,
                "model_format": model_format,
                "model_size_in_billions": model_size_in_billions,
                "quantizations": [quantization],
            }
            if hasattr(spec, "multimodal_projectors"):
                new_item["multimodal_projectors"] = getattr(
                    spec, "multimodal_projectors"
                )
            engine_param_list.append(new_item)
    return engine_param_list


def _build_engine_params_from_specs_by_quantization(
    family: Any, specs: List[Any]
) -> List[Dict[str, Any]]:
    engine_param_list: List[Dict[str, Any]] = []
    for spec in specs:
        quantization = getattr(spec, "quantization", None) or "none"
        model_format = getattr(spec, "model_format", None)
        model_size_in_billions = getattr(spec, "model_size_in_billions", None)
        existing = next(
            (
                item
                for item in engine_param_list
                if item.get("model_name") == family.model_name
                and item.get("model_format") == model_format
                and item.get("model_size_in_billions") == model_size_in_billions
                and item.get("quantization") == quantization
            ),
            None,
        )
        if existing:
            continue

        new_item = {
            "model_name": family.model_name,
            "model_format": model_format,
            "model_size_in_billions": model_size_in_billions,
            "quantization": quantization,
        }
        if hasattr(spec, "multimodal_projectors"):
            new_item["multimodal_projectors"] = getattr(spec, "multimodal_projectors")
        engine_param_list.append(new_item)
    return engine_param_list


def _annotate_engine_capabilities(
    params: List[Dict[str, Any]],
    engine_classes: List[Type[Any]],
    family: Optional[Any] = None,
    specs: Optional[List[Any]] = None,
    class_field: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Publish adapter capabilities for rebuilt engine parameter lists.

    The virtualenv-aware discovery path rebuilds entries from specs rather than
    from the engine registry, so the model class is not attached to them the way
    ``_clean_engine_param`` finds it. One engine name maps to several classes —
    MLX has a text one and a vision one, and only the latter takes a drafter —
    so resolve which of them claims each entry and read the flag off that,
    matching what the registry-built path reports.

    ``match_json`` is what narrows it, the same call the non-forced branch makes;
    it never checks whether the library is installed, so it works on this path
    too. When nothing claims an entry — which is normal here, since the forced
    branch exists precisely for engines that cannot match yet — fall back to
    whether any class of the engine could, so an entry offered for on-demand
    install is not reported as unable to draft.
    """
    for param in params:
        matching_specs = [
            spec
            for spec in specs or []
            if getattr(spec, "model_format", None) == param.get("model_format")
            and getattr(spec, "model_size_in_billions", None)
            == param.get("model_size_in_billions")
            and (
                class_field != "rerank_class"
                or (getattr(spec, "quantization", None) or "none")
                == param.get("quantization")
            )
        ]
        claimed: List[Type[Any]] = []
        for spec in matching_specs:
            quantization = getattr(spec, "quantization", None) or "none"
            for cls in engine_classes:
                match_func = getattr(cls, "match_json", None)
                if not callable(match_func):
                    continue
                try:
                    is_match, _, _, _ = _normalize_match_result(
                        match_func(family, spec, quantization), "", "match"
                    )
                except Exception:
                    is_match = False
                if is_match and cls not in claimed:
                    claimed.append(cls)
        considered = claimed or engine_classes
        param["support_draft_model"] = any(
            bool(getattr(cls, "support_draft_model", False)) for cls in considered
        )
        if (
            class_field == "rerank_class"
            and claimed
            and _adapter_supports_replica_autoscaling(claimed[0])
        ):
            param["replica_autoscaling"] = True
    return params


def _force_virtualenv_engine_params(
    family: Optional[Any],
    supported_engines: Dict[str, List[Type[Any]]],
    engine_markers: Set[str],
    engine_params: Dict[str, Any],
    available_params: Dict[str, List[Dict[str, Any]]],
    enable_virtual_env: bool,
    param_builder: Optional[Callable[[Any, List[Any]], List[Dict[str, Any]]]] = None,
    class_field: Optional[str] = None,
) -> Dict[str, bool]:
    """
    Populate engine params for models with virtualenv markers.

    Behavior:
    - For virtualenv-enabled launches, use match_json to filter specs per engine.
      Only engines with matching specs are included - architecture compatibility
      is still enforced even with virtualenv.
      For architectures not known to SGLang, fall back to vLLM's match_json.
      Native SGLang compatibility restrictions remain authoritative.
    - For non-virtualenv launches, keep strict matching and only include engines
      with compatible specs.

    Returns a map of engine name -> matched (True/False) used by override logic.
    """
    match_status: Dict[str, bool] = {}
    if family is None or not engine_markers:
        return match_status
    param_builder = param_builder or _build_engine_params_from_specs
    specs = [
        spec
        for spec in getattr(family, "model_specs", []) or []
        if getattr(spec, "model_format", None) != "strata"
    ]
    for engine_name, engine_classes in supported_engines.items():
        if engine_name.lower() not in engine_markers:
            continue

        if enable_virtual_env:
            matched_specs: List[Any] = []
            for spec in specs:
                quantization = getattr(spec, "quantization", None) or "none"
                for cls in engine_classes:
                    match_func = getattr(cls, "match_json", None)
                    if not callable(match_func):
                        continue
                    try:
                        match_res = match_func(family, spec, quantization)
                    except Exception:
                        match_res = False
                    is_match, _, _, _ = _normalize_match_result(
                        match_res,
                        f"Engine {engine_name} is not compatible with current model or environment",
                        "model_compatibility",
                    )
                    if is_match:
                        matched_specs.append(spec)
                        break

            if not matched_specs and engine_name.lower() == "sglang":
                from .llm.sglang.core import (
                    SGLANG_SUPPORTED_CHAT_MODELS,
                    SGLANG_SUPPORTED_MODELS,
                    SGLANG_SUPPORTED_VISION_MODEL_LIST,
                )

                matches_architectures = getattr(
                    family, "matches_supported_architectures", None
                )
                if callable(matches_architectures) and matches_architectures(
                    SGLANG_SUPPORTED_MODELS
                    + SGLANG_SUPPORTED_CHAT_MODELS
                    + SGLANG_SUPPORTED_VISION_MODEL_LIST
                ):
                    engine_params.pop(engine_name, None)
                    available_params.pop(engine_name, None)
                    match_status[engine_name] = False
                    continue
                vllm_classes: Optional[List[Type[Any]]] = None
                for candidate_name, candidate_classes in supported_engines.items():
                    if candidate_name.lower() == "vllm":
                        vllm_classes = candidate_classes
                        break
                if vllm_classes:
                    for spec in specs:
                        quantization = getattr(spec, "quantization", None) or "none"
                        for cls in vllm_classes:
                            match_func = getattr(cls, "match_json", None)
                            if not callable(match_func):
                                continue
                            try:
                                match_res = match_func(family, spec, quantization)
                            except Exception:
                                match_res = False
                            is_match, _, _, _ = _normalize_match_result(
                                match_res,
                                "Engine vLLM is not compatible with current model or environment",
                                "model_compatibility",
                            )
                            if is_match:
                                matched_specs.append(spec)
                                break

            # Only include engine if specs matched - architecture compatibility is required
            # even with virtualenv enabled
            if not matched_specs:
                match_status[engine_name] = False
                continue

            selected_specs = matched_specs
            engine_param_list = _annotate_engine_capabilities(
                param_builder(family, selected_specs),
                engine_classes,
                family,
                selected_specs,
                class_field,
            )
            engine_params[engine_name] = engine_param_list
            available_params[engine_name] = engine_param_list
            match_status[engine_name] = True
            continue

        has_match = False
        matched_specs = []
        mismatch_reason: Optional[str] = None
        for spec in specs:
            quantization = getattr(spec, "quantization", None) or "none"
            for cls in engine_classes:
                match_func = getattr(cls, "match_json", None)
                if not callable(match_func):
                    continue
                try:
                    match_res = match_func(family, spec, quantization)
                except Exception:
                    match_res = False
                is_match, reason, _, _ = _normalize_match_result(
                    match_res,
                    f"Engine {engine_name} is not compatible with current model or environment",
                    "model_compatibility",
                )
                if is_match:
                    has_match = True
                    matched_specs.append(spec)
                    break
                if match_res is not False and match_res is not None:
                    mismatch_reason = reason or mismatch_reason
            if has_match:
                continue

        match_status[engine_name] = has_match
        if not has_match and mismatch_reason:
            # Keep explicit compatibility errors instead of a generic override.
            engine_params[engine_name] = mismatch_reason
            available_params.pop(engine_name, None)
            continue
        if engine_name in available_params and isinstance(
            engine_params.get(engine_name), list
        ):
            continue
        selected_specs = matched_specs or specs
        engine_param_list = _annotate_engine_capabilities(
            param_builder(family, selected_specs),
            engine_classes,
            family,
            selected_specs,
            class_field,
        )
        if engine_param_list:
            engine_params[engine_name] = engine_param_list
            available_params[engine_name] = engine_param_list
    return match_status


def _drop_unavailable_marker_engines(
    available_engines: Dict[str, Any],
    family: Optional[Any],
    supported_engines: Dict[str, List[Type[Any]]],
    engine_markers: Set[str],
) -> None:
    """Re-validate virtualenv-marker engines for the strict discovery path.

    The per-model engine registries (LLM_ENGINES / EMBEDDING_ENGINES /
    RERANK_ENGINES) are generated once at import time using the process-global
    virtualenv flag, so a marker engine (e.g. vLLM for Qwen3-VL) can be baked in
    as available even though it is only reachable via on-demand install. The
    strict entry point (enable_virtual_env=False) must not offer such engines,
    so re-run check_lib + match_json under the current (strict) discovery scope
    and drop any marker engine that no longer qualifies. Non-marker engines are
    left untouched — they were matched without any virtualenv exemption.
    """
    if family is None or not engine_markers:
        return
    specs = getattr(family, "model_specs", []) or []
    for engine_name in list(available_engines.keys()):
        if engine_name.lower() not in engine_markers:
            continue
        engine_classes = supported_engines.get(engine_name, [])
        qualifies = False
        for engine_class in engine_classes:
            lib_ok, _, _, _ = _normalize_match_result(
                engine_class.check_lib(),
                f"Engine {engine_name} library could not be loaded",
                "dependency_missing",
            )
            if not lib_ok:
                continue
            match_func = getattr(engine_class, "match_json", None)
            for spec in specs:
                quantization = getattr(spec, "quantization", None) or "none"
                match_res = (
                    match_func(family, spec, quantization)
                    if callable(match_func)
                    else False
                )
                is_match, _, _, _ = _normalize_match_result(
                    match_res,
                    f"Engine {engine_name} is not compatible",
                    "model_compatibility",
                )
                if is_match:
                    qualifies = True
                    break
            if qualifies:
                break
        if not qualifies:
            # Remove from the available set; the caller's _collect_supported_engines
            # pass then annotates it with the proper unavailable reason.
            available_engines.pop(engine_name, None)


def _apply_virtualenv_engine_overrides(
    engine_params: Dict[str, Any],
    supported_engines: Dict[str, List[Type[Any]]],
    engine_markers: Set[str],
    enable_virtual_env: bool,
    match_status: Optional[Dict[str, bool]] = None,
):
    """
    Mark engines that require virtualenv, or replace them with a reason string.

    If an engine is referenced by virtualenv markers but its library is not
    available in the current environment, this annotates the engine params
    with virtualenv_required/virtualenv_reason (when virtualenv is enabled),
    or replaces the engine entry with a string reason (when disabled).
    """
    if not engine_markers:
        return
    match_status = match_status or {}

    for engine_name, params in list(engine_params.items()):
        if not isinstance(params, list):
            if engine_name not in supported_engines:
                continue
            if engine_name.lower() not in engine_markers:
                continue
            # string reason but marker matched: keep as-is for now
            continue
        if engine_name not in supported_engines:
            continue
        if engine_name.lower() not in engine_markers:
            continue

        lib_ok = False
        lib_reason = None
        for engine_class in supported_engines[engine_name]:
            check_lib = getattr(engine_class, "check_lib", None)
            result = check_lib() if callable(check_lib) else True
            lib_ok, reason, _, _ = _normalize_match_result(
                result,
                f"Engine {engine_name} library could not be loaded",
                "dependency_missing",
            )
            if lib_ok:
                break
            lib_reason = lib_reason or reason

        require_virtualenv = not lib_ok or not match_status.get(engine_name, True)
        reason = f"Engine {engine_name} is unavailable in the current environment."
        if not lib_ok and lib_reason:
            reason = f"{reason} {lib_reason}"
        if enable_virtual_env and engine_name.lower() in engine_markers:
            if require_virtualenv:
                for param in engine_params[engine_name]:
                    param["virtualenv_required"] = True
                    param["virtualenv_reason"] = reason
            continue

        if require_virtualenv:
            engine_params[engine_name] = reason


def _apply_engine_host_checks(
    engine_params: Dict[str, Any],
    supported_engines: Dict[str, List[Type[Any]]],
) -> None:
    """Reject engines whose non-installable host requirements are unmet."""

    for engine_name, engine_classes in supported_engines.items():
        if engine_name not in engine_params:
            continue
        host_reason: Optional[str] = None
        host_available = False
        for engine_class in engine_classes:
            check_host = getattr(engine_class, "check_host", None)
            host_ok, reason, _, _ = _normalize_match_result(
                check_host() if callable(check_host) else True,
                f"Engine {engine_name} is incompatible with this host",
                "model_compatibility",
            )
            if host_ok:
                host_available = True
                break
            host_reason = reason or host_reason
        if not host_available:
            engine_params[engine_name] = host_reason or (
                f"Engine {engine_name} is incompatible with this host"
            )


def extend_classes_once(target: List[type], classes: List[type]) -> None:
    """Append each class to ``target`` only if it is not already present.

    The embedding, rerank and LLM ``_install()`` functions run on every call
    to ``register_builtin_model()``, including the runtime refresh path
    (``Worker.update_model_type``, called repeatedly as the model catalog is
    re-downloaded). Without this guard, each refresh re-appends the same
    built-in engine classes to the shared module-level ``SUPPORTED_ENGINES``
    lists, growing them without bound.
    """
    for cls in classes:
        if cls not in target:
            target.append(cls)


def prune_stale_derived_registries(
    live_model_names: "set[str]", *derived_dicts: Dict[str, Any]
) -> None:
    """Drop entries for models no longer present after an install refresh.

    ``install_models_with_merge`` clears and rebuilds its ``built_in_dict`` from
    scratch on every refresh, but the engine and description registries derived
    from it (``EMBEDDING_ENGINES``/``EMBEDDING_MODEL_DESCRIPTIONS`` and their
    rerank counterparts) are only ever added to, never pruned: a model dropped
    from a later catalog still advertises a launch config and description while
    ``match_*()`` can no longer find it in the primary table.
    """
    for d in derived_dicts:
        for stale_name in [name for name in d if name not in live_model_names]:
            del d[stale_name]


def family_identity_key(model_spec: Any) -> str:
    """Serialize a model-family spec for value-based dedup during registry loads.

    Excludes ``is_builtin``: every ``_install()`` marks freshly loaded families
    with ``family.is_builtin = True`` right after loading them, so on a repeated
    ``register_builtin_model()`` refresh the newly parsed candidate (default
    ``is_builtin``) would never compare equal to the already-loaded, already-marked
    entry it duplicates.
    """
    return model_spec.json(exclude={"is_builtin"})


def check_dependency_available(
    module_name: str, friendly_name: Optional[str] = None
) -> Union[bool, Tuple[bool, str]]:
    """Check whether a dependency can be imported, returning detailed errors."""
    try:
        importlib.import_module(module_name)
    except ImportError as exc:
        return False, f"Failed to import {friendly_name or module_name}: {exc}"
    except OSError as exc:
        return (
            False,
            f"Failed to load {friendly_name or module_name} native extension: {exc}",
        )
    except Exception as exc:
        return False, f"Error while importing {friendly_name or module_name}: {exc}"
    return True


@functools.lru_cache
def has_cuda_device() -> bool:
    # use pynvml rather than torch to avoid initializing CUDA on import
    device_count = 0
    try:
        from pynvml import nvmlDeviceGetCount, nvmlInit, nvmlShutdown

        nvmlInit()
        device_count = nvmlDeviceGetCount()
    except Exception:
        pass
    finally:
        try:
            nvmlShutdown()
        except Exception:
            pass
    return device_count > 0


def is_locale_chinese_simplified() -> bool:
    import locale

    try:
        lang, _ = locale.getdefaultlocale()
        return lang == "zh_CN"
    except Exception:
        return False


_auto_detected_hub: Optional[str] = None
_auto_detect_hub_lock = threading.Lock()


def _uses_environment_proxy(url: str) -> bool:
    import requests

    try:
        proxies = requests.utils.get_environ_proxies(url)
        return bool(requests.utils.select_proxy(url, proxies))
    except Exception:
        # Let the direct reachability probe handle malformed endpoints and
        # other unexpected environment configuration.
        return False


def _is_hub_endpoint_reachable(url: str, timeout: float) -> bool:
    import requests

    session = requests.Session()
    # Auto detection must test direct connectivity.  If the endpoint is only
    # reachable through an environment proxy applicable to its URL scheme,
    # selecting Hugging Face would route large model downloads through the
    # user's proxy and consume its traffic quota.  Disable only proxies here;
    # keep trust_env enabled for CA bundles and netrc credentials used by direct
    # private mirrors.  Explicitly selecting Hugging Face remains possible.
    direct_proxies: Dict[str, Any] = {
        "http": None,
        "https": None,
        "all": None,
    }
    try:
        response = session.head(
            url,
            timeout=timeout,
            allow_redirects=True,
            proxies=direct_proxies,
        )
    except Exception:
        return False
    finally:
        session.close()
    # An error response (e.g. access denied or a 5xx from a broken mirror)
    # means downloads would fail as well, so treat it as unreachable.
    return response.status_code < 400


def _hf_offline_mode_enabled() -> bool:
    # Same truthy values huggingface_hub accepts for these variables.
    return any(
        os.environ.get(var, "").strip().lower() in ("1", "true", "yes", "on")
        for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def auto_detect_download_hub() -> str:
    """
    Decide between huggingface and modelscope by probing connectivity.

    Checks the actual Hugging Face endpoint (honoring ``HF_ENDPOINT`` mirrors).
    If requests to that endpoint would use an environment-configured proxy,
    returns "modelscope" without probing so large downloads do not consume
    proxy traffic. Otherwise, probes direct connectivity and returns
    "huggingface" only when the endpoint is reachable. When Hugging Face
    offline mode is enabled
    (``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE``), no probe runs and
    "huggingface" is returned directly: offline deployments read weights from
    a pre-populated local Hugging Face cache, which the huggingface_hub
    downloader resolves without network access, whereas falling back to
    modelscope would bypass that cache and attempt a real download. The result
    is cached for the lifetime of the process so the probe runs at most once.
    """
    global _auto_detected_hub
    if _auto_detected_hub is not None:
        return _auto_detected_hub
    with _auto_detect_hub_lock:
        if _auto_detected_hub is None:
            if _hf_offline_mode_enabled():
                _auto_detected_hub = "huggingface"
                logger.info(
                    "Auto-detected download hub: huggingface "
                    "(Hugging Face offline mode is enabled; "
                    "reading from the local cache)"
                )
                return _auto_detected_hub
            hf_endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
            if _uses_environment_proxy(hf_endpoint):
                _auto_detected_hub = "modelscope"
                logger.info(
                    "Auto-detected download hub: modelscope "
                    "(%s would use an environment-configured proxy)",
                    hf_endpoint,
                )
            elif _is_hub_endpoint_reachable(hf_endpoint, XINFERENCE_HUB_DETECT_TIMEOUT):
                _auto_detected_hub = "huggingface"
                logger.info(
                    "Auto-detected download hub: huggingface "
                    "(%s is directly reachable)",
                    hf_endpoint,
                )
            else:
                _auto_detected_hub = "modelscope"
                logger.info(
                    "Auto-detected download hub: modelscope "
                    "(%s is not directly reachable within %.1f seconds)",
                    hf_endpoint,
                    XINFERENCE_HUB_DETECT_TIMEOUT,
                )
    return _auto_detected_hub


def resolve_download_hub(
    download_hub: Optional[str], model_path: Optional[str] = None
) -> Optional[str]:
    """
    Resolve the "auto" download hub to a concrete hub before matching specs.

    Explicit "auto" always triggers connectivity detection. When no hub is
    specified at all, a concrete source pinned via ``XINFERENCE_MODEL_SRC`` is
    returned directly; otherwise detection runs unless a local ``model_path``
    was provided (in which case no download is needed).
    """
    if download_hub == "auto":
        return auto_detect_download_hub()
    if download_hub is None and model_path is None:
        model_src = os.environ.get(XINFERENCE_ENV_MODEL_SRC)
        if not model_src or model_src == "auto":
            return auto_detect_download_hub()
        if model_src in ("huggingface", "modelscope", "openmind_hub", "csghub"):
            return model_src
    return download_hub


def download_from_modelscope() -> bool:
    model_src = os.environ.get(XINFERENCE_ENV_MODEL_SRC)
    if model_src == "auto":
        return auto_detect_download_hub() == "modelscope"
    elif model_src:
        return model_src == "modelscope"
    elif is_locale_chinese_simplified():
        return True
    else:
        return False


def download_from_openmind_hub() -> bool:
    if os.environ.get(XINFERENCE_ENV_MODEL_SRC):
        return os.environ.get(XINFERENCE_ENV_MODEL_SRC) == "openmind_hub"
    else:
        return False


def download_from_csghub() -> bool:
    if os.environ.get(XINFERENCE_ENV_MODEL_SRC) == "csghub":
        return True
    return False


def get_cache_source_paths(cache_dir: str) -> Set[str]:
    """Return canonical source files recorded for a Xinference cache."""
    manifest_path = os.path.join(cache_dir, CACHE_SOURCE_MANIFEST)
    try:
        manifest_stat = os.lstat(manifest_path)
        if not stat.S_ISREG(manifest_stat.st_mode):
            logger.warning(
                "Ignoring non-regular cache source manifest: %s", manifest_path
            )
            return set()

        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        manifest_fd = os.open(manifest_path, open_flags)
        with os.fdopen(manifest_fd, "r", encoding="utf-8") as manifest_file:
            opened_stat = os.fstat(manifest_file.fileno())
            if not stat.S_ISREG(opened_stat.st_mode) or (
                opened_stat.st_dev,
                opened_stat.st_ino,
            ) != (manifest_stat.st_dev, manifest_stat.st_ino):
                logger.warning(
                    "Ignoring replaced cache source manifest: %s", manifest_path
                )
                return set()
            manifest = json.load(manifest_file)
    except FileNotFoundError:
        return set()
    except (JSONDecodeError, OSError, TypeError, ValueError) as exc:
        logger.warning(
            "Failed to read cache source manifest %s: %s", manifest_path, exc
        )
        return set()

    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        logger.warning("Invalid cache source manifest: %s", manifest_path)
        return set()

    source_paths = manifest.get("source_paths")
    if not isinstance(source_paths, list):
        logger.warning("Invalid cache source manifest: %s", manifest_path)
        return set()

    return {
        os.path.realpath(source_path)
        for source_path in source_paths
        if isinstance(source_path, str) and os.path.isabs(source_path)
    }


def _record_cache_source_path(cache_dir: str, source_path: str) -> None:
    """Atomically retain source provenance for symlink-to-copy fallbacks."""
    cache_dir = os.path.abspath(cache_dir)
    source_path = os.path.realpath(source_path)
    try:
        if os.path.commonpath([source_path, cache_dir]) == cache_dir:
            # Helpers such as ``merge_cached_files`` may link one cache file to
            # another. The cache directory already owns both paths.
            return
    except ValueError:
        # Different Windows drives cannot share a common path.
        pass

    manifest_path = os.path.join(cache_dir, CACHE_SOURCE_MANIFEST)
    with _CACHE_SOURCE_MANIFEST_LOCK:
        source_paths = get_cache_source_paths(cache_dir)
        if source_path in source_paths:
            return
        source_paths.add(source_path)

        os.makedirs(cache_dir, exist_ok=True)
        temp_path = f"{manifest_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as manifest_file:
                json.dump(
                    {"version": 1, "source_paths": sorted(source_paths)},
                    manifest_file,
                )
            os.replace(temp_path, manifest_path)
        finally:
            try:
                os.remove(temp_path)
            except FileNotFoundError:
                pass


def symlink_local_file(path: str, local_dir: str, relpath: str) -> str:
    from huggingface_hub.file_download import _create_symlink

    # cross-platform transcription of filename, to be used as a local file path.
    relative_filename = os.path.join(*relpath.split("/"))
    if os.path.normcase(os.path.normpath(relative_filename)) == os.path.normcase(
        CACHE_SOURCE_MANIFEST
    ):
        raise ValueError(
            f"Cannot use reserved cache metadata filename: {CACHE_SOURCE_MANIFEST}"
        )
    if os.name == "nt":
        if relative_filename.startswith("..\\") or "\\..\\" in relative_filename:
            raise ValueError(
                f"Invalid filename: cannot handle filename '{relative_filename}' on Windows. Please ask the repository"
                " owner to rename this file."
            )
    # Using `os.path.abspath` instead of `Path.resolve()` to avoid resolving symlinks
    local_dir_filepath = os.path.join(local_dir, relative_filename)
    if (
        Path(os.path.abspath(local_dir))
        not in Path(os.path.abspath(local_dir_filepath)).parents
    ):
        raise ValueError(
            f"Cannot copy file '{relative_filename}' to local dir '{local_dir}': file would not be in the local"
            " directory."
        )

    os.makedirs(os.path.dirname(local_dir_filepath), exist_ok=True)
    real_blob_path = os.path.realpath(path)
    _create_symlink(real_blob_path, local_dir_filepath, new_blob=False)
    if not os.path.islink(local_dir_filepath):
        _record_cache_source_path(local_dir, real_blob_path)
    return local_dir_filepath


def _normalize_patterns(patterns):
    """Normalize pattern argument to a list of fnmatch-compatible patterns.

    Accepts a single string, a list of strings, or ``None``.  Trailing
    ``/`` on a directory pattern (Hugging Face subtree exclusion syntax) is
    converted to ``/*`` so that ``fnmatchcase`` matches every file inside
    that subtree.
    """
    if patterns is None:
        return None
    if isinstance(patterns, str):
        patterns = [patterns]
    normalized = []
    for p in patterns:
        if p.endswith("/"):
            normalized.append(p + "*")
        else:
            normalized.append(p)
    return normalized


def create_symlink(
    download_dir: str,
    cache_dir: str,
    allow_patterns: Optional[List[str]] = None,
    ignore_patterns: Optional[List[str]] = None,
):
    # Files that should never be linked from a shared snapshot: ModelScope
    # SDK metadata (.msc) and partial downloads (.incomplete).
    _always_ignore = ["*.msc", "*.incomplete"]
    ignore_patterns = _normalize_patterns(ignore_patterns) or []
    ignore_patterns = ignore_patterns + _always_ignore
    allow_patterns = _normalize_patterns(allow_patterns)
    for subdir, _, files in os.walk(download_dir):
        for file in files:
            relpath = os.path.relpath(os.path.join(subdir, file), download_dir)
            posix_relpath = Path(relpath).as_posix()
            if allow_patterns is not None and not any(
                fnmatchcase(posix_relpath, pattern) for pattern in allow_patterns
            ):
                continue
            if any(fnmatchcase(posix_relpath, pattern) for pattern in ignore_patterns):
                continue
            if os.path.normcase(os.path.normpath(relpath)) == os.path.normcase(
                CACHE_SOURCE_MANIFEST
            ):
                logger.warning(
                    "Ignoring downloaded file with reserved cache metadata name: %s",
                    os.path.join(subdir, file),
                )
                continue
            symlink_local_file(os.path.join(subdir, file), cache_dir, relpath)


def retry_download(
    download_func: Callable,
    model_name: str,
    model_info: Optional[Dict],
    *args,
    **kwargs,
):
    last_ex = None
    for current_attempt in range(1, XINFERENCE_DOWNLOAD_MAX_ATTEMPTS + 1):
        try:
            logger.info(
                "Start downloading model '%s', attempt %d/%d",
                model_name,
                current_attempt,
                XINFERENCE_DOWNLOAD_MAX_ATTEMPTS,
            )
            result = download_func(*args, **kwargs)
            logger.info("Model '%s' downloaded successfully to %s", model_name, result)
            return result
        except Exception as e:
            remaining_attempts = XINFERENCE_DOWNLOAD_MAX_ATTEMPTS - current_attempt
            last_ex = e
            logger.debug(
                "Download failed: %s, download func: %s, download args: %s, kwargs: %s",
                e,
                download_func,
                args,
                kwargs,
            )
            logger.warning(
                f"Attempt {current_attempt} failed. Remaining attempts: {remaining_attempts}"
            )

    else:
        model_size = (
            model_info.pop("model_size", None) if model_info is not None else None
        )
        model_format = (
            model_info.pop("model_format", None) if model_info is not None else None
        )
        if model_size is not None or model_format is not None:  # LLM models
            raise RuntimeError(
                f"Failed to download model '{model_name}' "
                f"(size: {model_size}, format: {model_format}) "
                f"after multiple retries"
            ) from last_ex
        else:  # Embedding models
            raise RuntimeError(
                f"Failed to download model '{model_name}' after multiple retries"
            ) from last_ex


def retry_snapshot_download(
    download_func: Callable,
    model_name: str,
    model_info: Optional[Dict],
    *args,
    **kwargs,
):
    download_workers = os.environ.get("HF_HUB_DOWNLOAD_WORKERS")
    if download_workers is not None:
        kwargs.setdefault("max_workers", int(download_workers))
    downloaders = _cancellable_downloaders_var.get()
    if downloaders and getattr(download_func, "__module__", "").startswith(
        "modelscope."
    ):
        from inspect import signature

        if "progress_callbacks" in signature(download_func).parameters:
            downloader = downloaders[-1]

            class CancellationCallback:
                def __init__(self, filename: str, file_size: int):
                    self.end()

                def update(self, size: int) -> None:
                    self.end()

                def end(self) -> None:
                    if downloader.cancelled:
                        downloader.raise_error()

            kwargs["progress_callbacks"] = [
                CancellationCallback,
                *(kwargs.get("progress_callbacks") or ()),
            ]
    return retry_download(download_func, model_name, model_info, *args, **kwargs)


class ModelArtifactSource:
    """Download auxiliary model artifacts from the selected model hub.

    Some model runtimes need companion repositories in addition to the main
    model snapshot. Keeping source selection here prevents those runtimes from
    silently falling back to Hugging Face in ModelScope-only deployments.
    """

    def __init__(self, hub: Literal["huggingface", "modelscope"]):
        if hub not in ("huggingface", "modelscope"):
            raise ValueError(f"Unsupported model artifact source: {hub}")
        self.hub = hub

    @property
    def is_modelscope(self) -> bool:
        return self.hub == "modelscope"

    def snapshot_download(
        self,
        model_id: str,
        *,
        revision: Optional[str] = None,
        allow_patterns: Optional[List[str]] = None,
    ) -> str:
        download_kwargs: Dict[str, Any] = {}
        if revision is not None:
            download_kwargs["revision"] = revision

        if self.is_modelscope:
            from modelscope.hub.snapshot_download import (
                snapshot_download as download_func,
            )

            if allow_patterns is not None:
                download_kwargs["allow_file_pattern"] = allow_patterns
        else:
            from huggingface_hub import snapshot_download as download_func

            if allow_patterns is not None:
                download_kwargs["allow_patterns"] = allow_patterns

        return retry_snapshot_download(
            download_func,
            model_id,
            None,
            model_id,
            **download_kwargs,
        )


def valid_model_revision(
    meta_path: str,
    expected_model_revision: Optional[str],
    expected_model_hub: Optional[str] = None,
) -> bool:
    if not os.path.exists(meta_path):
        return False
    with open(meta_path, "r") as f:
        try:
            meta_data = json.load(f)
        except JSONDecodeError:  # legacy meta file for embedding models
            logger.debug("Legacy meta file detected.")
            return True

        if "model_revision" in meta_data:  # embedding, image
            real_revision = meta_data["model_revision"]
        elif "revision" in meta_data:  # llm
            real_revision = meta_data["revision"]
        else:
            logger.warning(
                f"No `revision` information in the `__valid_download` file. "
            )
            return False
        if expected_model_hub is not None and expected_model_hub != meta_data.get(
            "model_hub", "huggingface"
        ):
            logger.info("Use model cache from a different hub.")
            return True
        else:
            return real_revision == expected_model_revision


def get_cache_dir(model_spec: Any) -> str:
    return os.path.realpath(os.path.join(XINFERENCE_CACHE_DIR, model_spec.model_name))


def is_model_cached(model_spec: Any, name_to_revisions_mapping: Dict):
    cache_dir = get_cache_dir(model_spec)
    meta_path = os.path.join(cache_dir, "__valid_download")
    revisions = name_to_revisions_mapping[model_spec.model_name]
    if model_spec.model_revision not in revisions:  # Usually for UT
        revisions.append(model_spec.model_revision)
    return any([valid_model_revision(meta_path, revision) for revision in revisions])


def is_valid_model_name(model_name: str) -> bool:
    import re

    if len(model_name) == 0:
        return False

    # The name is used as a file name under the model directory, so it must
    # not contain a path separator (backslash on Windows) or be "." or "..".
    if model_name in (".", ".."):
        return False

    # check if contains +\/?%#&=\s; fullmatch so that a trailing newline
    # is rejected too ("$" also matches just before a final "\n").
    return re.fullmatch(r"[^+\\/?%#&=\s]*", model_name) is not None


def parse_uri(uri: str) -> Tuple[str, str]:
    import glob
    from urllib.parse import unquote, urlparse

    if os.path.exists(uri) or glob.glob(uri):
        return "file", uri
    else:
        parsed = urlparse(uri)
        scheme = parsed.scheme
        path = parsed.netloc + parsed.path
        if scheme == "file":
            if os.name == "nt":
                from nturl2path import url2pathname

                path = url2pathname(path)
            else:
                path = unquote(path)
        if parsed.scheme == "" or len(parsed.scheme) == 1:  # len == 1 for windows
            scheme = "file"
        return scheme, path


def is_valid_model_uri(model_uri: Optional[str]) -> bool:
    if not model_uri:
        return False

    src_scheme, src_root = parse_uri(model_uri)

    if src_scheme == "file":
        if not os.path.isabs(src_root):
            raise ValueError(f"Model URI cannot be a relative path: {model_uri}")
        return os.path.exists(src_root)
    else:
        # TODO: handle other schemes.
        return True


def is_remote_uri(model_uri: str) -> bool:
    """Whether resolving ``model_uri`` needs the network."""
    return parse_uri(model_uri)[0] == OCI_SCHEME


def resolve_model_uri(model_uri: str, model_name: Optional[str] = None) -> str:
    """The local directory a ``model_uri`` names, ready to be symlinked at.

    Shared by every cache manager so all model types accept the same schemes.
    A ``file://`` root is used as is; an ``oci://`` reference is pulled through
    llmman into its content-addressed store.
    """
    src_scheme, src_root = parse_uri(model_uri)
    if src_root.endswith("/"):
        # remove trailing path separator.
        src_root = src_root[:-1]

    if src_scheme == "file":
        if not os.path.isabs(src_root):
            raise ValueError(f"Model URI cannot be a relative path: {model_uri}")
        if not os.path.exists(src_root):
            of_model = f" of model {model_name!r}" if model_name else ""
            raise ValueError(
                f"Model URI path does not exist: {src_root}. "
                f"Please check the `model_uri`{of_model}."
            )
        return src_root
    elif src_scheme == OCI_SCHEME:
        return resolve_oci_model(src_root)
    else:
        raise ValueError(f"Unsupported URL scheme: {src_scheme}")


def link_model_uri(src_root: str, cache_dir: str) -> str:
    """Link a local model path into the cache and return the path to load.

    Creating a symlink on Windows needs Developer Mode or admin rights; without
    them, load the model from its local path instead of failing the launch.
    """
    try:
        os.symlink(src_root, cache_dir, target_is_directory=os.path.isdir(src_root))
    except OSError as e:
        if os.name != "nt" or getattr(e, "winerror", None) != 1314:
            raise
        logger.warning(
            "Cannot symlink %s to %s (%s); loading the model from its local path.",
            src_root,
            cache_dir,
            e,
        )
        return src_root
    return cache_dir


def cache_from_uri(model_spec: CacheableModelSpec) -> str:
    cache_dir = os.path.realpath(
        os.path.join(XINFERENCE_CACHE_DIR, model_spec.model_name)
    )
    if os.path.exists(cache_dir):
        logger.info("cache %s exists", cache_dir)
        return cache_dir

    assert model_spec.model_uri is not None
    src_root = resolve_model_uri(model_spec.model_uri, model_spec.model_name)
    os.makedirs(XINFERENCE_CACHE_DIR, exist_ok=True)
    return link_model_uri(src_root, cache_dir)


def select_device(device):
    with dependency_import_guard("torch"):
        import torch  # noqa: F401

    if device == "auto":
        return get_available_device()
    else:
        if not is_device_available(device):
            raise ValueError(f"{device} is unavailable in your environment")

    return device


def convert_float_to_int_or_str(model_size: float) -> Union[int, str]:
    """convert float to int or string

    if float can be presented as int, convert it to int, otherwise convert it to string
    """
    if int(model_size) == model_size:
        return int(model_size)
    else:
        return str(model_size)


def set_all_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


MAX_MEDIA_SEED = 2**31 - 1


def resolve_media_seed(seed: Any) -> Optional[int]:
    """Validate a media seed and replace -1 with a fresh random value."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("Seed must be an integer")

    value = int(seed)
    if value == -1:
        return random.SystemRandom().randrange(MAX_MEDIA_SEED + 1)
    if value < 0 or value > MAX_MEDIA_SEED:
        raise ValueError(f"Seed must be -1 or between 0 and {MAX_MEDIA_SEED}")
    return value


_cancellable_downloaders_var: ContextVar[Tuple["CancellableDownloader", ...]] = (
    ContextVar("cancellable_downloaders", default=())
)


class CancellableDownloader:
    _global_lock = threading.Lock()
    _active_instances = 0
    _active_registry: Set["CancellableDownloader"] = set()
    _original_update = None  # Class-level original update method (tqdm.auto.tqdm)
    _original_update_plain = None  # Class-level original update method (tqdm.tqdm)
    _original_init_plain = None  # Class-level original __init__ descriptor
    _original_thread_pool_submit = None  # Tuple with original pool submit method
    _patch_lock = threading.Lock()  # Additional lock for patching operations
    _tqdm_owner_attr = "_xinference_downloader"
    _main_progress_units = {"it", "file", "files"}

    def __init__(
        self,
        cancel_error_cls: Type[BaseException] = asyncio.CancelledError,
        cancelled_event: Optional[threading.Event] = None,
    ):
        self._cancelled = cancelled_event
        if self._cancelled is None:
            self._cancelled = threading.Event()
        self._done_event = threading.Event()
        self._cancel_error_cls = cancel_error_cls
        # Guards mutation/iteration of the progress sets below; a new download
        # bar can be added by patched_update (download thread) while another
        # thread iterates the same set in get_progress().
        self._progress_lock = threading.RLock()
        # progress for tqdm that is main
        self._main_progresses: Set[tqdm] = set()
        # progress for file downloader
        # mainly when tqdm unit is set
        self._download_progresses: Set[tqdm] = set()
        # A byte bar reaches 100% before the repository-level bar advances.
        # Keep those completed file contributions until a main-bar update
        # accounts for them, even if get_progress() was not called in between.
        self._unaccounted_download_progresses: Set[tqdm] = set()
        # Instance-specific tqdm tracking
        self._patched_instances: Set[int] = set()

    @classmethod
    def _get_tqdm_owner(cls, tqdm_instance: Any) -> Optional["CancellableDownloader"]:
        owner = getattr(tqdm_instance, cls._tqdm_owner_attr, None)
        if owner is not None:
            return owner

        downloaders = _cancellable_downloaders_var.get()
        if downloaders:
            owner = downloaders[-1]
        else:
            # Some download libraries create their own worker threads without
            # propagating contextvars. A single active downloader is still an
            # unambiguous owner; with concurrent downloaders, never guess.
            with cls._global_lock:
                if len(cls._active_registry) == 1:
                    owner = next(iter(cls._active_registry))

        if owner is not None:
            setattr(tqdm_instance, cls._tqdm_owner_attr, owner)
        return owner

    @classmethod
    def _is_main_progress_unit(cls, unit: Any) -> bool:
        return str(unit or "").lower() in cls._main_progress_units

    def _remove_from_context(self) -> None:
        downloaders = list(_cancellable_downloaders_var.get())
        for index in range(len(downloaders) - 1, -1, -1):
            if downloaders[index] is self:
                del downloaders[index]
                _cancellable_downloaders_var.set(tuple(downloaders))
                break

    def reset(self):
        # Hold _progress_lock around both clears so a concurrent get_progress()
        # caller (e.g. the progress-upload thread that already passed its done
        # check) cannot be mid-iteration when the sets are cleared — that race
        # raised "Set changed size during iteration".
        with self._progress_lock:
            self._main_progresses.clear()
            self._download_progresses.clear()
            self._unaccounted_download_progresses.clear()

    def _progress_snapshots(self) -> Tuple[List[tqdm], List[tqdm]]:
        """Return stable copies while tqdm callbacks may update the sets."""
        with self._progress_lock:
            return list(self._main_progresses), list(self._download_progresses)

    def get_progress(self) -> float:
        with self._progress_lock:
            if self.done:
                # directly return 1.0 when finished
                return 1.0
            # Don't return 1.0 when cancelled, calculate actual progress

            tasks = finished_tasks = 0
            for main_progress in self._main_progresses:
                tasks += main_progress.total or 0
                finished_tasks += main_progress.n

            if tasks == 0:
                # we assumed at least 1 task
                tasks = 1

            active_file_progress = 0.0
            for download_progress in self._download_progresses:
                total = download_progress.total
                downloaded = download_progress.n or 0

                # Completed downloads are represented either by finished_tasks
                # or by _unaccounted_download_progresses during the short gap
                # before the repository-level bar advances.
                if total is not None and downloaded >= total:
                    continue

                if total:
                    # Give every file the same weight, irrespective of its size.
                    active_file_progress += min(max(downloaded / total, 0.0), 1.0)
                elif downloaded > 0:
                    # Preserve the previous best-effort estimate for downloads
                    # whose total size is not available yet.
                    active_file_progress += 0.1

            unaccounted_file_progress = len(self._unaccounted_download_progresses)
            file_progress = active_file_progress + unaccounted_file_progress

            # A tqdm implementation may expose more than one byte progress bar
            # for the same file. Never let byte bars account for more file slots
            # than the repository-level progress reports as unfinished.
            unfinished_tasks = max(tasks - finished_tasks, 0)
            file_progress = min(file_progress, unfinished_tasks)
            return min(max((finished_tasks + file_progress) / tasks, 0.0), 1.0)

    @staticmethod
    def _finite_float(value: Any) -> Optional[float]:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if math.isfinite(result) else None

    def get_download_progress_details(self) -> List[Dict[str, Any]]:
        """Return JSON-serializable snapshots for files downloading right now.

        Repository-level tqdm bars count files and use ``it`` as their unit.
        File download bars use a byte unit, so only those bars are exposed.
        Completed byte bars remain visible until the download context resets,
        allowing clients to show both active and just-finished files.
        """
        _, download_progresses = self._progress_snapshots()
        files: List[Dict[str, Any]] = []

        for download_progress in download_progresses:
            if getattr(download_progress, "disable", False):
                continue

            unit = str(getattr(download_progress, "unit", "") or "")
            if unit.lower() not in {"b", "byte", "bytes"}:
                continue

            downloaded = self._finite_float(getattr(download_progress, "n", None))
            total = self._finite_float(getattr(download_progress, "total", None))
            if downloaded is None:
                continue

            format_dict = getattr(download_progress, "format_dict", {}) or {}
            rate = self._finite_float(format_dict.get("rate"))
            elapsed = self._finite_float(format_dict.get("elapsed"))
            downloaded = max(0.0, downloaded)
            total = max(0.0, total) if total is not None else None
            rate = max(0.0, rate) if rate is not None else None
            elapsed = max(0.0, elapsed) if elapsed is not None else 0.0
            completed = total is not None and total > 0 and downloaded >= total

            progress = None
            eta = None
            if total is not None and total > 0:
                progress = min(1.0, downloaded / total)
                if completed:
                    eta = 0.0
                    rate = None
                elif rate is not None and rate > 0:
                    eta = max(0.0, (total - downloaded) / rate)

            files.append(
                {
                    "name": str(getattr(download_progress, "desc", "") or ""),
                    "downloaded_bytes": int(downloaded),
                    "total_bytes": int(total) if total is not None else None,
                    "progress": progress,
                    "speed_bytes_per_second": rate,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": eta,
                    "status": "completed" if completed else "downloading",
                }
            )

        return sorted(files, key=lambda item: item["name"])

    def cancel(self):
        self._cancelled.set()
        self._done_event.set()

    @property
    def cancelled(self):
        return self._cancelled.is_set()

    @property
    def done(self):
        return self._done_event.is_set()

    def wait(self, timeout: float):
        self._done_event.wait(timeout)

    def raise_error(self, error_msg: str = "Download cancelled"):
        raise self._cancel_error_cls(error_msg)

    def patch_tqdm(self):
        # Use class-level patching to avoid conflicts. Route the bookkeeping
        # through the class (type(self)), not `self`: assigning to
        # self._original_update creates a per-instance attribute that shadows
        # the class attribute, so two concurrent downloaders each observe the
        # class-level None, patch tqdm independently, and keep their own
        # originals — the first to exit then restores tqdm.update while the
        # second is still active.
        with self._patch_lock:
            from concurrent.futures import ThreadPoolExecutor

            import tqdm as tqdm_module

            cls = type(self)

            if cls._original_update is None:
                cls._original_update = tqdm.update
            if cls._original_update_plain is None:
                cls._original_update_plain = tqdm_module.tqdm.update
            if cls._original_init_plain is None:
                # Keep the descriptor inside a tuple so accessing it through
                # this class does not invoke its own __get__ implementation.
                cls._original_init_plain = (tqdm_module.tqdm.__dict__["__init__"],)
            if cls._original_thread_pool_submit is None:
                # Store the function in a tuple to prevent descriptor binding
                # when it is accessed through CancellableDownloader.
                cls._original_thread_pool_submit = (ThreadPoolExecutor.submit,)

            if (
                cls._original_update is None
                or cls._original_update_plain is None
                or cls._original_init_plain is None
                or cls._original_thread_pool_submit is None
            ):
                return

            original_update_plain = cls._original_update_plain
            original_init_plain = cls._original_init_plain[0].__get__(
                None, tqdm_module.tqdm
            )
            original_thread_pool_submit = cls._original_thread_pool_submit[0]

            def patched_init(tqdm_instance, *args, **kwargs):
                # Bind ownership when the bar is created so later updates from
                # library worker threads remain scoped to the same downloader.
                downloader = CancellableDownloader._get_tqdm_owner(tqdm_instance)
                result = original_init_plain(tqdm_instance, *args, **kwargs)

                # Register the bar immediately, rather than waiting for its
                # first update. Repository-level bars do not update until the
                # first file finishes; delaying registration would make
                # get_progress() assume there is only one task until then.
                if (
                    downloader is not None
                    and not downloader.done
                    and not getattr(tqdm_instance, "disable", False)
                ):
                    unit = getattr(tqdm_instance, "unit", "it")
                    progresses = (
                        downloader._main_progresses
                        if downloader._is_main_progress_unit(unit)
                        else downloader._download_progresses
                    )
                    with downloader._progress_lock:
                        progresses.add(tqdm_instance)

                return result

            # Thread-safe patched update
            def patched_update(tqdm_instance, n=1):
                downloader = CancellableDownloader._get_tqdm_owner(tqdm_instance)
                progresses = None
                unit = None
                if downloader is not None:
                    # if download cancelled, throw error
                    if getattr(downloader, "cancelled", False):
                        downloader.raise_error()

                    if not downloader.done and not getattr(
                        tqdm_instance, "disable", False
                    ):
                        unit = getattr(tqdm_instance, "unit", "it")
                        if downloader._is_main_progress_unit(unit):
                            progresses = getattr(downloader, "_main_progresses", None)
                        else:
                            progresses = getattr(
                                downloader, "_download_progresses", None
                            )

                    if progresses is not None:
                        with downloader._progress_lock:
                            # Keep the tqdm update and the corresponding
                            # completed-file bookkeeping atomic with respect to
                            # get_progress().
                            progresses.add(tqdm_instance)
                            previous_n = getattr(tqdm_instance, "n", 0) or 0
                            result = original_update_plain(tqdm_instance, n)
                            current_n = getattr(tqdm_instance, "n", 0) or 0

                            if downloader._is_main_progress_unit(unit):
                                newly_accounted = max(int(current_n - previous_n), 0)
                                for _ in range(
                                    min(
                                        newly_accounted,
                                        len(
                                            downloader._unaccounted_download_progresses
                                        ),
                                    )
                                ):
                                    downloader._unaccounted_download_progresses.pop()
                            else:
                                total = getattr(tqdm_instance, "total", None)
                                if (
                                    total is not None
                                    and previous_n < total <= current_n
                                ):
                                    downloader._unaccounted_download_progresses.add(
                                        tqdm_instance
                                    )

                            return result

                # Call original update with safety check
                return original_update_plain(tqdm_instance, n)

            def patched_thread_pool_submit(executor, fn, /, *args, **kwargs):
                # ThreadPoolExecutor does not propagate contextvars. Capture
                # only the downloader ownership here so libraries that create
                # tqdm bars in nested pools can still bind each bar correctly.
                downloaders = _cancellable_downloaders_var.get()
                if not downloaders:
                    return original_thread_pool_submit(executor, fn, *args, **kwargs)

                def run_with_downloaders():
                    token = _cancellable_downloaders_var.set(downloaders)
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        _cancellable_downloaders_var.reset(token)

                return original_thread_pool_submit(executor, run_with_downloaders)

            tqdm_module.tqdm.__init__ = patched_init
            tqdm.update = patched_update
            tqdm_module.tqdm.update = patched_update
            ThreadPoolExecutor.submit = patched_thread_pool_submit

    def unpatch_tqdm(self):
        with self._patch_lock:
            cls = type(self)
            if cls._active_instances == 0:
                from concurrent.futures import ThreadPoolExecutor

                import tqdm as tqdm_module

                if cls._original_update is not None:
                    tqdm.update = cls._original_update
                    cls._original_update = None
                if cls._original_update_plain is not None:
                    tqdm_module.tqdm.update = cls._original_update_plain
                    cls._original_update_plain = None
                if cls._original_init_plain is not None:
                    tqdm_module.tqdm.__init__ = cls._original_init_plain[0]
                    cls._original_init_plain = None
                if cls._original_thread_pool_submit is not None:
                    ThreadPoolExecutor.submit = cls._original_thread_pool_submit[0]
                    cls._original_thread_pool_submit = None

    def __enter__(self):
        # Use global lock to prevent concurrent patching. _active_instances is
        # class-level bookkeeping (routed through type(self)) so concurrent
        # downloaders share one counter instead of each shadowing it per-instance.
        with self._global_lock:
            cls = type(self)
            if cls._active_instances == 0:
                self.patch_tqdm()
            cls._active_instances += 1
            cls._active_registry.add(self)
        _cancellable_downloaders_var.set(_cancellable_downloaders_var.get() + (self,))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            # Use global lock to prevent concurrent unpatching
            with self._global_lock:
                cls = type(self)
                cls._active_instances -= 1
                cls._active_registry.discard(self)
                if cls._active_instances == 0:
                    self.unpatch_tqdm()
        finally:
            self._remove_from_context()
        try:
            self._done_event.set()
            self.reset()
        except Exception as e:
            logger.debug(f"Error during CancellableDownloader cleanup: {e}")


def _adapter_supports_replica_autoscaling(model_class: Type[Any]) -> bool:
    return vars(model_class).get("replica_autoscaling") in (
        "batch",
        "native",
        "serialized",
    )


def _clean_engine_param(param: Dict[str, Any], class_field: str) -> Dict[str, Any]:
    """Drop the model class from an engine entry, keeping what callers need.

    ``support_draft_model`` is published so a caller can tell whether an engine
    can run a drafter for speculative decoding, rather than finding out when the
    launch is rejected. Shared by both engine-discovery entry points: they build
    otherwise identical payloads and have to stay in sync.
    """
    cleaned = {k: v for k, v in param.items() if k != class_field}
    support_draft_model = getattr(param.get(class_field), "support_draft_model", None)
    if support_draft_model is not None:
        cleaned["support_draft_model"] = bool(support_draft_model)
    model_class = param.get(class_field)
    if (
        class_field
        in (
            "audio_class",
            "image_class",
            "video_class",
            "rerank_class",
            "ocr_class",
            "decision_class",
            "llm_class",
        )
        and model_class
        and _adapter_supports_replica_autoscaling(model_class)
    ):
        cleaned["replica_autoscaling"] = True
    return cleaned


def get_engine_params_by_name(
    model_type: Optional[str],
    model_name: str,
    enable_virtual_env: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Strict engine discovery entry point (no on-demand install).

    The production Worker calls this when ``enable_virtual_env=False``. It also
    publishes the effective flag on ``virtualenv_discovery_var`` so engine
    ``match_json`` stays strict (e.g. keeps the Qwen3-VL vLLM>=0.14.0 check)
    instead of reading the process-global default, mirroring the virtualenv-
    aware entry point. The token is always reset so it never leaks.
    """
    effective = (
        XINFERENCE_ENABLE_VIRTUAL_ENV
        if enable_virtual_env is None
        else enable_virtual_env
    )
    token = virtualenv_discovery_var.set(bool(effective))
    try:
        return _get_engine_params_by_name(model_type, model_name, effective)
    finally:
        virtualenv_discovery_var.reset(token)


@no_type_check
def _get_engine_params_by_name(
    model_type: Optional[str],
    model_name: str,
    enable_virtual_env: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    engine_params: Dict[str, Any] = {}

    def _append_available_engine(
        engine: str, params: List[Dict[str, Any]], class_field: str
    ):
        cleaned_params = [_clean_engine_param(param, class_field) for param in params]
        engine_params[engine] = cleaned_params

    def _append_unavailable_engine(
        engine: str,
        reason: Optional[str],
        error_type: Optional[str],
        technical_details: Optional[str],
    ):
        engine_params[engine] = (
            reason
            or technical_details
            or f"Engine {engine} is not compatible with current model or environment"
        )

    def _collect_supported_engines(
        family: Optional[Any],
        supported_engines: Dict[str, List[Type[Any]]],
        engine_type_label: str,
    ):
        if family is None:
            return
        specs = getattr(family, "model_specs", [])
        for engine_name, engine_classes in supported_engines.items():
            if engine_name in engine_params:
                continue

            error_reason: Optional[str] = None
            error_type: Optional[str] = None
            error_details: Optional[str] = None
            relevant = False

            for engine_class in engine_classes:
                try:
                    lib_ok, lib_reason, lib_type, lib_details = _normalize_match_result(
                        engine_class.check_lib(),
                        f"Engine {engine_name} library could not be loaded",
                        "dependency_missing",
                    )
                    if not lib_ok:
                        relevant = True
                        error_reason = lib_reason
                        error_type = lib_type
                        error_details = lib_details
                        break

                    for spec in specs:
                        quantization = getattr(spec, "quantization", None) or "none"
                        match_func = getattr(engine_class, "match_json", None)
                        match_res = (
                            match_func(family, spec, quantization)
                            if callable(match_func)
                            else False
                        )
                        (
                            is_match,
                            reason,
                            m_err_type,
                            m_details,
                        ) = _normalize_match_result(
                            match_res,
                            f"Engine {engine_name} is not compatible with current {engine_type_label} model or environment",
                            "model_compatibility",
                        )
                        if is_match:
                            relevant = False
                            error_reason = None
                            break

                        relevant = True
                        if reason:
                            error_reason = reason
                        if m_err_type:
                            error_type = m_err_type
                        if m_details:
                            error_details = m_details
                        break
                    if relevant and error_reason:
                        break
                except Exception as e:
                    relevant = True
                    error_reason = f"Engine {engine_name} is not available: {str(e)}"
                    error_type = "configuration_error"
                    break

            if relevant:
                _append_unavailable_engine(
                    engine_name, error_reason, error_type, error_details
                )

    def _collect_supported_image_engines(
        families: List[Any],
        supported_engines: Dict[str, List[Type[Any]]],
        engine_type_label: str,
    ):
        if not families:
            return
        for engine_name, engine_classes in supported_engines.items():
            if engine_name in engine_params:
                continue

            error_reason: Optional[str] = None
            error_type: Optional[str] = None
            error_details: Optional[str] = None
            relevant = False

            for engine_class in engine_classes:
                try:
                    match_func = getattr(engine_class, "match", None)
                    matched = False
                    last_reason: Optional[str] = None
                    last_type: Optional[str] = None
                    last_details: Optional[str] = None
                    for family in families:
                        match_res = (
                            match_func(family) if callable(match_func) else False
                        )
                        (
                            is_match,
                            reason,
                            m_err_type,
                            m_details,
                        ) = _normalize_match_result(
                            match_res,
                            f"Engine {engine_name} is not compatible with current {engine_type_label} model or environment",
                            "model_compatibility",
                        )
                        if is_match:
                            matched = True
                            break
                        last_reason = reason or last_reason
                        last_type = m_err_type or last_type
                        last_details = m_details or last_details

                    if matched:
                        check_lib = getattr(engine_class, "check_lib", None)
                        lib_ok, lib_reason, lib_type, lib_details = (
                            _normalize_match_result(
                                check_lib() if callable(check_lib) else True,
                                f"Engine {engine_name} library could not be loaded",
                                "dependency_missing",
                            )
                        )
                        if not lib_ok:
                            relevant = True
                            error_reason = lib_reason
                            error_type = lib_type
                            error_details = lib_details
                        else:
                            relevant = False
                            error_reason = None
                            error_type = None
                            error_details = None
                        break

                    relevant = True
                    error_reason = last_reason
                    error_type = last_type
                    error_details = last_details
                    break
                except Exception as e:
                    relevant = True
                    error_reason = f"Engine {engine_name} is not available: {str(e)}"
                    error_type = "configuration_error"
                    break

            if relevant:
                _append_unavailable_engine(
                    engine_name, error_reason, error_type, error_details
                )

    def _validate_available_image_engines(
        families: List[Any],
        supported_engines: Dict[str, List[Type[Any]]],
        engine_type_label: str,
    ):
        if not families:
            return
        for engine_name, engine_data in list(engine_params.items()):
            if not isinstance(engine_data, list):
                continue
            if engine_name not in supported_engines:
                continue

            matched = False
            error_reason: Optional[str] = None
            error_type: Optional[str] = None
            error_details: Optional[str] = None

            for engine_class in supported_engines[engine_name]:
                try:
                    check_host = getattr(engine_class, "check_host", None)
                    if callable(check_host):
                        (
                            host_ok,
                            host_reason,
                            host_error_type,
                            host_details,
                        ) = _normalize_match_result(
                            check_host(),
                            f"Engine {engine_name} is incompatible with the current host",
                            "host_incompatible",
                        )
                        if not host_ok:
                            _append_unavailable_engine(
                                engine_name,
                                host_reason,
                                host_error_type,
                                host_details,
                            )
                            # The engine was evaluated and rejected by a hard,
                            # non-installable constraint. Do not let a
                            # virtualenv marker turn it back into an option.
                            matched = True
                            break

                    match_func = getattr(engine_class, "match", None)
                    for family in families:
                        match_res = (
                            match_func(family) if callable(match_func) else False
                        )
                        (
                            is_match,
                            reason,
                            m_err_type,
                            m_details,
                        ) = _normalize_match_result(
                            match_res,
                            f"Engine {engine_name} is not compatible with current {engine_type_label} model or environment",
                            "model_compatibility",
                        )
                        if is_match:
                            matched = True
                            break
                        error_reason = reason or error_reason
                        error_type = m_err_type or error_type
                        error_details = m_details or error_details
                    if matched:
                        check_lib = getattr(engine_class, "check_lib", None)
                        lib_ok, lib_reason, lib_type, lib_details = (
                            _normalize_match_result(
                                check_lib() if callable(check_lib) else True,
                                f"Engine {engine_name} library could not be loaded",
                                "dependency_missing",
                            )
                        )
                        if not lib_ok:
                            _append_unavailable_engine(
                                engine_name, lib_reason, lib_type, lib_details
                            )
                        break
                except Exception as e:
                    _append_unavailable_engine(
                        engine_name,
                        f"Engine {engine_name} is not available: {str(e)}",
                        "configuration_error",
                        None,
                    )
                    break

            if not matched and engine_name in engine_params:
                _append_unavailable_engine(
                    engine_name,
                    error_reason,
                    error_type,
                    error_details,
                )

    if model_type == "LLM":
        from .llm.llm_family import (
            LLM_ENGINES,
            SUPPORTED_ENGINES,
            get_llm_family_by_name,
        )

        if model_name not in LLM_ENGINES:
            return None

        available_engines = deepcopy(LLM_ENGINES[model_name])
        llm_family = get_llm_family_by_name(model_name)
        # Strict path: re-validate virtualenv-marker engines that were baked
        # into the registry under the process-global flag, so an engine only
        # reachable via on-demand install is not offered here.
        _drop_unavailable_marker_engines(
            available_engines,
            llm_family,
            SUPPORTED_ENGINES,
            _collect_virtualenv_installable_engines(llm_family),
        )
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "llm_class")

        _collect_supported_engines(llm_family, SUPPORTED_ENGINES, "LLM")
        return engine_params

    if model_type == "embedding":
        from .embedding.embed_family import BUILTIN_EMBEDDING_MODELS, EMBEDDING_ENGINES
        from .embedding.embed_family import (
            SUPPORTED_ENGINES as EMBEDDING_SUPPORTED_ENGINES,
        )

        if model_name not in EMBEDDING_ENGINES:
            return None

        available_engines = deepcopy(EMBEDDING_ENGINES[model_name])
        embedding_family_list = BUILTIN_EMBEDDING_MODELS.get(model_name, [])
        embedding_family = embedding_family_list[0] if embedding_family_list else None
        _drop_unavailable_marker_engines(
            available_engines,
            embedding_family,
            EMBEDDING_SUPPORTED_ENGINES,
            _collect_virtualenv_engine_markers(embedding_family),
        )
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "embedding_class")

        _collect_supported_engines(
            embedding_family, EMBEDDING_SUPPORTED_ENGINES, "embedding"
        )
        _apply_engine_host_checks(engine_params, EMBEDDING_SUPPORTED_ENGINES)
        return engine_params

    if model_type == "rerank":
        from .rerank.rerank_family import BUILTIN_RERANK_MODELS, RERANK_ENGINES
        from .rerank.rerank_family import SUPPORTED_ENGINES as RERANK_SUPPORTED_ENGINES

        if model_name not in RERANK_ENGINES:
            return None

        available_engines = deepcopy(RERANK_ENGINES[model_name])

        from .rerank.core import RerankModelFamilyV2

        rerank_family_list: List[RerankModelFamilyV2] = BUILTIN_RERANK_MODELS.get(
            model_name, []
        )
        rerank_family = rerank_family_list[0] if rerank_family_list else None
        _drop_unavailable_marker_engines(
            available_engines,
            rerank_family,
            RERANK_SUPPORTED_ENGINES,
            _collect_virtualenv_engine_markers(rerank_family),
        )
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "rerank_class")

        _collect_supported_engines(rerank_family, RERANK_SUPPORTED_ENGINES, "rerank")
        return engine_params

    if model_type == "image":
        from .image import BUILTIN_IMAGE_MODELS
        from .image.custom import get_user_defined_images
        from .image.engine_family import IMAGE_ENGINES
        from .image.engine_family import SUPPORTED_ENGINES as IMAGE_SUPPORTED_ENGINES
        from .image.engine_family import filter_image_engine_runtime_params
        from .image.ocr.ocr_family import OCR_ENGINES
        from .image.ocr.ocr_family import SUPPORTED_ENGINES as OCR_SUPPORTED_ENGINES

        def _get_image_families(model_name: str, is_ocr: bool) -> List[Any]:
            families: List[Any] = list(BUILTIN_IMAGE_MODELS.get(model_name, ()))
            families.extend(
                f for f in get_user_defined_images() if f.model_name == model_name
            )
            if is_ocr:
                return [
                    f
                    for f in families
                    if getattr(f, "model_ability", None)
                    and "ocr" in getattr(f, "model_ability")
                ]
            return [
                f
                for f in families
                if not (
                    getattr(f, "model_ability", None)
                    and "ocr" in getattr(f, "model_ability")
                )
            ]

        ocr_engines = OCR_ENGINES.get(model_name)
        if ocr_engines is not None:
            available_engines = deepcopy(ocr_engines.copy())
            for engine, params in available_engines.items():
                _append_available_engine(engine, params, "ocr_class")
            ocr_families = _get_image_families(model_name, is_ocr=True)
            _validate_available_image_engines(
                ocr_families,
                OCR_SUPPORTED_ENGINES,
                "OCR",
            )
            _collect_supported_image_engines(ocr_families, OCR_SUPPORTED_ENGINES, "OCR")
            return engine_params

        image_engines = IMAGE_ENGINES.get(model_name)
        if image_engines is None:
            return None

        available_engines = deepcopy(image_engines.copy())
        for engine, params in available_engines.items():
            runtime_params = filter_image_engine_runtime_params(
                params, enable_virtual_env=bool(enable_virtual_env)
            )
            if isinstance(runtime_params, str):
                _append_unavailable_engine(engine, runtime_params, None, None)
            else:
                _append_available_engine(engine, runtime_params, "image_class")
        image_families = _get_image_families(model_name, is_ocr=False)
        _validate_available_image_engines(
            image_families,
            IMAGE_SUPPORTED_ENGINES,
            "image",
        )
        _collect_supported_image_engines(
            image_families, IMAGE_SUPPORTED_ENGINES, "image"
        )
        return engine_params

    if model_type == "audio":
        from .audio import BUILTIN_AUDIO_MODELS
        from .audio.custom import get_user_defined_audios
        from .audio.engine_family import AUDIO_ENGINES, get_supported_engines_for_model

        if model_name not in AUDIO_ENGINES:
            return None

        available_engines = deepcopy(AUDIO_ENGINES[model_name])
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "audio_class")
        audio_families: List[Any] = list(BUILTIN_AUDIO_MODELS.get(model_name, []))
        audio_families.extend(
            f for f in get_user_defined_audios() if f.model_name == model_name
        )
        supported_audio_engines = get_supported_engines_for_model(audio_families)
        _validate_available_image_engines(
            audio_families,
            supported_audio_engines,
            "audio",
        )
        _collect_supported_image_engines(
            audio_families, supported_audio_engines, "audio"
        )
        return engine_params

    if model_type == "video":
        from .video import BUILTIN_VIDEO_MODELS
        from .video.core import VIDEO_REGISTRY_LOCK
        from .video.engine_family import VIDEO_ENGINES, get_supported_engines_for_model

        with VIDEO_REGISTRY_LOCK:
            if model_name not in VIDEO_ENGINES:
                return None
            available_engines = deepcopy(VIDEO_ENGINES[model_name])
            video_families: List[Any] = list(BUILTIN_VIDEO_MODELS.get(model_name, []))
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "video_class")
        supported_video_engines = get_supported_engines_for_model(video_families)
        _validate_available_image_engines(
            video_families,
            supported_video_engines,
            "video",
        )
        _collect_supported_image_engines(
            video_families, supported_video_engines, "video"
        )
        return engine_params

    if model_type == "world":
        from .world import BUILTIN_WORLD_MODELS
        from .world.engine_family import WORLD_ENGINES, get_supported_engines_for_model

        if model_name not in WORLD_ENGINES:
            return None

        available_engines = deepcopy(WORLD_ENGINES[model_name])
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "world_class")
        world_families: List[Any] = list(BUILTIN_WORLD_MODELS.get(model_name, []))
        supported_world_engines = get_supported_engines_for_model(world_families)
        _validate_available_image_engines(
            world_families,
            supported_world_engines,
            "world",
        )
        _collect_supported_image_engines(
            world_families, supported_world_engines, "world"
        )
        _apply_engine_host_checks(engine_params, supported_world_engines)
        return engine_params

    if model_type == "decision":
        from .decision.core import get_decision_engines

        return get_decision_engines(model_name, bool(enable_virtual_env))

    if model_type == "3d":
        from .three_d.core import BUILTIN_THREE_D_MODELS, REGISTRY_LOCK
        from .three_d.engine import THREE_D_ENGINES, get_supported_engines_for_model

        with REGISTRY_LOCK:
            if model_name not in THREE_D_ENGINES:
                return None
            available_engines = deepcopy(THREE_D_ENGINES[model_name])
            three_d_families = list(BUILTIN_THREE_D_MODELS.get(model_name, []))
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "three_d_class")
        supported_three_d_engines = get_supported_engines_for_model(three_d_families)
        _validate_available_image_engines(
            three_d_families,
            supported_three_d_engines,
            "3d",
        )
        _collect_supported_image_engines(
            three_d_families, supported_three_d_engines, "3d"
        )
        _apply_engine_host_checks(engine_params, supported_three_d_engines)
        return engine_params

    return None


def get_engine_params_by_name_with_virtual_env(
    model_type: Optional[str],
    model_name: str,
    enable_virtual_env: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Public entry point for virtualenv-aware engine discovery.

    Publishes the *effective* request-level virtualenv flag on
    ``virtualenv_discovery_var`` for the duration of the call so that engine
    ``match_json`` implementations honor an explicit ``enable_virtual_env=False``
    (e.g. keep the Qwen3-VL vLLM version check strict) instead of reading the
    process-global default. The token is always reset so the scope does not leak
    into subsequent calls (e.g. the launch path) on the same thread.
    """
    effective = (
        XINFERENCE_ENABLE_VIRTUAL_ENV
        if enable_virtual_env is None
        else enable_virtual_env
    )
    token = virtualenv_discovery_var.set(bool(effective))
    try:
        return _get_engine_params_by_name_with_virtual_env(
            model_type, model_name, effective
        )
    finally:
        virtualenv_discovery_var.reset(token)


@no_type_check
def _get_engine_params_by_name_with_virtual_env(
    model_type: Optional[str],
    model_name: str,
    enable_virtual_env: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """
    Resolve engine params for UI/launch flows with virtualenv awareness.

    This method keeps engine discovery compatible with virtualenv markers:
    - It expands engine params from model registries.
    - It applies virtualenv marker-based selection without blocking engines
      that rely on virtualenv-installed dependencies.
    - It annotates engines that require virtualenv when dependencies are
      missing in the current environment.
    """
    engine_params: Dict[str, Any] = {}
    available_params: Dict[str, List[Dict[str, Any]]] = {}
    if enable_virtual_env is None:
        enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV

    def _append_available_engine(
        engine: str, params: List[Dict[str, Any]], class_field: str
    ):
        cleaned_params = [_clean_engine_param(param, class_field) for param in params]
        engine_params[engine] = cleaned_params
        available_params[engine] = cleaned_params

    def _append_unavailable_engine(
        engine: str,
        reason: Optional[str],
        error_type: Optional[str],
        technical_details: Optional[str],
    ):
        # Keep legacy string format for unavailable engines
        engine_params[engine] = (
            reason
            or technical_details
            or f"Engine {engine} is not compatible with current model or environment"
        )

    def _collect_supported_engines(
        family: Optional[Any],
        supported_engines: Dict[str, List[Type[Any]]],
        engine_type_label: str,
    ):
        if family is None:
            return
        specs = getattr(family, "model_specs", [])
        for engine_name, engine_classes in supported_engines.items():
            if engine_name in engine_params:
                continue

            error_reason: Optional[str] = None
            error_type: Optional[str] = None
            error_details: Optional[str] = None
            relevant = False

            for engine_class in engine_classes:
                try:
                    lib_ok, lib_reason, lib_type, lib_details = _normalize_match_result(
                        engine_class.check_lib(),
                        f"Engine {engine_name} library could not be loaded",
                        "dependency_missing",
                    )
                    if not lib_ok:
                        relevant = True
                        error_reason = lib_reason
                        error_type = lib_type
                        error_details = lib_details
                        break

                    for spec in specs:
                        quantization = getattr(spec, "quantization", None) or "none"
                        match_func = getattr(engine_class, "match_json", None)
                        match_res = (
                            match_func(family, spec, quantization)
                            if callable(match_func)
                            else False
                        )
                        (
                            is_match,
                            reason,
                            m_err_type,
                            m_details,
                        ) = _normalize_match_result(
                            match_res,
                            f"Engine {engine_name} is not compatible with current {engine_type_label} model or environment",
                            "model_compatibility",
                        )
                        if is_match:
                            relevant = False
                            error_reason = None
                            break

                        relevant = True
                        if reason:
                            error_reason = reason
                        if m_err_type:
                            error_type = m_err_type
                        if m_details:
                            error_details = m_details
                        # Return the first failure to avoid later specs overwriting the root cause.
                        break
                    if relevant and error_reason:
                        break
                except Exception as e:
                    relevant = True
                    error_reason = f"Engine {engine_name} is not available: {str(e)}"
                    error_type = "configuration_error"
                    break

            if relevant:
                _append_unavailable_engine(
                    engine_name, error_reason, error_type, error_details
                )

    def _collect_supported_image_engines(
        families: List[Any],
        supported_engines: Dict[str, List[Type[Any]]],
        engine_type_label: str,
    ):
        if not families:
            return
        for engine_name, engine_classes in supported_engines.items():
            if engine_name in engine_params:
                continue

            error_reason: Optional[str] = None
            error_type: Optional[str] = None
            error_details: Optional[str] = None
            relevant = False

            for engine_class in engine_classes:
                try:
                    match_func = getattr(engine_class, "match", None)
                    matched = False
                    last_reason: Optional[str] = None
                    last_type: Optional[str] = None
                    last_details: Optional[str] = None
                    for family in families:
                        match_res = (
                            match_func(family) if callable(match_func) else False
                        )
                        (
                            is_match,
                            reason,
                            m_err_type,
                            m_details,
                        ) = _normalize_match_result(
                            match_res,
                            f"Engine {engine_name} is not compatible with current {engine_type_label} model or environment",
                            "model_compatibility",
                        )
                        if is_match:
                            matched = True
                            break
                        last_reason = reason or last_reason
                        last_type = m_err_type or last_type
                        last_details = m_details or last_details

                    if matched:
                        check_lib = getattr(engine_class, "check_lib", None)
                        lib_ok, lib_reason, lib_type, lib_details = (
                            _normalize_match_result(
                                check_lib() if callable(check_lib) else True,
                                f"Engine {engine_name} library could not be loaded",
                                "dependency_missing",
                            )
                        )
                        if not lib_ok:
                            relevant = True
                            error_reason = lib_reason
                            error_type = lib_type
                            error_details = lib_details
                        else:
                            relevant = False
                            error_reason = None
                            error_type = None
                            error_details = None
                        break

                    relevant = True
                    error_reason = last_reason
                    error_type = last_type
                    error_details = last_details
                    break
                except Exception as e:
                    relevant = True
                    error_reason = f"Engine {engine_name} is not available: {str(e)}"
                    error_type = "configuration_error"
                    break

            if relevant:
                _append_unavailable_engine(
                    engine_name, error_reason, error_type, error_details
                )

    def _validate_available_image_engines(
        families: List[Any],
        supported_engines: Dict[str, List[Type[Any]]],
        engine_type_label: str,
        engine_markers: Set[str],
        enable_virtual_env: bool,
    ):
        if not families:
            return
        for engine_name, engine_data in list(engine_params.items()):
            if not isinstance(engine_data, list):
                continue
            if engine_name not in supported_engines:
                continue

            matched = False
            error_reason: Optional[str] = None
            error_type: Optional[str] = None
            error_details: Optional[str] = None

            for engine_class in supported_engines[engine_name]:
                try:
                    check_host = getattr(engine_class, "check_host", None)
                    if callable(check_host):
                        (
                            host_ok,
                            host_reason,
                            host_error_type,
                            host_details,
                        ) = _normalize_match_result(
                            check_host(),
                            f"Engine {engine_name} is incompatible with the current host",
                            "host_incompatible",
                        )
                        if not host_ok:
                            _append_unavailable_engine(
                                engine_name,
                                host_reason,
                                host_error_type,
                                host_details,
                            )
                            # Hard host constraints cannot be repaired by
                            # installing dependencies in a virtualenv.
                            matched = True
                            break

                    match_func = getattr(engine_class, "match", None)
                    for family in families:
                        match_res = (
                            match_func(family) if callable(match_func) else False
                        )
                        (
                            is_match,
                            reason,
                            m_err_type,
                            m_details,
                        ) = _normalize_match_result(
                            match_res,
                            f"Engine {engine_name} is not compatible with current {engine_type_label} model or environment",
                            "model_compatibility",
                        )
                        if is_match:
                            matched = True
                            break
                        error_reason = reason or error_reason
                        error_type = m_err_type or error_type
                        error_details = m_details or error_details
                    if matched:
                        check_lib = getattr(engine_class, "check_lib", None)
                        lib_ok, lib_reason, lib_type, lib_details = (
                            _normalize_match_result(
                                check_lib() if callable(check_lib) else True,
                                f"Engine {engine_name} library could not be loaded",
                                "dependency_missing",
                            )
                        )
                        if not lib_ok:
                            if (
                                enable_virtual_env
                                and engine_name.lower() in engine_markers
                            ):
                                # Other classes for this engine may have weaker
                                # requirements. Keep the matched model's reason.
                                for param in engine_data:
                                    param["virtualenv_required"] = True
                                    param["virtualenv_reason"] = lib_reason
                                break
                            _append_unavailable_engine(
                                engine_name, lib_reason, lib_type, lib_details
                            )
                        break
                except Exception as e:
                    _append_unavailable_engine(
                        engine_name,
                        f"Engine {engine_name} is not available: {str(e)}",
                        "configuration_error",
                        None,
                    )
                    break

            if not matched and engine_name in engine_params:
                _append_unavailable_engine(
                    engine_name,
                    error_reason,
                    error_type,
                    error_details,
                )

    if model_type == "LLM":
        from .llm.llm_family import (
            LLM_ENGINES,
            SUPPORTED_ENGINES,
            get_llm_family_by_name,
        )

        if model_name not in LLM_ENGINES:
            return None

        available_engines = deepcopy(LLM_ENGINES[model_name])
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "llm_class")

        llm_family = get_llm_family_by_name(model_name)
        _collect_supported_engines(llm_family, SUPPORTED_ENGINES, "LLM")
        installable_engines = _collect_virtualenv_installable_engines(llm_family)
        match_status = _force_virtualenv_engine_params(
            llm_family,
            SUPPORTED_ENGINES,
            installable_engines,
            engine_params,
            available_params,
            enable_virtual_env,
        )
        _apply_virtualenv_engine_overrides(
            engine_params,
            SUPPORTED_ENGINES,
            installable_engines,
            enable_virtual_env,
            match_status,
        )
        allowed_engines = _collect_virtualenv_engine_markers(llm_family)
        if enable_virtual_env and allowed_engines:
            for engine_name in list(engine_params.keys()):
                if (
                    engine_name.lower() in installable_engines
                    or engine_name in available_engines
                    and engine_name == "Strata"
                ):
                    continue
                engine_params[engine_name] = (
                    f"Engine {engine_name} is not listed in model virtualenv packages."
                )

        return engine_params

    elif model_type == "embedding":
        from .embedding.embed_family import BUILTIN_EMBEDDING_MODELS, EMBEDDING_ENGINES
        from .embedding.embed_family import (
            SUPPORTED_ENGINES as EMBEDDING_SUPPORTED_ENGINES,
        )

        if model_name not in EMBEDDING_ENGINES:
            return None

        available_engines = deepcopy(EMBEDDING_ENGINES[model_name])
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "embedding_class")

        embedding_family_list = BUILTIN_EMBEDDING_MODELS.get(model_name, [])
        embedding_family = embedding_family_list[0] if embedding_family_list else None
        _collect_supported_engines(
            embedding_family, EMBEDDING_SUPPORTED_ENGINES, "embedding"
        )
        engine_markers = _collect_virtualenv_engine_markers(embedding_family)
        match_status = _force_virtualenv_engine_params(
            embedding_family,
            EMBEDDING_SUPPORTED_ENGINES,
            engine_markers,
            engine_params,
            available_params,
            enable_virtual_env,
            param_builder=_build_engine_params_from_specs_by_quantization,
        )
        _apply_engine_host_checks(engine_params, EMBEDDING_SUPPORTED_ENGINES)
        _apply_virtualenv_engine_overrides(
            engine_params,
            EMBEDDING_SUPPORTED_ENGINES,
            engine_markers,
            enable_virtual_env,
            match_status,
        )

        return engine_params

    elif model_type == "rerank":
        from .rerank.rerank_family import BUILTIN_RERANK_MODELS, RERANK_ENGINES
        from .rerank.rerank_family import SUPPORTED_ENGINES as RERANK_SUPPORTED_ENGINES

        if model_name not in RERANK_ENGINES:
            return None

        available_engines = deepcopy(RERANK_ENGINES[model_name])
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "rerank_class")

        from .rerank.core import RerankModelFamilyV2

        rerank_family_list: List[RerankModelFamilyV2] = BUILTIN_RERANK_MODELS.get(
            model_name, []
        )
        rerank_family = rerank_family_list[0] if rerank_family_list else None
        _collect_supported_engines(rerank_family, RERANK_SUPPORTED_ENGINES, "rerank")
        engine_markers = _collect_virtualenv_engine_markers(rerank_family)
        match_status = _force_virtualenv_engine_params(
            rerank_family,
            RERANK_SUPPORTED_ENGINES,
            engine_markers,
            engine_params,
            available_params,
            enable_virtual_env,
            param_builder=_build_engine_params_from_specs_by_quantization,
            class_field="rerank_class",
        )
        _apply_virtualenv_engine_overrides(
            engine_params,
            RERANK_SUPPORTED_ENGINES,
            engine_markers,
            enable_virtual_env,
            match_status,
        )

        return engine_params

    elif model_type == "image":
        from .image import BUILTIN_IMAGE_MODELS
        from .image.custom import get_user_defined_images
        from .image.engine_family import IMAGE_ENGINES
        from .image.engine_family import SUPPORTED_ENGINES as IMAGE_SUPPORTED_ENGINES
        from .image.engine_family import filter_image_engine_runtime_params
        from .image.ocr.ocr_family import OCR_ENGINES
        from .image.ocr.ocr_family import SUPPORTED_ENGINES as OCR_SUPPORTED_ENGINES

        def _get_image_families(model_name: str, is_ocr: bool) -> List[Any]:
            families: List[Any] = []
            if model_name in BUILTIN_IMAGE_MODELS:
                families.extend(BUILTIN_IMAGE_MODELS[model_name])
            families.extend(
                f for f in get_user_defined_images() if f.model_name == model_name
            )
            if is_ocr:
                return [
                    f
                    for f in families
                    if getattr(f, "model_ability", None)
                    and "ocr" in getattr(f, "model_ability")
                ]
            return [
                f
                for f in families
                if not (
                    getattr(f, "model_ability", None)
                    and "ocr" in getattr(f, "model_ability")
                )
            ]

        if model_name in OCR_ENGINES:
            available_engines = deepcopy(OCR_ENGINES[model_name])
            for engine, params in available_engines.items():
                _append_available_engine(engine, params, "ocr_class")
            ocr_families = _get_image_families(model_name, is_ocr=True)
            ocr_engine_markers: Set[str] = set()
            for family in ocr_families:
                ocr_engine_markers |= _collect_virtualenv_engine_markers(family)
            _validate_available_image_engines(
                ocr_families,
                OCR_SUPPORTED_ENGINES,
                "OCR",
                ocr_engine_markers,
                enable_virtual_env,
            )
            _collect_supported_image_engines(ocr_families, OCR_SUPPORTED_ENGINES, "OCR")
            _apply_virtualenv_engine_overrides(
                engine_params,
                OCR_SUPPORTED_ENGINES,
                ocr_engine_markers,
                enable_virtual_env,
            )
            return engine_params

        if model_name not in IMAGE_ENGINES:
            return None

        available_engines = deepcopy(IMAGE_ENGINES[model_name])
        for engine, params in available_engines.items():
            runtime_params = filter_image_engine_runtime_params(
                params, enable_virtual_env=enable_virtual_env
            )
            if isinstance(runtime_params, str):
                _append_unavailable_engine(engine, runtime_params, None, None)
            else:
                _append_available_engine(engine, runtime_params, "image_class")
        image_families = _get_image_families(model_name, is_ocr=False)
        image_engine_markers: Set[str] = set()
        for family in image_families:
            image_engine_markers |= _collect_virtualenv_engine_markers(family)
        _validate_available_image_engines(
            image_families,
            IMAGE_SUPPORTED_ENGINES,
            "image",
            image_engine_markers,
            enable_virtual_env,
        )
        _collect_supported_image_engines(
            image_families, IMAGE_SUPPORTED_ENGINES, "image"
        )
        _apply_virtualenv_engine_overrides(
            engine_params,
            IMAGE_SUPPORTED_ENGINES,
            image_engine_markers,
            enable_virtual_env,
        )

        return engine_params

    elif model_type == "audio":
        from .audio import BUILTIN_AUDIO_MODELS
        from .audio.custom import get_user_defined_audios
        from .audio.engine_family import AUDIO_ENGINES, get_supported_engines_for_model

        if model_name not in AUDIO_ENGINES:
            return None

        available_engines = deepcopy(AUDIO_ENGINES[model_name])
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "audio_class")
        audio_families: List[Any] = list(BUILTIN_AUDIO_MODELS.get(model_name, []))
        audio_families.extend(
            f for f in get_user_defined_audios() if f.model_name == model_name
        )
        supported_audio_engines = get_supported_engines_for_model(audio_families)
        audio_engine_markers: Set[str] = set()
        for family in audio_families:
            audio_engine_markers |= _collect_virtualenv_engine_markers(family)
        _validate_available_image_engines(
            audio_families,
            supported_audio_engines,
            "audio",
            audio_engine_markers,
            enable_virtual_env,
        )
        _collect_supported_image_engines(
            audio_families, supported_audio_engines, "audio"
        )
        _apply_virtualenv_engine_overrides(
            engine_params,
            supported_audio_engines,
            audio_engine_markers,
            enable_virtual_env,
        )

        return engine_params

    elif model_type == "video":
        from .video import BUILTIN_VIDEO_MODELS
        from .video.core import VIDEO_REGISTRY_LOCK
        from .video.engine_family import VIDEO_ENGINES, get_supported_engines_for_model

        with VIDEO_REGISTRY_LOCK:
            if model_name not in VIDEO_ENGINES:
                return None
            available_engines = deepcopy(VIDEO_ENGINES[model_name])
            video_families: List[Any] = list(BUILTIN_VIDEO_MODELS.get(model_name, []))
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "video_class")
        supported_video_engines = get_supported_engines_for_model(video_families)
        video_engine_markers: Set[str] = set()
        for family in video_families:
            video_engine_markers |= _collect_virtualenv_engine_markers(family)
        _validate_available_image_engines(
            video_families,
            supported_video_engines,
            "video",
            video_engine_markers,
            enable_virtual_env,
        )
        _collect_supported_image_engines(
            video_families, supported_video_engines, "video"
        )
        _apply_virtualenv_engine_overrides(
            engine_params,
            supported_video_engines,
            video_engine_markers,
            enable_virtual_env,
        )
        return engine_params

    elif model_type == "world":
        from .world import BUILTIN_WORLD_MODELS
        from .world.engine_family import WORLD_ENGINES, get_supported_engines_for_model

        if model_name not in WORLD_ENGINES:
            return None

        available_engines = deepcopy(WORLD_ENGINES[model_name])
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "world_class")
        world_families: List[Any] = list(BUILTIN_WORLD_MODELS.get(model_name, []))
        supported_world_engines = get_supported_engines_for_model(world_families)
        world_engine_markers: Set[str] = set()
        for family in world_families:
            world_engine_markers |= _collect_virtualenv_engine_markers(family)
        _validate_available_image_engines(
            world_families,
            supported_world_engines,
            "world",
            world_engine_markers,
            enable_virtual_env,
        )
        _collect_supported_image_engines(
            world_families, supported_world_engines, "world"
        )
        _apply_virtualenv_engine_overrides(
            engine_params,
            supported_world_engines,
            world_engine_markers,
            enable_virtual_env,
        )
        _apply_engine_host_checks(engine_params, supported_world_engines)
        return engine_params

    elif model_type == "decision":
        from .decision.core import get_decision_engines

        return get_decision_engines(model_name, bool(enable_virtual_env))

    elif model_type == "3d":
        from .three_d.core import BUILTIN_THREE_D_MODELS, REGISTRY_LOCK
        from .three_d.engine import THREE_D_ENGINES, get_supported_engines_for_model

        with REGISTRY_LOCK:
            if model_name not in THREE_D_ENGINES:
                return None
            available_engines = deepcopy(THREE_D_ENGINES[model_name])
            three_d_families = list(BUILTIN_THREE_D_MODELS.get(model_name, []))
        for engine, params in available_engines.items():
            _append_available_engine(engine, params, "three_d_class")
        supported_three_d_engines = get_supported_engines_for_model(three_d_families)
        three_d_engine_markers: Set[str] = set()
        for family in three_d_families:
            three_d_engine_markers |= _collect_virtualenv_engine_markers(family)
        _validate_available_image_engines(
            three_d_families,
            supported_three_d_engines,
            "3d",
            three_d_engine_markers,
            enable_virtual_env,
        )
        _collect_supported_image_engines(
            three_d_families, supported_three_d_engines, "3d"
        )
        _apply_virtualenv_engine_overrides(
            engine_params,
            supported_three_d_engines,
            three_d_engine_markers,
            enable_virtual_env,
        )
        _apply_engine_host_checks(engine_params, supported_three_d_engines)
        return engine_params

    raise ValueError(
        "Cannot support model_engine for "
        f"{model_type}, only available for LLM, embedding, rerank, image, audio, video, world, 3d, decision"
    )


def generate_model_file_names_with_quantization_parts(
    model_spec: Union["LlamaCppLLMSpecV2", "LlamaCppEmbeddingSpecV1"],
    multimodal_projector: Optional[str] = None,
) -> Tuple[List[str], str, bool]:
    file_names = []
    final_file_name = model_spec.model_file_name_template.format(
        quantization=model_spec.quantization
    )
    need_merge = False

    if (
        model_spec.quantization_parts is None
        or model_spec.quantization not in model_spec.quantization_parts
    ):
        file_names.append(final_file_name)
    elif (
        model_spec.quantization is not None
        and model_spec.quantization in model_spec.quantization_parts
    ):
        parts = model_spec.quantization_parts[model_spec.quantization]
        need_merge = True

        logger.info(
            f"Model {model_spec.model_id} {model_spec.model_format} {model_spec.quantization} has {len(parts)} parts."
        )

        if model_spec.model_file_name_split_template is None:
            raise ValueError(
                f"No model_file_name_split_template for model spec {model_spec.model_id}"
            )

        for part in parts:
            file_name = model_spec.model_file_name_split_template.format(
                quantization=model_spec.quantization, part=part
            )
            file_names.append(file_name)
    if multimodal_projector and not os.path.isabs(multimodal_projector):
        file_names.append(multimodal_projector)
    file_names.extend(getattr(model_spec, "auxiliary_files", None) or ())

    return file_names, final_file_name, need_merge


def merge_cached_files(
    cache_dir: str, input_file_names: List[str], output_file_name: str
):
    # now llama.cpp can find the gguf parts automatically
    # we only need to provide the first part
    # thus we create the symlink to the first part
    symlink_local_file(
        os.path.join(cache_dir, input_file_names[0]), cache_dir, output_file_name
    )

    logger.info(f"Merge complete.")


def flatten_model_src(input_json: dict):
    flattened = []
    base_info = {
        key: value
        for key, value in input_json.items()
        if key not in ("model_src", "model_specs")
    }

    if "model_specs" in input_json:
        for spec in input_json["model_specs"]:
            spec_base = base_info.copy()
            spec_base.update({k: v for k, v in spec.items() if k != "model_src"})
            for model_hub, hub_info in spec["model_src"].items():
                record = spec_base.copy()
                hub_info = hub_info.copy()
                hub_info.pop("model_hub", None)
                record.update(hub_info)
                record["model_hub"] = model_hub
                flattened.append(record)
        return flattened

    for model_hub, hub_info in input_json["model_src"].items():
        record = base_info.copy()
        hub_info = hub_info.copy()
        hub_info.pop("model_hub", None)
        record.update(hub_info)
        record["model_hub"] = model_hub
        flattened.append(record)
    return flattened


def flatten_quantizations(input_json: dict):
    flattened = []

    base_info = {key: value for key, value in input_json.items() if key != "model_src"}

    for model_hub, hub_info in input_json["model_src"].items():
        quantizations = hub_info["quantizations"]

        for quant in quantizations:
            record = base_info.copy()
            record["model_hub"] = model_hub
            record["quantization"] = quant

            for key, value in hub_info.items():
                if key not in ("quantizations", "model_metadata_by_quantization"):
                    if isinstance(value, str) and "{quantization}" in value:
                        try:
                            value = value.format(quantization=quant)
                        except Exception:
                            pass
                    record[key] = value

            if "model_metadata_by_quantization" in hub_info:
                record["model_metadata"] = hub_info[
                    "model_metadata_by_quantization"
                ].get(quant)
            flattened.append(record)
    return flattened


class ModelInstanceInfoMixin(ABC):
    @abstractmethod
    def to_description(self):
        """"""

    @abstractmethod
    def to_version_info(self):
        """"""


def is_flash_attn_available() -> bool:
    """
    Check if flash_attention can be enabled in the current environment.

    Checks the following conditions:
    1. Whether the flash_attn package is installed
    2. Whether CUDA GPU is available
    3. Whether PyTorch supports CUDA
    4. Whether GPU compute capability meets requirements (>= 8.0)

    Returns:
        bool: True if flash_attention can be enabled, False otherwise
    """
    import importlib.util

    # Check if flash_attn is installed
    if importlib.util.find_spec("flash_attn") is None:
        logger.debug("flash_attn package not found")
        return False

    try:
        import torch

        # Check if CUDA is available
        if not torch.cuda.is_available():
            logger.debug("CUDA not available")
            return False

        # Check GPU count
        if torch.cuda.device_count() == 0:
            logger.debug("No CUDA devices found")
            return False

        # Check current GPU compute capability
        # Flash Attention typically requires compute capability >= 8.0 (A100, H100, etc.)
        current_device = torch.cuda.current_device()
        capability = torch.cuda.get_device_capability(current_device)
        major, minor = capability
        compute_capability = major + minor * 0.1

        if compute_capability < 8.0:
            logger.debug(
                f"GPU compute capability {compute_capability} < 8.0, "
                "flash_attn may not work optimally"
            )
            return False

        # Try to import flash_attn core module to verify correct installation
        try:
            import flash_attn

            logger.debug(
                f"flash_attn version: {getattr(flash_attn, '__version__', 'unknown')}"
            )
            return True
        except ImportError as e:
            logger.debug(f"Failed to import flash_attn: {e}")
            return False
    except Exception as e:
        logger.debug(f"Error checking flash_attn availability: {e}")
        return False


def cache_clean(fn):
    @functools.wraps(fn)
    async def _async_wrapper(self, *args, **kwargs):
        import gc

        from ..device_utils import empty_cache

        result = await fn(self, *args, **kwargs)

        gc.collect()
        empty_cache()
        return result

    @functools.wraps(fn)
    def _wrapper(self, *args, **kwargs):
        import gc

        from ..device_utils import empty_cache

        result = fn(self, *args, **kwargs)

        gc.collect()
        empty_cache()
        return result

    if asyncio.iscoroutinefunction(fn):
        return _async_wrapper
    else:
        return _wrapper


def load_downloaded_models_to_dict(
    target_dict: Dict[str, Any], model_type: str, json_filename: str, load_func
):
    """Load downloaded JSON configurations into the specified dictionary.

    Args:
        target_dict: Dictionary to load models into
        model_type: Type of model (e.g., "llm", "embedding", "audio", "image", "rerank")
        json_filename: Name of the JSON file to load
        load_func: Function to load model family from JSON
    """
    from ..constants import XINFERENCE_MODEL_DIR

    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", model_type)
    json_file_path = os.path.join(builtin_dir, json_filename)

    try:
        load_func(json_file_path, target_dict)
    except Exception as e:
        import warnings

        warnings.warn(
            f"Failed to load downloaded {model_type} models from {json_file_path}: {e}"
        )


def load_github_models(
    model_type: str,
    load_model_family_func: Callable[..., None],
) -> Tuple[bool, Any]:
    from ..core.model_catalog import github_catalog_path, read_github_catalog

    complete, records = read_github_catalog(github_catalog_path(model_type))
    if model_type == "llm":
        families: Any = []
        load_model_family_func(records, families, register_metadata=False)
    else:
        families = {}
        load_model_family_func(records, families)
    return complete, families


def apply_github_catalog(
    current: Dict[str, List[Any]],
    downloaded: Dict[str, List[Any]],
    bundled: Dict[str, List[Any]],
    *,
    complete: bool,
    family_key: Optional[Callable[[Any], str]] = None,
) -> Dict[str, List[Any]]:
    """Apply the GitHub snapshot without elevating downloaded model provenance."""
    active = {} if complete else current.copy()
    if not complete and family_key is not None:
        refreshed_families = {
            family_key(model) for models in downloaded.values() for model in models
        }
        for name, models in current.items():
            remaining = [
                model for model in models if family_key(model) not in refreshed_families
            ]
            if remaining:
                active[name] = remaining
            else:
                del active[name]

    for name, models in downloaded.items():
        bundled_by_value = {
            family_identity_key(model): model for model in bundled.get(name, [])
        }
        for model in models:
            model.is_builtin = False
        active[name] = [
            bundled_by_value.get(family_identity_key(model), model) for model in models
        ]
    return active


def model_catalog_priority(model: Any, *, bundled: bool) -> float:
    """Rank catalog entries, preferring bundled entries with no comparable date."""
    timestamp = getattr(model, "updated_at", None)
    if type(timestamp) is int and timestamp >= 0:
        return timestamp
    return math.inf if bundled else -math.inf


def merge_models_by_timestamp(
    built_in_models: Dict[str, List[Any]],
    user_models: Dict[str, List[Any]],
    model_identity_func: Optional[Callable[[Any], Any]] = None,
) -> Dict[str, List[Any]]:
    """Merge bundled and downloaded models using optional updated_at timestamps.

    Args:
        built_in_models: Dictionary of built-in models
        user_models: Dictionary of downloaded models
        model_identity_func: Optional function that distinguishes independently
            versioned variants under the same model name.

    Returns:
        Merged dictionary with the newest comparable entries and bundled
        entries preferred when there is no comparable timestamp.
    """
    if model_identity_func is not None:
        merged_models: Dict[str, List[Any]] = {}
        model_names = dict.fromkeys([*built_in_models, *user_models])
        for model_name in model_names:
            models_by_identity: Dict[Any, List[Tuple[float, Any]]] = {}
            for catalog, bundled in ((built_in_models, True), (user_models, False)):
                for model in catalog.get(model_name, []):
                    models_by_identity.setdefault(
                        model_identity_func(model), []
                    ).append((model_catalog_priority(model, bundled=bundled), model))

            merged_models[model_name] = []
            for models in models_by_identity.values():
                # Variants with the same identity are interchangeable. Keep one
                # newest entry; because built-ins are ordered first, an equal-
                # timestamp downloaded copy does not create a duplicate.
                _, model = max(models, key=lambda candidate: candidate[0])
                merged_models[model_name].append(model)
        return merged_models

    merged_models = {}

    # First, add all built-in models
    for model_name, model_list in built_in_models.items():
        merged_models[model_name] = model_list.copy()

    # Then merge with user models, keeping the latest based on updated_at
    for model_name, user_model_list in user_models.items():
        if model_name not in merged_models:
            # New model from user, just add it
            merged_models[model_name] = user_model_list.copy()
        else:
            # Existing model, need to compare and merge based on updated_at
            built_in_list = merged_models[model_name]

            # Create a mapping of updated_at to model for comparison
            all_models = [
                (model_catalog_priority(model, bundled=True), model)
                for model in built_in_list
            ]
            # A bundled family without a comparable date takes precedence as
            # a whole, including variants that do have a date.
            if any(priority == math.inf for priority, _ in all_models):
                continue

            # Add user models, skipping any value-identical to a model already
            # present. install_models_with_merge reruns on every runtime refresh
            # against the same downloaded JSON, so without this guard a
            # downloaded entry sharing content and updated_at with an existing
            # one keeps re-appending as a duplicate on every call.
            existing_keys = {family_identity_key(model) for _, model in all_models}
            for model in user_model_list:
                key = family_identity_key(model)
                if key in existing_keys:
                    continue
                existing_keys.add(key)
                all_models.append((model_catalog_priority(model, bundled=False), model))

            # Sort by updated_at (newest first) and keep the latest
            all_models.sort(key=lambda x: x[0], reverse=True)

            # Keep the latest version(s) - in case there are multiple with the same updated_at
            latest_updated_at = all_models[0][0]
            latest_models = [
                model
                for updated_at, model in all_models
                if updated_at == latest_updated_at
            ]

            merged_models[model_name] = latest_models

    return merged_models


def install_models_with_merge(
    built_in_dict: Dict[str, Any],
    builtin_json_file: str,
    user_model_type: str,
    user_json_filename: str,
    has_downloaded_models_func,
    load_model_family_func,
    model_identity_func: Optional[Callable[[Any], Any]] = None,
    model_normalize_func: Optional[Callable[[Any, Dict[str, List[Any]]], None]] = None,
    github_family_key: Optional[Callable[[Any], str]] = None,
) -> None:
    """Install models with intelligent merging based on timestamps.

    Args:
        built_in_dict: Dictionary to store built-in models
        builtin_json_file: Path to built-in JSON file (relative to the model module)
        user_model_type: Type of model for user models (e.g., "llm", "embedding")
        user_json_filename: Name of user JSON file
        has_downloaded_models_func: Function to check if user models exist
        load_model_family_func: Function to load model family from JSON
        model_identity_func: Optional function that distinguishes independently
            versioned variants under the same model name.
        model_normalize_func: Optional function that upgrades downloaded model
            metadata before identity and timestamp comparison.
        github_family_key: Replacement key for GitHub records that expand into
            multiple model names.
    """
    import os.path

    # Always load built-in models first to ensure we have the latest models
    # For built-in models, use the path relative to the current model module
    current_dir = os.path.dirname(
        os.path.abspath(load_model_family_func.__code__.co_filename)
    )
    builtin_json_path = os.path.join(current_dir, builtin_json_file)

    # Load and mark into a fresh dict, never built_in_dict directly: a repeat
    # refresh would otherwise mark a downloaded family left over from a prior
    # merge as built-in too, then have it shadow its own correctly-False copy.
    freshly_loaded_builtins: Dict[str, Any] = {}
    load_model_family_func(builtin_json_path, freshly_loaded_builtins)

    # Mark these as vetted built-in models. Loaders may enable trust_remote_code
    # for built-ins without an operator opt-in; user-supplied / downloaded models
    # (loaded below) keep is_builtin=False and stay gated (CWE-94).
    for _specs in freshly_loaded_builtins.values():
        for _family in _specs:
            _family.is_builtin = True

    complete, github_models = load_github_models(
        user_model_type, load_model_family_func
    )
    merged_models = freshly_loaded_builtins
    if not complete and has_downloaded_models_func():
        user_models: Dict[str, Any] = {}
        load_downloaded_models_to_dict(
            user_models, user_model_type, user_json_filename, load_model_family_func
        )

        if model_normalize_func is not None:
            for user_model_list in user_models.values():
                for user_model in user_model_list:
                    model_normalize_func(user_model, freshly_loaded_builtins)

        # Merge models, keeping the latest version based on updated_at
        merged_models = merge_models_by_timestamp(
            freshly_loaded_builtins, user_models, model_identity_func
        )

    if complete or github_models:
        merged_models = apply_github_catalog(
            merged_models,
            github_models,
            freshly_loaded_builtins,
            complete=complete,
            family_key=github_family_key,
        )
    built_in_dict.clear()
    built_in_dict.update(merged_models)


def allow_trust_remote_code(model_family) -> bool:
    """Whether a model may execute code bundled in its repository (auto_map ->
    modeling_*.py via transformers/sentence-transformers/FlagEmbedding).

    Allowed only for vetted built-in model integrations, or when the operator
    opts in with XINFERENCE_TRUST_REMOTE_CODE. User-registered / custom models
    (is_builtin=False) never enable it implicitly, which closes drive-by remote
    code execution through the unauthenticated launch API (CWE-94).
    """
    from ..constants import XINFERENCE_TRUST_REMOTE_CODE

    return bool(XINFERENCE_TRUST_REMOTE_CODE) or bool(
        getattr(model_family, "is_builtin", False)
    )
