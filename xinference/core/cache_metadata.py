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
import os
from logging import getLogger
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple, cast
from weakref import WeakValueDictionary

from .cache_tracker import cache_model_type

logger = getLogger(__name__)
_cache_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
uncertain_cache_workers: Set[str] = set()


def cache_operation_lock(address: str) -> asyncio.Lock:
    """Share the cache guard with a supervisor using this worker's registry."""
    lock = _cache_locks.get(address)
    if lock is None:
        lock = _cache_locks[address] = asyncio.Lock()
    return lock


from ..constants import XINFERENCE_ENABLE_VIRTUAL_ENV


def tag_model_type(
    version_info: Dict[str, List[Dict]], model_type: str
) -> Dict[str, List[Dict]]:
    for versions in version_info.values():
        for version in versions:
            version["model_type"] = model_type
    return version_info


async def publish_registered_cache(
    tracker: Any,
    address: str,
    model_type: str,
    model_spec: Any,
    generate_versions: Callable[[Any], Dict[str, List[Dict]]],
) -> None:
    try:
        if tracker is None:
            uncertain_cache_workers.add(address)
        else:
            await tracker.record_model_version(
                tag_model_type(generate_versions(model_spec), model_type), address
            )
    except asyncio.CancelledError:
        uncertain_cache_workers.add(address)
        raise
    except Exception:
        uncertain_cache_workers.add(address)
        logger.warning(
            "Failed to record cache ownership for %s",
            model_spec.model_name,
            exc_info=True,
        )


async def call_typed_cache_tracker(method, model_name: str, model_type: Optional[str]):
    if model_type is not None:
        try:
            return await method(model_name, model_type=model_type)
        except TypeError as exc:
            if "unexpected keyword argument 'model_type'" not in str(exc):
                raise
    return await method(model_name)


def get_custom_registration(model_type: str, model_name: str) -> Any:
    from ..model.custom import RegistryManager

    kind = model_type.lower()
    if kind in ("video", "world"):
        return None  # These families have no custom registry.
    return RegistryManager.get_registry(kind).find_model(model_name)


def _registered_cache_paths(
    spec: Any, kind: str, generate: Callable[[Any], Dict[str, List[Dict]]]
) -> Set[str]:
    if kind in ("embedding", "rerank"):
        # Inventory lists a subset of variants for these families. A
        # registration can still use another spec's cache entry.
        return {
            spec.copy(update={"model_specs": [variant]}).to_version_info()[
                "model_file_location"
            ]
            for variant in spec.model_specs
        }
    return {
        path
        for rows in generate(spec).values()
        for row in rows
        if (path := row.get("model_file_location"))
    }


def get_other_custom_cache_paths(
    registrations: Dict[str, Tuple], model_name: str, model_type: str
) -> Set[str]:
    from ..model.custom import RegistryManager
    from ..model.utils import parse_uri

    paths: Set[str] = set()
    for kind, (_, _, _, generate) in registrations.items():
        if kind in ("video", "world"):
            continue
        for spec in RegistryManager.get_registry(kind.lower()).get_custom_models():
            if (spec.model_name, kind.lower()) == (model_name, model_type.lower()):
                continue
            paths.update(_registered_cache_paths(spec, kind, generate))
            variants = [spec, *(getattr(spec, "model_specs", None) or ())]
            if kind == "image" and spec.controlnet:
                from ..model.image.cache_manager import ImageCacheManager

                variants.extend(spec.controlnet)
                paths.update(
                    ImageCacheManager(cn).get_cache_dir() for cn in spec.controlnet
                )
            # A live URI can name the shared cache entry before the consumer
            # has created or published a cache entry of its own.
            for variant in variants:
                uri = getattr(variant, "model_uri", None)
                if uri:
                    scheme, path = parse_uri(uri)
                    if scheme == "file" and os.path.isabs(path):
                        paths.add(path)
    return paths


def _is_stale_controlnet_link(
    link: str, uris: Set[str], owners: List[Tuple[str, Any]]
) -> bool:
    from pathlib import Path

    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.file_download import REGEX_COMMIT_HASH, repo_folder_name

    from ..model.utils import parse_uri
    from .worker import WorkerActor

    if not uris or not (os.path.islink(link) or WorkerActor._is_cache_junction(link)):
        return False
    try:
        entry = os.lstat(link)
        target = os.path.realpath(link, strict=True)
    except (FileNotFoundError, NotADirectoryError):
        return False
    if not any(
        scheme == "file"
        and os.path.isabs(source)
        and os.path.exists(source)
        and os.path.samefile(target, source)
        and not WorkerActor._cache_paths_overlap([link], [source])
        for scheme, source in map(parse_uri, uris)
    ):
        return False
    for path, owner in owners:
        if not entry.st_ino or not os.path.lexists(path):
            return False
        if not os.path.samestat(entry, os.lstat(path)):
            return False
        # A pinned snapshot can itself link to storage outside the repository.
        if (
            owner.model_hub != "huggingface"
            or getattr(owner, "model_uri", None)
            or not REGEX_COMMIT_HASH.fullmatch(owner.model_revision or "")
        ):
            return False
        config = owner.cache_config or {}
        name = repo_folder_name(repo_id=owner.model_id, repo_type="model")
        roots = {
            config.get("cache_dir") or HF_HUB_CACHE,
            WorkerActor._download_cache_roots_by_hub()["huggingface"],
        }
        downloads: List[str] = []
        for root in roots:
            repo = Path(root).expanduser() / name
            downloads.extend(
                (str(repo), str(repo / "snapshots" / owner.model_revision))
            )
        if config.get("local_dir"):
            downloads.append(os.path.expanduser(config["local_dir"]))
        if WorkerActor._cache_paths_overlap([target], downloads):
            return False
    return os.path.samestat(entry, os.lstat(link))


async def unregister_registered_cache(
    tracker: Any,
    address: str,
    registrations: Dict[str, Tuple],
    model_type: str,
    model_name: str,
    *,
    expected_spec: Any = None,
    inventory_pending: bool = False,
) -> None:
    """Retire a registration while the caller holds its publication guard."""
    from .worker import WorkerActor

    _, _, unregister, generate = registrations[model_type]
    spec = get_custom_registration(model_type, model_name)
    if expected_spec is not None and spec is not expected_spec:
        return

    links: Dict[str, str] = {}
    uris: Dict[str, Set[str]] = {}
    if (
        spec is not None
        and model_type != "flexible"  # This family reports the user's source directly.
        and not inventory_pending
        and address not in uncertain_cache_workers
    ):
        try:
            from ..model.image.cache_manager import ImageCacheManager

            cache_dir = ImageCacheManager.get_cache_dir_for_family
            paths = _registered_cache_paths(spec, model_type, generate)
            if model_type == "image":
                for family in (spec, *(spec.controlnet or ())):
                    if uri := getattr(family, "model_uri", None):
                        uris.setdefault(cache_dir(family), set()).add(uri)
            links = {
                path: WorkerActor._cache_removal_entry(path)
                for path in paths | uris.keys()
                if os.path.islink(path) or WorkerActor._is_cache_junction(path)
            }
        except Exception:
            logger.debug(
                "Cannot identify the cache entry for %s", model_name, exc_info=True
            )

    try:
        unregister(model_name, False)
        if tracker is None:
            uncertain_cache_workers.add(address)
            return
        try:
            await tracker.unregister_worker_model_version(
                address, model_name, model_type
            )
        except AttributeError as exc:
            if "has no attribute 'unregister_worker_model_version'" not in str(exc):
                raise
            await call_typed_cache_tracker(
                tracker.unregister_model_version, model_name, model_type
            )
            return
    except Exception:
        uncertain_cache_workers.add(address)
        raise

    if not links:
        return
    try:
        from ..model.custom import RegistryManager
        from ..model.image.custom import ImageModelRegistry

        other_paths = {
            row["model_file_location"]
            for row in await tracker.list_cached_models(address)
        }
        if not all(other_paths):
            return
        other_paths.update(
            get_other_custom_cache_paths(registrations, model_name, model_type)
        )
        other_paths.update(
            row["model_file_location"]
            for name, rows in get_model_version_infos().items()
            for row in rows
            if (name, cache_model_type(row)) != (model_name, model_type.lower())
            and row.get("model_file_location")
        )
        registry = cast(ImageModelRegistry, RegistryManager.get_registry("image"))
        checkpoints: List[Tuple[str, Any]] = []
        for family in registry.get_builtin_model_families():
            other_paths.update(registry._get_primary_cache_dirs(family))
            checkpoints.extend((cache_dir(cn), cn) for cn in family.controlnet or ())
        for path, link in links.items():
            if WorkerActor._cache_paths_overlap([link], list(other_paths)):
                continue
            owners = [
                (reserved, cn)
                for reserved, cn in checkpoints
                if WorkerActor._cache_paths_overlap([link], [reserved])
            ]
            if owners:
                if not _is_stale_controlnet_link(link, uris.get(path, set()), owners):
                    continue
            elif path not in paths:
                continue
            if WorkerActor._is_cache_junction(link):
                os.rmdir(link)
            elif os.path.islink(link):
                os.unlink(link)
    except Exception:
        logger.warning(
            "Could not retire the cache link for %s", model_name, exc_info=True
        )


def get_model_version_infos() -> Dict[str, List[Dict]]:
    from ..model.audio import get_audio_model_descriptions
    from ..model.decision import get_decision_model_descriptions
    from ..model.embedding import get_embedding_model_descriptions
    from ..model.flexible import get_flexible_model_descriptions
    from ..model.image import get_image_model_descriptions
    from ..model.llm import get_llm_version_infos
    from ..model.rerank import get_rerank_model_descriptions
    from ..model.three_d import get_three_d_model_descriptions
    from ..model.video import get_video_model_descriptions
    from ..model.world import get_world_model_descriptions

    result: Dict[str, List[Dict]] = {}
    for model_type, get_versions in (
        ("LLM", get_llm_version_infos),
        ("embedding", get_embedding_model_descriptions),
        ("rerank", get_rerank_model_descriptions),
        ("decision", get_decision_model_descriptions),
        ("image", get_image_model_descriptions),
        ("audio", get_audio_model_descriptions),
        ("video", get_video_model_descriptions),
        ("world", get_world_model_descriptions),
        ("3d", get_three_d_model_descriptions),
        ("flexible", get_flexible_model_descriptions),
    ):
        for name, versions in tag_model_type(get_versions(), model_type).items():
            result.setdefault(name, []).extend(versions)
    return result


def get_cached_model_engines(
    model_name: str,
    model_type: str,
    model_version: str,
    engine_params: Optional[Dict[str, Any]],
    *,
    enable_virtual_env: bool = XINFERENCE_ENABLE_VIRTUAL_ENV,
) -> Optional[List[str]]:
    """Match a cached artifact against discovery on the worker owning its files."""
    if engine_params is None:
        return None
    engines = []
    for engine, params in engine_params.items():
        # Unavailable engines contain an explanatory string instead of specs.
        if not isinstance(params, list):
            continue
        for param in params:
            if param.get("model_name") != model_name:
                continue
            if model_type == "LLM":
                from ..model.llm.utils import get_model_version

                versions = [
                    get_model_version(
                        model_name,
                        param["model_format"],
                        param["model_size_in_billions"],
                        quantization,
                    )
                    for quantization in param["quantizations"]
                ]
                matches = model_version in versions
            elif model_type == "embedding":
                # Engine entries identify format and quantization; token limit
                # and vector dimensions belong to the model, not the engine.
                suffix = f"--{param['model_format']}--{param['quantization']}"
                matches = model_version.startswith(
                    f"{model_name}--"
                ) and model_version.endswith(suffix)
            elif model_type == "audio":
                from ..model.audio import BUILTIN_AUDIO_MODELS
                from ..model.audio.core import match_audio
                from ..model.audio.custom import get_user_defined_audios

                families = list(BUILTIN_AUDIO_MODELS.get(model_name, []))
                families.extend(
                    family
                    for family in get_user_defined_audios()
                    if family.model_name == model_name
                )
                matches = False
                for candidate in families:
                    if model_version != (candidate.cache_name or candidate.model_name):
                        continue
                    try:
                        family = match_audio(
                            model_name,
                            download_hub=cast(
                                Literal[
                                    "huggingface",
                                    "modelscope",
                                    "openmind_hub",
                                    "csghub",
                                ],
                                candidate.model_hub,
                            ),
                            model_engine=engine,
                            quantization=candidate.quantization,
                        )
                    except ValueError:
                        # Discovery can offer an engine without this quantization.
                        continue
                    if model_version == (family.cache_name or family.model_name):
                        matches = True
                        break
            elif model_type == "video":
                from ..model.video import BUILTIN_VIDEO_MODELS
                from ..model.video.core import VIDEO_REGISTRY_LOCK

                # Cache metadata must not depend on the selected download hub.
                with VIDEO_REGISTRY_LOCK:
                    families = list(BUILTIN_VIDEO_MODELS.get(model_name, []))
                matches = any(
                    (family.engine or "").lower() == engine.lower()
                    and model_version == (family.cache_name or family.model_name)
                    for family in families
                )
            elif model_type == "image":
                from ..model.image.minimax_h3 import (
                    MINIMAX_H3_IMAGE_NAME,
                    parse_native_cache_version,
                )
                from ..model.image.utils import OCRIA_MODEL_NAMES

                if model_name == MINIMAX_H3_IMAGE_NAME:
                    native_version = parse_native_cache_version(model_version)
                    matches = (
                        native_version[0].lower() == engine.lower()
                        if native_version
                        else model_version == MINIMAX_H3_IMAGE_NAME
                        and engine.lower() == "diffusers"
                    )
                elif model_name in OCRIA_MODEL_NAMES and model_version != model_name:
                    from .utils import parse_model_version

                    _, _, model_format, *quantizations = parse_model_version(
                        model_version, model_type
                    )
                    quantization = quantizations[0] if quantizations else None
                    matches = (
                        param.get("model_format") == model_format
                        and param.get("quantization") == quantization
                    )
                else:
                    # ControlNet versions share the base model's engine.
                    matches = model_version == model_name or model_version.startswith(
                        f"{model_name}--"
                    )
            elif model_type == "decision":
                from ..model.decision.core import (
                    decision_engine_error,
                    get_decision_family,
                )

                decision_family = get_decision_family(model_name)
                matches = decision_family is not None and any(
                    spec.cache_name == model_version
                    and engine in spec.engines
                    and spec.model_format == param.get("model_format")
                    and spec.quantization == param.get("quantization")
                    # Discovery merges MLX rows across different backend packages.
                    and (
                        engine != "MLX"
                        or decision_engine_error(
                            engine, spec, check_package=not enable_virtual_env
                        )
                        is None
                    )
                    for spec in decision_family.model_specs
                )
            elif model_type == "3d":
                from ..model.three_d.core import BUILTIN_THREE_D_MODELS, REGISTRY_LOCK

                with REGISTRY_LOCK:
                    matches = any(
                        family.cache_name == model_version
                        and family.model_engine == engine
                        for family in BUILTIN_THREE_D_MODELS.get(model_name, [])
                    )
            else:
                matches = model_version == model_name
            if matches:
                engines.append(engine)
                break
    return engines
