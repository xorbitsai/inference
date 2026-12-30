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
"""
Generate the package lists used to build the xinference-pypiserver image.

This script loads the *real* engine-dependency definitions
(``ENGINE_VIRTUALENV_PACKAGES`` etc.) and the *real* marker-filtering logic
(``filter_virtualenv_packages_by_markers``) straight from the xinference
source tree — without installing xinference — so the generated lists can
never drift from what the runtime actually installs. Only ``pydantic``,
``packaging`` and ``orjson`` are needed.

Usage:
    python generate_package_lists.py --platform amd64 --out /tmp/out
    python generate_package_lists.py --platform arm64 --cuda-version 13.0 \
        --src-root /path/to/repo --out /tmp/out

Outputs (under --out):
    engines/<engine>.in         one resolvable requirement set per engine
    engines/<engine>.meta.json  extra index URLs / index strategy per engine
    pins.json                   per-model specs and their additional indexes
    urls.txt                    direct wheel URLs (target arch only)
    git.txt                     unsupported direct references (Git and source archives)
    manifest.json               generation parameters and counts
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform as _platform
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from urllib.parse import unquote, urlsplit

from packaging.requirements import InvalidRequirement, Requirement

PLATFORM_MACHINE = {"amd64": "x86_64", "arm64": "aarch64"}
PADDLE_CPU_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/cpu"

SYSTEM_PLACEHOLDER_RE = re.compile(r"^#system_([a-z0-9_-]+)#$")
ENGINE_MARKER_RE = re.compile(r"#(?:model_)?engine#\s*==\s*['\"]([^'\"]+)['\"]")
XOSCAR_RUNTIME_MARKERS = {"has_cuda", "not has_cuda"}
DIRECT_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
BARE_URL_MARKER_RE = re.compile(r"(https?://\S+)\s+;\s*(.*)")

# Temporarily omit individual model requirements awaiting an upstream release.
# Remove each exception when a compatible candidate is published.
DEFERRED_MODEL_PINS: Dict[Tuple[str, str, Optional[str], str], str] = {}

# Trim this model's separate CUDA stack while its engine requires remote source.
PRUNED_OFFLINE_MODEL_ENGINES = {("Audio8-TTS-Realistic-0.6b", "sglang-omni")}


def load_xinference_modules(src_root: Path) -> Tuple[Any, Any]:
    """
    Load ``xinference.core.utils`` and ``xinference.core.virtual_env_manager``
    from source files without installing the package.
    """

    def _load(name: str, path: Path, is_pkg: bool = False) -> types.ModuleType:
        if is_pkg:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]  # type: ignore[attr-defined]
            sys.modules[name] = module
            return module
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "xinference" or name.startswith("xinference.")
    }
    try:
        pkg_root = src_root / "xinference"
        _load("xinference", pkg_root, is_pkg=True)
        _load("xinference.constants", pkg_root / "constants.py")
        # Stub xinference._compat instead of loading the real module: it drags
        # in openai at import time, while core.utils only needs BaseModel.
        compat = types.ModuleType("xinference._compat")
        try:
            from pydantic.v1 import BaseModel  # pydantic v2, matches _compat
        except ImportError:
            from pydantic import BaseModel  # type: ignore[assignment]
        compat.BaseModel = BaseModel  # type: ignore[attr-defined]
        sys.modules["xinference._compat"] = compat
        _load("xinference.core", pkg_root / "core", is_pkg=True)
        core_utils = _load("xinference.core.utils", pkg_root / "core" / "utils.py")
        venv_manager = _load(
            "xinference.core.virtual_env_manager",
            pkg_root / "core" / "virtual_env_manager.py",
        )
        return core_utils, venv_manager
    finally:
        for name in list(sys.modules):
            if name == "xinference" or name.startswith("xinference."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def iter_virtualenv_settings(
    model_dir: Path,
) -> Iterator[Tuple[str, str, Dict[str, Any]]]:
    """Yield (json_relpath, model_name, settings) for every virtualenv block."""

    def _walk(obj: Any, model_name: str) -> Iterator[Tuple[str, Dict[str, Any]]]:
        if isinstance(obj, dict):
            model_name = obj.get("model_name", model_name)
            virtualenv = obj.get("virtualenv")
            if isinstance(virtualenv, dict) and isinstance(
                virtualenv.get("packages"), list
            ):
                yield model_name, virtualenv
            for value in obj.values():
                yield from _walk(value, model_name)
        elif isinstance(obj, list):
            for item in obj:
                yield from _walk(item, model_name)

    for json_path in sorted(model_dir.rglob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        # Use forward slashes so the emitted source labels are identical across
        # platforms (Path str-ifies with backslashes on Windows), keeping the
        # generated package lists and their tests portable.
        rel = json_path.relative_to(model_dir).as_posix()
        for model_name, settings in _walk(data, "<unknown>"):
            yield rel, model_name, settings


def iter_virtualenv_packages(
    model_dir: Path,
) -> Iterator[Tuple[str, str, List[str]]]:
    """Yield packages without changing the legacy iterator's tuple format."""
    for rel, model_name, settings in iter_virtualenv_settings(model_dir):
        yield rel, model_name, list(settings["packages"])


def classify_spec(spec: str) -> str:
    """Distinguish direct wheels, unsupported sources, and index requirements."""
    candidate = spec.strip()
    if DIRECT_SCHEME_RE.match(candidate) or candidate.startswith(
        ("git+", "hg+", "svn+", "bzr+")
    ):
        target = candidate.split(maxsplit=1)[0]
    elif "@" in candidate:
        try:
            target = Requirement(normalize_mirror_spec(candidate)).url
        except InvalidRequirement:
            return "pin"
    else:
        return "pin"
    if target is None:
        return "pin"
    if target.startswith(("http://", "https://")) and unquote(
        urlsplit(target).path
    ).endswith(".whl"):
        return "url"
    return "source"


def normalize_mirror_spec(spec: str) -> str:
    """Convert mirror requirements to syntax pip can evaluate.

    The offline mirror must carry dependencies for both CPU and CUDA model
    launches. xoscar selects the applicable branch when it creates the model
    virtualenv, but the mirror builder feeds every branch to pip ahead of time.
    Keep both requirements while removing the runtime-only marker.
    """

    candidate = spec.strip()
    requirement, separator, marker = candidate.partition(";")
    if separator and marker.strip().lower() in XOSCAR_RUNTIME_MARKERS:
        return requirement.strip()
    bare_wheel = BARE_URL_MARKER_RE.fullmatch(candidate)
    if bare_wheel is not None:
        # Pip accepts markers on named direct requirements.
        url, marker = bare_wheel.groups()
        filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        if filename.endswith(".whl"):
            name = filename.split("-", 1)[0]
            return f"{name} @ {url} ; {marker}"
    return candidate


def is_dependency_macro(spec: str) -> bool:
    """True for '#xxx_dependencies#' / 'xxx_dependencies' engine macros."""
    name = spec.split(";", 1)[0].strip().lower()
    if name.startswith("#") and name.endswith("#"):
        name = name[1:-1]
    return name.endswith("_dependencies")


def system_placeholder_name(spec: str) -> Optional[str]:
    """Return the bare package name for a '#system_xxx#' placeholder."""
    name = spec.split(";", 1)[0].strip().lower()
    match = SYSTEM_PLACEHOLDER_RE.match(name)
    return match.group(1) if match else None


def engine_file_name(engine: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", engine.lower())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=("amd64", "arm64"))
    parser.add_argument("--cuda-version", default="13.0")
    parser.add_argument(
        "--exclude-engines",
        default="mlx",
        help="comma-separated engine buckets to skip (default: mlx, which is "
        "not usable in the Linux runtime image)",
    )
    parser.add_argument(
        "--exclude-packages",
        default="mlx",
        help="comma-separated case-insensitive substrings; per-model pins "
        "whose package name matches are skipped (default: mlx — MLX-only "
        "models cannot run in the Linux runtime image and their packages "
        "do not resolve for a Linux platform)",
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=None,
        help="repository root containing the xinference package "
        "(default: derived from this script's in-repo location)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # Resolve lazily: inside the image build this script does not live in
    # the repository tree and --src-root is always passed.
    src_root = args.src_root or Path(__file__).resolve().parents[4]

    machine = PLATFORM_MACHINE[args.platform]
    # filter_virtualenv_packages_by_markers consults platform.machine();
    # evaluate markers for the *target* architecture, not the build host.
    _platform.machine = lambda: machine  # type: ignore[assignment]

    core_utils, venv_manager = load_xinference_modules(src_root)
    filter_packages = core_utils.filter_virtualenv_packages_by_markers
    engine_packages: Dict[str, List[str]] = venv_manager.ENGINE_VIRTUALENV_PACKAGES
    engine_format_packages: Dict[str, Dict[str, List[str]]] = getattr(
        venv_manager, "ENGINE_VIRTUALENV_MODEL_FORMAT_PACKAGES", {}
    )
    engine_extra_indexes: Dict[str, List[str]] = (
        venv_manager.ENGINE_VIRTUALENV_EXTRA_INDEX_URLS
    )
    engine_index_strategy: Dict[str, str] = (
        venv_manager.ENGINE_VIRTUALENV_INDEX_STRATEGY
    )
    is_find_links_only_requirement = getattr(
        venv_manager,
        "is_model_find_links_only_requirement",
        lambda _model_name, _spec: False,
    )

    excluded_engines = {
        e.strip().lower() for e in args.exclude_engines.split(",") if e.strip()
    }
    excluded_packages = [
        p.strip().lower() for p in args.exclude_packages.split(",") if p.strip()
    ]

    out = args.out
    (out / "engines").mkdir(parents=True, exist_ok=True)

    urls: Set[str] = set()
    unsupported_sources: Set[str] = set()
    pins: Dict[str, Set[str]] = {}  # spec -> sources
    pin_indexes: Dict[str, List[str]] = {}
    excluded_pins: Set[str] = set()
    find_links_only_pins: Dict[str, Set[str]] = {}
    deferred_model_pins: List[Dict[str, str]] = []
    online_only_model_engines: List[Dict[str, str]] = []

    def _add(
        spec: str, source: str, extra_index_urls: Optional[List[str]] = None
    ) -> None:
        spec = normalize_mirror_spec(spec)
        kind = classify_spec(spec)
        if kind == "url":
            urls.add(spec)
        elif kind == "source":
            unsupported_sources.add(spec)
        else:
            name = spec.split(";", 1)[0].strip().lower()
            if any(pattern in name for pattern in excluded_packages):
                excluded_pins.add(spec)
                return
            pins.setdefault(spec, set()).add(source)
            if extra_index_urls:
                indexes = pin_indexes.setdefault(spec, [])
                for index in extra_index_urls:
                    if index not in indexes:
                        indexes.append(index)

    # ------------------------------------------------------------------
    # Engine buckets: straight from ENGINE_VIRTUALENV_PACKAGES.
    # ------------------------------------------------------------------
    engines_meta: Dict[str, Dict[str, Any]] = {}
    for engine, packages in sorted(engine_packages.items()):
        if engine.lower() in excluded_engines:
            continue
        combined_packages = list(packages)
        for format_packages in engine_format_packages.get(engine, {}).values():
            for package in format_packages:
                if package not in combined_packages:
                    combined_packages.append(package)
        filtered = filter_packages(
            combined_packages, engine, args.cuda_version, "linux"
        )
        specs: List[str] = []
        for spec in filtered:
            if classify_spec(spec) == "pin":
                if spec not in specs:
                    specs.append(spec)
            else:
                _add(spec, "engine:" + engine)
        fname = engine_file_name(engine)
        (out / "engines" / f"{fname}.in").write_text("".join(f"{s}\n" for s in specs))
        meta = {
            "engine": engine,
            "extra_index_urls": engine_extra_indexes.get(engine, []),
            "index_strategy": engine_index_strategy.get(engine),
        }
        (out / "engines" / f"{fname}.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n"
        )
        engines_meta[fname] = meta

    # ------------------------------------------------------------------
    # Per-model concrete specs from the model JSONs.
    # ------------------------------------------------------------------
    model_dir = src_root / "xinference" / "model"
    for rel, model_name, settings in iter_virtualenv_settings(model_dir):
        packages = settings["packages"]
        online_only_engines = settings.get("online_only_engines") or {}
        extra_index_url = settings.get("extra_index_url")
        extra_index_urls = (
            [extra_index_url]
            if isinstance(extra_index_url, str)
            else list(extra_index_url or [])
        )
        find_links = settings.get("find_links") or []
        if isinstance(find_links, str):
            find_links = [find_links]
        concrete = [p for p in packages if not is_dependency_macro(p)]
        candidate_engines: Set[Optional[str]] = {None}
        for pkg in concrete:
            for engine in ENGINE_MARKER_RE.findall(pkg):
                if engine.lower() not in excluded_engines:
                    candidate_engines.add(engine)
        for cand in candidate_engines:
            source = rel + ":" + model_name + (f" ({cand})" if cand else "")
            candidate_indexes = extra_index_urls
            if extra_index_url is None and cand is not None:
                candidate_indexes = engine_extra_indexes.get(cand.lower(), [])
            filtered = filter_packages(list(concrete), cand, args.cuda_version, "linux")
            if cand and (online_only := online_only_engines.get(cand.lower())):
                online_only_model_engines.append(
                    {
                        "model_name": model_name,
                        "engine": cand.lower(),
                        "source": source,
                        "reason": online_only["reason"],
                    }
                )
                # Keep unsupported sources visible without adding them to the mirror.
                for spec in filtered:
                    spec = normalize_mirror_spec(spec)
                    if classify_spec(spec) == "source":
                        unsupported_sources.add(spec)
                continue
            if cand and (model_name, cand.lower()) in PRUNED_OFFLINE_MODEL_ENGINES:
                # Use the worker's check so a switch to a wheel restores mirroring.
                remote_sources = core_utils.find_remote_direct_reference_packages(
                    core_utils.rewrite_direct_url_packages_for_index(filtered)
                )
                if remote_sources:
                    unsupported_sources.update(
                        normalize_mirror_spec(spec) for spec in remote_sources
                    )
                    continue
            for spec in filtered:
                sysname = system_placeholder_name(spec)
                if sysname is not None:
                    spec = sysname
                reason = DEFERRED_MODEL_PINS.get((rel, model_name, cand, spec))
                if reason:
                    deferred_model_pins.append(
                        {"spec": spec, "source": source, "reason": reason}
                    )
                    continue
                # Worker-local Find Links dependencies do not exist on the
                # configured package indexes.  The runtime installs them via a
                # dedicated hook when supplied, so mirroring them here would
                # make an otherwise valid offline image build fail.
                if is_find_links_only_requirement(model_name, spec):
                    find_links_only_pins.setdefault(spec, set()).add(source)
                    continue
                # Paddle's ARM64 wheels are on a Simple project page. Use its
                # parent index for this pin only, not for shared pins like torch.
                indexes = candidate_indexes
                if (
                    spec.startswith("paddlepaddle==")
                    and f"{PADDLE_CPU_INDEX}/paddlepaddle/" in find_links
                ):
                    indexes = [*indexes, PADDLE_CPU_INDEX]
                _add(spec, source, indexes)

    (out / "urls.txt").write_text("".join(f"{u}\n" for u in sorted(urls)))
    (out / "git.txt").write_text(
        "".join(f"{spec}\n" for spec in sorted(unsupported_sources))
    )
    (out / "pins.json").write_text(
        json.dumps(
            [
                {
                    "spec": spec,
                    "sources": sorted(sources),
                    **(
                        {"extra_index_urls": pin_indexes[spec]}
                        if spec in pin_indexes
                        else {}
                    ),
                }
                for spec, sources in sorted(pins.items())
            ],
            indent=2,
        )
        + "\n"
    )
    manifest = {
        "platform": args.platform,
        "machine": machine,
        "cuda_version": args.cuda_version,
        "excluded_engines": sorted(excluded_engines),
        "excluded_pins": sorted(excluded_pins),
        "find_links_only_pins": [
            {"spec": spec, "sources": sorted(sources)}
            for spec, sources in sorted(find_links_only_pins.items())
        ],
        "deferred_model_pins": sorted(
            deferred_model_pins, key=lambda pin: (pin["source"], pin["spec"])
        ),
        "online_only_model_engines": sorted(
            online_only_model_engines, key=lambda item: item["source"]
        ),
        "engines": engines_meta,
        "counts": {
            "engines": len(engines_meta),
            "pins": len(pins),
            "urls": len(urls),
            "git": len(unsupported_sources),
            "find_links_only": len(find_links_only_pins),
            "deferred_model_pins": len(deferred_model_pins),
            "online_only_model_engines": len(online_only_model_engines),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
