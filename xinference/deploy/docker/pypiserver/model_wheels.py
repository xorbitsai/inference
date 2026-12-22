# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Resolve independent model requirements and fetch their shared wheels once."""

from __future__ import annotations

import filecmp
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from html import escape
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Set, Tuple
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

# These public CUDA indexes publish small, enumerable project directories.
# Never crawl PyPI or an arbitrary model-provided index.
_PYTORCH_INDEX = re.compile(r"https://download\.pytorch\.org/whl/cu\d+")
_CUDA_INDEX = re.compile(
    r"https://(?:download\.pytorch\.org/whl/cu\d+|"
    r"wheels\.vllm\.ai/\d+\.\d+\.\d+/cu\d+|flashinfer\.ai/whl)"
)


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: List[Dict[str, Optional[str]]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "a" and dict(attrs).get("href"):
            self.links.append(dict(attrs))


def _links(url: str) -> List[Dict[str, Optional[str]]]:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=15) as response:
                body = response.read().decode("utf-8")
            break
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    parser = _Links()
    parser.feed(body)
    parser.close()
    if not parser.links:
        raise ValueError(f"No links at {url}")
    return parser.links


def _cache_project(index: str, name: str, root: Path) -> None:
    url = f"{index}/{name}/"
    page = ["<!DOCTYPE html><html><body>"]
    for attrs in _links(url):
        href = urljoin(url, attrs["href"] or "")
        if urlsplit(href).scheme != "https":
            raise ValueError(f"Invalid package link at {url}")
        attrs["href"] = href
        # Preserve hash fragments and Simple API metadata, including yanks.
        fields = " ".join(
            f'{key}="{escape(value or "", quote=True)}"'
            for key, value in attrs.items()
            if key == "href" or key.startswith("data-")
        )
        page.append(f'<a {fields}>{escape(urlsplit(href).path.split("/")[-1])}</a>')
    page.append("</body></html>")
    project = root / canonicalize_name(name)
    project.mkdir()
    (project / "index.html").write_text("\n".join(page), encoding="utf-8")


def cache_indexes(indexes: Set[str], work: Path) -> Dict[str, str]:
    """Use build-local Simple pages so missing projects need no HTTP requests."""
    cached: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index in sorted(indexes):
            if not _CUDA_INDEX.fullmatch(index):
                continue
            futures: List[Future[None]] = []
            try:
                projects = set()
                for attrs in _links(index + "/"):
                    path = attrs["href"] or ""
                    if index == "https://flashinfer.ai/whl" and not path.startswith(
                        "flashinfer-"
                    ):
                        # The other directories are CUDA variants, not projects.
                        continue
                    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*/", path):
                        raise ValueError(f"Unexpected project path {path!r}")
                    projects.add(path[:-1])
                if not projects or len(projects) > 512:
                    raise ValueError("Unexpected CUDA index size")
                root = Path(tempfile.mkdtemp(dir=work))
                futures = [
                    pool.submit(_cache_project, index, p, root) for p in projects
                ]
                for future in as_completed(futures):
                    future.result()
                cached[index] = root.resolve().as_uri()
                print(f"Cached {len(projects)} projects from {index}", flush=True)
            except (OSError, HTTPException, ValueError) as exc:
                # A partial snapshot is unusable. Leave running requests alone
                # and free the shared workers for the next index.
                for future in futures:
                    future.cancel()
                print(f"WARN: using live index {index}: {exc}", flush=True)
    return cached


def model_indexes(extra: List[str], pytorch_index: str) -> List[str]:
    """Prefer the image's CUDA build when PyTorch indexes tie on version."""
    urls = list(dict.fromkeys([*extra, pytorch_index]))
    # Some ARM64 torchvision/torchaudio releases omit the CUDA suffix.
    # Their cu129 and cu130 builds have identical filenames but different
    # hashes. uv uses index order to break version ties. Keep the other
    # channels available for exact local pins and releases missing on cu130.
    if _PYTORCH_INDEX.fullmatch(pytorch_index):
        for i, url in enumerate(urls):
            if url == pytorch_index:
                break
            if _PYTORCH_INDEX.fullmatch(url):
                urls.remove(pytorch_index)
                urls.insert(i, pytorch_index)
                break
    return urls


class Wheel(NamedTuple):
    name: str
    version: str
    index_url: str


class Plan(NamedTuple):
    spec: str
    indexes: List[str]
    wheels: Set[Wheel]
    unconstrained: bool


def _parse_lock(output: str, origins: Dict[str, str]) -> Set[Wheel]:
    # The annotation identifies which of several CUDA indexes won. A plain
    # name/version pair cannot distinguish republished builds across indexes.
    lines = iter(line.strip() for line in output.splitlines() if line.strip())
    wheels = set()
    for line in lines:
        req = Requirement(line)
        specifiers = list(req.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==" or req.marker:
            raise ValueError(f"Not an exact pin: {line}")
        annotation = next(lines, "")
        if not annotation.startswith("# from "):
            raise ValueError(f"Missing index for {line}")
        index = origins[annotation[len("# from ") :].rstrip("/")]
        version = str(Version(specifiers[0].version))
        wheels.add(Wheel(canonicalize_name(req.name), version, index))
    return wheels


def resolve_pin(
    spec: str,
    constraints: Path,
    indexes: List[str],
    cached: Dict[str, str],
    python_version: str,
    python_platform: str,
    *,
    allow_unconstrained: bool = True,
) -> Tuple[Set[Wheel], bool]:
    """Resolve one pin, retaining the existing pip path for source packages."""
    root_name = canonicalize_name(Requirement(spec).name)
    origins = {indexes[0].rstrip("/"): indexes[0]}
    origins.update({cached.get(url, url).rstrip("/"): url for url in indexes[1:]})
    cmd = [
        "uv",
        "pip",
        "compile",
        "-",
        "--no-header",
        "--no-annotate",
        "--emit-index-annotation",
        "--no-build",
        "--python-version",
        python_version,
        "--python-platform",
        python_platform,
        "--index-strategy",
        "unsafe-best-match",
        "--index-url",
        indexes[0],
    ]
    for url in indexes[1:]:
        cmd.extend(["--extra-index-url", cached.get(url, url)])
    for options in (["-c", str(constraints)], []):
        try:
            proc = subprocess.run(
                cmd + options,
                input=spec + "\n",
                text=True,
                capture_output=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            print(f"WARN: uv resolution timed out for {spec}", flush=True)
            break
        if not proc.returncode:
            try:
                wheels = _parse_lock(proc.stdout, origins)
            except (KeyError, ValueError) as exc:
                print(f"WARN: cannot use uv lock for {spec}: {exc}", flush=True)
                break
            if any(w.name == root_name for w in wheels):
                return wheels, not options
            break
        if (
            not allow_unconstrained
            or proc.returncode != 1
            or "No solution found" not in proc.stderr
        ):
            break
    return set(), False


def torch_versions(dest: Path) -> Set[Version]:
    """Read actual builds, including CUDA local versions, from the wheelhouse."""
    return {parse_wheel_filename(p.name)[1] for p in dest.glob("torch-*.whl")}


def reuse_torch(
    plans: List[Plan],
    dest: Path,
    work: Path,
    index_url: str,
    cached: Dict[str, str],
    python_version: str,
    python_platform: str,
) -> List[Plan]:
    """Avoid a new Torch stack pulled in only by relaxed model resolutions."""
    existing = torch_versions(dest)
    pool = {w for plan in plans for w in plan.wheels}
    versions = sorted(
        existing | {Version(w.version) for w in pool if w.name == "torch"}
    )
    if len(versions) < 2 or versions[-1] in existing:
        return plans
    previous, newest = versions[-2:]
    if previous.public == newest.public:
        return plans

    # A single hard requirement makes the whole stack necessary. Try only the
    # next available version and keep the original plans on any uncertainty.
    result = []
    constraints = work / "constraints-reuse-torch.txt"
    for plan in plans:
        if not any(
            w.name == "torch" and Version(w.version) == newest for w in plan.wheels
        ):
            result.append(plan)
            continue
        name = canonicalize_name(Requirement(plan.spec).name)
        if not plan.unconstrained or name == "torch":
            return plans
        root = next(w for w in plan.wheels if w.name == name)
        constraints.write_text(f"torch=={previous}\n{name}=={root.version}\n")
        wheels, _ = resolve_pin(
            plan.spec,
            constraints,
            [index_url, *plan.indexes],
            cached,
            python_version,
            python_platform,
            allow_unconstrained=False,
        )
        if (
            root not in wheels
            or not wheels <= pool
            or not any(
                w.name == "torch" and Version(w.version) == previous for w in wheels
            )
        ):
            return plans
        result.append(plan._replace(wheels=wheels, unconstrained=False))
    print(
        f"Reusing torch=={previous} instead of torch=={newest} for model pins",
        flush=True,
    )
    return result


def _batches(wheels: Set[Wheel]) -> List[List[Wheel]]:
    # A pip invocation cannot select two versions of the same project.
    groups: Dict[str, List[List[Wheel]]] = defaultdict(list)
    for wheel in sorted(wheels):
        batches = groups[wheel.index_url]
        for batch in batches:
            if len(batch) < 24 and batch[-1].name != wheel.name:
                batch.append(wheel)
                break
        else:
            batches.append([wheel])
    return [batch for batches in groups.values() for batch in batches]


def fetch_wheels(
    wheels: Set[Wheel], dest: Path, pip_download: Callable, env: Dict[str, str]
) -> Set[Wheel]:
    """Stage binary-only downloads independently. Retry missing pins via pip."""
    # Reuse engine downloads just as pip does with a shared --dest. Hard links
    # let pip validate existing files without copying or deleting the originals.
    existing: Dict[Tuple[str, Version], List[Path]] = defaultdict(list)
    for path in dest.glob("*.whl"):
        name, version, _, _ = parse_wheel_filename(path.name)
        existing[(name, version)].append(path)

    def fetch(batch: List[Wheel]) -> Set[Wheel]:
        with tempfile.TemporaryDirectory(dir=dest) as stage:
            folder = Path(stage)
            for wheel in batch:
                for saved in existing.get((wheel.name, Version(wheel.version)), []):
                    (folder / saved.name).hardlink_to(saved)
            proc = pip_download(
                ["--only-binary=:all:", *(f"{w.name}=={w.version}" for w in batch)],
                folder,
                index_url=batch[0].index_url,
                extra_index_urls=[],
                no_deps=True,
                env=env,
            )
            if proc.returncode:
                if len(batch) == 1:
                    return set(batch)
                # Don't force every model sharing an unrelated popular
                # dependency down the pip path when one wheel is missing.
                mid = len(batch) // 2
                return fetch(batch[:mid]) | fetch(batch[mid:])
            expected = {(w.name, Version(w.version)): w for w in batch}
            missing = set(batch)
            for path in folder.glob("*.whl"):
                name, version, _, _ = parse_wheel_filename(path.name)
                if (name, version) not in expected:
                    continue
                missing.discard(expected[(name, version)])
                target = dest / path.name
                # Atomic publication prevents a concurrent source from replacing
                # an identically named wheel with different contents.
                try:
                    target.hardlink_to(path)
                except FileExistsError:
                    if not path.samefile(target) and not filecmp.cmp(
                        path, target, shallow=False
                    ):
                        raise RuntimeError(f"Conflicting wheel contents: {path.name}")
            return missing

    missing: Set[Wheel] = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for failed in pool.map(fetch, _batches(wheels)):
            missing.update(failed)
    return missing
