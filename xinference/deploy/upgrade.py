# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Prepare a package upgrade before the existing component handoff."""

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Optional
from urllib.parse import urlsplit, urlunsplit

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from .process_host import start_process

UPGRADE_INDEX_ENV = "XINFERENCE_UPGRADE_INDEX_URL"
# Local service hosts also reap adopted children. These commands own their
# Popen exit status until their explicit watcher has consumed it.
active_command_pids: set[int] = set()


class _ResolutionError(RuntimeError):
    pass


def validate_upgrade(
    version: Optional[str],
    executable: Optional[str] = None,
    current_version: Optional[str] = None,
) -> None:
    if version is None:
        return
    if executable is not None:
        raise ValueError("Specify either version or python_executable")
    try:
        if not isinstance(version, str) or len(version) > 128:
            raise InvalidVersion(str(version))
        parsed = Version(version)
        if parsed.is_prerelease or parsed.is_devrelease:
            raise InvalidVersion(version)
    except InvalidVersion as error:
        raise ValueError("version must be a stable package version") from error
    if current_version is not None and parsed <= Version(current_version):
        raise ValueError("The upgrade version must be newer than the running version")


def upgrade_index(environment: Dict[str, str]) -> str:
    return (
        environment.get(UPGRADE_INDEX_ENV)
        or environment.get("PIP_INDEX_URL")
        or "https://pypi.org/simple"
    )


def _environment(environment: Dict[str, str]) -> Dict[str, str]:
    # Use the same single source for discovery and installation. Do not inherit
    # project configuration, extra indexes or source-checkout import paths.
    excluded = {
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "__PYVENV_LAUNCHER__",
    }
    allowed_uv = {"UV_CACHE_DIR", "UV_HTTP_TIMEOUT", "UV_NATIVE_TLS", "UV_SYSTEM_CERTS"}
    return {
        **{
            key: value
            for key, value in environment.items()
            if key not in excluded and (not key.startswith("UV_") or key in allowed_uv)
        },
        # Keep index credentials out of the subprocess command line.
        "UV_INDEX_URL": upgrade_index(environment),
    }


def redact_output(text: str) -> str:
    """Keep rewritten project URLs useful without persisting their credentials."""

    def replace(match):
        url = urlsplit(match[0])
        return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))

    return re.sub(r"https?://[^\s<>\"']+", replace, text)


async def _has_resolution_failure(stream: BinaryIO) -> bool:
    heading = b"No solution found when resolving dependencies"
    stream.seek(0)
    overlap = b""
    while chunk := stream.read(8192):
        window = overlap + chunk
        if heading in window:
            return True
        overlap = window[-(len(heading) - 1) :]
        # A failed command can leave a large spool. Keep the service responsive.
        await asyncio.sleep(0)
    return False


async def _command(
    command: list[str],
    environment: Dict[str, str],
    directory: Path,
    report: Callable[..., None],
    timeout: float = 1800,
    capture_all: bool = False,
) -> str:
    # File output works on Windows' selector API loop too, without subprocess
    # transports or a process-lifetime wait on the serving executor.
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        process = await start_process(
            command,
            env=environment,
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=errors if capture_all else subprocess.STDOUT,
        )
        active_command_pids.add(process.pid)
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if time.monotonic() > deadline:
                    raise RuntimeError("Package upgrade command timed out")
                await asyncio.sleep(0.2)
            output.seek(0, os.SEEK_END)
            size = output.tell()
            output.seek(0 if capture_all else max(0, size - 8192))
            raw = output.read().decode(errors="replace")
            errors.seek(0, os.SEEK_END)
            errors.seek(max(0, errors.tell() - 8192))
            diagnostics = errors.read().decode(errors="replace")
            text = redact_output(raw + diagnostics)[-8192:]
            if text.strip():
                report(log=text)
            if process.returncode:
                conflict = await _has_resolution_failure(output) or (
                    capture_all and await _has_resolution_failure(errors)
                )
                error = _ResolutionError if conflict else RuntimeError
                raise error("Package upgrade command failed: " + text[-2000:])
            return raw if capture_all else text
        finally:
            if process.poll() is None:
                import psutil

                with contextlib.suppress(psutil.Error):
                    children = psutil.Process(process.pid).children(recursive=True)
                    for child in reversed(children):
                        with contextlib.suppress(psutil.Error):
                            child.kill()
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            try:
                await asyncio.to_thread(process.wait)
            finally:
                active_command_pids.discard(process.pid)


def _uv() -> str:
    from uv import find_uv_bin

    return find_uv_bin()


async def check_update(
    executable: str,
    current_version: str,
    environment: Dict[str, str],
) -> Dict[str, Any]:
    env = _environment(environment)
    with tempfile.TemporaryDirectory(prefix="xinference-update-") as directory:
        root = Path(directory)
        requirements = root / "requirements.in"
        requirements.write_text("xinference\n")
        result = await _command(
            [
                _uv(),
                "--no-config",
                "pip",
                "compile",
                str(requirements),
                "--no-deps",
                "--no-header",
                "--no-annotate",
                "--prerelease",
                "disallow",
                "--python",
                executable,
                "--no-python-downloads",
                "--refresh",
            ],
            env,
            root,
            lambda **fields: None,
            timeout=60,
        )
    match = re.search(r"^xinference==([^\s;]+)", result, re.MULTILINE)
    if match is None:
        raise RuntimeError("Package source returned no stable Xinference version")
    latest = match[1]
    return {
        "current_version": current_version,
        "latest_version": latest,
        "update_available": Version(latest) > Version(current_version),
    }


MIGRATE = """
import asyncio, inspect, json, sys
from importlib.metadata import distribution
context = json.loads(sys.argv[1])
for entry in distribution('xinference').entry_points:
    if entry.group == 'xinference.migrations':
        result = entry.load()(context)
        if inspect.isawaitable(result):
            asyncio.run(result)
"""

VERIFY = """
import json, sys, xinference
from importlib.metadata import version
from pathlib import Path
from packaging.version import Version
assert Path(xinference.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), 'Xinference was imported outside the target environment'
assert Version(version('xinference')) == Version(sys.argv[1]), 'Installed package version differs from requested version'
assert Version(xinference.__version__) == Version(sys.argv[1]), 'Loaded code version differs from requested version'
"""

PACKAGE_BASELINE = """
import json, sys
from importlib.metadata import distributions, packages_distributions
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
installed = {}
for dist in distributions():
    name = canonicalize_name(dist.metadata['Name'])
    installed.setdefault(name, dist)

def requirements(dist, extra):
    for spec in dist.requires or ():
        requirement = Requirement(spec)
        if requirement.marker is None or requirement.marker.evaluate({'extra': extra}):
            yield requirement

def runtime_dependencies():
    # Model and operator extras are not part of Xinference's base environment.
    # Extras that are active in a base requirement (e.g. jose[cryptography])
    # are followed, but other extras cannot be recovered from installed metadata.
    managed_extras = {'', 'guard'} if sys.argv[1] == 'guard' else {''}
    pending = [('xinference', extra) for extra in managed_extras]
    visited = set()
    while pending:
        name, extra = pending.pop()
        if name not in installed or (name, extra) in visited:
            continue
        visited.add((name, extra))
        for dep in requirements(installed[name], extra):
            dep_name = canonicalize_name(dep.name)
            pending.extend((dep_name, feature) for feature in ('', *dep.extras))

    def constraint(requirement):
        # Markers were already evaluated for the extra; an extra that repeats a
        # base requirement only differs by its marker and adds no constraint.
        return (
            canonicalize_name(requirement.name),
            frozenset(requirement.extras),
            requirement.specifier,
            requirement.url,
        )

    protected = set()
    for name, dist in installed.items():
        # Xinference's own extras select inference engines and integrations, so
        # everything they declare stays pinned, even when the base requirements
        # repeat it. Only a dependency's extra (e.g. modelscope[hub]) that
        # repeats one of its base requirements leaves that requirement movable.
        base = set(requirements(dist, ''))
        repeats = (
            set() if name == 'xinference' else {constraint(dep) for dep in base}
        )
        for extra in dist.metadata.get_all('Provides-Extra', []):
            if (name, extra) not in visited:
                protected.update(
                    canonicalize_name(dep.name)
                    for dep in set(requirements(dist, extra)) - base
                    if constraint(dep) not in repeats
                )
    return sorted({name for name, _ in visited} - protected - {'xinference', 'pip'})

def extension_providers(configured):
    # Distributions that provide configured extensions keep their source pins,
    # even when they are also part of the core dependency graph. None means a
    # configured module cannot be attributed to installed distributions.
    modules = [entry.split(':')[0].strip() for entry in configured.split(',') if entry.strip()]
    owners = packages_distributions()
    providers = set()
    for module in modules:
        names = owners.get(module.split('.')[0])
        if not names:
            return None
        providers.update(canonicalize_name(name) for name in names)
    return providers

packages = {name: dist.version for name, dist in installed.items() if name not in {'xinference', 'pip'}}
try:
    adjustable = runtime_dependencies()
except InvalidRequirement:
    # Unknown metadata cannot establish which dependencies are safe to unlock.
    adjustable = []
providers = extension_providers(sys.argv[2] if len(sys.argv) > 2 else '')
# Keep every source pin when an extension's owner is unclear.
adjustable = [] if providers is None else [name for name in adjustable if name not in providers]
print(json.dumps([packages, adjustable]))
"""

VERIFY_PACKAGES = """
import json, sys
from importlib.metadata import version
from packaging.version import Version
from pathlib import Path
for name, expected in json.loads(Path(sys.argv[1]).read_text()).items():
    if Version(version(name)) != Version(expected):
        raise RuntimeError('Source dependency changed during upgrade: ' + name)
"""


def torch_backend(packages: Dict[str, str]) -> Optional[str]:
    """Route PyTorch wheels by the installed build, never by GPU auto-detection."""
    version = packages.get("torch")
    backend = Version(version).local if version else None
    if backend and re.fullmatch(r"cpu|cu\d+|rocm\d+(?:\.\d+)*|xpu", backend):
        return backend
    return None


def _upgrade_requirements(
    frozen: str, baseline: Dict[str, str], adjustable: set[str]
) -> tuple[str, Dict[str, str]]:
    pins = baseline.copy()
    requirements = []
    for line in frozen.splitlines():
        # Keep editable installs, direct references, local builds and prereleases
        # pinned, even when their package name belongs to the base dependency graph.
        match = re.fullmatch(r"([\w.-]+)==([\w.!+-]+)", line)
        if match:
            name = canonicalize_name(match[1])
            if name in adjustable and match[2] == baseline.get(name):
                installed = Version(match[2])
                if installed.local is None and not installed.is_prerelease:
                    pins.pop(name)
                    line = f"{name}>={installed}"
        requirements.append(line + "\n")
    return "".join(requirements), pins


async def prepare_upgrade(
    version: str,
    component: str,
    executable: str,
    current_version: str,
    environment: Dict[str, str],
    report: Callable[..., None],
) -> str:
    validate_upgrade(version, current_version=current_version)
    from ..constants import XINFERENCE_HOME

    home = Path(XINFERENCE_HOME).resolve()
    root = home / "upgrades" / f"{component}-{uuid.uuid4().hex}"
    root.parent.mkdir(parents=True, exist_ok=True)
    env = _environment(environment)
    uv = _uv()
    guard_enabled = environment.get("XINFERENCE_GUARD_ENABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    preserve_packages = (
        component == "worker"
        or guard_enabled
        or bool(environment.get("XINFERENCE_EXTENSIONS", "").strip())
    )
    try:
        report(status="installing")
        baseline = None
        requirements = None
        constraints = None
        with tempfile.TemporaryDirectory(
            prefix=".upgrade-profile-", dir=root.parent
        ) as temporary:
            profile = Path(temporary)
            if preserve_packages:
                # Try the installed profile first, retaining engine and extension
                # builds, including editable and direct reference installs.
                frozen = await _command(
                    [
                        uv,
                        "--no-config",
                        "pip",
                        "freeze",
                        "--python",
                        executable,
                        "--exclude",
                        "xinference",
                        "--exclude",
                        "pip",
                    ],
                    env,
                    profile,
                    lambda **fields: None,
                    timeout=60,
                    capture_all=True,
                )
                raw = await _command(
                    [
                        executable,
                        "-I",
                        "-c",
                        PACKAGE_BASELINE,
                        "guard" if guard_enabled else "",
                        environment.get("XINFERENCE_EXTENSIONS", ""),
                    ],
                    env,
                    profile,
                    lambda **fields: None,
                    timeout=60,
                    capture_all=True,
                )
                baseline, adjustable = json.loads(raw)
                backend = torch_backend(baseline)
                if backend:
                    from ..core.virtual_env_manager import PYTORCH_PACKAGES

                    pytorch = profile / "pytorch.txt"
                    pytorch.write_text(
                        "".join(
                            f"{name}=={baseline[name]}\n"
                            for name in sorted(PYTORCH_PACKAGES)
                            if name in baseline and Version(baseline[name]).local
                        )
                    )
                    try:
                        # Private/offline mirrors may already serve these
                        # builds. Prefer them before selecting the official
                        # PyTorch backend, which routes only that ecosystem.
                        await _command(
                            [
                                uv,
                                "--no-config",
                                "pip",
                                "compile",
                                str(pytorch),
                                "--no-deps",
                                "--no-header",
                                "--no-annotate",
                                "--python",
                                executable,
                                "--no-python-downloads",
                                "--refresh",
                            ],
                            env,
                            profile,
                            lambda **fields: None,
                            timeout=60,
                        )
                    except RuntimeError:
                        env["UV_TORCH_BACKEND"] = backend
                requirements = profile / "requirements.txt"
                requirements.write_text(frozen)
                constraints = profile / "constraints.txt"
                constraints.write_text(
                    "".join(
                        f"{name}=={version}\n" for name, version in baseline.items()
                    )
                )
            await _command(
                [
                    uv,
                    "--no-config",
                    "venv",
                    "--python",
                    executable,
                    "--no-python-downloads",
                    *(["--system-site-packages"] if preserve_packages else []),
                    str(root),
                ],
                env,
                root.parent,
                report,
            )
            python = str(
                root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            )
            install = [
                uv,
                "--no-config",
                "pip",
                "install",
                "--python",
                python,
                "--prerelease",
                "disallow",
                "--refresh-package",
                "xinference",
            ]
            target = (
                f"xinference{'[guard]' if guard_enabled else ''}=={Version(version)}"
            )
            if requirements is None:
                await _command([*install, target], env, root.parent, report)
            else:
                assert constraints is not None and baseline is not None
                try:
                    await _command(
                        [
                            *install,
                            target,
                            "-r",
                            str(requirements),
                            "-c",
                            str(constraints),
                        ],
                        env,
                        root.parent,
                        report,
                    )
                except _ResolutionError:
                    from ..core.virtual_env_manager import PYTORCH_PACKAGES

                    updated, pins = _upgrade_requirements(
                        frozen, baseline, set(adjustable) - PYTORCH_PACKAGES
                    )
                    if pins == baseline:
                        raise
                    requirements.write_text(target + "\n" + updated)
                    # Existing versions are resolver preferences. Keep exact
                    # constraints for every other package, including packages
                    # that were visible to Python but absent from uv freeze.
                    lock = profile / "resolved.txt"
                    lock.write_text(constraints.read_text())
                    constraints.write_text(
                        "".join(f"{name}=={value}\n" for name, value in pins.items())
                    )
                    await _command(
                        [
                            uv,
                            "--no-config",
                            "pip",
                            "compile",
                            str(requirements),
                            "--constraint",
                            str(constraints),
                            "--output-file",
                            str(lock),
                            "--no-header",
                            "--no-annotate",
                            "--no-strip-extras",
                            "--python",
                            python,
                            "--no-python-downloads",
                            "--prerelease",
                            "disallow",
                            "--refresh-package",
                            "xinference",
                        ],
                        env,
                        profile,
                        lambda **fields: None,
                    )
                    await _command(
                        [*install, "-r", str(lock), "-c", str(constraints)],
                        env,
                        root.parent,
                        report,
                    )
                    await _command(
                        [uv, "--no-config", "pip", "check", "--python", python],
                        env,
                        root.parent,
                        report,
                    )
                    baseline = pins
            await _command(
                [python, "-I", "-c", VERIFY, str(Version(version))],
                env,
                root.parent,
                report,
                timeout=60,
            )
            if baseline is not None:
                baseline_file = profile / "baseline.json"
                baseline_file.write_text(json.dumps(baseline))
                await _command(
                    [python, "-I", "-c", VERIFY_PACKAGES, str(baseline_file)],
                    env,
                    root.parent,
                    report,
                    timeout=60,
                )
        report(status="migrating")
        context = json.dumps(
            {
                "component": component,
                "source_version": current_version,
                "target_version": str(Version(version)),
                "home": str(home),
            }
        )
        await _command([python, "-I", "-c", MIGRATE, context], env, root.parent, report)
        report(status="starting", python_executable=python)
        return python
    except BaseException:
        # This environment has never served requests. Retain successful ones,
        # including after a failed handoff, for diagnostics and manual reuse.
        await asyncio.to_thread(shutil.rmtree, root, True)
        raise
