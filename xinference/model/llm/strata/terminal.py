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

"""Provision Strata Terminal inside the worker's model virtual environment."""

import hashlib
import os
import platform
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import requests
from filelock import FileLock, Timeout
from tqdm.auto import tqdm

from ....constants import XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL

# Pinned from the upstream install-manifest.txt. Terminal ships its own
# Python interpreter and packages, independently of the GPU engine/weights.
_RELEASE = "https://github.com/Niko1221/Strata/releases/download/v0.2.30"
_BUNDLES = {
    ("Darwin", "arm64"): (
        "strata-control-0.1.77-macos-arm64",
        "0bc5d71cad5a5a1ec324878bb16538413d9d5725e549c46a070baafdb90f7566",
    ),
    ("Linux", "x86_64"): (
        "strata-control-0.1.79-linux-x86_64",
        "f64712d2f998e2bbc224d7958eeff73ce8992126d00ec9a64d43a5da8b424997",
    ),
    ("Linux", "aarch64"): (
        "strata-control-0.1.79-linux-aarch64",
        "17c6ddefab7b39f60c961d29d8831874ed29c215a476f05294fdf9818afa40f3",
    ),
}


def _bundle() -> Optional[tuple[str, str]]:
    return _BUNDLES.get((platform.system(), platform.machine().lower()))


def can_install_terminal(venv: Optional[str]) -> bool:
    return bool(venv and not XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL and _bundle())


def find_terminal(venv: Optional[str]) -> Optional[str]:
    if os.name != "posix":
        return None
    # Preserve operator-provided installations, including offline workers.
    executable = shutil.which("strata")
    if executable:
        return os.path.abspath(executable)
    bundle = _bundle()
    if venv and bundle:
        binary = Path(venv) / bundle[0] / "bin" / "strata"
        if binary.is_file() and os.access(binary, os.X_OK):
            return str(binary.absolute())
    return None


def check_install_cancelled() -> None:
    from ...utils import _cancellable_downloaders_var

    downloaders = _cancellable_downloaders_var.get()
    if downloaders and downloaders[-1].cancelled:
        downloaders[-1].raise_error()


@contextmanager
def install_lock(path: Path) -> Iterator[None]:
    lock = FileLock(str(path))
    while True:
        check_install_cancelled()
        try:
            lock.acquire(timeout=0.5)
            break
        except Timeout:
            continue
    try:
        yield
    finally:
        lock.release()


def _unpack_terminal(staging: Path, name: str, expected: str) -> Path:
    archive = staging / "terminal.tar.gz"
    digest = hashlib.sha256()
    with (
        requests.get(
            f"{_RELEASE}/{name}.tar.gz", stream=True, timeout=(10, 30)
        ) as response,
        archive.open("wb") as output,
    ):
        response.raise_for_status()
        # The worker tracks byte progress bars for the launch dialog.
        with tqdm(
            desc=f"{name}.tar.gz",
            total=int(response.headers.get("Content-Length", 0)) or None,
            unit="B",
            unit_scale=True,
        ) as progress:
            for chunk in response.iter_content(64 * 1024):
                check_install_cancelled()
                digest.update(chunk)
                output.write(chunk)
                progress.update(len(chunk))
    if digest.hexdigest() != expected:
        raise RuntimeError(f"Strata Terminal checksum mismatch for {name}")

    root = staging / "bundle"
    with tarfile.open(archive, "r:gz") as package:
        package.extractall(root, filter="data")
    binary = root / "bin" / "strata"
    if not binary.is_file():
        raise RuntimeError(f"Missing bin/strata in {name}")
    binary.chmod(0o755)
    return root


def ensure_terminal(venv: Optional[str]) -> str:
    executable = find_terminal(venv)
    if executable:
        return executable
    bundle = _bundle()
    if not venv or not bundle or XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL:
        raise ValueError(
            "Strata Terminal is unavailable. Enable online model virtual environments "
            "on a supported worker or put strata on the worker's PATH."
        )
    name, digest = bundle
    dest = Path(venv) / name
    with install_lock(dest.parent / f".{name}.lock"):
        executable = find_terminal(venv)
        if executable:
            return executable
        with tempfile.TemporaryDirectory(dir=venv, prefix=".strata-") as tmp:
            root = _unpack_terminal(Path(tmp), name, digest)
            check_install_cancelled()
            root.rename(dest)
        return str(dest.absolute() / "bin" / "strata")
