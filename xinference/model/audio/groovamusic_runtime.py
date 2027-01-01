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

"""Load the separately licensed Producer runtime from a verified source archive."""

import hashlib
import sys
import tempfile
from pathlib import Path

from ...constants import XINFERENCE_HOME
from ..utils import _hf_offline_mode_enabled

_REVISION = "93e17df9332a83ea4ce8ccafe55381a8af42f783"
_SHA256 = "62e20af588de8ad320587ca6ce203622fe7989348649ec46059c7c4598590a08"
_URL = f"https://codeload.github.com/inclusionAI/GroovaMusic/zip/{_REVISION}"


def _verified(path: Path) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == _SHA256


def ensure_groova_runtime() -> None:
    """Import from the original ZIP, which includes the complete research license."""
    import requests
    from filelock import FileLock

    root = Path(XINFERENCE_HOME) / "runtimes" / "groovamusic"
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{_REVISION}.zip"
    with FileLock(str(archive) + ".lock"):
        if not _verified(archive):
            if _hf_offline_mode_enabled():
                raise RuntimeError(
                    f"GroovaMusic needs the verified archive from {_URL} at {archive}"
                )
            with tempfile.TemporaryDirectory(dir=root) as staging:
                download = Path(staging) / archive.name
                with requests.get(_URL, stream=True, timeout=(10, 60)) as response:
                    response.raise_for_status()
                    with download.open("wb") as target:
                        for chunk in response.iter_content(1024 * 1024):
                            target.write(chunk)
                if not _verified(download):
                    raise RuntimeError("GroovaMusic runtime archive SHA-256 mismatch")
                download.replace(archive)

    # Upstream has no Python packaging metadata. zipimport supports the package
    # directly and avoids unpacking executable files into the checkpoint cache.
    source = str(archive / f"GroovaMusic-{_REVISION}")
    if source not in sys.path:
        sys.path.insert(0, source)


def bind_sglang_attention(producer) -> None:
    """Expose each LM's own paged FA2 backend during SGLang graph capture."""
    try:
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
    except ModuleNotFoundError as exc:
        # Upstream's 0.5.10 reads the backend directly from forward_batch.
        if exc.name != "sglang.srt.model_executor.forward_context":
            raise
        return

    # Since 0.5.13 RadixAttention reads the active context instead. Producer
    # owns the forward loop, so no SGLang ModelRunner sets it for us.
    for runtime in producer.model._sglang_runtimes:
        ctx = ForwardContext(attn_backend=runtime.forward_batch.attn_backend)
        runtime.forward = forward_context(ctx)(runtime.forward)
