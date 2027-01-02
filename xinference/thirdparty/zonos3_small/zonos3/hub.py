"""Resolve a zonos3 artifact from a local directory or a Hugging Face repo ID, in the native or the Transformers format.

A Hub repo such as ``Zyphra/ZONOS3-Small`` holds the Transformers checkpoint at its root and the native artifact in
``zonos3/``; only the native files the chosen precision needs are downloaded. A checkpoint that exists only in the
Transformers format (a local directory, or a repo without ``zonos3/``) is converted once into the native layout
(``zonos3.convert.from_transformers``), cached under ``~/.cache/zonos3/artifacts`` and loaded from there.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger("zonos3.hub")

DEFAULT_REPO_ID = "Zyphra/ZONOS3-Small"
NATIVE_FOLDER = "zonos3"  # the native artifact's folder in a Hub repo
SHARED_FILES = (
    "config.json",
    "tokenizer.json",
    "lm_dense.safetensors",
    "refcomp.safetensors",
    "codec_decoder.safetensors",
    "codec_encoder.safetensors",
    "teacher.safetensors",
)
EXPERT_FILES = {
    "q8": "lm_experts_q8.safetensors",
    "bf16": "lm_experts_bf16.safetensors",
    "nvfp4": "lm_experts_nvfp4.safetensors",
}
OPTIONAL_FILES = ("manifest.json", "wave_encoder.safetensors")
TRANSFORMERS_PATTERNS = ("*.json", "*.jinja", "model*.safetensors", "wave_encoder.safetensors")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def required_files(precision: str = "q8") -> tuple[str, ...]:
    """Files an artifact directory must contain to load the engine at ``precision``."""
    if precision not in EXPERT_FILES:
        raise ValueError(f"unsupported precision {precision!r}; expected one of {tuple(EXPERT_FILES)}")
    return (*SHARED_FILES, EXPERT_FILES[precision])


def is_hf_repo_id(artifact: str | Path) -> bool:
    """True if ``artifact`` looks like a Hugging Face ``namespace/name`` repo ID (not a local path)."""
    return isinstance(artifact, str) and bool(_REPO_ID_RE.match(artifact))


def is_transformers_checkpoint(path: Path) -> bool:
    """True if ``path`` holds a Transformers ZONOS3-Small checkpoint (``config.json`` with model_type zonos3_small)."""
    try:
        return json.loads((path / "config.json").read_text()).get("model_type") == "zonos3_small"
    except (OSError, ValueError):
        return False


def _from_transformers(path: Path, precision: str) -> Path:
    from .convert import from_transformers

    return from_transformers(path, precision=precision)


def resolve_artifact(artifact: str | Path = DEFAULT_REPO_ID, *, precision: str = "q8",
                     revision: str | None = None) -> Path:
    """A local native artifact directory for ``artifact``, downloading or converting it when needed.

    Local directories are used as they are (a Transformers checkpoint is converted first) without importing
    ``huggingface_hub`` or touching the network.
    """
    needed = required_files(precision)
    local = Path(artifact).expanduser()
    if local.is_dir():
        return _from_transformers(local, precision) if is_transformers_checkpoint(local) else local
    if not is_hf_repo_id(artifact):
        raise FileNotFoundError(f"artifact directory not found: {artifact}")
    from huggingface_hub import snapshot_download

    log.info("resolving artifact %s (precision=%s, revision=%s) from Hugging Face Hub", artifact, precision, revision)
    allow = [f"{NATIVE_FOLDER}/{name}" for name in (*needed, *OPTIONAL_FILES)]
    native = Path(snapshot_download(repo_id=artifact, revision=revision, allow_patterns=allow)) / NATIVE_FOLDER
    if native.is_dir():
        missing = [name for name in needed if not (native / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Hugging Face repo {artifact!r} (precision={precision!r}) is missing required "
                                    f"artifact file(s) in {NATIVE_FOLDER}/: {', '.join(missing)}")
        return native
    snap = Path(snapshot_download(repo_id=artifact, revision=revision, allow_patterns=list(TRANSFORMERS_PATTERNS)))
    if not is_transformers_checkpoint(snap):
        raise FileNotFoundError(f"Hugging Face repo {artifact!r} has neither a {NATIVE_FOLDER}/ artifact nor a "
                                f"Transformers ZONOS3-Small checkpoint")
    log.info("%s has no %s/ folder: converting its Transformers checkpoint", artifact, NATIVE_FOLDER)
    return _from_transformers(snap, precision)
