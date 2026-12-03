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

import hashlib
import json
import logging
import shutil
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple, Union
from urllib.request import urlopen

from filelock import FileLock

from ..cache_manager import CacheManager
from ..utils import ModelArtifactSource, symlink_local_file

if TYPE_CHECKING:
    from .core import ThreeDModelFamilyV1

logger = logging.getLogger(__name__)

_PIPELINE_FILE = "pipeline.json"
_SOURCES_FILE = "pixal3d-sources.json"
_DEPENDENCY_DIR = "dependencies"
_MODEL_NAMES = {
    "sparse_structure_decoder",
    "sparse_structure_flow_model",
    "shape_slat_decoder",
    "shape_slat_flow_model_512",
    "shape_slat_flow_model_1024",
    "tex_slat_decoder",
    "tex_slat_flow_model_1024",
}
# BiRefNet loads dynamic Transformers code. Verify both modules and the config
# that controls which code Transformers imports.
RMBG_SHA256 = {
    "config.json": "c97ea21569daf66b205491a4635147dd3bc42c7c168b89d7d75b53f67ef548ae",
    "BiRefNet_config.py": "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52",
    "birefnet.py": "e499d75224b8819e985e68fb78b7a8e8c99316840474e74e16b5529f03ca2860",
}
# The Hugging Face DINOv3 mirror is the one used by the official inference.py.
# The publisher's Hugging Face repository is gated.
_DEPENDENCIES = {
    "dinov3": (
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "3c276edd87d6f6e569ff0c4400e086807d0f3881",
        ("config.json", "model.safetensors"),
    ),
    "rmbg": (
        "briaai/RMBG-2.0",
        "briaai/RMBG-2.0",
        "6a88d6a65119856a743be87ec1e6bee6f08e1f93",
        (*RMBG_SHA256, "model.safetensors"),
    ),
    "moge": (
        "Ruicheng/moge-2-vitl",
        "Ruicheng/moge-2-vitl",
        "39c4d5e957afe587e04eec59dc2bcc3be5ecd968",
        ("model.pt",),
    ),
}
_NAF_FILE = "naf_release.pth"
_NAF_URL = f"https://github.com/valeoai/NAF/releases/download/model/{_NAF_FILE}"
_NAF_SHA256 = "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f"


def _read_pipeline_config(root: Path) -> Dict[str, Any]:
    with (root / _PIPELINE_FILE).open(encoding="utf-8") as stream:
        config = json.load(stream)
    try:
        models = config["args"]["models"]
        model_names = set(models)
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid Pixal3D pipeline.json") from error
    if not isinstance(models, dict) or not _MODEL_NAMES <= model_names:
        raise ValueError("Pixal3D pipeline.json is missing single-image models")
    # The upstream single-image pipeline loads only these model entries.
    models = {name: stem for name, stem in models.items() if name in _MODEL_NAMES}
    for stem in models.values():
        if not isinstance(stem, str) or "\\" in stem or ":" in stem:
            raise ValueError(f"Invalid Pixal3D checkpoint path: {stem!r}")
        path = PurePosixPath(stem)
        if path.parts[:1] != ("ckpts",) or len(path.parts) < 2 or ".." in path.parts:
            raise ValueError(f"Invalid Pixal3D checkpoint path: {stem!r}")
    config["args"]["models"] = models
    return config


def _checkpoint_files(config: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(
        stem + suffix
        for stem in config["args"]["models"].values()
        for suffix in (".json", ".safetensors")
    )


def _require_files(root: Path, files: Tuple[str, ...]) -> None:
    for filename in files:
        path = root / filename
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing Pixal3D file: {path}")


def _verify_file(path: Path, expected_sha256: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for Pixal3D file: {path}")


def resolve_pipeline_config(model_path: Union[str, Path]) -> Dict[str, Any]:
    """Resolve this pipeline's files from the local cache before loading."""
    root = Path(model_path).absolute()
    config = _read_pipeline_config(root)
    _require_files(root, _checkpoint_files(config))
    dependencies = root / _DEPENDENCY_DIR
    for name, (_, _, _, filenames) in _DEPENDENCIES.items():
        _require_files(dependencies / name, filenames)
    for filename, sha256 in RMBG_SHA256.items():
        _verify_file(dependencies / "rmbg" / filename, sha256)
    naf_path = dependencies / _NAF_FILE
    _verify_file(naf_path, _NAF_SHA256)

    args = config["args"]
    args["models"] = {name: str(root / stem) for name, stem in args["models"].items()}
    args["image_cond_model"]["args"]["model_name"] = str(dependencies / "dinov3")
    args["rembg_model"]["args"]["model_name"] = str(dependencies / "rmbg")
    config["dependencies"] = {
        "moge": str(dependencies / "moge" / "model.pt"),
        "naf": str(naf_path),
    }
    return config


def _download_dependency(
    ms_id: str, hf_id: str, hf_revision: str, files: Tuple[str, ...]
) -> Tuple[str, Dict[str, str]]:
    from modelscope.hub.errors import NotExistError
    from requests.exceptions import HTTPError

    try:
        snapshot = ModelArtifactSource("modelscope").snapshot_download(
            ms_id, revision="master", allow_patterns=list(files)
        )
        _require_files(Path(snapshot), files)
        return snapshot, {"hub": "modelscope", "model_id": ms_id, "revision": "master"}
    except (FileNotFoundError, HTTPError, NotExistError, RuntimeError) as error:
        # retry_snapshot_download wraps the Hub's exception in RuntimeError.
        # Only a missing repository or artifact warrants switching hubs.
        reason = error.__cause__ or error
        missing = isinstance(reason, (NotExistError, FileNotFoundError))
        if isinstance(reason, HTTPError) and reason.response is not None:
            missing = reason.response.status_code == 404
        if not missing:
            raise
        logger.info("Pixal3D dependency %s is unavailable on ModelScope", ms_id)

    snapshot = ModelArtifactSource("huggingface").snapshot_download(
        hf_id, revision=hf_revision, allow_patterns=list(files)
    )
    _require_files(Path(snapshot), files)
    return snapshot, {"hub": "huggingface", "model_id": hf_id, "revision": hf_revision}


def _cache_naf(root: Path) -> None:
    if root.is_file():
        try:
            _verify_file(root, _NAF_SHA256)
            return
        except ValueError:
            logger.warning("Replacing invalid Pixal3D NAF checkpoint at %s", root)
    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = root.with_suffix(".tmp")
    try:
        with urlopen(_NAF_URL, timeout=60) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        _verify_file(temporary, _NAF_SHA256)
        temporary.replace(root)
    finally:
        temporary.unlink(missing_ok=True)


class Pixal3DCacheManager(CacheManager):
    _model_family: "ThreeDModelFamilyV1"

    def get_cache_status(self) -> bool:
        root = Path(self.get_cache_dir())
        if (
            not getattr(self._model_family, "model_uri", None)
            and not (root / _SOURCES_FILE).is_file()
        ):
            return False
        try:
            resolve_pipeline_config(root)
        except (OSError, KeyError, TypeError, ValueError):
            return False
        return True

    def cache(self) -> str:
        root = Path(self.get_cache_dir())
        root.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{root}.lock", preserve_lock_file=True):
            if self.get_cache_status():
                return str(root)
            if getattr(self._model_family, "model_uri", None):
                local_path = self._cache_from_uri(self._model_family)
                resolve_pipeline_config(local_path)
                return local_path

            model_id = self._model_family.model_id
            revision = self._model_family.model_revision
            hub = self._model_family.model_hub
            source = ModelArtifactSource(hub)
            config_snapshot = source.snapshot_download(
                model_id, revision=revision, allow_patterns=[_PIPELINE_FILE]
            )
            config = _read_pipeline_config(Path(config_snapshot))
            main_files = (_PIPELINE_FILE, *_checkpoint_files(config))
            snapshot = source.snapshot_download(
                model_id, revision=revision, allow_patterns=list(main_files)
            )
            _require_files(Path(snapshot), main_files)
            for filename in main_files:
                symlink_local_file(str(Path(snapshot) / filename), str(root), filename)

            sources: Dict[str, Mapping[str, Optional[str]]] = {
                "main": {"hub": hub, "model_id": model_id, "revision": revision}
            }
            for name, (ms_id, hf_id, hf_revision, files) in _DEPENDENCIES.items():
                snapshot, sources[name] = _download_dependency(
                    ms_id, hf_id, hf_revision, files
                )
                dependency_dir = root / _DEPENDENCY_DIR / name
                for filename in files:
                    symlink_local_file(
                        str(Path(snapshot) / filename), str(dependency_dir), filename
                    )
            _cache_naf(root / _DEPENDENCY_DIR / _NAF_FILE)
            sources["naf"] = {"hub": "github", "url": _NAF_URL}
            resolve_pipeline_config(root)
            temporary = root / f"{_SOURCES_FILE}.tmp"
            try:
                temporary.write_text(
                    json.dumps(sources, indent=2) + "\n", encoding="utf-8"
                )
                temporary.replace(root / _SOURCES_FILE)
            finally:
                temporary.unlink(missing_ok=True)
            logger.info("Pixal3D cache sources at %s: %s", root, sources)
            return str(root)
