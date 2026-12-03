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
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from ..cache_manager import CacheManager

if TYPE_CHECKING:
    from .core import ThreeDModelFamilyV1

_PIPELINE_FILE = "pipeline.json"
_DECODER_REPO = "microsoft/TRELLIS-image-large"
_DEPENDENCY_DIR = "dependencies"
_TRANSFORMERS_COMPONENTS = {
    "image_cond_model": (
        "DinoV3FeatureExtractor",
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        {"config.json", "model.safetensors", "preprocessor_config.json"},
    ),
    "rembg_model": (
        "BiRefNet",
        "briaai/RMBG-2.0",
        {
            "BiRefNet_config.py",
            "birefnet.py",
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
        },
    ),
}
_CHECKPOINT_NAMES = {
    "sparse_structure_decoder",
    "sparse_structure_flow_model",
    "shape_slat_decoder",
    "shape_slat_flow_model_512",
    "shape_slat_flow_model_1024",
    "tex_slat_decoder",
    "tex_slat_flow_model_512",
    "tex_slat_flow_model_1024",
}
_CHECKPOINT_STEM = re.compile(r"ckpts/[A-Za-z0-9][A-Za-z0-9_.-]*")


def _read_pipeline(root: Path) -> dict:
    path = root / _PIPELINE_FILE
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Cannot read TRELLIS.2 pipeline configuration {path}"
        ) from error
    if (
        not isinstance(config, dict)
        or config.get("name") != "Trellis2ImageTo3DPipeline"
        or not isinstance(config.get("args"), dict)
    ):
        raise ValueError(f"Invalid TRELLIS.2 pipeline configuration {path}")
    models = config["args"].get("models")
    if not isinstance(models, dict) or not _CHECKPOINT_NAMES.issubset(models):
        raise ValueError(f"Missing TRELLIS.2 checkpoint references in {path}")
    return config


def _checkpoint_source(reference: str) -> tuple[Optional[str], str]:
    if isinstance(reference, str):
        prefix = _DECODER_REPO + "/"
        repo_id = _DECODER_REPO if reference.startswith(prefix) else None
        stem = reference[len(prefix) :] if repo_id else reference
        if _CHECKPOINT_STEM.fullmatch(stem):
            return repo_id, stem
    raise ValueError(f"Invalid TRELLIS.2 checkpoint reference: {reference!r}")


def _pipeline_files(config: dict) -> dict[Optional[str], set[str]]:
    args = config["args"]
    files: dict[Optional[str], set[str]] = {None: {_PIPELINE_FILE}}
    for reference in args["models"].values():
        repo_id, stem = _checkpoint_source(reference)
        files.setdefault(repo_id, set()).update((f"{stem}.json", f"{stem}.safetensors"))
    for component, (class_name, repo_id, required) in _TRANSFORMERS_COMPONENTS.items():
        entry = args.get(component)
        if (
            not isinstance(entry, dict)
            or entry.get("name") != class_name
            or not isinstance(entry.get("args"), dict)
            or entry["args"].get("model_name") != repo_id
        ):
            raise ValueError(f"Invalid TRELLIS.2 dependency reference: {component}")
        files.setdefault(repo_id, set()).update(required)
    return files


def _local_repository(root: Path, repo_id: Optional[str]) -> Path:
    return root / _DEPENDENCY_DIR / repo_id if repo_id else root


def _missing_files(root: Path, files: set[str]) -> list[str]:
    return [
        name
        for name in sorted(files)
        if not (path := root / name).is_file() or path.stat().st_size == 0
    ]


def resolve_pipeline_config(model_path: Union[str, Path]) -> dict:
    """Resolve the upstream config using only model files already on disk."""
    root = Path(model_path).resolve()
    config = _read_pipeline(root)
    for repo_id, files in _pipeline_files(config).items():
        path = _local_repository(root, repo_id)
        missing = _missing_files(path, files)
        if missing:
            raise ValueError(f"Missing TRELLIS.2 files in {path}: {', '.join(missing)}")

    args = config["args"]
    for component, reference in args["models"].items():
        checkpoint_repo, stem = _checkpoint_source(reference)
        args["models"][component] = str(_local_repository(root, checkpoint_repo) / stem)
    for component, (_, transformer_repo, _) in _TRANSFORMERS_COMPONENTS.items():
        args[component]["args"]["model_name"] = str(
            _local_repository(root, transformer_repo)
        )
    return config


class Trellis2CacheManager(CacheManager):
    _model_family: "ThreeDModelFamilyV1"

    def get_cache_status(self) -> bool:
        try:
            resolve_pipeline_config(self.get_cache_dir())
        except (OSError, ValueError):
            return False
        return True

    def _download_snapshot(
        self, repo_id: str, revision: Optional[str], files: set[str]
    ) -> Path:
        from ..utils import ModelArtifactSource

        directory = Path(
            ModelArtifactSource(self._model_family.model_hub).snapshot_download(
                repo_id, revision=revision, allow_patterns=sorted(files)
            )
        ).resolve()
        missing = _missing_files(directory, files)
        if missing:
            raise ValueError(
                f"Missing TRELLIS.2 files in {repo_id}@{revision}: {', '.join(missing)}"
            )
        return directory

    def cache(self) -> str:
        from filelock import FileLock

        from ..utils import symlink_local_file

        root = Path(self.get_cache_dir())
        root.parent.mkdir(parents=True, exist_ok=True)
        revision = self._model_family.model_revision
        dependency_revision = (
            "master" if self._model_family.model_hub == "modelscope" else "main"
        )
        with FileLock(f"{root}.lock", preserve_lock_file=True):
            if self.get_cache_status():
                return str(root)
            if _missing_files(root, {_PIPELINE_FILE}):
                snapshot = self._download_snapshot(
                    self._model_family.model_id, revision, {_PIPELINE_FILE}
                )
                symlink_local_file(
                    str(snapshot / _PIPELINE_FILE), str(root), _PIPELINE_FILE
                )

            config = _read_pipeline(root)
            for repo_id, files in _pipeline_files(config).items():
                path = _local_repository(root, repo_id)
                missing = _missing_files(path, files)
                if not missing:
                    continue
                if repo_id is None:
                    snapshot = self._download_snapshot(
                        self._model_family.model_id, revision, files
                    )
                    for name in missing:
                        symlink_local_file(str(snapshot / name), str(root), name)
                else:
                    snapshot = self._download_snapshot(
                        repo_id, dependency_revision, files
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.is_symlink():
                        path.unlink()
                    # Keep shared auxiliary snapshots in their Hub cache.
                    # Cache cleanup traverses regular directories only.
                    path.symlink_to(snapshot, target_is_directory=True)
            resolve_pipeline_config(root)
        return str(root)
