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
from pathlib import Path
from typing import Dict, List, Union

from ..._model_catalog import read_model_records
from ...constants import MAX_MESH_INFERENCE_STEPS as MAX_MESH_INFERENCE_STEPS
from ..utils import flatten_model_src, install_models_with_merge
from .core import BUILTIN_THREE_D_MODELS, REGISTRY_LOCK, ThreeDModelFamilyV1
from .engine import THREE_D_ENGINES, generate_engine_config_by_model_name

MAX_MESH_IMAGE_BYTES = 16 * 1024 * 1024
_BUNDLED_MODELS = Path(__file__).resolve().parent / "models"


def get_three_d_model_descriptions() -> Dict[str, List[dict]]:
    with REGISTRY_LOCK:
        return {
            name: [family.to_version_info() for family in families]
            for name, families in BUILTIN_THREE_D_MODELS.items()
        }


def load_model_family_from_json(
    catalog_path: Union[str, List[dict]],
    target_families: Dict[str, List[ThreeDModelFamilyV1]],
) -> None:
    if (
        isinstance(catalog_path, str)
        and Path(catalog_path) == _BUNDLED_MODELS
        and not _BUNDLED_MODELS.exists()
        and not _BUNDLED_MODELS.is_symlink()
    ):
        # Packages with no built-in 3D models may omit this directory.
        return
    for record in read_model_records(catalog_path, __file__):
        for source in flatten_model_src(record):
            family = ThreeDModelFamilyV1(**source)
            target_families.setdefault(family.model_name, []).append(family)


def _has_downloaded_models() -> bool:
    from ...constants import XINFERENCE_MODEL_DIR

    return (Path(XINFERENCE_MODEL_DIR) / "v2/builtin/3d/3d_models.json").is_file()


def register_builtin_model() -> None:
    with REGISTRY_LOCK:
        install_models_with_merge(
            BUILTIN_THREE_D_MODELS,
            str(_BUNDLED_MODELS),
            "3d",
            "3d_models.json",
            _has_downloaded_models,
            load_model_family_from_json,
            model_identity_func=lambda model: (model.model_hub, model.model_name),
        )
        THREE_D_ENGINES.clear()
        for families in BUILTIN_THREE_D_MODELS.values():
            for family in families:
                generate_engine_config_by_model_name(family)
