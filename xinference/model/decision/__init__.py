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
from ..utils import flatten_model_src, install_models_with_merge
from .core import BUILTIN_DECISION_MODELS, DecisionFamily

_BUNDLED_MODELS = Path(__file__).resolve().parent / "models"


def load_model_family_from_json(
    catalog_path: Union[str, List[dict]], target: Dict[str, List[DecisionFamily]]
) -> None:
    for row in read_model_records(catalog_path, __file__):
        family = DecisionFamily(
            **{
                **row,
                "model_specs": [
                    source
                    for spec in row["model_specs"]
                    for source in flatten_model_src(
                        {**spec, "model_name": row["model_name"]}
                    )
                ],
            }
        )
        target.setdefault(family.model_name, []).append(family)


def _has_downloaded_models() -> bool:
    from ...constants import XINFERENCE_MODEL_DIR

    return (
        Path(XINFERENCE_MODEL_DIR) / "v2/builtin/decision/decision_models.json"
    ).is_file()


def register_builtin_model() -> None:
    install_models_with_merge(
        BUILTIN_DECISION_MODELS,
        str(_BUNDLED_MODELS),
        "decision",
        "decision_models.json",
        _has_downloaded_models,
        load_model_family_from_json,
    )


def get_decision_model_descriptions() -> Dict[str, List[dict]]:
    descriptions: Dict[str, List[dict]] = {
        model_name: [spec.to_version_info() for spec in families[0].model_specs]
        for model_name, families in BUILTIN_DECISION_MODELS.items()
    }
    # Include custom (user-defined / persisted) decision models so that
    # the cache tracker can discover their versions after a restart.
    from .custom import registry

    for family in registry.get_custom_models():
        descriptions[family.model_name] = [
            spec.to_version_info() for spec in family.model_specs
        ]
    return descriptions
