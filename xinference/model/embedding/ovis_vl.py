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

from typing import Optional

from ...core.exceptions import InvalidModelRequestError


def is_ovis_vl_model(model_name: str) -> bool:
    return model_name in {"Ovis-VL-Embedding-2B", "Ovis-VL-Embedding-9B"}


def validate_ovis_dimensions(dimensions: Optional[int], native_dimensions: int) -> None:
    if dimensions is not None and (
        isinstance(dimensions, bool)
        or not isinstance(dimensions, int)
        or dimensions != native_dimensions
    ):
        raise InvalidModelRequestError(
            f"Ovis-VL-Embedding supports only its native dimension {native_dimensions}."
        )
