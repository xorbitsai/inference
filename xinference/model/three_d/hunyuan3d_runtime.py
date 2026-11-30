# Copyright 2026 Xinference Holdings Pte. Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from pathlib import Path
from typing import Optional

SHAPE_RUNTIME_ROOT_ENV = "XINFERENCE_HUNYUAN3D_RUNTIME_ROOT"


def resolve_shape_runtime(*, required: bool = False) -> Optional[Path]:
    value = os.environ.get(SHAPE_RUNTIME_ROOT_ENV)
    if value is None:
        if required:
            raise ValueError(
                f"Set {SHAPE_RUNTIME_ROOT_ENV} on the worker to launch Hunyuan3D-2.1"
            )
        return None

    root = Path(value)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(
            f"{SHAPE_RUNTIME_ROOT_ENV} must be an absolute path to an existing directory"
        )
    root = root.resolve()
    for relative in ("hy3dshape/hy3dshape", "hy3dshape"):
        package = root / relative
        if package.resolve() == package and all(
            source.is_file() and source.resolve() == source
            for source in (package / "__init__.py", package / "pipelines.py")
        ):
            return package
    raise ValueError(
        f"{SHAPE_RUNTIME_ROOT_ENV} must contain hy3dshape/hy3dshape/pipelines.py "
        "or hy3dshape/pipelines.py and its package __init__.py"
    )
