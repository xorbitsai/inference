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
from typing import Optional, Tuple

SHAPE_RUNTIME_ROOT_ENV = "XINFERENCE_HUNYUAN3D_RUNTIME_ROOT"
PAINT_RUNTIME_ROOT_ENV = "XINFERENCE_HUNYUAN3D_PAINT_RUNTIME_ROOT"


def _resolve_runtime(
    variable: str, packages: Tuple[str, ...], entrypoint: str, *, required: bool = False
) -> Optional[Path]:
    value = os.environ.get(variable)
    if value is None:
        if required:
            raise ValueError(f"Set {variable} on the worker to launch Hunyuan3D-2.1")
        return None

    root = Path(value)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(
            f"{variable} must be an absolute path to an existing directory"
        )
    root = root.resolve()
    for relative in packages:
        package = root / relative
        if package.resolve() == package and all(
            source.is_file() and source.resolve() == source
            for source in (package / "__init__.py", package / entrypoint)
        ):
            return package
    layouts = " or ".join(f"{package}/{entrypoint}" for package in packages)
    raise ValueError(f"{variable} must contain {layouts} and its package __init__.py")


def resolve_shape_runtime(*, required: bool = False) -> Optional[Path]:
    return _resolve_runtime(
        SHAPE_RUNTIME_ROOT_ENV,
        ("hy3dshape/hy3dshape", "hy3dshape"),
        "pipelines.py",
        required=required,
    )


def resolve_paint_runtime() -> Optional[Path]:
    return _resolve_runtime(
        PAINT_RUNTIME_ROOT_ENV, ("hy3dpaint",), "textureGenPipeline.py"
    )
