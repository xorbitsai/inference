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
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional, Tuple

WEMM_OMNI_MOE_MODEL = "WeMM-Embedding-Omni-35B-A3B"


def read_wemm_omni_config(
    model_path: str, model_name: str, dimensions: int
) -> Dict[str, Any]:
    """Read the official checkpoint config and verify the model identity."""
    config_path = Path(model_path) / "config.json"
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid {model_name} config.json.")

    native_dim = config.get("embedding_dimension")
    if type(native_dim) is not int or native_dim != dimensions:
        raise ValueError(
            f"{model_name} requires a checkpoint with "
            f"{dimensions} native dimensions, found {native_dim!r}."
        )
    model_type = "qwen3_5_moe" if model_name == WEMM_OMNI_MOE_MODEL else "qwen3_5"
    if config.get("model_type") != model_type:
        raise ValueError(f"{model_name} requires checkpoint model_type {model_type!r}.")
    return config


def stage_wemm_omni_checkpoint(
    model_path: str,
) -> Tuple[str, Optional[TemporaryDirectory]]:
    """Keep local Python imports beside the checkpoint's original filenames."""
    source = Path(model_path)
    if not any(path.is_symlink() for path in source.glob("*.py")):
        return model_path, None

    # Transformers 5.11 hashes local imports relative to resolved Python paths.
    # HF snapshots link to unnamed blobs, so use real Python source files and
    # leave large weights in the model cache.
    staging = TemporaryDirectory(prefix="xinference-wemm-omni-")
    checkpoint = Path(staging.name) / source.name
    try:
        checkpoint.mkdir()
        for path in source.iterdir():
            target = checkpoint / path.name
            if path.suffix == ".py" and path.is_file():
                shutil.copyfile(path, target)
            else:
                target.symlink_to(path.resolve(), target_is_directory=path.is_dir())
    except BaseException:
        staging.cleanup()
        raise
    return str(checkpoint), staging
