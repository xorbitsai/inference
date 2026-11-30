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
from typing import TYPE_CHECKING, Callable, Dict, Literal, Optional, Tuple, Union

from ..utils import ModelArtifactSource

if TYPE_CHECKING:
    from .core import ThreeDModelFamilyV1

# Expected lengths and SHA-256 from the official ModelScope weight snapshots.
PAINT_FILES = {
    "hunyuan3d-paintpbr-v2-1/feature_extractor/preprocessor_config.json": (
        342,
        "2a1da83b5e1032aaeef397552ddb408dca0d8cd1dc58f61bf6abf38d6f33a0a2",
    ),
    "hunyuan3d-paintpbr-v2-1/scheduler/scheduler_config.json": (
        387,
        "9a6a7268e4d7c1bc5000450927070e338dc57a51f4530078627c88f5828e792d",
    ),
    "hunyuan3d-paintpbr-v2-1/text_encoder/config.json": (
        613,
        "7e33bfc475f6cf76e69b28b101993ca834d1f22ff4d35caefde32d63d4f42fba",
    ),
    "hunyuan3d-paintpbr-v2-1/text_encoder/pytorch_model.bin": (
        1_361_671_895,
        "c3e254d7b61353497ea0be2c4013df4ea8f739ee88cffa0ba58cd085459ed565",
    ),
    "hunyuan3d-paintpbr-v2-1/tokenizer/merges.txt": (
        524_619,
        "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    ),
    "hunyuan3d-paintpbr-v2-1/tokenizer/special_tokens_map.json": (
        460,
        "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6",
    ),
    "hunyuan3d-paintpbr-v2-1/tokenizer/tokenizer_config.json": (
        807,
        "d562b18a0c6d32a168fce3d7a342fce64579ebacffb98fb71b0affc494fc32d8",
    ),
    "hunyuan3d-paintpbr-v2-1/tokenizer/vocab.json": (
        1_059_962,
        "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    ),
    "hunyuan3d-paintpbr-v2-1/unet/config.json": (
        911,
        "ce0c6d379e3b1d3e1f79338de70c80a1e36f17a6372439a8249b6fb0dfa1b608",
    ),
    "hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin": (
        3_925_293_863,
        "675a1b5cd0098b2002637c443946529c03c5cd54427f40245263350feb3dd5b8",
    ),
    "hunyuan3d-paintpbr-v2-1/vae/config.json": (
        553,
        "424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903",
    ),
    "hunyuan3d-paintpbr-v2-1/vae/diffusion_pytorch_model.bin": (
        334_707_217,
        "1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc",
    ),
}

DINO_FILES = {
    "config.json": (
        548,
        "15d2e68b709674c0eb9bb5cc8b73e57ebe9a169a425bef224f46ae10053806a2",
    ),
    "model.safetensors": (
        4_546_005_432,
        "917d3c470db999d32a312f8542149be91c7cbac61ee8fb4b67ae3d82b79ce21f",
    ),
    "preprocessor_config.json": (
        436,
        "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    ),
}

ESRGAN_FILES = {
    "RealESRGAN_x4plus.safetensors": (
        66_857_836,
        "37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb",
    ),
}


def _has_files(path: Path, files: Dict[str, Tuple[int, str]]) -> bool:
    try:
        return all(
            (path / name).stat().st_size == size for name, (size, _) in files.items()
        )
    except OSError:
        return False


def stage_paint_assets(
    model_family: "ThreeDModelFamilyV1",
    model_path: Union[Path, str],
    override_path: Optional[Union[Path, str]],
    directory: Path,
    check_cancelled: Callable[[], None],
) -> None:
    # Expose only the verified files to upstream loaders. Hub snapshots/local
    # overrides can have other files including Python modules and weight variants.
    from .hunyuan3d import _verify_file

    local_root = Path(override_path or model_path)
    specs: Tuple[
        Tuple[
            Optional[str],
            Literal["huggingface", "modelscope"],
            str,
            Optional[str],
            Dict[str, Tuple[int, str]],
        ],
        ...,
    ] = (
        (
            None,
            model_family.model_hub,
            model_family.model_id,
            model_family.model_revision,
            PAINT_FILES,
        ),
        ("dinov2-giant", "modelscope", "facebook/dinov2-giant", "master", DINO_FILES),
        (
            None,
            "modelscope",
            "Comfy-Org/Real-ESRGAN_repackaged",
            "master",
            ESRGAN_FILES,
        ),
    )
    for relative_dir, hub, model_id, revision, files in specs:
        check_cancelled()
        local = local_root / relative_dir if relative_dir else local_root
        if not _has_files(local, files):
            if override_path is not None:
                raise ValueError(f"Incomplete Hunyuan3D Paint assets at {local}")
            local = Path(
                ModelArtifactSource(hub).snapshot_download(
                    model_id, revision=revision, allow_patterns=list(files)
                )
            )
        check_cancelled()
        for name, (size, digest) in files.items():
            source = local / name
            if not source.is_file() or source.stat().st_size != size:
                raise ValueError(
                    f"Missing or truncated Hunyuan3D Paint asset: {source}"
                )
            _verify_file(source, digest, label="Paint", check_cancelled=check_cancelled)
            output = (
                directory / relative_dir / name if relative_dir else directory / name
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.symlink_to(source.resolve())
