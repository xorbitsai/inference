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

"""MiniMax-H3-Image checkpoint variants and modular Diffusers pipeline."""

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union
from urllib.parse import quote

from PIL import Image

from ...core.exceptions import InvalidModelRequestError
from .modular import ModularDiffusionModel
from .utils import MAX_IMAGE_SEED, resolve_image_seed_list

if TYPE_CHECKING:
    from .core import ImageModelFamilyV2


MINIMAX_H3_IMAGE_NAME = "MiniMax-H3-Image"
MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES = {
    f"{MINIMAX_H3_IMAGE_NAME}-vllm": "vLLM",
    f"{MINIMAX_H3_IMAGE_NAME}-sglang": "SGLang",
}


def prepare_native_edit(
    image: Union[Image.Image, List[Image.Image]],
    prompt: Union[str, List[str]],
    kwargs: Dict[str, Any],
) -> Tuple[str, List[Image.Image]]:
    """Normalize edit inputs for the native SGLang and vLLM pipelines."""
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    if not isinstance(prompt, str):
        raise InvalidModelRequestError("MiniMax-H3-Image requires a string prompt")
    # The REST edit endpoint sends whitespace when no negative prompt is supplied.
    negative_prompt = kwargs.get("negative_prompt")
    if isinstance(negative_prompt, str) and not negative_prompt.strip():
        kwargs.pop("negative_prompt")
    images = list(image) if isinstance(image, (list, tuple)) else [image]
    references = kwargs.pop("reference_images", None)
    if references is not None:
        images.extend(
            references if isinstance(references, (list, tuple)) else [references]
        )
    if not 1 <= len(images) <= 16 or not all(
        isinstance(reference, Image.Image) for reference in images
    ):
        raise InvalidModelRequestError(
            "MiniMax-H3-Image requires 1 to 16 reference images"
        )
    return prompt, images


def prepare_native_sampling(
    prompt: str,
    n: int,
    width: int,
    height: int,
    response_format: str,
    generate_config: Dict[str, Any],
) -> List[int]:
    """Validate the distilled sampler and resolve one seed per engine request."""
    if response_format not in ("url", "b64_json"):
        raise InvalidModelRequestError("response_format must be 'url' or 'b64_json'")
    if not isinstance(prompt, str) or not prompt.strip():
        raise InvalidModelRequestError("MiniMax-H3-Image requires a prompt")
    if width <= 0 or height <= 0:
        raise InvalidModelRequestError("Image dimensions must be positive")
    if generate_config.get("negative_prompt") is not None:
        raise InvalidModelRequestError(
            "MiniMax-H3-Image does not support negative_prompt"
        )
    steps = generate_config.get("num_inference_steps", 6)
    if not isinstance(steps, int) or steps != 6:
        raise InvalidModelRequestError(
            "MiniMax-H3-Image requires num_inference_steps=6"
        )
    for key in ("guidance_scale", "true_cfg_scale"):
        scale = generate_config.get(key, 1)
        if isinstance(scale, bool) or scale != 1:
            raise InvalidModelRequestError(f"MiniMax-H3-Image requires {key}=1")
    seed = generate_config.get("seed")
    # The native sampler generates one image per request.
    if seed is None or (isinstance(seed, int) and seed == -1):
        seed = []
    elif not isinstance(seed, (list, tuple)):
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not (0 <= seed <= MAX_IMAGE_SEED)
        ):
            raise InvalidModelRequestError(
                f"Image seeds must be -1 or between 0 and {MAX_IMAGE_SEED}"
            )
        seed = [(seed + index) % (MAX_IMAGE_SEED + 1) for index in range(n)]
    try:
        seeds = resolve_image_seed_list(seed, n)
    except ValueError as exc:
        raise InvalidModelRequestError(str(exc)) from exc
    assert seeds is not None
    return seeds


def get_native_cache_name(model_spec: "ImageModelFamilyV2", cache_name: str) -> str:
    revision = quote(model_spec.model_revision, safe="").replace(".", "%2E")
    return f"{cache_name}--{model_spec.model_hub}--{revision}"


def parse_native_cache_version(
    model_version: str,
) -> Optional[Tuple[str, Optional[Literal["huggingface", "modelscope"]]]]:
    parts = model_version.split("--", 2)
    engine = MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES.get(parts[0])
    if engine is None:
        return None
    if len(parts) == 1:
        return engine, None
    if len(parts) == 3 and parts[2]:
        if parts[1] == "huggingface":
            return engine, "huggingface"
        if parts[1] == "modelscope":
            return engine, "modelscope"
    return None


def _native_snapshot_matches(legacy: Path, snapshot: Path) -> bool:
    # The same model index may appear in multiple revisions. Verify all links
    # so a different revision's weights cannot match through its index alone.
    for path in legacy.rglob("*"):
        if path.is_dir():
            continue
        cached_file = snapshot / path.relative_to(legacy)
        if not cached_file.is_file() or path.resolve() != cached_file.resolve():
            return False
    return True


def legacy_native_cache_matches(
    model_spec: "ImageModelFamilyV2", cache_dir: str
) -> bool:
    """Check whether an old link tree points into the selected hub cache."""
    legacy = Path(cache_dir)
    if not (legacy / "model_index.json").is_file():
        return False
    if model_spec.model_hub == "huggingface":
        from huggingface_hub import try_to_load_from_cache

        cached_index = try_to_load_from_cache(
            model_spec.model_id, "model_index.json", revision=model_spec.model_revision
        )
        return isinstance(cached_index, str) and _native_snapshot_matches(
            legacy, Path(cached_index).parent
        )

    root = os.environ.get("MODELSCOPE_CACHE") or None
    if root:
        # The SDK prefers flat caches when both layouts exist. Preserve links
        # that already point into the requested revision's snapshot.
        snapshot = (
            Path(root)
            / "models"
            / model_spec.model_id.replace("/", "--")
            / "snapshots"
            / model_spec.model_revision
        )
        if _native_snapshot_matches(legacy, snapshot):
            return True

    from modelscope.hub.errors import CacheNotFound
    from modelscope.hub.snapshot_download import snapshot_download

    try:
        cached_snapshot = snapshot_download(
            model_spec.model_id,
            revision=model_spec.model_revision,
            cache_dir=root,
            local_files_only=True,
        )
    except CacheNotFound:
        return False
    return _native_snapshot_matches(legacy, Path(cached_snapshot))


def prepare_native_model_spec(
    model_spec: "ImageModelFamilyV2", cache_name: str, *, legacy: bool = False
) -> "ImageModelFamilyV2":
    """Use an engine- and source-specific link tree for the native hub snapshot."""
    model_spec = model_spec.copy(deep=True)
    model_spec.cache_name = (
        cache_name if legacy else get_native_cache_name(model_spec, cache_name)
    )
    model_spec.cache_config = {
        **(model_spec.cache_config or {}),
        "allow_patterns": [
            "model_index.json",
            "pdd_*",
            "transformer/*",
            "text_encoder/*",
            "tokenizer/*",
            "processor/*",
            "vae/*",
        ],
    }
    return model_spec


class MiniMaxH3ImageModel(ModularDiffusionModel):
    _display_name = _component_label = "MiniMax-H3-Image"
    _pipeline_class_name = "MiniMaxH3ImageModularPipeline"
    _diffusers_requirement = "diffusers>=0.43.0"
    _max_reference_images = 16
    # Both hubs publish the same index, whose component repository IDs use the
    # Hugging Face namespace. Resolve them to the selected hub's local snapshot.
    _component_repositories = (
        "MiniMaxAI/MiniMax-H3-Image",
        "MiniMax/MiniMax-H3-Image",
    )
