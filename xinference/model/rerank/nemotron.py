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
"""Input and dependency contracts for Nemotron 3.5 multimodal reranking."""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, requires, version
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

from packaging.requirements import Requirement
from packaging.version import Version
from urllib3.exceptions import HTTPError

from ...core.exceptions import InvalidModelRequestError
from ..llm import media
from ..utils import check_dependency_available, virtual_env_allows_missing_engine

NEMOTRON_RERANK_MODEL_NAME = "Nemotron-3.5-Rerank-8B"
NEMOTRON_BF16_RERANK_MODELS = frozenset(
    {NEMOTRON_RERANK_MODEL_NAME, "Nemotron-3.5-Rerank-1B-BF16"}
)
NEMOTRON_NVFP4_RERANK_MODELS = frozenset(
    {"Nemotron-3.5-Rerank-1B-NVFP4", "Nemotron-3.5-Rerank-8B-NVFP4"}
)
NEMOTRON_RERANK_MODELS = NEMOTRON_BF16_RERANK_MODELS | NEMOTRON_NVFP4_RERANK_MODELS


def nemotron_vllm_min_version(model_name: str) -> str:
    return "0.34.0" if model_name in NEMOTRON_NVFP4_RERANK_MODELS else "0.32.0"


def validate_nemotron_rerank_options(max_chunks_per_doc: Optional[int]) -> None:
    if max_chunks_per_doc is not None:
        raise InvalidModelRequestError(
            "rerank hasn't support `max_chunks_per_doc` parameter."
        )


def check_nemotron_dependencies(
    engine: str, model_name: str, *, for_discovery: bool = True
) -> Union[bool, Tuple[bool, str]]:
    if for_discovery and virtual_env_allows_missing_engine():
        return True
    if engine == "vllm":
        requirements = [("vllm", nemotron_vllm_min_version(model_name))]
        if model_name in NEMOTRON_NVFP4_RERANK_MODELS:
            requirements.append(("transformers", "5.17.0"))
    else:
        # Transformers 5.20 imports torch.distributed.checkpoint.hf_storage.
        requirements = [
            ("torch", "2.8.0"),
            ("torchvision", "0.23.0"),
            ("torchaudio", "2.8.0"),
            ("transformers", "5.20.0"),
        ]
    if engine == "sentence_transformers":
        requirements.append(("sentence-transformers", "6.1.0"))

    installed = {}
    for package, minimum in requirements:
        try:
            installed[package] = Version(version(package))
        except PackageNotFoundError:
            # Transformers can run without torchaudio, but imports it if present.
            if package == "torchaudio":
                continue
            return False, f"Nemotron reranker requires {package}>={minimum}"
        if installed[package] < Version(minimum):
            return (
                False,
                f"Nemotron reranker requires {package}>={minimum}, "
                f"current: {installed[package]}",
            )
    for companion in ("torchvision", "torchaudio"):
        if companion not in installed:
            continue
        for dependency in requires(companion) or []:
            requirement = Requirement(dependency)
            if (
                requirement.name.lower() == "torch"
                and (requirement.marker is None or requirement.marker.evaluate())
                and installed["torch"] not in requirement.specifier
            ):
                return (
                    False,
                    f"Nemotron reranker requires matching Torch and {companion}: "
                    f"{companion} {installed[companion]} requires {requirement}, "
                    f"current torch: {installed['torch']}",
                )
    for package in installed:
        result = check_dependency_available(package.replace("-", "_"), package)
        if result is not True:
            return result
    if engine == "transformers":
        result = check_dependency_available("accelerate", "accelerate")
        if result is not True:
            return result
    return check_dependency_available("PIL", "Pillow")


def validate_nemotron_dependencies(engine: str, model_name: str) -> None:
    result = check_nemotron_dependencies(engine, model_name, for_discovery=False)
    if isinstance(result, tuple):
        raise ValueError(result[1])


def nemotron_content(value: Any, *, query: bool = False) -> List[Dict[str, Any]]:
    """Accept existing rerank dictionaries and OpenAI content blocks."""
    if isinstance(value, str):
        content = [{"type": "text", "text": value}]
    elif isinstance(value, dict):
        if "content" in value:
            content = value["content"]
        else:
            content = []
            if value.get("text") is not None:
                content.append({"type": "text", "text": value["text"]})
            for key in ("image", "image_url"):
                if value.get(key) is not None:
                    content.append({"type": "image", "image": value[key]})
            if any(
                key in value for key in ("video", "video_url", "audio", "audio_url")
            ):
                raise InvalidModelRequestError(
                    "Nemotron reranker supports only text and image documents"
                )
    else:
        raise InvalidModelRequestError(
            "Nemotron reranker inputs must be strings or dictionaries"
        )
    if not isinstance(content, list) or not content:
        raise InvalidModelRequestError(
            "Nemotron reranker content must be a non-empty list"
        )
    normalized = []
    images = 0
    for block in content:
        if not isinstance(block, dict):
            raise InvalidModelRequestError(
                "Nemotron reranker content items must be dictionaries"
            )
        kind = block.get("type")
        if kind == "text":
            if not isinstance(block.get("text"), str):
                raise InvalidModelRequestError(
                    "Nemotron reranker text must be a string"
                )
            normalized.append({"type": "text", "text": block["text"]})
        elif kind in ("image", "image_url") and not query:
            image = block.get(kind)
            if isinstance(image, dict):
                image = image.get("url")
            if not isinstance(image, str) or not image.startswith(
                ("http://", "https://", "data:image/")
            ):
                raise InvalidModelRequestError(
                    "Nemotron reranker image must be an image URL or data URL"
                )
            images += 1
            normalized.append({"type": "image", "image": image})
        else:
            raise InvalidModelRequestError(
                "Nemotron reranker requires text queries and text/image documents"
            )
    if images > 1:
        raise InvalidModelRequestError(
            "Nemotron reranker supports at most one image per document"
        )
    return normalized


@dataclass
class _PreparedDocument:
    original: Any
    content: List[Dict[str, Any]]


def _prepare_document(document: Any) -> _PreparedDocument:
    if isinstance(document, _PreparedDocument):
        return document
    content = nemotron_content(document)
    for block in content:
        if block["type"] == "image":
            from PIL import Image, ImageOps

            try:
                data = media.load_media_bytes(block["image"])
                with Image.open(BytesIO(data)) as image:
                    block["image"] = ImageOps.exif_transpose(image).convert("RGB")
            except (
                HTTPError,
                OSError,
                SyntaxError,
                ValueError,
                Image.DecompressionBombError,
            ) as exc:
                raise InvalidModelRequestError(
                    f"Cannot load Nemotron reranker image: {exc}"
                ) from exc
    return _PreparedDocument(document, content)


def prepare_nemotron_request(
    documents: List[Any], query: Any
) -> List[_PreparedDocument]:
    """Prepare one request before adding any of its documents to a batch."""
    nemotron_content(query, query=True)
    return [_prepare_document(document) for document in documents]


def nemotron_messages(query: Any, document: Any) -> List[Dict[str, Any]]:
    return [
        {"role": "query", "content": nemotron_content(query, query=True)},
        {
            "role": "document",
            "content": [dict(block) for block in _prepare_document(document).content],
        },
    ]
