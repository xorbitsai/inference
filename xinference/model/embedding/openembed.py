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

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from ...core.exceptions import InvalidModelRequestError
from .multimodal import normalize_embedding_messages

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage


def is_openembed_model(model_name: str) -> bool:
    return model_name.startswith("OpenEmbed-")


def load_openembed_image(image: Any) -> "PILImage":
    """Resolve image inputs through Xinference's media loading policy."""
    from io import BytesIO

    from PIL import Image, ImageOps
    from urllib3.exceptions import HTTPError

    from ..llm.media import load_media_bytes

    if isinstance(image, Image.Image):
        return image
    try:
        if not isinstance(image, str):
            raise ValueError("Expected an image source or PIL image.")
        with Image.open(BytesIO(load_media_bytes(image))) as decoded:
            return ImageOps.exif_transpose(decoded).convert("RGB")
    except (OSError, ValueError, HTTPError, Image.DecompressionBombError) as exc:
        raise InvalidModelRequestError(f"Cannot load OpenEmbed image: {exc}") from exc


def normalize_openembed_messages(
    sample: Union[str, Dict[str, Any]], *, prompt: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Build the official conversation: one user turn, images first, then text."""
    try:
        messages = normalize_embedding_messages(sample, model_name="OpenEmbed")
    except ValueError as exc:
        raise InvalidModelRequestError(str(exc)) from exc
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise InvalidModelRequestError("OpenEmbed expects exactly one user message.")

    content = messages[0]["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]

    images: List[Dict[str, Any]] = []
    texts: List[str] = []
    for item in content:
        if item["type"] == "image":
            if isinstance(item["image"], str) and not item["image"].strip():
                raise InvalidModelRequestError("OpenEmbed image input cannot be empty.")
            images.append({"type": "image", "image": item["image"]})
        elif item["type"] == "text":
            texts.append(item["text"])
        else:
            raise InvalidModelRequestError(
                "OpenEmbed supports text and image input only."
            )
    if not images and not texts:
        raise InvalidModelRequestError("OpenEmbed input must contain text or images.")
    if texts or prompt:
        images.append({"type": "text", "text": (prompt or "") + " ".join(texts)})
    return [{"role": "user", "content": images}]
