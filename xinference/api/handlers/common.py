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

"""Request parsing and validation shared by multiple API handlers."""

import json
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException, Request
from PIL import Image

from ...core.exceptions import InvalidModelRequestError


def _check_media_count(n: Optional[int], *, video: bool = False) -> None:
    if n is None or n < 1:
        detail = "n must be at least 1" if video else "n must be a positive integer"
        raise HTTPException(status_code=400, detail=detail)


def _check_image_response_format(response_format: Optional[str]) -> None:
    """Reject an image response_format before the model is asked to generate.

    Every image backend returns its result through ``handle_image_result``,
    which accepts only these two values. Checked there, a bad value is found
    after a full generation and answered with 500.
    """
    if response_format not in ("url", "b64_json"):
        raise HTTPException(
            status_code=400, detail="response_format must be 'url' or 'b64_json'"
        )


def _decode_upload_image(fp: Any, field: str) -> Tuple[Image.Image, bool]:
    """Return upright pixels and whether the original upload was animated."""
    from ...model.llm.media import apply_exif_orientation

    try:
        image = Image.open(fp)
        # Image.open only reads the header; decode now so that truncated or
        # corrupt pixel data fails here instead of inside the model.
        image.load()
        # EXIF transposition can return a single-frame copy without this flag.
        is_animated = getattr(image, "is_animated", False)
    # UnidentifiedImageError is an OSError, and Pillow raises OSError for
    # truncated or otherwise undecodable data.
    except OSError as e:
        raise InvalidModelRequestError(f"{field} must be a valid image file") from e
    return apply_exif_orientation(image), is_animated


def _open_upload_image(fp: Any, field: str) -> Image.Image:
    image, _ = _decode_upload_image(fp, field)
    return image


def _check_animated_image_support(description: Dict[str, Any]) -> None:
    if (
        description.get("model_name", "").lower() == "minimax-h3-image"
        and (description.get("model_engine") or "").lower() == "vllm"
    ):
        raise InvalidModelRequestError("Image references must not be animated")


_INTERNAL_RESERVED_KWARGS = frozenset(
    {
        "inference_execution_handle",
        "_priority_request_id",
        "_request_priority",
        "_request_priority_capacity",
        "_chat_reservation_id",
        "_priority_managed",
        "_cancel_async_on_abort",
        "_wait_for_sync_on_cancel",
        "_minimum_context_window",
        "_expected_assistant_setup_id",
        "_embedding_reservation_id",
        "_embedding_admitted",
        "_embedding_queue_budget",
        "_replica_queue_budget",
        "_batch_queue_budget",
        "_speech_call_id",
        "_ocr_call_id",
    }
)


def _sanitize_public_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in kwargs.items()
        if key not in _INTERNAL_RESERVED_KWARGS
    }


def _parse_kwargs(kwargs: Optional[str]) -> Dict[str, Any]:
    if kwargs is None:
        return {}
    try:
        parsed_kwargs = json.loads(kwargs)
    # A value nested past the decoder's depth limit raises RecursionError.
    except (TypeError, ValueError, RecursionError) as e:
        raise HTTPException(
            status_code=400, detail="kwargs must be a valid JSON object"
        ) from e
    if not isinstance(parsed_kwargs, dict):
        raise HTTPException(status_code=400, detail="kwargs must be a JSON object")
    return _sanitize_public_kwargs(parsed_kwargs)


async def _read_json(request: Request) -> Any:
    """``request.json()``, reporting a body nested past the decoder's depth limit
    as the ``ValueError`` any other malformed body raises, so each route keeps
    answering it with its usual client error instead of a 500."""
    try:
        return await request.json()
    except RecursionError:
        raise ValueError("Request body must be valid JSON") from None


async def _read_json_object(request: Request) -> dict:
    """Read a JSON object body, answering 400 for anything else."""
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        # A body nested past the decoder's depth limit raises RecursionError.
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON"
        ) from None
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object"
        )
    return body
