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
import base64
import binascii
import re
from typing import Any, Dict, List, Literal, Optional

from ..._compat import BaseModel, Field, StrictStr, validator

MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_IMAGE_ENCODED_BYTES = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
_IMAGE_URL = re.compile(r"data:image/(?:png|jpeg|webp);base64,", re.IGNORECASE)


class DecisionQuestion(BaseModel):
    type: Literal["choice", "score", "noul"]
    instructions: StrictStr
    criteria: Any = None

    class Config:
        extra = "forbid"

    @validator("criteria", pre=True, always=True)
    def validate_criteria(cls, criteria, values):
        kind = values.get("type")
        if kind == "choice":
            if not isinstance(criteria, (dict, list)) or not 2 <= len(criteria) <= 26:
                raise ValueError("choice requires 2 to 26 options")
            if any(not isinstance(label, str) or not label for label in criteria):
                raise ValueError("choice labels must be nonempty strings")
            if isinstance(criteria, list):
                if len(set(criteria)) != len(criteria):
                    raise ValueError("choice labels must be unique")
                return dict.fromkeys(criteria)
            if any(
                value is not None and not isinstance(value, str)
                for value in criteria.values()
            ):
                raise ValueError("choice descriptions must be strings or null")
        elif kind == "score":
            if not isinstance(criteria, list) or not 2 <= len(criteria) <= 10:
                raise ValueError("score requires 2 to 10 ordered levels")
            if any(not isinstance(value, str) or not value for value in criteria):
                raise ValueError("score criteria must contain nonempty strings")
        elif kind == "noul" and criteria is not None:
            if not isinstance(criteria, dict) or criteria.keys() - {"true", "false"}:
                raise ValueError(
                    "noul criteria must map true and false to descriptions"
                )
            if any(
                value is not None and not isinstance(value, str)
                for value in criteria.values()
            ):
                raise ValueError("noul descriptions must be strings or null")
        return criteria


class SystemOneRequest(BaseModel):
    model: StrictStr
    state: Any = Field(...)
    questions: Dict[StrictStr, DecisionQuestion]
    images: Optional[List[StrictStr]] = None

    class Config:
        extra = "forbid"

    @validator("state")
    def validate_state(cls, value):
        if not isinstance(value, (str, dict, list)):
            raise ValueError("state must be a string, JSON object or JSON array")
        return value

    @validator("questions")
    def validate_questions(cls, value):
        if not 1 <= len(value) <= 64:
            raise ValueError("questions must contain 1 to 64 named questions")
        if any(not name or len(name) > 100 for name in value):
            raise ValueError("question names must contain 1 to 100 characters")
        return value

    @validator("images")
    def validate_images(cls, images):
        if not images:
            return images
        if len(images) > 1:
            raise ValueError("Clef Flash accepts one image per request")
        for image in images:
            match = _IMAGE_URL.match(image)
            if match is None:
                raise ValueError("images must be PNG, JPEG or WebP base64 data URLs")
            encoded = image[match.end() :]
            if not encoded or len(encoded) > MAX_IMAGE_ENCODED_BYTES:
                raise ValueError("image must contain at most 16 MiB of data")
            try:
                decoded = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("Invalid base64 decision image") from exc
            if len(decoded) > MAX_IMAGE_BYTES:
                raise ValueError("image must contain at most 16 MiB of data")
        return images
