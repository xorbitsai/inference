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

"""Shared response types for the REST API."""

from typing import Any

from starlette.responses import JSONResponse as StarletteJSONResponse

from ..core.utils import json_dumps


class JSONResponse(StarletteJSONResponse):
    """JSON response that uses the project's json_dumps for consistent serialization."""

    def render(self, content: Any) -> bytes:
        try:
            return json_dumps(content)
        except TypeError:
            # Responses payloads can echo JSON Schema bounds outside orjson's 64-bit int range.
            if isinstance(content, dict) and content.get("object") == "response":
                return super().render(content)
            raise
