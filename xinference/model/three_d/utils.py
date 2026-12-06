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

from io import BytesIO
from typing import TYPE_CHECKING

from ...core.exceptions import InvalidModelRequestError

if TYPE_CHECKING:
    from PIL.Image import Image

_MAX_IMAGE_DIMENSION = 4096


def decode_mesh_reference(image: bytes, max_image_bytes: int) -> "Image":
    from PIL import Image, ImageOps

    if not image or len(image) > max_image_bytes:
        raise InvalidModelRequestError(
            "Mesh reference image must be non-empty and at most 16 MiB"
        )
    try:
        with Image.open(BytesIO(image), formats=("PNG", "JPEG")) as original:
            if min(original.size) < 2 or max(original.size) > _MAX_IMAGE_DIMENSION:
                raise InvalidModelRequestError(
                    "Mesh reference image must be between 2 and 4096 pixels per side"
                )
            if getattr(original, "n_frames", 1) != 1:
                raise InvalidModelRequestError(
                    "Mesh reference image must contain a single frame"
                )
            decoded = ImageOps.exif_transpose(original).convert("RGBA")
    except (Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise InvalidModelRequestError(
            "Invalid PNG or JPEG mesh reference image"
        ) from error

    # Upstream crops can round a two-pixel-wide strip down to zero.
    bounds = decoded.getchannel("A").getbbox()
    if bounds is None or bounds[2] - bounds[0] < 3 or bounds[3] - bounds[1] < 3:
        raise InvalidModelRequestError(
            "Mesh reference image must span at least 3 visible pixels in each dimension"
        )
    return decoded
