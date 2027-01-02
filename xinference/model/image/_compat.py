# Copyright 2022-2026 XProbe Inc.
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

from PIL import Image

LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS  # type: ignore
NEAREST = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST  # type: ignore


def has_transparency(image: Image.Image) -> bool:
    """``Image.has_transparency_data``, which Pillow before 10.1 does not have."""
    return (
        "A" in image.getbands()
        or "transparency" in image.info
        # Since Pillow 13.1, the palette of a PNG holds its transparency.
        or (image.mode == "P" and image.palette.mode.endswith("A"))  # type: ignore
    )
