"""Shared normalized-coordinate and PP-DocLayoutV4 cropping utilities."""
import math
import os
import sys
from functools import lru_cache

import numpy as np
from PIL import Image

MAX_IMAGE_EDGE = 2048
# Validated asymmetric table padding (L, T, R, B) compensating for
# PP-DocLayoutV4's systematic right/bottom inward clipping while avoiding
# fillPoly pure-white edge erosion on unrectified pages.
TABLE_PAD_LTRB = (0, 0, 4, 5)


def fit_image(image, max_edge=MAX_IMAGE_EDGE):
    """Downscale an image to the supported bounds while preserving its aspect ratio."""
    if image.width > max_edge or image.height > max_edge:
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return image


def load_paddlex_cropper():
    """Load PaddleX into the OCR client without changing the server's environment."""
    crop_paths = os.environ.get("DTOCR_V4_CROP_SITE")
    previous_path = sys.path[:]
    try:
        if crop_paths:
            sys.path[:0] = crop_paths.split(os.pathsep)
        import cv2
        from paddlex.inference.common.reader.image_reader import ReadImage
        from paddlex.inference.pipelines.components.common.crop_image_regions import CropByBoxes

        cv2.setNumThreads(1)
        read_rgb = lru_cache(maxsize=4)(ReadImage(format="RGB").read)
        crop_by_boxes = CropByBoxes()
    finally:
        sys.path[:] = previous_path
    return read_rgb, crop_by_boxes


def quad_floor_ceil_box(quad, width, height):
    """Axis-aligned pixel bounding box of a quadrilateral using floor/ceil."""
    pts = np.asarray(quad, dtype=np.float64)
    left = max(0, int(math.floor(float(pts[:, 0].min()))))
    top = max(0, int(math.floor(float(pts[:, 1].min()))))
    right = min(int(width), int(math.ceil(float(pts[:, 0].max()))))
    bottom = min(int(height), int(math.ceil(float(pts[:, 1].max()))))
    return [left, top, right, bottom]


def collision_safe_pad_box(box, pad_ltrb, other_boxes, width, height):
    """Expand a pixel box outward by (L, T, R, B) without crossing adjacent regions.

    For each side, if another region overlaps along the orthogonal axis and lies
    strictly outside that side, expansion is capped at half the gap between them.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    p_left, p_top, p_right, p_bottom = [int(v) for v in pad_ltrb]
    if p_left == 0 and p_top == 0 and p_right == 0 and p_bottom == 0:
        return [x1, y1, x2, y2]

    max_l, max_t, max_r, max_b = p_left, p_top, p_right, p_bottom
    for ox1, oy1, ox2, oy2 in other_boxes:
        if min(y2, oy2) > max(y1, oy1):
            if ox2 <= x1:
                max_l = min(max_l, (x1 - ox2) // 2)
            elif ox1 >= x2:
                max_r = min(max_r, (ox1 - x2) // 2)
        if min(x2, ox2) > max(x1, ox1):
            if oy2 <= y1:
                max_t = min(max_t, (y1 - oy2) // 2)
            elif oy1 >= y2:
                max_b = min(max_b, (oy1 - y2) // 2)

    return [
        max(0, x1 - max(0, max_l)),
        max(0, y1 - max(0, max_t)),
        min(int(width), x2 + max(0, max_r)),
        min(int(height), y2 + max(0, max_b)),
    ]


def crop_paddlex_region(
    image_path,
    *,
    region,
    geometry,
    read_rgb,
    crop_by_boxes,
    page_regions=None,
    table_pad=TABLE_PAD_LTRB,
):
    image = read_rgb(image_path)
    height, width = image.shape[:2]
    if [width, height] != geometry["image_size"]:
        raise ValueError(f"Image dimensions do not match the V4 layout for {image_path}")

    correction = geometry["page_correction"]
    # Table cropping: pure axis-aligned RGB slice (no fillPoly whiteout) with
    # floor/ceil bounds + collision-safe right/bottom padding when page is unrectified.
    if (
        correction is None
        and region.get("task_type") == "table"
        and table_pad is not None
    ):
        base_box = quad_floor_ceil_box(region["polygon_px"], width, height)
        other_boxes = []
        if page_regions:
            my_idx = region.get("index")
            for other in page_regions:
                if other is region:
                    continue
                if my_idx is not None and other.get("index") == my_idx:
                    continue
                if other.get("task_type") == "skip" or "polygon_px" not in other:
                    continue
                other_boxes.append(quad_floor_ceil_box(other["polygon_px"], width, height))
        left, top, right, bottom = collision_safe_pad_box(
            base_box, table_pad, other_boxes, width, height
        )
        if right <= left or bottom <= top:
            left, top, right, bottom = base_box
        return Image.fromarray(image[top:bottom, left:right].copy())

    quad = np.asarray(region["polygon_px"])
    # Match PaddleX layout postprocessing with unit unclip before passing the quad.
    left, top = np.maximum([0, 0], np.round(quad.min(axis=0))).astype(int)
    right, bottom = np.minimum([width, height], np.round(quad.max(axis=0))).astype(int)
    box = {
        "cls_id": 0,
        "label": region["label"],
        "coordinate": [int(left), int(top), int(right), int(bottom)],
        "quad": region["polygon_px"],
    }
    crop_options = {}
    if correction is not None:
        homography = correction["homography"]
        crop_options = {
            "page_homography": None if homography is None else np.asarray(homography),
            "rot90_k": correction["rot90_k"],
        }
    crop, = crop_by_boxes(image, [box], geometry["layout_shape_mode"], **crop_options)
    return Image.fromarray(crop["img"])
