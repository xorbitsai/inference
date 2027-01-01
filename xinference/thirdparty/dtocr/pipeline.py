"""Xinference adaptation of DT-OCR page reconstruction and layout initialization."""

import os
from pathlib import Path

from .layout.detector import build_detector
from .postprocess.region import merge_page_to_markdown
from .recognition.cropping import load_paddlex_cropper, quad_floor_ceil_box
from .schema import Block, Page

LAYOUT_CONFIG = {"classes": {"text": 0.15, "display_formula": 0.15, "image": 0.45}, "split": True}


def page_result(index, data, *, page_rules=True):
    regions = data["layout_result"]
    w, h = data["crop_geometry"]["image_size"]
    blocks = []
    for r in regions:
        points = r["polygon_px"]
        blocks.append(
            Block(
                id=r["index"],
                type=r["task_type"],
                label=r["label"],
                bbox=quad_floor_ceil_box(points, w, h),
                polygon_px=points,
                reading_order=r.get("order"),
                layout_score=r.get("score"),
                content=r.get("merged") or "",
                retries=[k for k in ("vlm_formula_retry", "vlm_repetition_retry") if k in r],
            )
        )
    return Page(index, w, h, merge_page_to_markdown(regions, page_rules=page_rules) or "", blocks)


class Pipeline:
    def __init__(self, config):
        self.config = config
        self.detector = self.cropper = None

    def prepare(self):
        if self.detector is not None:
            return
        directory = self.config.layout_model
        if not directory or not (Path(directory) / "inference.yml").is_file():
            raise ValueError("Set --layout-model or DTOCR_LAYOUT_MODEL to the layout model directory")
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        try:
            self.cropper = load_paddlex_cropper()
            self.detector = build_detector(
                Path(directory), LAYOUT_CONFIG, device=self.config.layout_device
            )
        except ImportError as exc:
            raise RuntimeError(
                "Document parsing requires PaddleX OCR and PaddlePaddle"
            ) from exc
