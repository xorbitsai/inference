"""将 PP-DocLayoutV4 的区域、任务类型和页面校正参数写成两阶段推理的输入格式。"""

from paddlex.inference.pipelines.components.common.page_rectify import (
    plan_page_correction,
)

LABEL_TASK_MAPPING = {
    "text": [
        "abstract",
        "algorithm",
        "content",
        "doc_title",
        "figure_title",
        "paragraph_title",
        "reference_content",
        "text",
        "vertical_text",
        "vision_footnote",
        "seal",
        "formula_number",
        "header",
        "footer",
        "number",
        "footnote",
        "aside_text",
        "reference",
    ],
    "table": ["table"],
    "formula": ["display_formula", "inline_formula"],
    "skip": ["chart", "image", "footer_image", "header_image"],
    "abandon": [],
}


def task_type_for_label(label: str) -> str | None:
    for task_type, labels in LABEL_TASK_MAPPING.items():
        if label in labels:
            return task_type
    return None


def normalize(value, resolution):
    return int(max(0, min(value, resolution)) / resolution * 1000)


def serialize_region(index, box, width, height):
    x1, y1, x2, y2 = box["coordinate"]
    quad = box["quad"]
    if len(quad) != 4:
        raise ValueError(f"Expected four corners for region {index}")
    return {
        "index": index,
        "label": box["label"],
        "score": float(box["score"]),
        "bbox_2d": [
            normalize(x1, width),
            normalize(y1, height),
            normalize(x2, width),
            normalize(y2, height),
        ],
        "polygon": [[normalize(x, width), normalize(y, height)] for x, y in quad],
        "polygon_px": quad,
        "task_type": task_type_for_label(box["label"]) or "text",
        "order": box["order"],
    }


def serialize_page(row, result, correction_options):
    image_shape = result["input_img"].shape
    height, width = image_shape[:2]
    warp_params = [float(value) for value in result["warp_params"]]
    if len(warp_params) != 5:
        raise ValueError(f"Expected five warp parameters for {row['images'][0]}")
    correction = None
    if correction_options is not None:
        correction = plan_page_correction(image_shape, warp_params, **correction_options)
    page_correction = None
    if correction is not None:
        page_correction = {
            "homography": None if correction.homography is None else correction.homography.tolist(),
            "rot90_k": correction.rot90_k,
        }
    return {
        **row,
        "image_size": [width, height],
        "layout_shape_mode": "auto",
        "warp_params": warp_params,
        "page_correction": page_correction,
        "layout_result": [
            serialize_region(index, box, width, height) for index, box in enumerate(result["boxes"])
        ],
    }
