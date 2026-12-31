# Modified by Xinference to omit the standalone CLI and process pool.
"""Compute document layout on page images using PP-DocLayoutV4 (GPU recommended, CPU fallback)."""

import re
from pathlib import Path

LAYOUT_CPU_THREADS = 2
LAYOUT_BATCH_SIZE = 64
LAYOUT_GPU_BATCH_SIZE = 16
_DEVICE_RE = re.compile(r"^(?:auto|cpu|(?:gpu|cuda)(?::[0-9]+)?)$")


def normalize_layout_device(device: str) -> str:
    raw = (device or "auto").strip().lower()
    if not _DEVICE_RE.match(raw):
        raise ValueError(
            f"Unsupported layout device {device!r}; use 'auto', 'cpu', 'gpu', 'gpu:N', 'cuda', or 'cuda:N'"
        )
    if raw in {"gpu", "cuda"}:
        return "gpu:0"
    if raw.startswith("cuda:"):
        return "gpu:" + raw.split(":", 1)[1]
    return raw


def resolve_layout_device(device: str = "auto") -> str:
    target = normalize_layout_device(device)
    if target != "auto":
        return target
    import paddle

    if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
        return "gpu:0"
    return "cpu"


def build_detector(model_dir, config, device: str = "auto"):
    import cv2
    import paddle
    import paddlex
    import yaml
    from paddlex.inference.pipelines.paddleocr_vl.utils import filter_overlap_boxes

    from .serialize_layout import serialize_page

    cv2.setNumThreads(1)
    if (paddle.__version__, paddlex.__version__) != ("3.3.0", "3.8.0"):
        raise ValueError("Use PaddlePaddle 3.3.0 and PaddleX 3.8.0 for this comparison")
    resolved = resolve_layout_device(device)
    if resolved.startswith("gpu"):
        if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
            raise RuntimeError(
                f"Layout device {resolved!r} requested, but CUDA is unavailable in PaddlePaddle. "
                "Install paddlepaddle-gpu==3.3.0 or pass --layout-device cpu."
            )
    cfg = Path(paddlex.__file__).parent / "configs/pipelines/PaddleOCR-VL-1.8.yaml"
    ld = yaml.safe_load(cfg.read_text())["SubModules"]["LayoutDetection"]
    labels = yaml.safe_load((model_dir / "inference.yml").read_text())["label_list"]
    if len(labels) != 25 or [labels[k] for k in (5, 14, 22)] != [
        "display_formula",
        "image",
        "text",
    ]:
        raise ValueError("Unexpected layout class mapping")
    overrides = config.get("classes", {})
    if set(overrides) - set(labels):
        raise ValueError("Unknown layout class")
    base = config.get("threshold", 0.25)
    threshold = {i: overrides.get(name, base) for i, name in enumerate(labels)} if overrides else base
    fixed = {k: ld[k] for k in ("layout_nms", "layout_merge_bboxes_mode", "layout_unclip_ratio")}
    fixed["layout_merge_bboxes_mode"] = {
        **fixed["layout_merge_bboxes_mode"],
        **{labels.index(k): v for k, v in config.get("merge", {}).items()},
    }
    extra = (
        {}
        if resolved.startswith("gpu")
        else {"cpu_threads": LAYOUT_CPU_THREADS, "enable_mkldnn": False}
    )
    model = paddlex.create_model(
        model_name="PP-DocLayoutV4",
        model_dir=str(model_dir),
        device=resolved,
        threshold=0.25,
        **extra,
        **fixed,
    )
    correction = {"conf_thresh": 0.90, "min_roll": 2.0, "min_shear": 2.0, "min_keystone": 2.0}
    batch_size = LAYOUT_GPU_BATCH_SIZE if resolved.startswith("gpu") else LAYOUT_BATCH_SIZE
    return model, threshold, fixed, correction, config, filter_overlap_boxes, serialize_page, batch_size


def detect(part, detector):
    if len(detector) == 8:
        model, threshold, fixed, correction, config, filter_overlap_boxes, serialize_page, batch_size = (
            detector
        )
    else:
        model, threshold, fixed, correction, config, filter_overlap_boxes, serialize_page = detector
        batch_size = LAYOUT_BATCH_SIZE
    result = []
    for start in range(0, len(part), batch_size):
        batch = part[start : start + batch_size]
        paths = [row["images"][0] for _, row in batch]
        iterator = model.predict(
            paths,
            batch_size=batch_size,
            threshold=threshold,
            layout_shape_mode="auto",
            filter_overlap_boxes=False,
            layout_split_formula=config.get("split", False),
            layout_merge_bboxes_mode=fixed["layout_merge_bboxes_mode"],
        )
        for (idx, row), rr in zip(batch, iterator, strict=True):
            if rr["input_path"] != row["images"][0]:
                raise RuntimeError("Image order changed")
            rr["boxes"] = filter_overlap_boxes({"boxes": rr["boxes"]}, "auto")["boxes"]
            result.append((idx, serialize_page(row, rr, correction)))
    return result
