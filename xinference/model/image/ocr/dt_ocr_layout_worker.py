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

"""Standalone PaddleX process. Run by file path to avoid importing torch via Xinference."""

import ctypes
import ctypes.util
import json
import logging
import os
import platform
import signal
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace
from typing import Any


class LayoutWorker:
    def __init__(self, model_path: str):
        if __package__:
            from ....thirdparty.dtocr import pipeline
            from ....thirdparty.dtocr.layout import detector
            from ....thirdparty.dtocr.recognition import cropping
        else:
            # This worker runs by file path. Load only the vendored package
            # without importing xinference or exposing other bundled projects.
            sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "thirdparty"))
            try:
                from dtocr import pipeline
                from dtocr.layout import detector
                from dtocr.recognition import cropping
            finally:
                sys.path.pop(0)

        self._pipeline_cls = pipeline.Pipeline
        self._detector = detector
        self._cropping = cropping
        self._model_path = model_path
        self._pipeline: Any = None
        self._fallback_cpu = False

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.detector[0].close()
            self._pipeline = None

    def _detect(self, path: str, device: str) -> dict:
        if self._pipeline is None or self._pipeline.config.layout_device != device:
            self.close()
            config = SimpleNamespace(
                layout_model=self._model_path, layout_device=device
            )
            pipeline = self._pipeline_cls(config)
            pipeline.prepare()
            self._pipeline = pipeline
        [(_, row)] = self._detector.detect(
            [(0, {"images": [path]})], self._pipeline.detector
        )
        return row

    def prepare(self, directory: Path, requested: str) -> dict:
        path = str(directory / "page.png")
        device = (
            "cpu"
            if requested == "auto" and self._fallback_cpu
            else self._detector.resolve_layout_device(requested)
        )
        try:
            row = self._detect(path, device)
        except RuntimeError:
            if requested != "auto" or not device.startswith("gpu"):
                raise
            logging.warning("PP-DocLayoutV4 GPU failed, retrying on CPU", exc_info=True)
            row = self._detect(path, "cpu")
            self._fallback_cpu = True

        regions = row["layout_result"]
        geometry = {
            key: row[key]
            for key in ("image_size", "layout_shape_mode", "page_correction")
        }
        read_rgb, crop_by_boxes = self._pipeline.cropper
        try:
            # PP-DocLayoutV4 emits reading order, including unnumbered headers.
            # Keep skipped figures in the result but do not send them to the VLM.
            for index, region in enumerate(regions):
                task = region["task_type"]
                if task != "skip":
                    crop = self._cropping.crop_paddlex_region(
                        path,
                        region=region,
                        geometry=geometry,
                        read_rgb=read_rgb,
                        crop_by_boxes=crop_by_boxes,
                        page_regions=regions,
                    )
                    with crop:
                        self._cropping.fit_image(crop).save(
                            directory / f"{index}.png", compress_level=1
                        )
        finally:
            # The official cropper caches decoded pages by path.
            read_rgb.cache_clear()
        return {"layout_result": regions, "crop_geometry": geometry}


class _LayoutPathFinder(PathFinder):
    # PaddleX imports ModelScope, whose logger eagerly imports torch if it
    # can be found. Hide it in this process only. sys.modules["torch"] = None
    # would break scipy's array type checks.
    @classmethod
    def find_spec(cls, fullname: str, *args: Any, **kwargs: Any) -> Any:
        if fullname == "torch":
            return None
        return super().find_spec(fullname, *args, **kwargs)


def _terminate(*_: Any) -> None:
    raise SystemExit(0)


def main() -> None:
    # Some native dependencies write to fd 1. Reserve the original pipe for
    # responses before importing any of them, including dtocr's cropper.
    with os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1) as replies:
        os.dup2(2, 1)
        if PathFinder in sys.meta_path:
            sys.meta_path[sys.meta_path.index(PathFinder)] = _LayoutPathFinder
        # The bundled OpenBLAS in the Paddle 3.3.0 aarch64 wheel can
        # segfault on GB10 during prediction. Resolve the system BLAS first.
        if sys.platform == "linux" and platform.machine() == "aarch64":
            blas = ctypes.util.find_library("openblas")
            if blas:
                ctypes.CDLL(blas, mode=ctypes.RTLD_GLOBAL)
        signal.signal(signal.SIGTERM, _terminate)
        worker = LayoutWorker(sys.argv[1])
        try:
            # The parent is the only writer. Its exit also closes the pipe.
            for line in sys.stdin.buffer:
                try:
                    directory, device = json.loads(line)
                    page = worker.prepare(Path(directory), device)
                    reply = json.dumps(page, allow_nan=False)
                except Exception as exc:
                    logging.exception("PP-DocLayoutV4 failed")
                    reply = json.dumps({"error": str(exc)})
                print(reply, file=replies)
        finally:
            worker.close()


if __name__ == "__main__":
    main()
