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

"""DT-OCR page analysis and reconstruction shared by both recognition engines."""

import json
import os
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

from ....core.exceptions import InvalidModelRequestError
from .._compat import has_transparency

_LAYOUT_WORKER = Path(__file__).with_name("dt_ocr_layout_worker.py")
_LAYOUT_TIMEOUT = 300


def rgb_frame(image: Image.Image) -> Image.Image:
    """Apply the upstream page orientation and white background to PIL inputs."""
    frame = ImageOps.exif_transpose(image)
    if has_transparency(frame):
        with frame.convert("RGBA") as rgba:
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
    return frame if frame.mode == "RGB" else frame.convert("RGB")


def format_table(text: str, table_format: str = "html") -> str:
    if table_format == "otsl":
        return text
    if table_format != "html":
        raise InvalidModelRequestError("table_format must be 'html' or 'otsl'")

    from ....thirdparty.dtocr.postprocess.otsl import convert_otsl_to_html

    # Do not lose model output if the response contains no OTSL cells.
    return convert_otsl_to_html(text) or text


class DTDocument:
    """Keep one lazy PP-DocLayoutV4 predictor, never the rendered document."""

    def __init__(self, layout_path: Callable[[], str]):
        self._layout_path = layout_path
        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def _release(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        assert process.stdin and process.stdout
        with process:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close(self) -> None:
        with self._lock:
            self._release()

    def _detect(self, directory: str, device: str) -> dict:
        # Paddle and PyTorch can load incompatible native libraries. Keep
        # Paddle out of the model process, including when probing CUDA.
        if self._process is None or self._process.poll() is not None:
            self._release()
            self._process = subprocess.Popen(
                [sys.executable, str(_LAYOUT_WORKER), self._layout_path()],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
        process = self._process
        assert process.stdin and process.stdout
        expired = threading.Event()

        def abort() -> None:
            expired.set()
            process.kill()

        timer = threading.Timer(_LAYOUT_TIMEOUT, abort)
        timer.daemon = True
        timer.start()
        try:
            process.stdin.write((json.dumps([directory, device]) + "\n").encode())
            process.stdin.flush()
            line = process.stdout.readline()
            if expired.is_set():
                raise TimeoutError("PP-DocLayoutV4 timed out")
            if not line:
                raise RuntimeError("PP-DocLayoutV4 worker exited unexpectedly")
            page = json.loads(line)
            if "error" in page:
                raise RuntimeError(page["error"])
            return page
        except BaseException:
            self._release()
            raise
        finally:
            timer.cancel()
            timer.join()

    def prepare(
        self, image: Image.Image, layout_device: str = "auto"
    ) -> Tuple[dict, List[Tuple[str, Image.Image]]]:
        """Run layout serially. Return detached crops for concurrent recognition."""
        from ....thirdparty.dtocr.layout.detector import normalize_layout_device

        if not isinstance(layout_device, str):
            raise InvalidModelRequestError("layout_device must be a string")
        try:
            requested = normalize_layout_device(layout_device)
        except ValueError as e:
            raise InvalidModelRequestError(str(e)) from e

        # The upstream detector accepts file paths. Keep just this page on disk.
        with self._lock, TemporaryDirectory(prefix="dt-ocr-") as directory:
            with rgb_frame(image) as frame:
                frame.save(Path(directory) / "page.png", compress_level=1)
            page = self._detect(directory, requested)
            crops = []
            for index, region in enumerate(page["layout_result"]):
                task = region["task_type"]
                if task != "skip":
                    with Image.open(Path(directory) / f"{index}.png") as crop:
                        crops.append((task, crop.copy()))
            return page, crops

    @staticmethod
    def finish(
        page: dict,
        outputs: Sequence[str],
        table_format: str = "html",
        page_id: int = 1,
        page_rules: bool = True,
    ) -> dict:
        from ....thirdparty.dtocr.pipeline import page_result

        recognized = (r for r in page["layout_result"] if r["task_type"] != "skip")
        for region, text in zip(recognized, outputs, strict=True):
            if region["task_type"] == "table":
                text = format_table(text, table_format)
            region["merged"] = text
        return asdict(page_result(page_id, page, page_rules=page_rules))
