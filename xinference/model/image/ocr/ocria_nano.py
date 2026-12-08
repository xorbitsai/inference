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

import importlib.util
import io
import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from PIL import Image

from .ocr_family import OCRModel

if TYPE_CHECKING:
    from liteparse import LiteParse

    from ..core import ImageModelFamilyV2

logger = logging.getLogger(__name__)

_BACKEND = "ocria-nano"
_LAYOUT_FILE = "tablenet.onnx"
_MODEL_FILES = (
    "det.onnx",
    "det.meta.json",
    "router.onnx",
    "rec_latin.onnx",
    "rec_latin.charset.json",
    "rec_cjk.onnx",
    "rec_cjk.charset.json",
    "rec_rtl.onnx",
    "rec_rtl.charset.json",
    "rec_rtl.meta.json",
    "rec_world.onnx",
    "rec_world.charset.json",
    _LAYOUT_FILE,
)

# LiteParse keeps the models and native runtime alive for the process lifetime.
_runtime_lock = threading.Lock()
_bound_model_path: Optional[Path] = None
_bound_model_dir: Optional[tempfile.TemporaryDirectory] = None


def _onnx_runtime_library() -> Path:
    configured_path = os.environ.get("ORT_DYLIB_PATH")
    if configured_path:
        path = Path(configured_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"ORT_DYLIB_PATH does not name a file: {path}")
        return path

    spec = importlib.util.find_spec("onnxruntime")
    if spec and spec.submodule_search_locations:
        for location in spec.submodule_search_locations:
            capi = Path(location) / "capi"
            for pattern in (
                "libonnxruntime.so",
                "libonnxruntime.so.*",
                "libonnxruntime*.dylib",
                "onnxruntime.dll",
            ):
                for path in sorted(capi.glob(pattern)):
                    if path.is_file():
                        return path.resolve()
    raise RuntimeError(
        "OCRia-nano-1 requires the ONNX Runtime shared library. "
        "Install onnxruntime>=1.24.3 or set ORT_DYLIB_PATH to the library."
    )


def _bind_model_path(model_path: Path) -> None:
    global _bound_model_path, _bound_model_dir

    if _bound_model_path is not None:
        if _bound_model_path != model_path:
            raise RuntimeError(
                f"LiteParse in this process already uses {_bound_model_path}. "
                f"Load OCRia-nano-1 from {model_path} in a separate model process."
            )
        return

    missing = [name for name in _MODEL_FILES if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete OCRia-nano-1 snapshot at {model_path}: {', '.join(missing)}"
        )
    runtime_library = _onnx_runtime_library()
    model_dir = tempfile.TemporaryDirectory(prefix="xinference-ocria-nano-")
    alias = Path(model_dir.name) / _BACKEND
    try:
        try:
            alias.symlink_to(model_path, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            # Windows may require privileges to create a directory symlink.
            alias.mkdir()
            for name in _MODEL_FILES:
                shutil.copyfile(model_path / name, alias / name)
    except OSError:
        model_dir.cleanup()
        raise

    os.environ["LITEPARSE_MODEL_DIR"] = model_dir.name
    os.environ["ORT_DYLIB_PATH"] = str(runtime_library)
    _bound_model_path = model_path
    _bound_model_dir = model_dir


def _parse_image(parser: "LiteParse", image: Image.Image) -> str:
    with io.BytesIO() as buffer:
        image.convert("RGB").save(buffer, format="PNG")
        return parser.parse(buffer.getvalue()).text


class OCRiaNanoModel(OCRModel):
    required_libs = ("liteparse",)

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_name == "OCRia-nano-1"
            and getattr(model_family, "model_format", None) == "onnx"
        )

    def __init__(
        self,
        model_uid: str,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        model_spec: Optional["ImageModelFamilyV2"] = None,
        **kwargs: Any,
    ) -> None:
        if device not in (None, "cpu"):
            raise ValueError("OCRia-nano-1 requires device='cpu'.")
        self._model_uid = model_uid
        self._model_path = model_path
        self.model_family = model_spec
        self._parser: Optional["LiteParse"] = None

    @property
    def model_ability(self):
        return (self.model_family.model_ability or []) if self.model_family else []

    def load(self) -> None:
        if not self._model_path:
            raise ValueError("OCRia-nano-1 requires a local model directory.")
        model_path = Path(self._model_path).resolve()
        with _runtime_lock:
            if self._parser is not None:
                return
            _bind_model_path(model_path)

            from liteparse import LiteParse

            parser = LiteParse(
                ocr_enabled=True,
                ocr_backend=_BACKEND,
                ocr_failure_fatal=True,
                output_format="markdown",
                image_mode="off",
                keep_headers_footers=True,
                quiet=True,
                table_model=model_path / _LAYOUT_FILE,
            )
            try:
                backend = parser.get_config().ocr_backend
            except AttributeError as exc:
                # LiteParse 2.21.4 omits this unrelated field on its native config.
                if exc.name != "keep_clipped_text":
                    raise
                backend = parser._native.config.ocr_backend
            if backend != _BACKEND:
                raise RuntimeError(
                    f"Expected LiteParse backend {_BACKEND}, got {backend}"
                )

            # LiteParse initializes OCR lazily. Exercise it on a raster page before
            # reporting a successful load so missing or broken runtime files fail here.
            with Image.new("RGB", (64, 64), "white") as probe:
                _parse_image(parser, probe)
            self._parser = parser
        logger.info(
            "Loaded OCRia-nano-1 backend %s on CPU from %s", backend, model_path
        )

    def ocr(self, image: Image.Image, **kwargs: Any) -> str:
        if not isinstance(image, Image.Image):
            raise ValueError("Input must be a PIL Image")
        if self._parser is None:
            self.load()
        assert self._parser is not None
        return _parse_image(self._parser, image)
