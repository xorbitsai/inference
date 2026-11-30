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

import hashlib
import inspect
import json
import struct
import sys
import threading
from _thread import LockType
from contextlib import contextmanager
from importlib import import_module
from io import BytesIO
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import TYPE_CHECKING, Callable, Dict, Iterator, Optional

from packaging.version import Version

from ...core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ..cache_manager import CacheManager
from ..scheduler.core import AbortRequestMessage
from ..utils import resolve_media_seed
from . import MAX_MESH_IMAGE_BYTES, MAX_MESH_INFERENCE_STEPS
from .hunyuan3d_runtime import (
    PAINT_RUNTIME_ROOT_ENV,
    SHAPE_RUNTIME_ROOT_ENV,
    resolve_paint_runtime,
    resolve_shape_runtime,
)

if TYPE_CHECKING:
    from PIL.Image import Image

    from ...core.progress_tracker import Progressor
    from .core import ThreeDModelFamilyV1

_CONFIG_FILE = "hunyuan3d-dit-v2-1/config.yaml"
_CHECKPOINT_FILE = "hunyuan3d-dit-v2-1/model.fp16.ckpt"
_MODEL_FILE_SIZES = {_CONFIG_FILE: 2078, _CHECKPOINT_FILE: 7_366_389_768}
_CONFIG_SHA256 = "a9e9b66f0163a9b827d730633ac88f47fcc8e3071dcbb9ee12d88ef7537c5c6e"
_CHECKPOINT_SHA256 = "6b519fc7242f78e9b5f47ea4d55668fe3d944a2d27332f4ca68d29a6ff603f5e"
_MAX_IMAGE_DIMENSION = 4096
_MAX_GLB_BYTES = 64 * 1024 * 1024
_GLB_CHUNK_BYTES = 256 * 1024
_MIN_TORCH_VERSION = Version("2.10.0")
_OCTREE_RESOLUTION = 256
_PAINT_START_PROGRESS = 0.62
_PAINT_RUN_PROGRESS = 0.73


class _MeshGenerationCancelled(RuntimeError):
    pass


def _check_runtime_origin(name: str, module: ModuleType, expected: Path) -> None:
    origin = getattr(module, "__file__", None)
    if origin is None or Path(origin).resolve() != expected:
        raise RuntimeError(
            f"{name} was imported from outside the configured Hunyuan3D runtime"
        )


@contextmanager
def _import_runtime(package: Path, entrypoint: str) -> Iterator[ModuleType]:
    package_file = package / "__init__.py"
    module_file = package / f"{entrypoint}.py"
    if any(
        not path.is_file() or path.resolve() != path
        for path in (package_file, module_file)
    ):
        raise RuntimeError(f"Hunyuan3D runtime files are missing from {package}")

    qualified_name = f"{package.name}.{entrypoint}"
    for name, path in ((package.name, package_file), (qualified_name, module_file)):
        loaded = sys.modules.get(name)
        if loaded is not None:
            _check_runtime_origin(name, loaded, path)

    import_root = str(package.parent)
    sys.path.insert(0, import_root)
    try:
        module = import_module(qualified_name)
        loaded_package = sys.modules.get(package.name)
        if loaded_package is not None:
            _check_runtime_origin(package.name, loaded_package, package_file)
        _check_runtime_origin(qualified_name, module, module_file)
        yield module
    finally:
        sys.path.remove(import_root)


def _verify_file(
    path: Path,
    expected_digest: str,
    *,
    label: str = "Shape",
    check_cancelled: Optional[Callable[[], None]] = None,
) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            if check_cancelled is not None:
                check_cancelled()
    if digest.hexdigest() != expected_digest:
        raise ValueError(f"SHA-256 mismatch for Hunyuan3D {label} file: {path}")


def _validate_glb(glb: bytes, stage: str) -> None:
    if not isinstance(glb, bytes) or len(glb) < 12:
        raise RuntimeError(f"Hunyuan3D {stage} produced an invalid GLB")
    if len(glb) > _MAX_GLB_BYTES:
        raise RuntimeError(f"Hunyuan3D {stage} GLB exceeds 64 MiB")
    if struct.unpack_from("<4sII", glb) != (b"glTF", 2, len(glb)):
        raise RuntimeError(f"Hunyuan3D {stage} produced an invalid GLB header")


def _validate_painted_glb(glb: bytes) -> None:
    _validate_glb(glb, "Paint")
    try:
        json_size, json_type = struct.unpack_from("<I4s", glb, 12)
        json_end = 20 + json_size
        binary_size, binary_type = struct.unpack_from("<I4s", glb, json_end)
        binary_start = json_end + 8
        if (
            json_type != b"JSON"
            or binary_type != b"BIN\x00"
            or binary_start + binary_size != len(glb)
        ):
            raise ValueError("Invalid GLB chunks")
        document = json.loads(glb[20:json_end])
        buffers = document["buffers"]
        if len(buffers) != 1 or "uri" in buffers[0]:
            raise ValueError("Expected embedded GLB buffer")
        images = document["images"]
        if not images:
            raise ValueError("Expected GLB texture images")
        for image in images:
            view = document["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            if (
                "uri" in image
                or image["mimeType"] != "image/png"
                or view["buffer"] != 0
                or start < 0
                or view["byteLength"] < 8
                or start + view["byteLength"] > binary_size
                or glb[binary_start + start : binary_start + start + 8]
                != b"\x89PNG\r\n\x1a\n"
            ):
                raise ValueError("Expected embedded PNG texture")
        primitives = [p for mesh in document["meshes"] for p in mesh["primitives"]]
        if not primitives:
            raise ValueError("Expected GLB mesh primitives")
        for primitive in primitives:
            if "TEXCOORD_0" not in primitive["attributes"]:
                raise ValueError("Expected GLB UV coordinates")
            material = document["materials"][primitive["material"]]
            pbr = material["pbrMetallicRoughness"]
            for name in ("baseColorTexture", "metallicRoughnessTexture"):
                texture = document["textures"][pbr[name]["index"]]
                images[texture["source"]]
    except (
        AttributeError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        struct.error,
    ) as error:
        raise RuntimeError(
            "Hunyuan3D Paint produced a GLB without embedded PNG PBR textures"
        ) from error


def _decode_reference(image: bytes) -> "Image":
    from PIL import Image, ImageOps

    if not image or len(image) > MAX_MESH_IMAGE_BYTES:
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

    # The upstream crop uses max-minus-min coordinates, so resizing a
    # two-pixel-wide strip can round its target width to zero.
    bounds = decoded.getchannel("A").getbbox()
    if bounds is None or bounds[2] - bounds[0] < 3 or bounds[3] - bounds[1] < 3:
        raise InvalidModelRequestError(
            "Mesh reference image must span at least 3 visible pixels in each dimension"
        )
    return decoded


class Hunyuan3DShapeCacheManager(CacheManager):
    def __init__(self, model_family: "ThreeDModelFamilyV1"):
        cache_config = dict(model_family.cache_config or {})
        if not cache_config.get("allow_patterns"):
            cache_config["allow_patterns"] = list(_MODEL_FILE_SIZES)
        super().__init__(model_family.copy(update={"cache_config": cache_config}))

    def get_cache_status(self) -> bool:
        cache_root = Path(self.get_cache_dir())
        try:
            for filename, size in _MODEL_FILE_SIZES.items():
                info = (cache_root / filename).stat()
                if not S_ISREG(info.st_mode) or info.st_size != size:
                    return False
        except OSError:
            return False
        return True

    def _link_snapshot(self, download_dir: str, cache_dir: str) -> None:
        from ..utils import create_symlink

        patterns = (self._model_family.cache_config or {}).get("allow_patterns")
        create_symlink(download_dir, cache_dir, allow_patterns=patterns)

    def cache(self) -> str:
        path = super().cache()
        if not self.get_cache_status():
            raise ValueError(f"Incomplete Hunyuan3D Shape cache at {path}")
        return path


class Hunyuan3DShapeModel:
    allow_batch = False

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "ThreeDModelFamilyV1",
        *,
        paint_model_path: Optional[str] = None,
    ):
        self._model_uid = model_uid
        self._model_path = model_path
        # The Worker constructs the instance before serializing it to the model
        # subpool. Use its configuration before any request-provided subpool env.
        self._shape_runtime = resolve_shape_runtime()
        self._paint_runtime = resolve_paint_runtime()
        if model_spec.supports_mesh_texture and self._paint_runtime is None:
            model_spec = model_spec.copy(update={"supports_mesh_texture": False})
        self._model_spec = model_spec
        self._paint_model_path = paint_model_path
        self._pipeline = None
        self._shape_on_device = False
        # Model construction happens before xoscar serializes the instance.
        self._request_lock: Optional[LockType] = None
        self._requests: Dict[str, threading.Event] = {}

    @property
    def model_family(self) -> "ThreeDModelFamilyV1":
        return self._model_spec

    @property
    def model_spec(self) -> "ThreeDModelFamilyV1":
        return self._model_spec

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    def load(self) -> None:
        if self._shape_runtime is None:
            raise RuntimeError(
                f"Set {SHAPE_RUNTIME_ROOT_ENV} on the worker to launch Hunyuan3D-2.1"
            )
        import torch

        if Version(torch.__version__) < _MIN_TORCH_VERSION:
            raise RuntimeError(
                f"Hunyuan3D Shape requires PyTorch >= {_MIN_TORCH_VERSION}; "
                f"found {torch.__version__}"
            )
        if not torch.version.cuda or not torch.cuda.is_available():
            raise RuntimeError("Hunyuan3D Shape requires an NVIDIA CUDA GPU")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Hunyuan3D Shape requires exactly one visible CUDA GPU")

        weight_dir = Path(self._model_path)
        config = weight_dir / _CONFIG_FILE
        checkpoint = weight_dir / _CHECKPOINT_FILE
        # The upstream loader imports classes specified by the YAML and
        # deserializes the checkpoint. Only accept the verified upstream files.
        _verify_file(config, _CONFIG_SHA256)
        _verify_file(checkpoint, _CHECKPOINT_SHA256)

        # Upstream imports and the verified YAML use the absolute hy3dshape name.
        with _import_runtime(self._shape_runtime, "pipelines") as module:
            device = torch.device("cuda:0")
            # Release the loader's CPU checkpoint before allocating CUDA model
            # weights. Both compete for the same memory on unified-memory GPUs.
            pipeline = module.Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
                str(checkpoint),
                str(config),
                device=torch.device("cpu"),
                dtype=torch.float16,
                use_safetensors=False,
            )
            pipeline.to(device)
            self._device = device
            self._pipeline = pipeline
            self._shape_on_device = True
        self._request_lock = threading.Lock()

    def register_request(self, request_id: str) -> None:
        assert self._request_lock is not None
        with self._request_lock:
            if request_id in self._requests:
                raise RequestIdConflictError(f"Duplicate request id: {request_id}")
            self._requests[request_id] = threading.Event()

    def unregister_request(self, request_id: str) -> None:
        assert self._request_lock is not None
        with self._request_lock:
            self._requests.pop(request_id, None)

    async def abort_request(self, request_id: str) -> str:
        if self._request_lock is not None:
            with self._request_lock:
                event = self._requests.get(request_id)
                if event is not None:
                    event.set()
                    return AbortRequestMessage.DONE.name
        return AbortRequestMessage.NO_OP.name

    def _paint_mesh(
        self,
        mesh: bytes,
        reference: "Image",
        seed: Optional[int],
        check_cancelled: Callable[[], None],
        progressor: Optional["Progressor"],
    ) -> bytes:
        from .hunyuan3d_paint_assets import stage_paint_assets

        if self._paint_runtime is None:
            raise RuntimeError(
                f"Set {PAINT_RUNTIME_ROOT_ENV} on the worker to enable mesh texturing"
            )

        def on_progress(value: float) -> None:
            check_cancelled()
            if progressor is not None:
                progressor.set_progress(
                    _PAINT_RUN_PROGRESS + (0.99 - _PAINT_RUN_PROGRESS) * value
                )

        with (
            _import_runtime(self._paint_runtime, "textureGenPipeline") as module,
            TemporaryDirectory(prefix="xinference-hunyuan3d-paint-") as path,
        ):
            config_class = getattr(module, "Hunyuan3DPaintConfig", None)
            pipeline_class = getattr(module, "Hunyuan3DPaintPipeline", None)
            if (
                not callable(config_class)
                or not isinstance(pipeline_class, type)
                or not {"seed", "progress_callback"}.issubset(
                    inspect.signature(pipeline_class.__call__).parameters
                )
            ):
                raise RuntimeError(
                    f"{PAINT_RUNTIME_ROOT_ENV} must provide a compatible Paint pipeline "
                    "with seed and progress_callback parameters"
                )
            root = Path(path)
            assets = root / "assets"
            stage_paint_assets(
                self._model_spec,
                self._model_path,
                self._paint_model_path,
                assets,
                check_cancelled,
            )
            config = config_class(max_num_view=6, resolution=512)
            config.multiview_pretrained_path = str(assets / "hunyuan3d-paintpbr-v2-1")
            config.dino_ckpt_path = str(assets / "dinov2-giant")
            config.realesrgan_ckpt_path = str(assets / "RealESRGAN_x4plus.safetensors")
            check_cancelled()
            pipeline = pipeline_class(config)
            on_progress(0.0)
            source = root / "shape.glb"
            source.write_bytes(mesh)
            output = root / "painted.glb"
            pipeline(
                mesh_path=str(source),
                image_path=reference,
                output_mesh_path=str(output),
                use_remesh=False,
                save_glb=True,
                seed=seed,
                progress_callback=on_progress,
            )
            check_cancelled()
            with output.open("rb") as file:
                painted = file.read(_MAX_GLB_BYTES + 1)
            _validate_painted_glb(painted)
            return painted

    def image_to_mesh(
        self,
        image: bytes,
        *,
        seed: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        textured: bool = False,
        progressor: Optional["Progressor"] = None,
        request_id: Optional[str] = None,
    ) -> Iterator[bytes]:
        import numpy as np
        import torch

        if self._pipeline is None:
            raise RuntimeError("Hunyuan3D Shape has not been loaded")
        if not isinstance(textured, bool):
            raise InvalidModelRequestError("textured must be a boolean")
        if textured and not self._model_spec.supports_mesh_texture:
            raise InvalidModelRequestError("This model does not support mesh texturing")

        config = self._model_spec.default_generate_config or {}
        steps = num_inference_steps
        if steps is None:
            steps = config.get("num_inference_steps", MAX_MESH_INFERENCE_STEPS)
        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or not 1 <= steps <= MAX_MESH_INFERENCE_STEPS
        ):
            raise InvalidModelRequestError(
                f"num_inference_steps must be an integer between 1 and {MAX_MESH_INFERENCE_STEPS}"
            )
        try:
            seed = resolve_media_seed(seed)
        except ValueError as error:
            raise InvalidModelRequestError(str(error)) from error
        assert self._request_lock is not None
        with self._request_lock:
            event = self._requests.get(request_id) if request_id is not None else None

        def check_cancelled() -> None:
            if event is not None and event.is_set():
                raise _MeshGenerationCancelled(
                    f"Mesh generation request {request_id} was cancelled"
                )

        def on_step(step: int, _timestep, _outputs) -> None:
            check_cancelled()
            if progressor is not None:
                end = 0.60 if textured else 0.75
                progressor.set_progress(end * (step + 1) / steps)

        check_cancelled()
        reference = _decode_reference(image)
        check_cancelled()
        if not self._shape_on_device:
            self._pipeline.to(self._device)
            self._shape_on_device = True
        generator = (
            None
            if seed is None
            else torch.Generator(device=self._device).manual_seed(seed)
        )
        try:
            meshes = self._pipeline(
                image=reference,
                generator=generator,
                num_inference_steps=steps,
                octree_resolution=_OCTREE_RESOLUTION,
                output_type="trimesh",
                enable_pbar=False,
                callback=on_step,
                callback_steps=1,
            )
        except _MeshGenerationCancelled:
            # An abort can leave queued CUDA work after the sampler callback.
            torch.cuda.synchronize(self._device)
            raise
        check_cancelled()
        mesh = meshes[0] if meshes else None
        if (
            mesh is None
            or not len(mesh.vertices)
            or not len(mesh.faces)
            or mesh.faces.shape[1:] != (3,)
            or not np.isfinite(mesh.vertices).all()
            or mesh.faces.min() < 0
            or mesh.faces.max() >= len(mesh.vertices)
        ):
            raise RuntimeError("Hunyuan3D Shape produced an invalid triangle mesh")
        glb = mesh.export(file_type="glb")
        _validate_glb(glb, "Shape")
        check_cancelled()
        if textured:
            if progressor is not None:
                progressor.set_progress(_PAINT_START_PROGRESS)
            # Leave Shape on CPU until the next request. A failed Paint stage
            # may still have CUDA allocations owned by its exception traceback.
            self._shape_on_device = False
            self._pipeline.to(torch.device("cpu"))
            torch.cuda.empty_cache()
            try:
                glb = self._paint_mesh(
                    glb, reference, seed, check_cancelled, progressor
                )
            except _MeshGenerationCancelled:
                torch.cuda.synchronize(self._device)
                raise
            finally:
                torch.cuda.empty_cache()
            check_cancelled()
        if progressor is not None:
            progressor.set_progress(1.0)

        return (
            glb[offset : offset + _GLB_CHUNK_BYTES]
            for offset in range(0, len(glb), _GLB_CHUNK_BYTES)
        )
