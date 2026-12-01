# Copyright 2026 Xinference Holdings Pte. Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import struct
import threading
from typing import TYPE_CHECKING, Any, Iterator, Optional

from ...core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ..scheduler.core import AbortRequestMessage
from ..utils import resolve_media_seed
from . import MAX_MESH_IMAGE_BYTES, MAX_MESH_INFERENCE_STEPS
from .pixal3d_runtime import (
    CHECK_CANCELLED,
    PIXAL3D_LOW_VRAM_ENV,
    PIXAL3D_RUNTIME_ROOT_ENV,
    load_pixal3d_pipeline,
    offload_pixal3d_pipeline,
    resolve_pixal3d_runtime,
)
from .utils import decode_mesh_reference

if TYPE_CHECKING:
    from _thread import LockType

    from PIL.Image import Image

    from ...core.progress_tracker import Progressor
    from .core import ThreeDModelFamilyV1

_DECIMATION_TARGET = 1_000_000
_RASTER_TRIANGLE_LIMIT = 16_777_216
_MAX_GLB_BYTES = 64 * 1024 * 1024
_GLB_CHUNK_BYTES = 256 * 1024


class _MeshGenerationCancelled(RuntimeError):
    pass


def _estimate_camera(image: "Image", moge: Any, device: Any) -> dict[str, float]:
    import numpy as np
    import torch

    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(pixels).permute(2, 0, 1).to(device)
    fx = float(moge.infer(image_tensor)["intrinsics"].squeeze()[0, 0].item())
    if not math.isfinite(fx) or fx <= 0:
        raise RuntimeError("MoGe-2 produced an invalid horizontal focal length")
    # With the official unit mesh scale and zero image extension, projecting
    # x=-0.5 to the left edge yields a distance equal to the normalized focal length.
    return {
        "camera_angle_x": 2 * math.atan(0.5 / fx),
        "distance": fx,
        "mesh_scale": 1.0,
    }


def _export_glb(mesh: Any, textured: bool) -> bytes:
    import numpy as np
    import trimesh

    if mesh is None or not len(mesh.vertices) or not len(mesh.faces):
        raise RuntimeError("Pixal3D produced an empty mesh")
    if textured:
        from o_voxel.postprocess import to_glb

        if len(mesh.faces) > _RASTER_TRIANGLE_LIMIT:
            mesh.simplify(_RASTER_TRIANGLE_LIMIT)
        exported = to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=_DECIMATION_TARGET,
            # Keep the two embedded PNGs within the GLB response budget.
            texture_size=2048,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
        )
    else:
        if len(mesh.faces) > _DECIMATION_TARGET:
            mesh.simplify(_DECIMATION_TARGET)
        vertices = mesh.vertices.detach().cpu().numpy()[:, [0, 2, 1]]
        vertices[:, 2] *= -1  # Match the o-voxel GLB coordinate conversion.
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[255, 255, 255, 255],
            metallicFactor=0.0,
            roughnessFactor=1.0,
            doubleSided=True,
        )
        exported = trimesh.Trimesh(
            vertices=vertices,
            faces=mesh.faces.detach().cpu().numpy(),
            process=False,
            visual=trimesh.visual.TextureVisuals(material=material),
        )
    if (
        not len(exported.vertices)
        or not len(exported.faces)
        or exported.faces.shape[1:] != (3,)
        or not np.isfinite(exported.vertices).all()
        or exported.faces.min() < 0
        or exported.faces.max() >= len(exported.vertices)
    ):
        raise RuntimeError("Pixal3D produced an invalid triangle mesh")
    # Apply the rotation from the official single-image inference example.
    exported.apply_transform(
        np.array(
            [[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
            dtype=np.float64,
        )
    )
    # Embedded PNG textures work with generic GLB clients.
    glb = exported.export(file_type="glb")
    if (
        not isinstance(glb, bytes)
        or len(glb) < 12
        or struct.unpack_from("<4sII", glb) != (b"glTF", 2, len(glb))
    ):
        raise RuntimeError("Pixal3D produced an invalid GLB header")
    if len(glb) > _MAX_GLB_BYTES:
        raise RuntimeError("Pixal3D GLB exceeds 64 MiB")
    return glb


class Pixal3DModel:
    allow_batch = False

    def __init__(
        self, model_uid: str, model_path: str, model_spec: "ThreeDModelFamilyV1"
    ):
        self._model_uid = model_uid
        self._model_path = model_path
        self._model_spec = model_spec
        # Read the worker's configuration before serializing to the model subpool.
        self._runtime_root = resolve_pixal3d_runtime()
        self._low_vram = os.environ.get(PIXAL3D_LOW_VRAM_ENV, "0") == "1"
        self._pipeline: Any = None
        self._moge: Any = None
        self._device: Any = None
        self._request_lock: Optional["LockType"] = None
        self._requests: dict[str, threading.Event] = {}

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
        import torch

        from .pixal3d_cache import resolve_pipeline_config

        if self._runtime_root is None:
            raise RuntimeError(
                f"Set {PIXAL3D_RUNTIME_ROOT_ENV} on the worker to launch Pixal3D"
            )
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Pixal3D requires exactly one visible NVIDIA CUDA GPU")
        self._device = torch.device("cuda:0")
        self._pipeline, self._moge = load_pixal3d_pipeline(
            self._runtime_root,
            resolve_pipeline_config(self._model_path),
            self._device,
            self._low_vram,
        )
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
        import torch

        if not isinstance(textured, bool):
            raise InvalidModelRequestError("textured must be a boolean")
        if self._pipeline is None or self._request_lock is None:
            raise RuntimeError("Pixal3D has not been loaded")
        steps = num_inference_steps
        if steps is None:
            steps = (self._model_spec.default_generate_config or {}).get(
                "num_inference_steps", 12
            )
        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or not 1 <= steps <= MAX_MESH_INFERENCE_STEPS
        ):
            raise InvalidModelRequestError(
                f"num_inference_steps must be an integer between 1 and {MAX_MESH_INFERENCE_STEPS}"
            )
        try:
            seed = resolve_media_seed(-1 if seed is None else seed)
        except ValueError as error:
            raise InvalidModelRequestError(str(error)) from error

        with self._request_lock:
            event = self._requests.get(request_id) if request_id is not None else None

        def check_cancelled() -> None:
            if event is not None and event.is_set():
                raise _MeshGenerationCancelled(
                    f"Mesh generation request {request_id} was cancelled"
                )

        check_cancelled()
        reference = decode_mesh_reference(image, MAX_MESH_IMAGE_BYTES)
        token = CHECK_CANCELLED.set(check_cancelled)
        try:
            with torch.no_grad():
                try:
                    prepared = self._pipeline.preprocess_image(reference)
                except ValueError as error:
                    raise InvalidModelRequestError(
                        "Pixal3D could not identify a visible foreground in the reference image"
                    ) from error
                if min(prepared.size) < 2:
                    raise InvalidModelRequestError(
                        "Pixal3D could not identify a visible foreground in the reference image"
                    )
                check_cancelled()
                try:
                    self._moge.to(self._device)
                    camera = _estimate_camera(prepared, self._moge, self._device)
                finally:
                    self._moge.cpu()
                    torch.cuda.empty_cache()
                check_cancelled()
                if progressor is not None:
                    progressor.set_progress(0.2)
                meshes = self._pipeline.run(
                    prepared,
                    camera_params=camera,
                    seed=seed,
                    sparse_structure_sampler_params={"steps": steps},
                    shape_slat_sampler_params={"steps": steps},
                    tex_slat_sampler_params={"steps": steps},
                    preprocess_image=False,
                )
                check_cancelled()
                if progressor is not None:
                    progressor.set_progress(0.8)
                glb = _export_glb(meshes[0] if meshes else None, textured)
        except Exception:
            if self._low_vram:
                offload_pixal3d_pipeline(self._pipeline)
                torch.cuda.empty_cache()
            raise
        finally:
            CHECK_CANCELLED.reset(token)
        check_cancelled()
        if progressor is not None:
            progressor.set_progress(1.0)
        return (
            glb[offset : offset + _GLB_CHUNK_BYTES]
            for offset in range(0, len(glb), _GLB_CHUNK_BYTES)
        )
