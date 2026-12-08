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
import json
import os
import struct
import sys
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, Optional

from ...core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ..scheduler.core import AbortRequestMessage
from ..utils import resolve_media_seed
from . import MAX_MESH_IMAGE_BYTES, MAX_MESH_INFERENCE_STEPS
from .utils import decode_mesh_reference

if TYPE_CHECKING:
    from _thread import LockType

    from ...core.progress_tracker import Progressor
    from .core import ThreeDModelFamilyV1

TRELLIS2_RUNTIME_ROOT_ENV = "XINFERENCE_TRELLIS2_RUNTIME_ROOT"
_PIPELINE_MODULE = "trellis2.pipelines.trellis2_image_to_3d"
_PACKAGE_FILES = {
    "trellis2": "trellis2/__init__.py",
    "trellis2.pipelines": "trellis2/pipelines/__init__.py",
    _PIPELINE_MODULE: "trellis2/pipelines/trellis2_image_to_3d.py",
}
# These are the executable files and AutoClass configuration of BRIA's RMBG-2.0.
_RMBG_SHA256 = {
    "config.json": "c97ea21569daf66b205491a4635147dd3bc42c7c168b89d7d75b53f67ef548ae",
    "BiRefNet_config.py": "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52",
    "birefnet.py": "e499d75224b8819e985e68fb78b7a8e8c99316840474e74e16b5529f03ca2860",
}
_DECIMATION_TARGET = 1_000_000
_RASTER_TRIANGLE_LIMIT = 16_777_216
_TEXTURE_SIZE = 2048
_MAX_GLB_BYTES = 64 * 1024 * 1024
_GLB_CHUNK_BYTES = 256 * 1024
_CHECK_CANCELLED: ContextVar[Optional[Callable[[], None]]] = ContextVar(
    "trellis2_check_cancelled", default=None
)


class _MeshGenerationCancelled(RuntimeError):
    pass


def resolve_trellis2_runtime(*, required: bool = False) -> Optional[Path]:
    value = os.environ.get(TRELLIS2_RUNTIME_ROOT_ENV)
    if value is None:
        if required:
            raise ValueError(
                f"Set {TRELLIS2_RUNTIME_ROOT_ENV} on the worker to launch TRELLIS.2-4B"
            )
        return None
    root = Path(value)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(
            f"{TRELLIS2_RUNTIME_ROOT_ENV} must be an absolute path to an existing directory"
        )
    root = root.resolve()
    if not all(
        (root / filename).is_file() and (root / filename).resolve() == root / filename
        for filename in _PACKAGE_FILES.values()
    ):
        raise ValueError(
            f"{TRELLIS2_RUNTIME_ROOT_ENV} must point to a TRELLIS.2 checkout "
            "containing trellis2/pipelines/trellis2_image_to_3d.py"
        )
    return root


@contextmanager
def _import_runtime(root: Path) -> Iterator[ModuleType]:
    def check_origins() -> None:
        for name, filename in _PACKAGE_FILES.items():
            path = root / filename
            if not path.is_file() or path.resolve() != path:
                raise RuntimeError(f"TRELLIS.2 runtime file is missing: {path}")
            module = sys.modules.get(name)
            if module is not None:
                origin = getattr(module, "__file__", None)
                if origin is None or Path(origin).resolve() != path:
                    raise RuntimeError(
                        f"{name} was imported from outside the configured TRELLIS.2 runtime"
                    )

    check_origins()
    sys.path.insert(0, str(root))
    try:
        module = import_module(_PIPELINE_MODULE)
        check_origins()
        yield module
    finally:
        sys.path.remove(str(root))


def _load_rmbg(model_path: str, rembg_class: Any) -> Any:
    path = Path(model_path)
    # Expose only the verified configuration/source and the safetensors file to
    # the upstream Transformers wrapper, which uses trust_remote_code=True.
    with TemporaryDirectory(prefix="xinference-trellis2-rmbg-") as directory:
        local = Path(directory)
        for filename, expected_digest in _RMBG_SHA256.items():
            data = (path / filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected_digest:
                raise ValueError(
                    f"SHA-256 mismatch for TRELLIS.2 RMBG file: {filename}"
                )
            (local / filename).write_bytes(data)
        weights = (path / "model.safetensors").resolve(strict=True)
        (local / "model.safetensors").symlink_to(weights)
        return rembg_class(model_name=str(local))


def _load_pipeline(upstream: ModuleType, args: dict) -> Any:
    import torch.nn.functional as F
    from safetensors.torch import load_file

    model_module = import_module("trellis2.models")
    pipeline_class: Any = upstream.Trellis2ImageTo3DPipeline
    dino_class: Any = upstream.image_feature_extractor.DinoV3FeatureExtractor
    sampler_class: Any = upstream.samplers.FlowEulerGuidanceIntervalSampler

    class LocalPipeline(pipeline_class):
        def preprocess_image(self, image):
            message = "TRELLIS.2 could not identify a visible foreground in the reference image"
            try:
                cropped = super().preprocess_image(image)
            except ValueError as error:
                raise InvalidModelRequestError(message) from error
            if 0 in cropped.size:
                raise InvalidModelRequestError(message)
            return cropped

        def sample_tex_slat(self, cond, flow_model, shape_slat, sampler_params):
            # The official run method passes this argument through in every
            # resolution mode. A None value is our geometry-only request.
            if sampler_params is None:
                return None
            return super().sample_tex_slat(cond, flow_model, shape_slat, sampler_params)

        def decode_latent(self, shape_slat, tex_slat, resolution):
            if tex_slat is None:
                meshes, _ = self.decode_shape_slat(shape_slat, resolution)
                return meshes
            return super().decode_latent(shape_slat, tex_slat, resolution)

    class LocalDinoV3(dino_class):
        def extract_features(self, image):
            if hasattr(self.model, "layer"):
                return super().extract_features(image)
            # Transformers 5.4 moved the layers into a separate encoder. Read
            # its output before the final learned norm, as upstream does.
            image = image.to(self.model.embeddings.patch_embeddings.weight.dtype)
            hidden_states = self.model.embeddings(image, bool_masked_pos=None)
            position_embeddings = self.model.rope_embeddings(image)
            hidden_states = self.model.model(
                hidden_states, position_embeddings=position_embeddings
            ).last_hidden_state
            return F.layer_norm(hidden_states, hidden_states.shape[-1:])

    class RequestSampler(sampler_class):
        def sample(self, *args, **kwargs):
            kwargs["verbose"] = False
            return super().sample(*args, **kwargs)

        def sample_once(self, *args, **kwargs):
            check_cancelled = _CHECK_CANCELLED.get()
            if check_cancelled is not None:
                check_cancelled()
            return super().sample_once(*args, **kwargs)

    models = {}
    for name in pipeline_class.model_names_to_load:
        stem = args["models"][name]
        with open(f"{stem}.json", encoding="utf-8") as file:
            config = json.load(file)
        if config["name"] not in model_module.__all__:
            raise ValueError(
                f"Unsupported TRELLIS.2 checkpoint class: {config['name']}"
            )
        model = getattr(model_module, config["name"])(**config["args"])
        model.load_state_dict(load_file(f"{stem}.safetensors"), strict=False)
        models[name] = model

    samplers = {}
    for stage in ("sparse_structure", "shape_slat", "tex_slat"):
        sampler_name = f"{stage}_sampler"
        config = args[sampler_name]
        if config["name"] != "FlowEulerGuidanceIntervalSampler":
            raise ValueError(f"Unsupported TRELLIS.2 sampler: {config['name']}")
        samplers[sampler_name] = RequestSampler(**config["args"])
        samplers[f"{sampler_name}_params"] = config["params"]

    return LocalPipeline(
        models=models,
        **samplers,
        shape_slat_normalization=args["shape_slat_normalization"],
        tex_slat_normalization=args["tex_slat_normalization"],
        image_cond_model=LocalDinoV3(**args["image_cond_model"]["args"]),
        rembg_model=_load_rmbg(
            args["rembg_model"]["args"]["model_name"], upstream.rembg.BiRefNet
        ),
        default_pipeline_type=args.get("default_pipeline_type", "1024_cascade"),
        low_vram=True,
    )


def _as_glb(mesh: Any, textured: bool) -> bytes:
    import numpy as np
    import trimesh

    if mesh is None or not len(mesh.vertices) or not len(mesh.faces):
        raise RuntimeError("TRELLIS.2 produced an empty triangle mesh")
    if textured:
        from o_voxel.postprocess import to_glb

        if len(mesh.faces) > _RASTER_TRIANGLE_LIMIT:
            mesh.simplify(_RASTER_TRIANGLE_LIMIT)
        mesh = to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=_DECIMATION_TARGET,
            texture_size=_TEXTURE_SIZE,
            remesh=False,
        )
    else:
        if len(mesh.faces) > _DECIMATION_TARGET:
            mesh.simplify(_DECIMATION_TARGET)
        vertices = mesh.vertices.detach().cpu().numpy()
        # Use the same Y-up coordinate conversion as the official PBR exporter.
        vertices = vertices[:, [0, 2, 1]]
        vertices[:, 2] *= -1
        # The shape decoder can produce thin, open surfaces.
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[255, 255, 255, 255],
            metallicFactor=0.0,
            roughnessFactor=1.0,
            doubleSided=True,
        )
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=mesh.faces.detach().cpu().numpy(),
            process=False,
            visual=trimesh.visual.TextureVisuals(material=material),
        )
    if (
        not len(mesh.vertices)
        or not len(mesh.faces)
        or mesh.faces.shape[1:] != (3,)
        or not np.isfinite(mesh.vertices).all()
        or mesh.faces.min() < 0
        or mesh.faces.max() >= len(mesh.vertices)
    ):
        raise RuntimeError("TRELLIS.2 produced an invalid triangle mesh")

    glb = mesh.export(file_type="glb")
    if (
        not isinstance(glb, bytes)
        or len(glb) < 12
        or struct.unpack_from("<4sII", glb) != (b"glTF", 2, len(glb))
    ):
        raise RuntimeError("TRELLIS.2 produced an invalid GLB header")
    if len(glb) > _MAX_GLB_BYTES:
        raise RuntimeError("TRELLIS.2 GLB exceeds 64 MiB")
    return glb


class Trellis2Model:
    allow_batch = False

    def __init__(
        self, model_uid: str, model_path: str, model_spec: "ThreeDModelFamilyV1"
    ):
        self._model_uid = model_uid
        self._model_path = model_path
        self._model_spec = model_spec
        # Capture the Worker configuration before launching the model subpool.
        self._runtime_root = resolve_trellis2_runtime()
        self._pipeline: Any = None
        self._request_lock: Optional["LockType"] = None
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
        from .trellis2_cache import resolve_pipeline_config

        if self._runtime_root is None:
            raise RuntimeError(
                f"Set {TRELLIS2_RUNTIME_ROOT_ENV} on the worker to launch TRELLIS.2-4B"
            )
        import torch

        if not sys.platform.startswith("linux") or not torch.version.cuda:
            raise RuntimeError("TRELLIS.2 requires Linux and NVIDIA CUDA")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("TRELLIS.2 requires exactly one visible NVIDIA CUDA GPU")
        args = resolve_pipeline_config(self._model_path)["args"]
        with _import_runtime(self._runtime_root) as upstream:
            self._pipeline = _load_pipeline(upstream, args)
            self._pipeline.to(torch.device("cuda:0"))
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
        if not isinstance(textured, bool):
            raise InvalidModelRequestError("textured must be a boolean")
        if self._pipeline is None or self._request_lock is None:
            raise RuntimeError("TRELLIS.2 has not been loaded")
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
        if progressor is not None:
            progressor.set_progress(0.1)
        token = _CHECK_CANCELLED.set(check_cancelled)
        try:
            meshes = self._pipeline.run(
                image=reference,
                seed=seed,
                sparse_structure_sampler_params={"steps": steps},
                shape_slat_sampler_params={"steps": steps},
                tex_slat_sampler_params={"steps": steps} if textured else None,
            )
        except Exception:
            # Upstream low-VRAM helpers offload after each successful stage.
            # A failed or cancelled stage can leave its model on the GPU.
            for component in self._pipeline.models.values():
                component.cpu()
            self._pipeline.image_cond_model.cpu()
            self._pipeline.rembg_model.cpu()
            raise
        finally:
            _CHECK_CANCELLED.reset(token)
        check_cancelled()
        if progressor is not None:
            progressor.set_progress(0.8)
        glb = _as_glb(meshes[0] if meshes else None, textured)
        check_cancelled()
        if progressor is not None:
            progressor.set_progress(1.0)
        return (
            glb[offset : offset + _GLB_CHUNK_BYTES]
            for offset in range(0, len(glb), _GLB_CHUNK_BYTES)
        )
