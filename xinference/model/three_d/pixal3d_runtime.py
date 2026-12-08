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

import hashlib
import json
import logging
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

PIXAL3D_RUNTIME_ROOT_ENV = "XINFERENCE_PIXAL3D_RUNTIME_ROOT"
PIXAL3D_LOW_VRAM_ENV = "XINFERENCE_PIXAL3D_LOW_VRAM"
_PIPELINE_MODULE = "pixal3d.pipelines.pixal3d_image_to_3d"
_PROJECTOR_MODULE = "pixal3d.trainers.flow_matching.mixins.image_conditioned_proj"
_RUNTIME_FILES = {
    "pixal3d": "pixal3d/__init__.py",
    "pixal3d.pipelines": "pixal3d/pipelines/__init__.py",
    _PIPELINE_MODULE: "pixal3d/pipelines/pixal3d_image_to_3d.py",
    _PROJECTOR_MODULE: "pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py",
}
_IMAGE_CONDITIONS = {
    "ss": (512, 16, None),
    "shape_512": (512, 32, 512),
    "shape_1024": (1024, 64, 512),
    "tex_1024": (1024, 64, 1024),
}
CHECK_CANCELLED: ContextVar[Optional[Callable[[], None]]] = ContextVar(
    "pixal3d_check_cancelled", default=None
)


def resolve_pixal3d_runtime(*, required: bool = False) -> Optional[Path]:
    value = os.environ.get(PIXAL3D_RUNTIME_ROOT_ENV)
    if value is None:
        if required:
            raise ValueError(
                f"Set {PIXAL3D_RUNTIME_ROOT_ENV} on the worker to launch Pixal3D"
            )
        return None
    root = Path(value)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(
            f"{PIXAL3D_RUNTIME_ROOT_ENV} must be an absolute path to an existing directory"
        )
    root = root.resolve()
    naf_hub = root.parent / "NAF/hubconf.py"
    if not all(
        path.is_file() and path.resolve() == path
        for path in [*(root / name for name in _RUNTIME_FILES.values()), naf_hub]
    ):
        raise ValueError(
            f"{PIXAL3D_RUNTIME_ROOT_ENV} must point to a Pixal3D checkout with "
            "an official NAF checkout alongside it"
        )
    return root


@contextmanager
def _import_runtime(root: Path) -> Iterator[None]:
    def check_origins() -> None:
        for name, filename in _RUNTIME_FILES.items():
            path = root / filename
            if not path.is_file() or path.resolve() != path:
                raise RuntimeError(f"Pixal3D runtime file is missing: {path}")
            module = sys.modules.get(name)
            if module is not None:
                origin = getattr(module, "__file__", None)
                if origin is None or Path(origin).resolve() != path:
                    raise RuntimeError(
                        f"{name} was imported from outside the configured Pixal3D runtime"
                    )

    check_origins()
    sys.path.insert(0, str(root))
    try:
        yield
        check_origins()
    finally:
        sys.path.remove(str(root))


def _load_background_remover(model_path: str, model_class: Any) -> Any:
    from .pixal3d_cache import RMBG_SHA256

    path = Path(model_path)
    # The upstream BiRefNet wrapper uses Transformers AutoClass. Expose only
    # the allowlisted, verified sources and safetensors to its dynamic loader.
    with TemporaryDirectory(prefix="xinference-pixal3d-rmbg-") as directory:
        local = Path(directory)
        for filename, digest in RMBG_SHA256.items():
            data = (path / filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for Pixal3D RMBG file: {filename}")
            (local / filename).write_bytes(data)
        weights = (path / "model.safetensors").resolve(strict=True)
        (local / "model.safetensors").symlink_to(weights)
        return model_class(model_name=str(local))


def _load_checkpoint(models: Any, stem: str) -> Any:
    from accelerate import init_empty_weights
    from safetensors import safe_open

    with open(f"{stem}.json", encoding="utf-8") as stream:
        config = json.load(stream)
    model_name = config["name"]
    if model_name not in models.__all__:
        raise ValueError(f"Unsupported Pixal3D checkpoint class: {model_name}")
    # Keep upstream-generated positional buffers on CPU. Initialize only the
    # learned parameters on meta, then preserve the dtype chosen by each layer.
    with init_empty_weights(include_buffers=False):
        model = getattr(models, model_name)(**config["args"])
    expected = model.state_dict()
    with safe_open(f"{stem}.safetensors", framework="pt", device="cpu") as stream:
        weights = {
            name: stream.get_tensor(name).to(dtype=value.dtype)
            for name, value in expected.items()
        }
    model.load_state_dict(weights, strict=True, assign=True)
    return model


def load_pixal3d_pipeline(
    root: Path, config: dict, device: Any, low_vram: bool
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F
    from moge.model.v2 import MoGeModel

    args = config["args"]
    with _import_runtime(root):
        upstream = import_module(_PIPELINE_MODULE)
        projector_module = import_module(_PROJECTOR_MODULE)
        models = import_module("pixal3d.models")
        projector_class: Any = projector_module.DinoV3ProjFeatureExtractor
        sampler_class: Any = upstream.samplers.FlowEulerGuidanceIntervalSampler

        class Pixal3DProjector(projector_class):
            def extract_features(self, image):
                if hasattr(self.model, "layer"):
                    return super().extract_features(image)
                # New Transformers versions wrap the layers in an encoder.
                # Read its output before the final learned normalization.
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
                check_cancelled = CHECK_CANCELLED.get()
                if check_cancelled is not None:
                    check_cancelled()
                return super().sample_once(*args, **kwargs)

        samplers = {}
        for stage in ("sparse_structure", "shape_slat", "tex_slat"):
            name = f"{stage}_sampler"
            sampler = args[name]
            if sampler["name"] != "FlowEulerGuidanceIntervalSampler":
                raise ValueError(f"Unsupported Pixal3D sampler: {sampler['name']}")
            samplers[name] = RequestSampler(**sampler["args"])
            samplers[f"{name}_params"] = sampler["params"]

        naf = torch.hub.load(
            str(root.parent / "NAF"),
            "naf",
            source="local",
            pretrained=False,
            device="cpu",
        )
        naf.load_state_dict(
            torch.load(
                config["dependencies"]["naf"], weights_only=True, map_location="cpu"
            )
        )
        naf.eval().requires_grad_(False)

        projectors = {}
        for stage, (image_size, grid_resolution, naf_size) in _IMAGE_CONDITIONS.items():
            projector = Pixal3DProjector(
                model_name=args["image_cond_model"]["args"]["model_name"],
                image_size=image_size,
                grid_resolution=grid_resolution,
                use_naf_upsample=naf_size is not None,
                naf_target_size=naf_size,
            ).eval()
            if naf_size is not None:
                projector.naf_model = naf
            projectors[f"image_cond_model_{stage}"] = projector

        checkpoints = {}
        for name, stem in args["models"].items():
            logger.info("Loading Pixal3D checkpoint %s", name)
            checkpoints[name] = _load_checkpoint(models, stem)
        pipeline = upstream.Pixal3DImageTo3DPipeline(
            models=checkpoints,
            shape_slat_normalization=args["shape_slat_normalization"],
            tex_slat_normalization=args["tex_slat_normalization"],
            rembg_model=_load_background_remover(
                args["rembg_model"]["args"]["model_name"], upstream.rembg.BiRefNet
            ),
            low_vram=low_vram,
            default_pipeline_type=(
                "1024_cascade" if low_vram else args["default_pipeline_type"]
            ),
            **samplers,
            **projectors,
        )
        pipeline.to(device)
        if not low_vram:
            for projector in projectors.values():
                projector.to(device)

    moge = MoGeModel.from_pretrained(config["dependencies"]["moge"]).eval()
    return pipeline, moge


def offload_pixal3d_pipeline(pipeline: Any) -> None:
    for model in pipeline.models.values():
        model.cpu()
    pipeline.models["shape_slat_decoder"].low_vram = False
    for stage in _IMAGE_CONDITIONS:
        getattr(pipeline, f"image_cond_model_{stage}").cpu()
    pipeline.rembg_model.cpu()
