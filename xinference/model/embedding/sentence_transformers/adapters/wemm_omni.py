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

import json
import os
from importlib.metadata import PackageNotFoundError, version
from subprocess import SubprocessError, TimeoutExpired, run
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Type

import numpy as np
import torch
from jinja2.exceptions import TemplateError
from urllib3.exceptions import HTTPError

from .....core.exceptions import InvalidModelRequestError
from ....llm.media import media_workspace
from ....utils import (
    allow_trust_remote_code,
    check_dependency_available,
    virtual_env_allows_missing_engine,
)
from ...core import EmbeddingSpecV1
from ...multimodal import EmbeddingInput
from ...wemm_omni import normalize_wemm_omni_inputs
from ...wemm_omni_checkpoint import (
    WEMM_OMNI_MOE_MODEL,
    read_wemm_omni_config,
    stage_wemm_omni_checkpoint,
)
from .base import EncodedEmbeddings, EngineMatch, SentenceTransformerAdapter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


_DENSE_FP8 = "wemm_embedding_stage3_fp8"
_MOE_FP8 = "wemm_embedding_block_fp8_reference"
_REQUIRED_VERSIONS = {
    "transformers": "5.11.0",
    "sentence-transformers": "5.7.0",
}


class WeMMOmniAdapter(SentenceTransformerAdapter):
    _model_sources: Optional[TemporaryDirectory] = None

    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if (model_spec.model_format, model_spec.quantization) not in {
            ("pytorch", "none"),
            ("fp8", "fp8"),
        }:
            return (
                False,
                "WeMM-Embedding-Omni uses Sentence Transformers for BF16 and FP8.",
            )
        if not virtual_env_allows_missing_engine():
            try:
                _check_library_versions()
            except ImportError as exc:
                return False, str(exc)
        return True

    def check_runtime(self) -> None:
        _check_library_versions()
        for module, package in (
            ("qwen_vl_utils", "qwen-vl-utils"),
            ("soundfile", "soundfile"),
            ("av", "av"),
        ):
            _check_dependency(module, package)
        if self.engine.model_family.model_name == WEMM_OMNI_MOE_MODEL:
            _check_dependency("causal_conv1d", "causal-conv1d")
            _check_dependency("fla", "flash-linear-attention")

    def load(self, model_cls: Type["SentenceTransformer"]) -> None:
        try:
            super().load(model_cls)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self._model_sources is not None:
            self._model_sources.cleanup()
            self._model_sources = None

    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        is_moe = self.engine.model_family.model_name == WEMM_OMNI_MOE_MODEL
        use_fp8 = self.engine._model_spec.model_format == "fp8"
        self._validate_checkpoint(is_moe, use_fp8)

        device = self.engine._device
        if device == "auto":
            device = None
        dtype = torch_dtype or torch.bfloat16
        model_kwargs: Dict[str, Any] = {"dtype": dtype}

        if use_fp8:
            if dtype != torch.bfloat16:
                raise ValueError("WeMM-Embedding-Omni FP8 requires BF16 activations.")
            cuda_device = torch.device(device or "cuda")
            if cuda_device.type != "cuda" or not torch.cuda.is_available():
                raise ValueError("WeMM-Embedding-Omni FP8 requires a CUDA device.")
            if is_moe:
                # The official block-FP8 checkpoint performs its GEMMs in BF16.
                model_kwargs["device_map"] = {"": str(cuda_device)}
            else:
                # The official dense FP8 loader expects no device_map. ST loads
                # on CPU, then moves the checkpoint to the validated CUDA device.
                _check_fp8_matmul(cuda_device)
            device = str(cuda_device)
        elif is_moe:
            device_map = self.engine._kwargs.get("device_map")
            if device_map is not None:
                model_kwargs["device_map"] = device_map

        source, staging = stage_wemm_omni_checkpoint(self.engine._model_path)
        try:
            model = model_cls(
                source,
                device=device,
                trust_remote_code=allow_trust_remote_code(self.engine.model_family),
                model_kwargs=model_kwargs,
            )
        except BaseException:
            if staging is not None:
                staging.cleanup()
            raise
        # The official processor keeps its checkpoint path for lazy media setup.
        self.stop()
        self._model_sources = staging
        return model

    def _validate_checkpoint(self, is_moe: bool, use_fp8: bool) -> None:
        family = self.engine.model_family
        config = read_wemm_omni_config(
            self.engine._model_path, family.model_name, family.dimensions
        )

        fp8_markers = {_DENSE_FP8, _MOE_FP8} & config.keys()
        expected_markers = {_MOE_FP8 if is_moe else _DENSE_FP8} if use_fp8 else set()
        if fp8_markers != expected_markers:
            weight_format = "FP8" if use_fp8 else "BF16"
            raise ValueError(
                f"{family.model_name} requires its official {weight_format} checkpoint."
            )
        if _MOE_FP8 in fp8_markers:
            reference = config[_MOE_FP8]
            if (
                not isinstance(reference, dict)
                or reference.get("native_fp8_gemm") is not False
            ):
                raise ValueError(
                    f"{family.model_name} requires the official FP8 checkpoint with BF16 computation."
                )

    def validate_dimensions(self, dimensions: Optional[int]) -> None:
        if dimensions is None:
            return
        assert self.engine._model is not None
        supported = self.engine._model[0].config.matryoshka_dimensions
        if dimensions not in supported:
            raise InvalidModelRequestError(
                "WeMM-Embedding-Omni dimensions must be one of "
                f"{list(supported)}, got {dimensions}."
            )

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        encode_kwargs = dict(kwargs)
        dimensions = encode_kwargs.pop("dimensions", None)
        if dimensions is None:
            dimensions = self.engine._kwargs.get("dimensions")
        self.validate_request_dimensions(dimensions)
        encode_kwargs.pop("convert_to_numpy", None)
        encode_kwargs.pop("return_sparse", None)
        encode_kwargs.pop("normalize_embedding", None)
        encode_kwargs.pop("normalize_embeddings", None)
        encode_kwargs.pop("truncate_dim", None)
        # One sample per forward preserves the upstream FP8 scaling and keeps
        # multimodal memory use independent of the API batch size.
        encode_kwargs["batch_size"] = 1
        encode_kwargs["dimension"] = dimensions

        assert self.engine._model is not None
        try:
            with media_workspace() as workspace, torch.inference_mode():
                inputs = normalize_wemm_omni_inputs(sentences, workspace)
                try:
                    outputs = self.engine._model.encode(
                        inputs, convert_to_numpy=True, **encode_kwargs
                    )
                except ModuleNotFoundError as exc:
                    if not _undecodable_video(exc, inputs):
                        raise
                    raise InvalidModelRequestError(
                        "WeMM-Embedding-Omni could not process the input: "
                        "video could not be decoded: invalid data"
                    ) from exc
        except InvalidModelRequestError:
            raise
        except (
            AssertionError,
            HTTPError,
            KeyError,
            NotImplementedError,
            OSError,
            StopIteration,
            TemplateError,
            TimeoutExpired,
            TypeError,
            ValueError,
        ) as exc:
            raise InvalidModelRequestError(
                f"WeMM-Embedding-Omni could not process the input: {exc}"
            ) from exc

        # The checkpoint pools and normalizes the requested prefix. Account for
        # rounding in its BF16 output before serializing the vectors as FP32.
        vectors = np.asarray(outputs, dtype=np.float32)
        if len(vectors):
            norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
            vectors = vectors / np.maximum(norms, np.float32(1e-12))
        # Sentence Transformers' native encode does not return token counts.
        return list(vectors), -1 if inputs else 0, [-1] * len(inputs)


def check_wemm_omni_recovery_versions(
    python_executable: str, env: Optional[Mapping[str, str]]
) -> None:
    """Validate installed package versions in the selected recovery interpreter."""
    if env is None:
        from .....core.utils import build_subpool_envs_for_python

        env = build_subpool_envs_for_python({}, python_executable)
    probe = """
import json
import sys
from importlib.metadata import PackageNotFoundError, version

versions = {}
for package in sys.argv[1:]:
    try:
        versions[package] = version(package)
    except PackageNotFoundError:
        versions[package] = None
print(json.dumps(versions))
"""
    try:
        result = run(
            [python_executable, "-c", probe, *_REQUIRED_VERSIONS],
            env={**os.environ, **env},
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
        installed_versions = json.loads(result.stdout.splitlines()[-1])
        if not isinstance(installed_versions, dict) or (
            installed_versions.keys() != _REQUIRED_VERSIONS.keys()
            or any(
                item is not None and not isinstance(item, str)
                for item in installed_versions.values()
            )
        ):
            raise ValueError("Invalid package metadata response")
    except (OSError, SubprocessError, ValueError, IndexError) as exc:
        raise ValueError(
            "Cannot inspect WeMM-Embedding-Omni dependencies in "
            f"the selected Python interpreter {python_executable!r}."
        ) from exc
    try:
        _check_library_versions(installed_versions)
    except ImportError as exc:
        raise ValueError(
            f"{exc} Selected Python interpreter: {python_executable!r}."
        ) from exc


def _check_library_versions(
    installed_versions: Optional[Mapping[str, Optional[str]]] = None,
) -> None:
    for package, required in _REQUIRED_VERSIONS.items():
        try:
            installed = (
                version(package)
                if installed_versions is None
                else installed_versions[package]
            )
        except PackageNotFoundError:
            installed = None
        if installed is None:
            raise ImportError(f"WeMM-Embedding-Omni requires {package}=={required}.")
        if installed != required:
            raise ImportError(
                f"WeMM-Embedding-Omni requires {package}=={required}, "
                f"current: {installed}."
            )


def _check_dependency(module: str, package: str) -> None:
    result = check_dependency_available(module, package)
    if isinstance(result, tuple):
        raise ImportError(f"WeMM-Embedding-Omni requires {package}. {result[1]}")


def _check_fp8_matmul(device: torch.device) -> None:
    try:
        # Probe the same tensor-wise E4M3FN/BF16 kernel used by the official
        # loader. Compute capability alone cannot verify the installed build.
        matrix = torch.zeros((32, 32), device=device).to(torch.float8_e4m3fn)
        scale = torch.ones(1, device=device, dtype=torch.float32)
        torch._scaled_mm(
            matrix,
            matrix.t(),
            scale,
            scale,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )
        torch.cuda.current_stream(device).synchronize()
    except (
        AttributeError,
        NotImplementedError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"WeMM-Embedding-Omni FP8 requires E4M3FN CUDA matrix "
            f"multiplication with BF16 output on {device}: {exc}"
        ) from exc


def _undecodable_video(
    error: ModuleNotFoundError, inputs: List[Dict[str, Any]]
) -> bool:
    """Check whether the missing fallback decoder masked invalid video data."""
    if error.name not in ("torchcodec", "torchcodec.decoders"):
        return False
    paths = [
        item["path"]
        for sample in inputs
        for item in sample["media"]
        if item["type"] == "video" and "path" in item
    ]
    if not paths:
        return False

    # The checkpoint records the first decoder failure on the last exception.
    for note in getattr(error, "__notes__", ()):
        if note.startswith("PyAV:"):
            return note.startswith("PyAV: InvalidDataError:")

    # Without a decoder note (e.g. Python 3.10), check only the container.
    # A failed diagnostic must leave the original server error intact.
    try:
        import av

        for path in paths:
            try:
                container = av.open(path)
            except av.error.InvalidDataError:
                return True
            container.close()
    except Exception:
        return False
    return False
