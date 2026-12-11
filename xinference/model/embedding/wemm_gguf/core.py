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

import importlib
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, List, Optional, Tuple, Union

from urllib3.exceptions import HTTPError

from ....core.exceptions import InvalidModelRequestError
from ....types import Embedding, EmbeddingData, EmbeddingUsage
from ...batch import BatchMixin
from ...llm.media import media_workspace
from ...utils import allow_trust_remote_code, check_dependency_available, select_device
from ..core import (
    EmbeddingModel,
    EmbeddingModelFamilyV2,
    EmbeddingSpecV1,
    LlamaCppEmbeddingSpecV1,
)
from ..wemm_omni import is_wemm_omni_model, normalize_wemm_omni_inputs
from ..wemm_omni_checkpoint import read_wemm_omni_config, stage_wemm_omni_checkpoint

_QUANTIZATIONS = ("Q4_K_M", "Q6_K", "Q8_0")


def _load_runtime(source: Path) -> Tuple[Any, Any]:
    modules = (
        ("runtime.gguf.runtime", "runtime/gguf/runtime.py"),
        ("patch.common.embedding_profile", "patch/common/embedding_profile.py"),
    )
    for _, filename in modules:
        if not (source / filename).is_file():
            raise ValueError(f"WeMM GGUF source file is missing: {source / filename}")

    # The official runtime imports patch.common lazily, including during
    # requests. Keep the configured checkout on this model process's path.
    source_path = str(source)
    added = source_path not in sys.path
    if added:
        sys.path.insert(0, source_path)
    try:
        runtime_module, profile_module = (
            importlib.import_module(name) for name, _ in modules
        )
        for module, (_, filename) in zip((runtime_module, profile_module), modules):
            origin = module.__file__
            if (
                origin is None
                or Path(origin).resolve() != (source / filename).resolve()
            ):
                raise ImportError(
                    f"{module.__name__} is outside the configured WeMM GGUF checkout."
                )
        return runtime_module.GGUFEmbedder, profile_module.EmbeddingProfile
    except BaseException:
        if added:
            sys.path.remove(source_path)
        raise


class WeMMOmniGGUFEmbeddingModel(EmbeddingModel, BatchMixin):
    """Tencent's Python media frontend and persistent llama.cpp GGUF worker."""

    replica_autoscaling = "batch"
    supports_dimensions = True
    _decodes_token_arrays = True
    _device: Optional[str]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        EmbeddingModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.create_embedding, **kwargs)  # type: ignore
        if self.batch_size < 1:
            raise InvalidModelRequestError("batch_size must be positive.")
        self._dimensions = self._kwargs.get("dimensions")
        self._checkpoint_staging: Optional[TemporaryDirectory] = None

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if os.name != "posix":
            return False, "The WeMM GGUF worker requires a POSIX platform."
        return True

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        host = cls.check_host()
        if host is not True:
            return host
        try:
            installed = version("transformers")
        except PackageNotFoundError:
            installed = "missing"
        if installed != "5.11.0":
            return (
                False,
                f"WeMM GGUF requires transformers==5.11.0, current: {installed}.",
            )
        for module, distribution in (
            ("gguf", "gguf"),
            ("qwen_vl_utils", "qwen-vl-utils"),
            ("av", "PyAV"),
        ):
            result = check_dependency_available(module, distribution)
            if result is not True:
                return result
        return True

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> bool:
        return (
            is_wemm_omni_model(model_family.model_name)
            and model_spec.model_format == "ggufv2"
            and quantization in _QUANTIZATIONS
            and cls.check_host() is True
        )

    @staticmethod
    def _validate_dimensions(
        dimensions: Optional[int], supported: Tuple[int, ...]
    ) -> None:
        if dimensions is not None and (
            type(dimensions) is not int or dimensions not in supported
        ):
            raise InvalidModelRequestError(
                f"WeMM GGUF supports dimensions {', '.join(map(str, supported))}."
            )

    def load(self) -> None:
        dependency = self.check_lib()
        if dependency is not True:
            raise ImportError(dependency[1])  # type: ignore[index]
        if not allow_trust_remote_code(self.model_family):
            raise ValueError(
                "WeMM GGUF requires trusted checkpoint code. "
                "Set XINFERENCE_TRUST_REMOTE_CODE to allow custom checkpoints."
            )
        source_setting = os.getenv("XINFERENCE_WEMM_GGUF_SOURCE")
        if not source_setting:
            raise ValueError(
                "Set XINFERENCE_WEMM_GGUF_SOURCE to the official WeMM-Embedding checkout."
            )
        source = Path(source_setting).resolve()
        runner_setting = os.getenv("XINFERENCE_WEMM_GGUF_RUNNER")
        runner = (
            Path(runner_setting).resolve()
            if runner_setting
            else source / "build" / "gguf" / "bin" / "wemm-gguf-embed"
        )
        if not runner.is_file() or not os.access(runner, os.X_OK):
            raise ValueError(
                f"WeMM GGUF worker is missing or not executable: {runner}. "
                "Set XINFERENCE_WEMM_GGUF_RUNNER to the built wemm-gguf-embed."
            )
        model_spec = self._model_spec
        assert isinstance(model_spec, LlamaCppEmbeddingSpecV1)
        quantization = model_spec.quantization
        model_path = Path(self._model_path)
        language = model_path / model_spec.model_file_name_template.format(
            quantization=quantization
        )
        if not language.is_file():
            raise FileNotFoundError(
                f"Selected WeMM GGUF language file is missing: {language}"
            )
        runtime, profile_loader = _load_runtime(source)
        config = read_wemm_omni_config(
            str(model_path), self._model_name, self.model_family.dimensions
        )
        profile = profile_loader.from_config(config)
        if profile.output_dimension != self.model_family.dimensions:
            raise ValueError(
                f"WeMM GGUF checkpoint has {profile.output_dimension} dimensions. "
                f"{self._model_name} requires {self.model_family.dimensions}."
            )
        self._validate_dimensions(self._dimensions, profile.mrl_dimensions)
        self._device = select_device(self._device or "auto")
        worker_settings = {
            name: self._kwargs[name]
            for name in ("gpu_layers", "threads", "context", "batch", "timeout")
            if name in self._kwargs
        }
        checkpoint_path, staging = stage_wemm_omni_checkpoint(str(model_path))
        try:
            model = runtime(
                Path(checkpoint_path),
                runner,
                device=self._device,
                weight_format=quantization,
                **worker_settings,
            )
        except BaseException:
            if staging is not None:
                staging.cleanup()
            raise
        self._checkpoint_staging = staging
        self._tokenizer = model.processor.tokenizer
        self._model = model

    def stop(self) -> None:
        model, self._model = self._model, None
        staging, self._checkpoint_staging = self._checkpoint_staging, None
        self._tokenizer = None
        try:
            if model is not None:
                model.close()
        finally:
            if staging is not None:
                staging.cleanup()

    def _create_embedding(self, sentences: Any, **kwargs: Any) -> Embedding:
        from torch.nn.functional import normalize

        model = self._model
        if model is None:
            raise RuntimeError("Model is not loaded.")
        dimensions = kwargs.get("dimensions", self._dimensions)
        self._validate_dimensions(dimensions, model.profile.mrl_dimensions)
        if kwargs.get("return_sparse", False):
            raise InvalidModelRequestError(
                "WeMM GGUF does not support sparse embeddings."
            )
        sentences = self._fix_langchain_openai_inputs(sentences)
        if not isinstance(sentences, list):
            sentences = [sentences]

        data: List[EmbeddingData] = []
        token_counts: List[int] = []
        for index, sentence in enumerate(sentences):
            try:
                with media_workspace() as workspace:
                    (sample,) = normalize_wemm_omni_inputs(sentence, workspace)
                    inputs = model.processor.prepare(sample)
            except (
                AssertionError,
                HTTPError,
                OSError,
                StopIteration,
                TypeError,
                ValueError,
            ) as exc:
                raise InvalidModelRequestError(
                    f"{self._model_name} could not process the input: {exc}"
                ) from exc
            token_counts.append(inputs["input_ids"].shape[-1])
            pooled = model.encode_prepared(inputs, dim=dimensions).float()
            # Some checkpoints round their normalized prefix to BF16.
            (vector,) = normalize(pooled, p=2, dim=-1).tolist()
            data.append(
                EmbeddingData(index=index, object="embedding", embedding=vector)
            )

        tokens = sum(token_counts)
        return self._with_token_counts(
            Embedding(
                object="list",
                model=kwargs.get("model_uid"),
                model_replica=self._model_uid,
                data=data,
                usage=EmbeddingUsage(prompt_tokens=tokens, total_tokens=tokens),
            ),
            token_counts,
        )


def validate_wemm_gguf_launch_host(
    model_name: str,
    model_engine: Optional[str],
    model_format: Optional[str] = None,
    quantization: Optional[str] = None,
) -> None:
    """Reject a WeMM GGUF launch before setup can create artifacts."""
    if not is_wemm_omni_model(model_name):
        return
    if model_engine is not None:
        if model_engine.lower() != "wemm_gguf":
            return
    elif model_format != "ggufv2" and (
        model_format is not None or (quantization or "").upper() not in _QUANTIZATIONS
    ):
        return

    host = WeMMOmniGGUFEmbeddingModel.check_host()
    if isinstance(host, tuple):
        raise ValueError(host[1])
