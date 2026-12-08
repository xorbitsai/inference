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

from typing import Any, Dict, Optional

import torch

from .....core.exceptions import InvalidModelRequestError
from ....utils import check_dependency_available, virtual_env_allows_missing_engine
from ...core import EmbeddingSpecV1
from ...multimodal import EmbeddingInput
from ...wemm import ensure_wemm_video_reader, normalize_wemm_inputs
from .base import EncodedEmbeddings, EngineMatch, SentenceTransformerAdapter


class WeMMAdapter(SentenceTransformerAdapter):
    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if not virtual_env_allows_missing_engine():
            dep_check = check_dependency_available(
                "sentence_transformers", "sentence-transformers"
            )
            if dep_check != True:
                return dep_check
            dep_check = check_dependency_available("qwen_vl_utils", "qwen-vl-utils")
            if dep_check != True:
                return dep_check
            from importlib.metadata import PackageNotFoundError, version

            from packaging.version import Version
            from sentence_transformers import __version__ as st_version
            from transformers import __version__ as transformers_version

            if Version(st_version) < Version("5.7.0"):
                return (
                    False,
                    "WeMM-Embedding requires sentence-transformers>=5.7.0, "
                    f"current: {st_version}",
                )
            if Version(transformers_version) < Version("5.2.0"):
                return (
                    False,
                    "WeMM-Embedding requires transformers>=5.2.0, "
                    f"current: {transformers_version}",
                )
            try:
                qwen_utils_version = version("qwen-vl-utils")
            except PackageNotFoundError:
                return False, "Cannot determine the installed qwen-vl-utils version"
            if Version(qwen_utils_version) < Version("0.0.14"):
                return (
                    False,
                    "WeMM-Embedding requires qwen-vl-utils>=0.0.14, "
                    f"current: {qwen_utils_version}",
                )
        if model_spec.model_format != "pytorch":
            return False, "WeMM-Embedding supports pytorch format only"
        return True

    def validate_dimensions(self, dimensions: Optional[int]) -> None:
        if dimensions is None:
            return
        assert self.engine._model is not None
        config = self.engine._model[0].auto_model.config
        supported = getattr(config, "matryoshka_dimensions", None)
        if supported is not None and dimensions not in supported:
            raise InvalidModelRequestError(
                f"WeMM-Embedding dimensions must be one of {list(supported)}, got {dimensions}."
            )

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        # WeMM relies on Sentence Transformers 5.7's modality-aware
        # ``encode`` path. The shared text encoder bypasses its
        # role/content conversion and vision preprocessing.
        input_was_single = isinstance(sentences, (str, dict))
        wemm_inputs = normalize_wemm_inputs(sentences)
        ensure_wemm_video_reader()

        wemm_kwargs = dict(kwargs)
        wemm_kwargs.pop("convert_to_numpy", None)
        wemm_kwargs.pop("return_sparse", None)
        if "normalize_embedding" in wemm_kwargs:
            wemm_kwargs["normalize_embeddings"] = wemm_kwargs.pop("normalize_embedding")
        dimensions = wemm_kwargs.pop("dimensions", None)
        if dimensions is not None:
            wemm_kwargs["truncate_dim"] = dimensions
        wemm_kwargs.setdefault("batch_size", 1)

        assert self.engine._model is not None
        with torch.inference_mode():
            wemm_out = self.engine._model.encode(
                wemm_inputs,
                convert_to_numpy=True,
                **wemm_kwargs,
            )
        if input_was_single:
            if hasattr(wemm_out, "ndim") and getattr(wemm_out, "ndim", 0) > 1:
                all_embeddings = [wemm_out[0]]
            else:
                all_embeddings = [wemm_out]
        elif hasattr(wemm_out, "ndim") and getattr(wemm_out, "ndim", 0) == 1:
            all_embeddings = [wemm_out]
        else:
            all_embeddings = list(wemm_out)
        all_token_nums = len(wemm_inputs)
        token_counts = [1] * len(wemm_inputs)
        return all_embeddings, all_token_nums, token_counts
