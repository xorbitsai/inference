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

import tempfile
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from jinja2.exceptions import TemplateError
from urllib3.exceptions import HTTPError

from .....core.exceptions import InvalidModelRequestError
from ....llm.media import (
    decode_data_uri,
    local_path,
    materialize_messages_media,
    media_workspace,
)
from ....utils import virtual_env_allows_missing_engine
from ...core import EmbeddingSpecV1
from ...multimodal import EmbeddingInput, normalize_embedding_inputs
from ...ovis_vl import validate_ovis_dimensions
from .base import EncodedEmbeddings, EngineMatch, SentenceTransformerAdapter


class OvisVLAdapter(SentenceTransformerAdapter):
    @classmethod
    def match_spec(cls, model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if model_spec.model_format != "pytorch":
            return False, "Ovis-VL-Embedding supports pytorch format only"
        if not virtual_env_allows_missing_engine():
            from importlib.metadata import PackageNotFoundError, version

            try:
                cls._check_ovis_vl_versions(
                    version("sentence-transformers"), version("transformers")
                )
            except (PackageNotFoundError, ValueError) as exc:
                return False, str(exc)
        return True

    def check_loaded_library(self, st_version: str) -> None:
        from transformers import __version__ as transformers_version

        self._check_ovis_vl_versions(st_version, transformers_version)

    def validate_dimensions(self, dimensions: Optional[int]) -> None:
        validate_ovis_dimensions(dimensions, self.engine._native_embedding_dimensions)

    @staticmethod
    def _check_ovis_vl_versions(st_version: str, transformers_version: str) -> None:
        from packaging.version import Version

        if Version(st_version) < Version("5.4.0"):
            raise ValueError(
                "Ovis-VL-Embedding requires sentence-transformers>=5.4.0, "
                f"current: {st_version}"
            )
        if Version(transformers_version) < Version("5.12.1"):
            raise ValueError(
                "Ovis-VL-Embedding requires transformers>=5.12.1, "
                f"current: {transformers_version}"
            )

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        encode_kwargs = dict(kwargs)
        encode_kwargs.pop("convert_to_numpy", None)
        encode_kwargs.pop("return_sparse", None)
        encode_kwargs.pop("normalize_embedding", None)
        validate_ovis_dimensions(
            encode_kwargs.pop("dimensions", None),
            self.engine._native_embedding_dimensions,
        )
        encode_kwargs["normalize_embeddings"] = True
        encode_kwargs.setdefault("batch_size", 1)
        with torch.inference_mode():
            outputs, input_count = self._encode_ovis_vl(sentences, **encode_kwargs)
        # Checkpoint pooling can normalize in BF16. Return unit vectors
        # at the precision used by the API.
        outputs = np.asarray(outputs, dtype=np.float32)
        norms = np.linalg.norm(outputs, axis=-1, keepdims=True)
        outputs = outputs / np.maximum(norms, 1e-12)
        all_embeddings = [outputs] if outputs.ndim == 1 else list(outputs)
        # Sentence Transformers encode does not expose per-input token counts.
        all_token_nums = -1 if input_count else 0
        token_counts = [-1] * input_count
        if isinstance(sentences, str):
            all_embeddings = [all_embeddings]
        return all_embeddings, all_token_nums, token_counts

    def _encode_ovis_vl(
        self, sentences: EmbeddingInput, **kwargs: Any
    ) -> Tuple[Any, int]:
        model_name = self.engine.model_family.model_name
        assert self.engine._model is not None

        try:
            inputs = normalize_embedding_inputs(sentences, model_name=model_name)
            with media_workspace() as workspace:
                for messages in inputs:
                    materialize_messages_media(messages, workspace)
                    for message in messages:
                        content = message["content"]
                        if not isinstance(content, list):
                            continue
                        for item in content:
                            modality = item["type"]
                            source = item.get(modality)
                            if modality not in {"image", "video"} or not isinstance(
                                source, str
                            ):
                                continue
                            if source.lower().startswith("file://"):
                                item[modality] = local_path(source)
                            elif modality == "video" and source.startswith("data:"):
                                # The Transformers video loader needs a file path.
                                with tempfile.NamedTemporaryFile(
                                    dir=workspace, suffix=".mp4", delete=False
                                ) as video:
                                    video.write(decode_data_uri(source))
                                    item["video"] = video.name
                outputs = self.engine._model.encode(
                    inputs, convert_to_numpy=True, **kwargs
                )
        except (
            AssertionError,
            HTTPError,
            OSError,
            StopIteration,
            TemplateError,
            TypeError,
            ValueError,
        ) as exc:
            raise InvalidModelRequestError(
                f"{model_name} could not process the input: {exc}"
            ) from exc
        return outputs, len(inputs)
