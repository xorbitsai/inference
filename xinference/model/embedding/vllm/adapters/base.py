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

from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple, Type, Union

from packaging.version import Version

from .....utils import dependency_import_message
from ....utils import virtual_env_allows_missing_engine
from ...core import EmbeddingSpecV1

if TYPE_CHECKING:
    from ..core import VLLMEmbeddingModel


EngineMatch = Union[bool, Tuple[bool, str]]
EncodedEmbeddings = Tuple[List[Any], List[int]]
SUPPORTED_MODELS_PREFIXES = {"bge", "gte", "text2vec", "m3e", "Qwen3", "bce", "WeMM"}


def unpack_outputs(outputs: List[Any]) -> EncodedEmbeddings:
    embeddings = []
    token_counts = []
    for output in outputs:
        embeddings.append(output.outputs.embedding)
        token_counts.append(
            len(output.prompt_token_ids) if hasattr(output, "prompt_token_ids") else 0
        )
    return embeddings, token_counts


class VLLMEmbeddingAdapter:
    """Default vLLM embedding behavior and model-family hooks."""

    native_pooling = True
    truncate_context = True
    minimum_version: Optional[str] = None
    accepts_other_prefixes = False

    def __init__(self, engine: "VLLMEmbeddingModel") -> None:
        self.engine = engine

    @classmethod
    def match_spec(cls, model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if cls.minimum_version is not None:
            allow_missing_env = virtual_env_allows_missing_engine()
            try:
                import vllm
            except ImportError as exc:
                if not allow_missing_env:
                    return False, dependency_import_message("vllm", exc)
            else:
                if not allow_missing_env and Version(vllm.__version__) < Version(
                    cls.minimum_version
                ):
                    return (
                        False,
                        f"{model_name} requires vLLM>={cls.minimum_version}, "
                        f"current: {vllm.__version__}",
                    )
        if model_spec.model_format != "pytorch":
            return False, "vLLM embedding engine only supports pytorch format"
        if (
            not cls.accepts_other_prefixes
            and model_name.split("-", 1)[0] not in SUPPORTED_MODELS_PREFIXES
        ):
            return (
                False,
                f"Model family {model_name} is not in the supported model prefix list for vLLM embeddings",
            )
        return True

    def load(self) -> None:
        self.engine._load_pooling()

    def configure_load(self) -> None:
        """Set model options common to synchronous and asynchronous pooling."""

    def load_sync(self, llm_cls: Type[Any], version: Version) -> Any:
        if version >= Version("0.13.0"):
            return llm_cls(
                model=self.engine._model_path, runner="pooling", **self.engine._kwargs
            )
        return llm_cls(
            model=self.engine._model_path, task="embed", **self.engine._kwargs
        )

    def pooling_options(self, **kwargs: Any) -> Tuple[Optional[int], bool]:
        normalize_embedding = kwargs.get("normalize_embedding", True)
        # Also accept the sentence-transformers spelling used by other engines.
        normalize_embedding = kwargs.get("normalize_embeddings", normalize_embedding)
        return kwargs.get("dimensions"), normalize_embedding

    def truncate_value(
        self, value: Any, n_tokens: int, fallback: Callable[[Any, int], Any]
    ) -> Any:
        return fallback(value, n_tokens)

    def prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        return sentences

    def embed(self, inputs: Any, **kwargs: Any) -> EncodedEmbeddings:
        inputs, pool_params, _ = self.engine._prepare_embedding(inputs, **kwargs)
        return unpack_outputs(self.encode(inputs, pool_params, **kwargs))

    def encode(self, inputs: Any, pool_params: Any, **kwargs: Any) -> List[Any]:
        return self.engine._embed_sync(inputs, pooling_params=pool_params)


class SyncVLLMEmbeddingAdapter(VLLMEmbeddingAdapter):
    """Model families that build multimodal inputs for the synchronous LLM."""

    native_pooling = False
    truncate_context = False
    model_label: str

    def check_runtime_version(self, version: Version) -> None:
        if self.minimum_version is not None and version < Version(self.minimum_version):
            raise ValueError(
                f"{self.model_label} requires vLLM>={self.minimum_version}"
            )

    def configure_sync(self) -> None:
        """Set model options for the synchronous LLM."""

    def load_sync(self, llm_cls: Type[Any], version: Version) -> Any:
        self.check_runtime_version(version)
        self.configure_sync()
        return llm_cls(
            model=self.engine._model_path, runner="pooling", **self.engine._kwargs
        )
