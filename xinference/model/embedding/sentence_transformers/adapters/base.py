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

import logging
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

import torch

from .....core.exceptions import InvalidModelRequestError
from ....utils import allow_trust_remote_code, check_dependency_available
from ...core import _EMBEDDING_TRUNCATE_CHAR_PER_TOKEN, EmbeddingSpecV1
from ...multimodal import EmbeddingInput, truncate_embedding_message_text

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from ..core import SentenceTransformerEmbeddingModel


logger = logging.getLogger(__name__)

EncodedEmbeddings = Tuple[Any, int, Optional[List[int]]]
EngineMatch = Union[bool, Tuple[bool, str]]


class SentenceTransformerAdapter:
    """Default ST behavior and extension points for model-family adapters."""

    def __init__(self, engine: "SentenceTransformerEmbeddingModel") -> None:
        self.engine = engine

    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        from .....constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        # virtualenv mode: dependencies provided by child venv, skip import check
        if not XINFERENCE_ENABLE_VIRTUAL_ENV:
            dep_check = check_dependency_available(
                "sentence_transformers", "sentence-transformers"
            )
            if dep_check != True:
                return dep_check
        if model_spec.model_format not in ["pytorch"]:
            return False, "SentenceTransformer embeddings require pytorch format"
        return True

    def validate_launch_options(self) -> None:
        """Check model-specific options when constructing the engine."""

    def check_runtime(self) -> None:
        """Validate requirements before importing Sentence Transformers."""

    def check_loaded_library(self, st_version: str) -> None:
        """Check versions once the engine library has been imported."""

    def stop(self) -> None:
        """Release model-specific runtime resources."""

    def load(self, model_cls: Type["SentenceTransformer"]) -> None:
        torch_dtype = None
        if torch_dtype_str := self.engine._kwargs.get("torch_dtype"):
            try:
                torch_dtype = getattr(torch, torch_dtype_str)
                if torch_dtype not in [
                    torch.float16,
                    torch.float32,
                    torch.bfloat16,
                ]:
                    logger.warning(
                        f"Load embedding model with unsupported torch dtype :  {torch_dtype_str}. Using default torch dtype: fp32."
                    )
                    torch_dtype = torch.float32
            except AttributeError:
                logger.warning(
                    f"Load embedding model with  unknown torch dtype '{torch_dtype_str}'. Using default torch dtype: fp32."
                )
                torch_dtype = torch.float32

        dimensions = self.engine._kwargs.get("dimensions")
        assert dimensions is None or isinstance(dimensions, int), (
            "The `dimensions` argument must be an integer, "
            f"but got {type(dimensions)}: {dimensions}"
        )

        model = self.load_model(model_cls, torch_dtype, dimensions)
        self.engine._model = model

        # Our encoding loop needs one padded row per input for token usage,
        # token embeddings and output ordering. Newer sentence-transformers
        # automatically packs FA2 inputs without an attention_mask. Keep its
        # padded layout while preserving the selected attention implementation.
        for module in model.modules():
            if hasattr(module, "unpad_inputs"):
                module.unpad_inputs = False

        # The dimension getter includes the configured truncation. Query the
        # untruncated width once, before the model starts serving requests.
        get_dimension = getattr(model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = getattr(model, "get_sentence_embedding_dimension", None)
        if get_dimension is not None:
            truncate_dim = model.truncate_dim
            try:
                model.truncate_dim = None
                native_dimensions = get_dimension()
            finally:
                model.truncate_dim = truncate_dim
            self.engine._native_embedding_dimensions = (
                native_dimensions or self.engine.model_family.dimensions
            )

        self.validate_dimensions(dimensions)

    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        return model_cls(
            self.engine._model_path,
            device=self.engine._device,
            trust_remote_code=allow_trust_remote_code(self.engine.model_family),
            truncate_dim=dimensions,
            model_kwargs=self.model_kwargs(torch_dtype),
        )

    def model_kwargs(
        self, torch_dtype: Optional[torch.dtype]
    ) -> Optional[Dict[str, Any]]:
        return {"torch_dtype": torch_dtype} if torch_dtype else None

    def validate_dimensions(self, dimensions: Optional[int]) -> None:
        """Check model-specific dimension constraints on load and before enqueue."""

    def validate_request_dimensions(self, dimensions: Optional[int]) -> None:
        if dimensions is not None:
            if (
                isinstance(dimensions, bool)
                or not isinstance(dimensions, int)
                or dimensions <= 0
            ):
                raise InvalidModelRequestError(
                    "The `dimensions` argument must be a positive integer."
                )
            if dimensions > self.engine._native_embedding_dimensions:
                raise InvalidModelRequestError(
                    "The `dimensions` argument must be at most "
                    f"{self.engine._native_embedding_dimensions} for this model."
                )
            self.validate_dimensions(dimensions)

    def truncate_value(
        self, value: Any, n_tokens: int, fallback: Callable[[Any, int], Any]
    ) -> Any:
        return fallback(value, n_tokens)

    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        kwargs.pop("task", None)
        # Also accept the singular spelling used by the vLLM engine.
        if "normalize_embedding" in kwargs:
            normalize = kwargs.pop("normalize_embedding")
            kwargs.setdefault("normalize_embeddings", normalize)
        kwargs.setdefault("normalize_embeddings", True)
        if kwargs.get("return_sparse", False):
            raise InvalidModelRequestError(
                "`return_sparse` is not supported for `sentence_transformers` backend, "
                "please use `flag` instead"
            )

    def prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        return sentences

    def prepare_device(self, model: "SentenceTransformer", device: Any) -> None:
        """Prepare the device before the shared text encoding loop."""

    def count_tokens(
        self, features: Dict[str, Any], batch_size: int
    ) -> Tuple[int, List[int]]:
        attention_mask = features["attention_mask"]
        return attention_mask.sum().item(), attention_mask.sum(1).tolist()

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        embeddings, total_tokens, token_counts = self.engine._encode_text(
            self.engine._model, sentences, convert_to_numpy=False, **kwargs
        )
        if isinstance(sentences, str):
            embeddings = [embeddings]
        return embeddings, total_tokens, token_counts


class StructuredInputAdapter(SentenceTransformerAdapter):
    """Sentence Transformers adapters that accept structured chat inputs."""

    def _empty_input_placeholder(self, sample: Dict[str, Any]) -> str:
        return ""

    def truncate_value(
        self, value: Any, n_tokens: int, fallback: Callable[[Any, int], Any]
    ) -> Any:
        if not isinstance(value, dict) or not {"content", "messages"}.intersection(
            value
        ):
            return fallback(value, n_tokens)

        tokenizer: Any = self.engine._tokenizer
        chars_per_token = _EMBEDDING_TRUNCATE_CHAR_PER_TOKEN
        chars_left = n_tokens * chars_per_token
        placeholder = self._empty_input_placeholder(value) if n_tokens == 0 else ""

        def tokenize(text: str) -> Any:
            return tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=chars_left // chars_per_token + 1,
            )

        def truncate_text(text: str) -> str:
            nonlocal chars_left, placeholder
            if not chars_left:
                if text and placeholder:
                    text, placeholder = placeholder, ""
                    return text
                return ""
            if tokenizer is not None:
                try:
                    remaining = chars_left // chars_per_token
                    encoded = tokenize(text)
                    count = len(encoded.input_ids)
                    if count <= remaining:
                        chars_left -= count * chars_per_token
                        return text

                    left = getattr(tokenizer, "truncation_side", "right") == "left"
                    source = text
                    if remaining and getattr(encoded, "is_fast", False):
                        edge = count - remaining if left else remaining - 1
                        span = encoded.token_to_chars(edge)
                        if span is not None:
                            source = text[span.start :] if left else text[: span.end]

                    # A token boundary may split a character. Keep verified source text.
                    low, high = 0, len(source)
                    size = high
                    while low < high:
                        part = source[len(source) - size :] if left else source[:size]
                        if len(tokenize(part).input_ids) <= remaining:
                            low = size
                        else:
                            high = size - 1
                        size = (low + high + 1) // 2
                    chars_left = 0
                    return source[len(source) - low :] if left else source[:low]
                except Exception:
                    logger.debug(
                        "Cannot truncate structured text with the tokenizer",
                        exc_info=True,
                    )

            text = text[:chars_left]
            chars_left -= len(text)
            return text

        return truncate_embedding_message_text(value, truncate_text)


def version_error(
    model_name: str, requirements: Tuple[Tuple[str, str], ...]
) -> Optional[str]:
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

    for package, minimum in requirements:
        requirement = f"{model_name} requires {package}>={minimum}"
        try:
            installed = version(package)
        except PackageNotFoundError:
            return requirement
        if Version(installed) < Version(minimum):
            return f"{requirement}, current: {installed}"
    return None
