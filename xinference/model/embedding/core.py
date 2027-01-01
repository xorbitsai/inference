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

import abc
import codecs
import gc
import inspect
import logging
import os
import time
from abc import abstractmethod
from collections import defaultdict, deque
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Union,
    cast,
)

from xoscar import extensible

from ..._compat import (
    ROOT_KEY,
    BaseModel,
    ErrorWrapper,
    Field,
    ValidationError,
    validator,
)
from ...core.exceptions import InvalidModelRequestError
from ...device_utils import empty_cache
from ...types import Embedding, EmbeddingUsage
from ...utils import make_hashable
from ..batch import BatchRequestError
from ..core import VirtualEnvSettings
from ..llm.context_length import ContextLengthExceeded
from ..utils import ModelInstanceInfoMixin, virtualenv_discovery_var
from .embed_family import get_default_embedding_engine, match_embedding

logger = logging.getLogger(__name__)


# How many distinct undecodable token ids an error message lists.
_MAX_SHOWN_INVALID_IDS = 10


# Keep short queries together to avoid extra model-forward overhead.
_SENTENCE_BATCH_MIN_SPLIT_CHARS = 256


def _get_sentence_batch_ranges(
    sentences: List[Any], batch_size: int, *, split_by_length: bool
) -> List[Tuple[int, int]]:
    """Split length-sorted text without padding short inputs to long outliers.

    Character length is the same inexpensive estimate used for encode sorting.
    Short inputs stay together even when their relative lengths differ widely.
    Structured inputs and non-sentence outputs retain fixed-size batches.
    """
    # batch_size can come straight from the request body, so reject non-int
    # values here instead of letting range() raise a TypeError (HTTP 500).
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise InvalidModelRequestError(
            f"batch_size must be an integer, got {batch_size!r}"
        )
    if batch_size <= 0:
        raise InvalidModelRequestError("batch_size must be greater than 0")
    if not split_by_length or not all(isinstance(s, str) for s in sentences):
        return [
            (start, min(start + batch_size, len(sentences)))
            for start in range(0, len(sentences), batch_size)
        ]

    batches = []
    start = 0
    while start < len(sentences):
        longest = max(1, len(sentences[start]))
        end = start + 1
        while end < min(start + batch_size, len(sentences)):
            if longest > _SENTENCE_BATCH_MIN_SPLIT_CHARS and longest > 2 * max(
                1, len(sentences[end])
            ):
                break
            end += 1
        batches.append((start, end))
        start = end
    return batches


def validate_native_dimensions(
    dimensions: Any, native_dimensions: int, engine: str
) -> None:
    """Reject a request ``dimensions`` that an engine cannot honor.

    Engines without truncation support would otherwise return full-size
    vectors. The native dimension itself is accepted.
    """
    if dimensions is not None and (
        isinstance(dimensions, bool)
        or not isinstance(dimensions, int)
        or dimensions != native_dimensions
    ):
        raise InvalidModelRequestError(
            f"The {engine} embedding engine does not support the `dimensions` "
            f"argument; only the native dimension {native_dimensions} is accepted."
        )


def _is_token_array(item) -> bool:
    return isinstance(item, list) and len(item) > 0 and isinstance(item[0], int)


def _decode_token_array(enc, line) -> str:
    # Decode each token into bytes, join them, then read them as UTF-8.
    data = b"".join(enc.decode_single_token_bytes(token) for token in line)
    # Clients split long texts at token boundaries, and ``truncate_prompt_tokens``
    # cuts there too. Such a cut can fall inside a multi-byte character: drop the
    # partial character at either end. Invalid bytes elsewhere still raise.
    start = 0
    while start < min(3, len(data)) and data[start] & 0xC0 == 0x80:
        start += 1
    decoder = codecs.getincrementaldecoder("utf-8")()
    text = decoder.decode(data[start:])
    partial = decoder.getstate()[0]
    if partial[:1] == b"\xed" and partial[1:2] >= b"\xa0":
        # ED A0 to ED BF would start a surrogate, which UTF-8 does not allow, but
        # the incremental decoder holds it back like any other partial character.
        partial.decode("utf-8")
    return text


# Used for check whether the model is cached.
# Init when registering all the builtin models.
EMBEDDING_MODEL_DESCRIPTIONS: Dict[str, List[Dict]] = defaultdict(list)
EMBEDDING_EMPTY_CACHE_COUNT = int(
    os.getenv("XINFERENCE_EMBEDDING_EMPTY_CACHE_COUNT", "10")
)
EMBEDDING_EMPTY_CACHE_TOKENS = int(
    os.getenv("XINFERENCE_EMBEDDING_EMPTY_CACHE_TOKENS", "8192")
)
EMBEDDING_GC_INTERVAL = float(os.getenv("XINFERENCE_EMBEDDING_GC_INTERVAL", "60"))
assert EMBEDDING_EMPTY_CACHE_COUNT > 0
assert EMBEDDING_EMPTY_CACHE_TOKENS > 0
assert EMBEDDING_GC_INTERVAL >= 0

# Char-per-token estimate used by ``EmbeddingModel._truncate_sentences`` for the
# character-based fallback (engines without a Python tokenizer, e.g. llama_cpp,
# or when the tokenizer call itself fails). English-biased; CJK may run longer.
_EMBEDDING_TRUNCATE_CHAR_PER_TOKEN = int(
    os.getenv("XINFERENCE_EMBEDDING_TRUNCATE_CHAR_PER_TOKEN", "4")
)
assert _EMBEDDING_TRUNCATE_CHAR_PER_TOKEN > 0


def get_embedding_model_descriptions():
    import copy

    return copy.deepcopy(EMBEDDING_MODEL_DESCRIPTIONS)


class _TransformersEmbeddingSpec(BaseModel):
    model_hub: str = "huggingface"
    model_id: Optional[str]
    model_uri: Optional[str]
    model_revision: Optional[str]
    quantization: str


class TransformersEmbeddingSpecV1(_TransformersEmbeddingSpec):
    model_format: Literal["pytorch"]


class FP8EmbeddingSpecV1(_TransformersEmbeddingSpec):
    model_format: Literal["fp8"]


class LlamaCppEmbeddingSpecV1(BaseModel):
    model_format: Literal["ggufv2"]
    model_hub: str = "huggingface"
    model_id: Optional[str]
    model_uri: Optional[str]
    model_revision: Optional[str]
    quantization: str
    model_file_name_template: str
    model_file_name_split_template: Optional[str]
    quantization_parts: Optional[Dict[str, List[str]]]
    multimodal_projector: Optional[str] = None
    auxiliary_files: Optional[List[str]] = None


EmbeddingSpecV1 = Annotated[
    Union[TransformersEmbeddingSpecV1, FP8EmbeddingSpecV1, LlamaCppEmbeddingSpecV1],
    Field(discriminator="model_format"),
]


# this class define the basic info of embedding model
class EmbeddingModelFamilyV2(BaseModel, ModelInstanceInfoMixin):
    version: Literal[2]
    model_name: str
    dimensions: int
    max_tokens: int
    language: List[str]
    # Extra accepted input modalities. Text is implicit for every embedding model.
    model_ability: List[Literal["embed_vision", "embed_video", "embed_audio"]] = Field(
        default_factory=list
    )
    model_specs: List["EmbeddingSpecV1"]
    cache_config: Optional[dict]
    virtualenv: Optional[VirtualEnvSettings]
    # Provenance: True only for bundled built-in models (gates trust_remote_code).
    is_builtin: bool = False

    class Config:
        extra = "allow"

    @validator("model_ability", pre=True, each_item=True)
    def normalize_legacy_model_ability(cls, ability: Any) -> Any:
        # Persisted custom V2 registrations may still use unprefixed modalities.
        if isinstance(ability, str) and ability in ("vision", "video", "audio"):
            return f"embed_{ability}"
        return ability

    def to_description(self):
        spec = self.model_specs[0]
        return {
            "model_type": "embedding",
            "address": getattr(self, "address", None),
            "accelerators": getattr(self, "accelerators", None),
            "model_name": self.model_name,
            "model_engine": getattr(self, "model_engine", None),
            "model_format": spec.model_format,
            "dimensions": self.dimensions,
            "max_tokens": self.max_tokens,
            "language": self.language,
            "model_ability": ["embed", *self.model_ability],
            "model_hub": spec.model_hub,
            "model_revision": spec.model_revision,
            "quantization": spec.quantization,
        }

    def to_version_info(self):
        from .cache_manager import EmbeddingCacheManager

        cache_manager = EmbeddingCacheManager(self)

        return {
            "model_version": get_model_version(self),
            "model_file_location": cache_manager.get_cache_dir(),
            "cache_status": cache_manager.get_cache_status(),
            "dimensions": self.dimensions,
            "max_tokens": self.max_tokens,
        }


def get_model_version(embedding_model: EmbeddingModelFamilyV2) -> str:
    spec = embedding_model.model_specs[0]
    return f"{embedding_model.model_name}--{embedding_model.max_tokens}--{embedding_model.dimensions}--{spec.model_format}--{spec.quantization}"


def generate_embedding_description(
    model_family: EmbeddingModelFamilyV2,
) -> Dict[str, List[Dict]]:
    res = defaultdict(list)
    specs = [x for x in model_family.model_specs if x.model_hub == "huggingface"]
    for spec in specs:
        family = model_family.copy()
        family.model_specs = [spec]
        res[model_family.model_name].append(family.to_version_info())
    return res


class _EmbeddingResult(dict):
    """Carry input-order token counts without adding fields to the wire response."""

    def __init__(self, result: Embedding, token_counts: List[int]) -> None:
        super().__init__(result)
        self.token_counts = token_counts


class EmbeddingModel(abc.ABC):
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_family: EmbeddingModelFamilyV2,
        quantization: Optional[str] = None,
        device: Optional[str] = None,
        **kwargs,
    ):
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        self._model = None
        self._tokenizer = None
        self._counter = 0
        self._last_gc_time: Optional[float] = None
        self.model_family = model_family
        self._model_spec = model_family.model_specs[0]
        self._quantization = quantization
        self._model_name = self.model_family.model_name
        self._kwargs = kwargs

    @classmethod
    @abstractmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        pass

    @classmethod
    @abstractmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        pass

    @classmethod
    def match(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ):
        """
        Return if the model_spec can be matched.
        """
        lib_result = cls.check_lib()
        if lib_result != True:
            return False
        match_result = cls.match_json(model_family, model_spec, quantization)
        return match_result == True

    @abstractmethod
    def load(self):
        """
        Load embedding model
        """

    # Engines that decode token arrays with tiktoken (see
    # ``_fix_langchain_openai_inputs``) set this so that ``validate_input`` can
    # reject undecodable ids for one request before it joins a shared batch.
    _decodes_token_arrays = False
    # Engines whose tokenizer only accepts text (flag) set this so token arrays
    # are rejected for that request instead of failing the shared batch.
    _rejects_token_arrays = False

    def validate_input(self, sentences, truncate_prompt_tokens=None) -> None:
        """Reject token arrays the engine could not handle, for ONE request.

        The engines run over a batch shared with other requests, where one bad
        input would fail every caller. Raises ``InvalidModelRequestError`` (an
        HTTP 400) instead. Decoding engines are checked on the ids that will
        actually be decoded, i.e. after ``truncate_prompt_tokens`` is applied.
        """
        if not isinstance(sentences, list):
            return
        from ...core.exceptions import InvalidModelRequestError

        if self._rejects_token_arrays:
            if any(_is_token_array(line) for line in sentences):
                raise InvalidModelRequestError(
                    "Token arrays are not supported by this embedding engine; "
                    "send the input as text."
                )
            return
        if not self._decodes_token_arrays:
            return
        n_tokens = self._effective_token_limit(truncate_prompt_tokens)
        arrays = [
            line[:n_tokens] if n_tokens is not None else line
            for line in sentences
            if _is_token_array(line)
        ]
        arrays = [line for line in arrays if line]
        if not arrays:
            # tiktoken is optional: only token arrays need it.
            return
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        # Only the first ``_MAX_SHOWN_INVALID_IDS`` distinct ids are reported, so
        # stop once one more distinct id shows up: the work stays linear and a
        # request full of invalid ids cannot hold up the actor's event loop.
        unknown: List[int] = []  # encounter order, for the message
        seen: Set[Any] = set()
        for line in arrays:
            for token in line:
                try:
                    enc.decode_single_token_bytes(token)
                except (KeyError, OverflowError, TypeError, ValueError):
                    try:
                        if token in seen:
                            continue
                        seen.add(token)
                    except TypeError:  # unhashable id
                        token = repr(token)
                        if token in seen:
                            continue
                        seen.add(token)
                    unknown.append(token)
                    if len(unknown) > _MAX_SHOWN_INVALID_IDS:
                        break
            if len(unknown) > _MAX_SHOWN_INVALID_IDS:
                break
            if not unknown:
                try:
                    _decode_token_array(enc, line)
                except UnicodeDecodeError:
                    raise InvalidModelRequestError(
                        "Token ids do not decode to valid UTF-8 text with the "
                        "cl100k_base tokenizer."
                    ) from None
        if unknown:
            shown = ", ".join(str(t) for t in unknown[:_MAX_SHOWN_INVALID_IDS])
            raise InvalidModelRequestError(
                f"Token ids not recognized by the cl100k_base tokenizer used to "
                f"decode token arrays: {shown}"
                f"{', ...' if len(unknown) > _MAX_SHOWN_INVALID_IDS else ''}."
            )

    def _fix_langchain_openai_inputs(
        self,
        sentences: Union[str, Dict[str, Any], List[Union[str, Dict[str, Any]]]],
    ):
        # Check if any element is a list of integers (token ids); decode per
        # element so token arrays can share a batch with texts. An empty list is
        # a token array that ``truncate_prompt_tokens=0`` sliced to nothing: it
        # decodes to the empty string, one embedding per token array.
        if isinstance(sentences, list) and any(
            _is_token_array(s) or s == [] for s in sentences
        ):
            # List[List[int]] stands for encoded inputs
            enc = None
            lines_decoded: List[Any] = []

            for line in sentences:
                if line == []:
                    lines_decoded.append("")
                    continue
                if not _is_token_array(line):
                    lines_decoded.append(line)
                    continue
                if enc is None:
                    import tiktoken

                    enc = tiktoken.get_encoding("cl100k_base")
                try:
                    lines_decoded.append(_decode_token_array(enc, line))
                except (ValueError, TypeError, UnicodeDecodeError) as e:
                    raise ValidationError([ErrorWrapper(e, loc=ROOT_KEY)], self)

            # Update sentences to be the list of decoded strings
            if len(lines_decoded) == 1:
                sentences = lines_decoded[0]
            else:
                sentences = lines_decoded
        return sentences

    @staticmethod
    # copied from sentence-transformers
    def _text_length(text):
        if isinstance(text, dict):  # {key: value} case
            return len(next(iter(text.values())))
        elif not hasattr(text, "__len__"):  # Object has no len() method
            return 1
        elif len(text) == 0 or isinstance(text[0], int):  # Empty string or list of ints
            return len(text)
        else:
            return sum([len(t) for t in text])  # Sum of length of individual strings

    @abstractmethod
    def _create_embedding(
        self,
        sentences: Any,
        **kwargs,
    ):
        """
        Creating embeddings from sentences.

        Parameters
        ----------
        sentences: Union[str, Dict[str, Any], List[Union[str, Dict[str, Any]]]]
            Text or multimodal input. To embed multiple inputs in one request,
            pass a list of strings or multimodal dictionaries.

        Returns
        -------
        Embedding
           The resulted Embedding vector that can be easily consumed by machine learning models and algorithms.
        """

    @extensible
    def create_embedding(
        self,
        sentences: Union[str, Dict[str, Any], List[Union[str, Dict[str, Any]]]],
        **kwargs,
    ):
        return self._create_embedding_with_truncation(sentences, **kwargs)

    def _create_embedding_with_truncation(self, sentences: Any, **kwargs) -> Embedding:
        truncate_prompt_tokens = kwargs.pop("truncate_prompt_tokens", None)
        if truncate_prompt_tokens is not None:
            sentences = self._truncate_sentences(sentences, truncate_prompt_tokens)
        return self._create_embedding(sentences, **kwargs)

    @staticmethod
    def _with_token_counts(result: Embedding, token_counts: List[int]) -> Embedding:
        return cast(Embedding, _EmbeddingResult(result, token_counts))

    def _prepare_batch_inputs(self, sentences: List[Any], **kwargs) -> List[Any]:
        """Prepare one request before merging its inputs with other requests."""
        return sentences

    @create_embedding.batch  # type: ignore
    def create_embedding(self, args_list, kwargs_list):
        grouped = defaultdict(
            lambda: {"sentences": [], "offsets": [], "kwargs": None, "indices": []}
        )
        results_with_index: List[Tuple[int, Union[Embedding, BatchRequestError]]] = []

        # 1. Group by kwargs hash
        for i, (args, kwargs) in enumerate(zip(args_list, kwargs_list)):
            sentences, extra_kwargs = self._extract_sentences_kwargs(args, kwargs)
            if isinstance(sentences, (str, dict)):
                sentences = [sentences]

            try:
                sentences = self._prepare_batch_inputs(sentences, **extra_kwargs)
            except InvalidModelRequestError as exc:
                results_with_index.append((i, BatchRequestError(exc)))
                continue

            # Options that compare equal can differ in type (1, True, 1.0) and
            # engines such as Mistral accept only an exact int, so group by name,
            # type and value. This also keeps 256 and 256.0 apart.
            key = tuple(
                (name, type(value), make_hashable(value))
                for name, value in sorted(extra_kwargs.items())
            )
            group = grouped[key]
            group["kwargs"] = extra_kwargs

            current_offset = len(group["sentences"])
            group["offsets"].append((current_offset, len(sentences)))
            group["sentences"].extend(sentences)
            group["indices"].append(i)  # remember original position

        # 2. Process each group separately
        pending_groups = deque(grouped.values())
        while pending_groups:
            group = pending_groups.popleft()
            sentences = group["sentences"]
            kwargs = group["kwargs"]
            offsets = group["offsets"]
            indices = group["indices"]

            try:
                embedding_list = self._create_embedding_with_truncation(
                    sentences, **kwargs
                )
            except (ContextLengthExceeded, InvalidModelRequestError) as exc:
                if len(indices) == 1:
                    results_with_index.append((indices[0], BatchRequestError(exc)))
                else:
                    # Retry each caller with the original inputs and budget
                    # to identify which request failed validation.
                    pending_groups.extend(
                        {
                            "sentences": sentences[offset : offset + count],
                            "offsets": [(0, count)],
                            "kwargs": kwargs,
                            "indices": [index],
                        }
                        for (offset, count), index in zip(offsets, indices)
                    )
                continue
            except Exception as exc:
                # Requests with other options are encoded in their own group;
                # do not fail them with this group's error.
                results_with_index.extend(
                    (index, BatchRequestError(exc)) for index in indices
                )
                continue
            usage = embedding_list.get("usage", {})
            token_counts = (
                embedding_list.token_counts
                if isinstance(embedding_list, _EmbeddingResult)
                else None
            )
            if token_counts is None and len(offsets) > 1:
                # Opaque backends such as llama.cpp expose only an aggregate.
                # Preserve unknown sentinels; never present that aggregate as
                # the count for a request slice.
                usage = {key: min(value, -1) for key, value in usage.items()}
            model_uid = kwargs.get("model_uid", "unknown")

            # 3. Split and attach original index
            for (offset, n), idx in zip(offsets, indices):
                data = embedding_list["data"][offset : offset + n]
                request_usage = usage
                if token_counts is not None and len(offsets) > 1:
                    counts = token_counts[offset : offset + n]
                    tokens = min(counts, default=0)
                    if tokens >= 0:
                        tokens = sum(counts)
                    request_usage = EmbeddingUsage(
                        prompt_tokens=tokens, total_tokens=tokens
                    )
                # Re-normalize the per-item index to [0, n) for this caller.
                # Engines number ``index`` over the whole concatenated batch
                # (global enumerate); without this, a call whose inputs land at a
                # non-zero offset leaks the global index (e.g. ``[1, 2]`` instead
                # of ``[0, 1]``). ``embedding_list`` is the throw-away batch
                # result and the per-caller slices are disjoint, so mutating the
                # index in place is safe.
                for j, item in enumerate(data):
                    item["index"] = j
                result = Embedding(
                    object="list",
                    model=model_uid,
                    model_replica=self._model_uid,
                    data=data,
                    usage=request_usage,
                )
                results_with_index.append((idx, result))

        # 4. Sort by original call order
        results_with_index.sort(key=lambda x: x[0])
        results = [r for _, r in results_with_index]
        return results

    def _extract_sentences_kwargs(self, args, kwargs):
        """
        Extract the 'sentences' argument and remaining kwargs from (*args, **kwargs)
        for a given function.

        This uses inspect.signature(func).bind_partial() to automatically match
        both positional and keyword arguments, while handling bound methods
        (functions with 'self' as the first parameter).

        Args:
            func: The target function whose parameters define how to bind args/kwargs.
            args: The positional arguments passed to the function.
            kwargs: The keyword arguments passed to the function.

        Returns:
            A tuple (sentences, extra_kwargs), where:
              - sentences: The extracted 'sentences' argument (never None).
              - extra_kwargs: Remaining keyword arguments excluding 'sentences'.

        Raises:
            KeyError: If 'sentences' argument is not found.
            TypeError: If args/kwargs do not match the function signature.
        """
        sig = inspect.signature(self._create_embedding)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()

        if "sentences" not in bound.arguments:
            raise KeyError("'sentences' argument not found in args/kwargs")

        sentences = bound.arguments["sentences"]
        extra_kwargs = {k: v for k, v in kwargs.items() if k != "sentences"}
        return sentences, extra_kwargs

    def _truncate_sentences(
        self,
        sentences: Union[
            str,
            List[str],
            List[int],
            List[List[int]],
            Dict[str, Any],
            List[Dict[str, Any]],
            List[Union[str, Dict[str, Any]]],
        ],
        truncate_prompt_tokens: Optional[int],
    ) -> Union[
        str,
        List[str],
        List[int],
        List[List[int]],
        Dict[str, Any],
        List[Dict[str, Any]],
        List[Union[str, Dict[str, Any]]],
    ]:
        """Truncate input to ``truncate_prompt_tokens`` tokens before encoding.

        Mirrors vLLM LLM semantics (``xinference/model/llm/vllm/core.py``):
        ``None`` = no truncation, ``>0`` = cap at N tokens, ``==0`` = explicit
        empty (``max_length=0``), ``<0`` = cap at the model's own ``max_tokens``.

        Token arrays (``List[int]`` / ``List[List[int]]``) are sliced to N ids.
        By default, multimodal dicts (``Dict[str, Any]`` /
        ``List[Dict[str, Any]]``) keep their keys and non-text values, and only
        the ``text`` field is truncated (``image`` / ``video`` / ``audio`` and
        other media fields are preserved verbatim). Plain ``str`` / ``List[str]`` are
        truncated token-based (sentence_transformers / flag / vllm) with a
        character-based fallback (llama_cpp, or tokenizer failure).

        A tokenizer/decode failure degrades to a character-based cut.
        This runs before ``_fix_langchain_openai_inputs`` decodes token arrays, so it
        must not stringify structured inputs (that would corrupt them -- e.g.
        ``[[1, 2, 3]]`` embedded as the literal text ``"[[1,"``).
        """
        n_tokens = self._effective_token_limit(truncate_prompt_tokens)
        if n_tokens is None:
            return sentences

        return self._truncate_value(sentences, n_tokens)

    def _effective_token_limit(
        self, truncate_prompt_tokens: Optional[int]
    ) -> Optional[int]:
        """Resolve ``truncate_prompt_tokens`` to a token count, matching vLLM LLM
        ``_tokenize``: ``None`` -> no truncation, ``>0`` -> cap at N tokens,
        ``==0`` -> empty input, ``<0`` -> cap at the model's own max_tokens."""
        if truncate_prompt_tokens is None:
            return None
        if truncate_prompt_tokens >= 0:
            return truncate_prompt_tokens
        n_tokens = getattr(self.model_family, "max_tokens", None)
        if not n_tokens:  # None / 0 -> unknown, give up truncation safely
            logger.debug(
                "truncate_prompt_tokens<0 but max_tokens unknown for %s; skip",
                self._model_uid,
            )
            return None
        return n_tokens

    def _truncate_value(self, value: Any, n_tokens: int) -> Any:
        """Recursively truncate ``value`` to ``n_tokens`` while preserving its
        structure (see ``_truncate_sentences``)."""
        # Token arrays: a single doc as a flat list of token ids.
        if isinstance(value, list) and len(value) > 0 and isinstance(value[0], int):
            return value[:n_tokens]
        # Multimodal / structured: truncate ONLY the ``text`` field. The
        # other Jina multimodal fields (``image`` / ``video`` / ``audio``)
        # carry URLs, file paths or base64 payloads; truncating them corrupts
        # the media (e.g. a 222-char base64 was cut to 32 chars at n=8). Keys
        # and non-text values are preserved verbatim.
        if isinstance(value, dict):
            return {
                k: (
                    self._truncate_text(v, n_tokens)
                    if k == "text" and isinstance(v, str)
                    else v
                )
                for k, v in value.items()
            }
        # A list of texts or of dicts: recurse per element.
        if isinstance(value, list):
            return [self._truncate_value(item, n_tokens) for item in value]
        if isinstance(value, str):
            return self._truncate_text(value, n_tokens)
        # Numbers / None / other primitives: leave untouched.
        return value

    def _truncate_text(
        self, s: str, n_tokens: int, *, add_special_tokens: bool = True
    ) -> str:
        """Token-based truncation of a single string, with a character-based
        fallback (llama_cpp has no Python tokenizer, or the call may raise).

        A zero limit matches vLLM ``max_length=0``. Without special tokens,
        return the empty string without invoking the tokenizer.
        """
        if n_tokens == 0 and not add_special_tokens:
            return ""
        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is not None:
            try:
                ids = tokenizer(
                    s,
                    add_special_tokens=add_special_tokens,
                    truncation=True,
                    max_length=n_tokens,
                ).input_ids
                if len(ids) > n_tokens:
                    # Hugging Face tokenizers ignore max_length=0 and leave the
                    # text whole when the limit cannot hold the special tokens
                    # (e.g. 1 for [CLS] ... [SEP]). Nothing of the text fits.
                    return ""
                return tokenizer.decode(ids, skip_special_tokens=True)
            except Exception:
                logger.debug(
                    "token-based truncation failed for %s, fallback to char",
                    self._model_uid,
                    exc_info=True,
                )
        # Fallback: character-based cut (llama_cpp, or tokenizer failure).
        return s[: n_tokens * _EMBEDDING_TRUNCATE_CHAR_PER_TOKEN]

    def _get_batch_size(self, *args, **kwargs) -> int:
        sentences = self._extract_sentences_kwargs(args, kwargs)[0]
        if isinstance(sentences, list):
            return len(sentences)
        else:
            return 1

    def convert_ids_to_tokens(
        self,
        batch_token_ids: Union[List[Union[int, str]], List[List[Union[int, str]]]],
        **kwargs,
    ) -> Union[List[str]]:
        """
        Convert token ids to tokens
        """
        assert self._model is not None
        if isinstance(batch_token_ids, (int, str)):
            return self._tokenizer.convert_ids_to_tokens([int(str(batch_token_ids))])[0]

        batch_decoded_texts: List[str] = []

        # check if it's a nested list
        if (
            isinstance(batch_token_ids, list)
            and batch_token_ids
            and isinstance(batch_token_ids[0], list)
        ):
            for token_ids in batch_token_ids:
                token_ids = [int(token_id) for token_id in token_ids]  # type: ignore
                batch_decoded_texts.append(
                    self._tokenizer.convert_ids_to_tokens(token_ids)
                )
        else:
            batch_token_ids = [int(token_id) for token_id in batch_token_ids]  # type: ignore
            batch_decoded_texts = self._tokenizer.convert_ids_to_tokens(batch_token_ids)
        return batch_decoded_texts

    def _clean_cache_if_needed(self, all_token_nums: int):
        # clean cache if possible
        self._counter += 1
        if (
            self._counter % EMBEDDING_EMPTY_CACHE_COUNT == 0
            or all_token_nums >= EMBEDDING_EMPTY_CACHE_TOKENS
        ):
            logger.debug(
                "Empty embedding cache, calling count %s, all_token_nums %s",
                self._counter,
                all_token_nums,
            )
            # A full heap scan can take much longer than GPU cache cleanup.
            # Keep the existing cache-release policy, but collect cycles only
            # on the first cleanup and at most once per GC interval afterwards.
            now = time.monotonic()
            if (
                self._last_gc_time is None
                or now - self._last_gc_time >= EMBEDDING_GC_INTERVAL
            ):
                gc.collect()
                self._last_gc_time = time.monotonic()
            empty_cache()


def create_embedding_model_instance(
    model_uid: str,
    model_name: str,
    model_engine: Optional[str],
    model_format: Optional[str] = None,
    quantization: Optional[str] = None,
    download_hub: Optional[
        Literal["huggingface", "modelscope", "openmind_hub", "csghub"]
    ] = None,
    model_path: Optional[str] = None,
    **kwargs,
) -> EmbeddingModel:
    from .cache_manager import EmbeddingCacheManager
    from .wemm_omni import is_wemm_omni_model

    enable_virtual_env = kwargs.pop("enable_virtual_env", None)
    cache_only = kwargs.pop("_xinference_cache_only", False)
    recovery_python = kwargs.pop("_xinference_model_python_executable", None)
    model_env = kwargs.pop("_xinference_model_env", None)
    model_family = match_embedding(model_name, model_format, quantization, download_hub)

    spec = model_family.model_specs[0]
    if model_format:
        # Use the registered spelling for the case-insensitively matched format.
        model_format = spec.model_format
    is_wemm_omni = is_wemm_omni_model(model_name)
    if is_wemm_omni:
        model_format = spec.model_format
        quantization = spec.quantization
    elif quantization or spec.model_format == "ggufv2":
        # ``match_embedding`` matches quantization case-insensitively; use the
        # spelling from the matched spec for engine lookup and file names.
        quantization = spec.quantization

    if model_engine is None:
        model_engine = get_default_embedding_engine(model_name, spec.model_format)

    if is_wemm_omni:
        from .wemm_gguf.core import validate_wemm_gguf_launch_host

        validate_wemm_gguf_launch_host(model_engine)

    from .embed_family import (
        check_engine_by_model_name_and_engine,
        check_engine_by_model_name_and_engine_with_virtual_env,
    )

    if enable_virtual_env is None:
        from ...constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV

    # The registry may lack engines whose dependencies are absent on the host.
    # A recovery interpreter has its own packages, just like a managed venv.
    separate_runtime = bool(
        enable_virtual_env or (is_wemm_omni and recovery_python is not None)
    )
    if separate_runtime:
        embedding_cls = check_engine_by_model_name_and_engine_with_virtual_env(
            model_engine,
            model_name,
            model_format,
            quantization,
            model_family=model_family,
        )
    else:
        embedding_cls = check_engine_by_model_name_and_engine(
            model_engine,
            model_name,
            model_format,
            quantization,
        )
    if is_wemm_omni:
        token = virtualenv_discovery_var.set(separate_runtime)
        try:
            matched = embedding_cls.match_json(model_family, spec, spec.quantization)
        finally:
            virtualenv_discovery_var.reset(token)
        if matched is not True:
            message = (
                f"Model {model_name} cannot be run on engine {model_engine} "
                f"with format {spec.model_format}."
            )
            if isinstance(matched, tuple):
                message += f" {matched[1]}"
            raise ValueError(message)
        if not cache_only:
            engine_name = model_engine.lower()
            if recovery_python is not None and engine_name == "sentence_transformers":
                from .sentence_transformers.adapters.wemm_omni import (
                    check_wemm_omni_recovery_versions,
                )

                check_wemm_omni_recovery_versions(recovery_python, model_env)
            elif engine_name == "wemm_gguf" and not separate_runtime:
                dependencies = embedding_cls.check_lib()
                if dependencies is not True:
                    raise ValueError(
                        dependencies[1]
                        if isinstance(dependencies, tuple)
                        else f"Engine {model_engine} is unavailable on this worker."
                    )
    # Cache only after the engine is accepted: an invalid engine must not
    # download the model before it is rejected.
    if model_path is None:
        cache_manager = EmbeddingCacheManager(model_family)
        model_path = cache_manager.cache()
        if model_engine.lower() == "sentence_transformers":
            cache_manager.cache_sentence_transformers_config()
    # Record the engine actually used (including the default fallback above) on
    # the family object so ``to_description`` can surface it to ``/v1/models``.
    # Copy first to avoid mutating a possibly shared family object.
    model_family = model_family.copy()
    model_family.model_engine = model_engine
    model = embedding_cls(
        model_uid,
        model_path,
        model_family,
        quantization,
        **kwargs,
    )
    return model
