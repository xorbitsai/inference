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
import logging
import os
import shutil
import tempfile
import unicodedata
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
    cast,
    no_type_check,
)

import numpy as np
import torch
from jinja2.exceptions import TemplateError
from urllib3.exceptions import HTTPError

from ....core.exceptions import InvalidModelRequestError
from ....types import Embedding, EmbeddingData, EmbeddingUsage
from ....utils import dependency_import_guard
from ...batch import BatchMixin
from ...llm.media import (
    decode_data_uri,
    local_path,
    materialize_messages_media,
    media_workspace,
)
from ...utils import (
    ModelArtifactSource,
    allow_trust_remote_code,
    check_dependency_available,
    is_flash_attn_available,
    virtual_env_allows_missing_engine,
)
from ..core import EmbeddingModel, EmbeddingModelFamilyV2, EmbeddingSpecV1
from ..multimodal import (
    EmbeddingInput,
    normalize_embedding_inputs,
    normalize_embedding_messages,
)
from ..openembed import (
    is_openembed_model,
    load_openembed_image,
    normalize_openembed_messages,
    truncate_openembed_input,
)
from ..ovis_vl import is_ovis_vl_model, validate_ovis_dimensions
from ..wemm import ensure_wemm_video_reader, is_wemm_model, normalize_wemm_inputs

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)
SENTENCE_TRANSFORMER_MODEL_LIST: List[str] = []
# Keep short queries together to avoid extra model-forward overhead.
_SENTENCE_BATCH_MIN_SPLIT_CHARS = 256
_QWEN3_VL_MAX_FRAME_PIXELS = 786_432
_QWEN3_VL_DEFAULT_TOTAL_PIXELS = 10 * _QWEN3_VL_MAX_FRAME_PIXELS


def _openembed_version_error() -> Optional[str]:
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

    for package, minimum in (
        ("sentence-transformers", "5.7.0"),
        ("transformers", "5.15.0"),
    ):
        requirement = f"OpenEmbed requires {package}>={minimum}"
        try:
            installed = version(package)
        except PackageNotFoundError:
            return requirement
        if Version(installed) < Version(minimum):
            return f"{requirement}, current: {installed}"
    return None


def _qwen3_vl_version_error() -> Optional[str]:
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

    for package, minimum in (
        ("sentence-transformers", "6.3.0"),
        ("transformers", "5.13.1"),
    ):
        requirement = f"Qwen3-VL-Embedding requires {package}>={minimum}"
        try:
            installed = version(package)
        except PackageNotFoundError:
            return requirement
        if Version(installed) < Version(minimum):
            return f"{requirement}, current: {installed}"
    return None


def _openembed_sentence_input(
    sample: Any, prompt: Optional[str]
) -> List[Dict[str, Any]]:
    messages = normalize_openembed_messages(sample, prompt=prompt)
    for block in messages[0]["content"]:
        if block["type"] == "image":
            block["image"] = load_openembed_image(block["image"])
    return messages


def _get_sentence_batch_ranges(
    sentences: List[Any], batch_size: int, *, split_by_length: bool
) -> List[Tuple[int, int]]:
    """Split length-sorted text without padding short inputs to long outliers.

    Character length is the same inexpensive estimate used for encode sorting.
    Short inputs stay together even when their relative lengths differ widely.
    Structured inputs and non-sentence outputs retain fixed-size batches.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")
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


def _resolve_sentence_transformer_device(model: Any, device: Any) -> Any:
    """Use an explicit encode device or the model's public device property."""

    if device is not None:
        return device
    return model.device


def _atomic_write_text(path: str, content: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = file.name
            file.write(content)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _patch_json_file(path: str, update: Any) -> None:
    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    update(data)
    content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(path, content)


def _copy_python_sources(source_dir: str, target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    for filename in os.listdir(source_dir):
        source_path = os.path.join(source_dir, filename)
        if filename.endswith(".py") and os.path.isfile(source_path):
            shutil.copyfile(source_path, os.path.join(target_dir, filename))


def _copy_python_sources_to_transformers_cache(source_dir: str) -> None:
    from transformers.dynamic_module_utils import (
        HF_MODULES_CACHE,
        TRANSFORMERS_DYNAMIC_MODULE_NAME,
        create_dynamic_module,
    )

    submodule = os.path.basename(source_dir)
    full_submodule = os.path.join(TRANSFORMERS_DYNAMIC_MODULE_NAME, submodule)
    create_dynamic_module(full_submodule)
    _copy_python_sources(source_dir, os.path.join(HF_MODULES_CACHE, full_submodule))


def _patch_python_source(
    path: str, original: str, replacement: str, marker: str
) -> None:
    with open(path, encoding="utf-8") as file:
        source = file.read()

    if marker in source:
        return
    if original not in source:
        raise RuntimeError(f"Unable to apply ModelScope compatibility patch to {path}")

    _atomic_write_text(path, source.replace(original, replacement, 1))


def _patch_jina_clip_config(data: Dict[str, Any], text_model_path: str) -> None:
    data["auto_map"] = {
        "AutoConfig": "configuration_clip.JinaCLIPConfig",
        "AutoModel": "modeling_clip.JinaCLIPModel",
    }
    text_config = data.get("text_config")
    if text_config is None:
        text_config = {}
    elif not isinstance(text_config, dict):
        raise RuntimeError("Invalid Jina CLIP text_config: expected a JSON object")
    text_config["hf_model_name_or_path"] = text_model_path
    data["text_config"] = text_config


def _patch_jina_clip_custom_st(model_path: str) -> None:
    custom_st_path = os.path.join(model_path, "custom_st.py")
    _patch_python_source(
        custom_st_path,
        "from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoTokenizer",
        "from transformers import (\n"
        "    AutoConfig,\n"
        "    AutoImageProcessor,\n"
        "    AutoModel,\n"
        "    XLMRobertaTokenizerFast,\n"
        ")",
        "XLMRobertaTokenizerFast",
    )
    _patch_python_source(
        custom_st_path,
        "        self.tokenizer = AutoTokenizer.from_pretrained(\n"
        "            tokenizer_name_or_path or model_name_or_path,\n"
        "            **tokenizer_kwargs,\n"
        "        )",
        "        tokenizer_source = tokenizer_name_or_path or model_name_or_path\n"
        "        tokenizer_kwargs.pop('config', None)\n"
        "        self.tokenizer = XLMRobertaTokenizerFast.from_pretrained(\n"
        "            tokenizer_source,\n"
        "            **tokenizer_kwargs,\n"
        "        )",
        "tokenizer_kwargs.pop('config', None)",
    )


def _patch_jina_clip_modeling(model_path: str) -> None:
    modeling_path = os.path.join(model_path, "modeling_clip.py")
    _patch_python_source(
        modeling_path,
        "    AutoTokenizer,\n",
        "    AutoTokenizer,\n    XLMRobertaTokenizerFast,\n",
        "XLMRobertaTokenizerFast",
    )
    _patch_python_source(
        modeling_path,
        "            self.tokenizer = AutoTokenizer.from_pretrained(\n"
        "                self.config._name_or_path, trust_remote_code=True\n"
        "            )",
        "            self.tokenizer = XLMRobertaTokenizerFast.from_pretrained(\n"
        "                self.config._name_or_path\n"
        "            )",
        "self.tokenizer = XLMRobertaTokenizerFast.from_pretrained",
    )


def _patch_xlm_roberta_modeling(model_path: str) -> None:
    modeling_path = os.path.join(model_path, "modeling_xlm_roberta.py")
    _patch_python_source(
        modeling_path,
        "        self.tokenizer = AutoTokenizer.from_pretrained(\n"
        "            self.name_or_path, trust_remote_code=True\n"
        "        )",
        "        self.tokenizer = None",
        "self.tokenizer = None",
    )


def _prepare_modelscope_jina_clip_v2(
    model_path: str, artifact_source: ModelArtifactSource
) -> None:
    clip_impl_path = artifact_source.snapshot_download(
        "jinaai/jina-clip-implementation",
        allow_patterns=["*.py", "configuration.json"],
    )
    _copy_python_sources(clip_impl_path, model_path)
    _patch_jina_clip_custom_st(model_path)
    _patch_jina_clip_modeling(model_path)

    text_model_path = artifact_source.snapshot_download(
        "jinaai/jina-embeddings-v3", allow_patterns=["config.json"]
    )
    text_impl_path = artifact_source.snapshot_download(
        "jinaai/xlm-roberta-flash-implementation",
        allow_patterns=["*.py", "configuration.json"],
    )
    _copy_python_sources(text_impl_path, text_model_path)
    _patch_xlm_roberta_modeling(text_model_path)
    _copy_python_sources_to_transformers_cache(text_model_path)

    def patch_processor_config(data: Dict[str, Any]) -> None:
        data["auto_map"] = {
            "AutoImageProcessor": "processing_clip.JinaCLIPImageProcessor",
            "AutoProcessor": "processing_clip.JinaCLIPProcessor",
        }

    def patch_text_config(data: Dict[str, Any]) -> None:
        data["_name_or_path"] = text_model_path
        data["auto_map"] = {
            "AutoConfig": "configuration_xlm_roberta.XLMRobertaFlashConfig",
            "AutoModel": "modeling_lora.XLMRobertaLoRA",
            "AutoModelForMaskedLM": "modeling_xlm_roberta.XLMRobertaForMaskedLM",
            "AutoModelForPreTraining": (
                "modeling_xlm_roberta.XLMRobertaForPreTraining"
            ),
        }

    _patch_json_file(
        os.path.join(model_path, "config.json"),
        lambda data: _patch_jina_clip_config(data, text_model_path),
    )
    _patch_json_file(
        os.path.join(model_path, "preprocessor_config.json"), patch_processor_config
    )
    _patch_json_file(os.path.join(text_model_path, "config.json"), patch_text_config)


# jina-embeddings-v3: the model card encodes with ``task=task, prompt_name=task``;
# ``task`` selects the LoRA adapter in forward(), ``prompt_name`` the instruction.
# v3 model.prompts keys use dot-notation: "retrieval.passage", "retrieval.query", etc.
JINA_V3_TASK_TO_PROMPT_NAME: Dict[str, str] = {
    "retrieval.passage": "retrieval.passage",
    "retrieval.query": "retrieval.query",
    "retrieval": "retrieval.passage",
    "passage": "retrieval.passage",
    "query": "retrieval.query",
    # v3 has no "document" adapter or prompt; documents use the passage one.
    "document": "retrieval.passage",
}

# jina-embeddings-v4: custom forward() consumes task param directly, bypasses prompt_name
# This set is only for validation; task value is passed directly to model.forward()
JINA_V4_VALID_TASKS = {
    "retrieval.passage",
    "retrieval.query",
    "retrieval",
    "text-matching",
    "code",
    "passage",
    "query",
    "document",
}

# jina-embeddings-v5 (text-* and omni-*): custom encode() consumes ``task`` directly.
# Valid tasks come from the v5 model cards on HuggingFace.
JINA_V5_VALID_TASKS = {
    "retrieval",
    "text-matching",
    "classification",
    "clustering",
}
# v5 retrieval additionally uses ``prompt_name`` to distinguish query vs document.
JINA_V5_PROMPT_NAME_ALIASES = {
    "query": "query",
    "document": "document",
    "passage": "document",
    "retrieval.query": "query",
    "retrieval.passage": "document",
}


def _resolve_jina_task(
    model_name: str, task: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve Jina API task parameter.

    Returns:
        (prompt_name, task_passthrough)
        - v3: (prompt_name, prompt_name) — prompt template plus the LoRA adapter
              of the same name, passed to model.forward()
        - v4: (None, task) — passes task directly to model.forward()
        - v5: (prompt_name_or_None, task) — passes task directly to model.encode();
              v5 models reject a missing task, so default to ``retrieval`` when the
              caller does not pass one (OpenAI-compatible clients usually omit it)
        - other models: (None, None)
    """
    model_lower = model_name.lower()
    if task is None:
        # v5 mandates a task on every call. Fall back to ``retrieval`` so OpenAI-
        # style clients that have no notion of a task parameter still work.
        if "jina-embeddings-v5" in model_lower:
            return None, "retrieval"
        return None, None
    if "jina-embeddings-v3" in model_lower:
        prompt_name = JINA_V3_TASK_TO_PROMPT_NAME.get(task)
        if prompt_name is None:
            valid = sorted(JINA_V3_TASK_TO_PROMPT_NAME.keys())
            raise ValueError(
                f"Invalid task: {task}. Must be one of {valid} for model {model_name}."
            )
        # The task also selects v3's LoRA adapter in model.forward(); the
        # prompt alone runs the model without it.
        return prompt_name, prompt_name
    elif "jina-embeddings-v4" in model_lower:
        if task not in JINA_V4_VALID_TASKS:
            valid = sorted(JINA_V4_VALID_TASKS)
            raise ValueError(
                f"Invalid task: {task}. Must be one of {valid} for model {model_name}."
            )
        return None, task
    elif "jina-embeddings-v5" in model_lower:
        # ``task`` may carry either a v5 task name or a retrieval-side alias
        # (e.g. ``query`` / ``document``). Aliases imply ``task=retrieval``.
        prompt_name = JINA_V5_PROMPT_NAME_ALIASES.get(task)
        if prompt_name is not None:
            return prompt_name, "retrieval"
        if task not in JINA_V5_VALID_TASKS:
            valid = sorted(
                JINA_V5_VALID_TASKS | set(JINA_V5_PROMPT_NAME_ALIASES.keys())
            )
            raise ValueError(
                f"Invalid task: {task}. Must be one of {valid} for model {model_name}."
            )
        return None, task
    return None, None


def _build_encode_kwargs(
    kwargs: Dict[str, Any], prompt_name: Optional[str] = None
) -> Dict[str, Any]:
    """Build encode kwargs with optional prompt_name for Jina models.

    Args:
        kwargs: Original kwargs from the API call
        prompt_name: Optional prompt_name resolved from Jina task parameter

    Returns:
        Dictionary with encode parameters including prompt_name if provided
    """
    encode_kwargs = dict(convert_to_numpy=False, **kwargs)
    if prompt_name is not None:
        encode_kwargs["prompt_name"] = prompt_name
    return encode_kwargs


class SentenceTransformerEmbeddingModel(EmbeddingModel, BatchMixin):
    replica_autoscaling = "batch"
    _decodes_token_arrays = True

    def __init__(self, *args, **kwargs) -> None:
        EmbeddingModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.create_embedding, **kwargs)  # type: ignore
        self._native_embedding_dimensions = self.model_family.dimensions

    def _wrap_method(self) -> Callable[..., Awaitable[Embedding]]:
        enqueue = super()._wrap_method()

        async def create_embedding(
            model: "SentenceTransformerEmbeddingModel", *args: Any, **kwargs: Any
        ) -> Embedding:
            dimensions = kwargs.get("dimensions")
            if dimensions is not None:
                if (
                    isinstance(dimensions, bool)
                    or not isinstance(dimensions, int)
                    or dimensions <= 0
                ):
                    raise InvalidModelRequestError(
                        "The `dimensions` argument must be a positive integer."
                    )
                if dimensions > model._native_embedding_dimensions:
                    raise InvalidModelRequestError(
                        "The `dimensions` argument must be at most "
                        f"{model._native_embedding_dimensions} for this model."
                    )
                if is_wemm_model(model.model_family.model_name):
                    model._validate_wemm_dimensions(dimensions)
                elif is_ovis_vl_model(model.model_family.model_name):
                    validate_ovis_dimensions(
                        dimensions, model._native_embedding_dimensions
                    )
            return await enqueue(model, *args, **kwargs)

        return create_embedding

    def load(self):
        qwen3_vl = self.model_family.model_name.startswith("Qwen3-VL-Embedding")
        if qwen3_vl:
            if error := _qwen3_vl_version_error():
                raise ImportError(error)
            if not os.path.isfile(os.path.join(self._model_path, "modules.json")):
                raise ValueError(
                    "Qwen3-VL-Embedding requires the official Sentence Transformers "
                    "snapshot containing modules.json. Update the supplied model directory."
                )
        openembed = is_openembed_model(self.model_family.model_name)
        if openembed and (error := _openembed_version_error()):
            raise ImportError(error)
        # sentence-transformers >= 5.4 imports torchcodec at import time and only
        # tolerates ImportError/OSError; a broken (version-mismatched) torchcodec
        # raises RuntimeError and would abort loading of a text-only model. Defuse
        # it before importing sentence_transformers (see #5208). Kept outside the
        # try/except below so a mistake here surfaces instead of being reported as
        # a missing sentence-transformers.
        from ...utils import neutralize_broken_torchcodec

        neutralize_broken_torchcodec()

        with dependency_import_guard(
            "sentence_transformers",
            install_hint="Install with `pip install sentence-transformers`.",
        ):
            import sentence_transformers
            from sentence_transformers import SentenceTransformer

            if is_ovis_vl_model(self.model_family.model_name):
                from transformers import __version__ as transformers_version

                self._check_ovis_vl_versions(
                    sentence_transformers.__version__, transformers_version
                )

            if sentence_transformers.__version__ < "3.1.0":
                raise ValueError(
                    "The sentence_transformers version must be greater than 3.1.0. "
                    "Please upgrade your version via `pip install -U sentence_transformers` or refer to "
                    "https://github.com/UKPLab/sentence-transformers"
                )

        class XSentenceTransformer(SentenceTransformer):
            def to(self, *args, **kwargs):
                pass

        torch_dtype = None
        if torch_dtype_str := self._kwargs.get("torch_dtype"):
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

        dimensions = self._kwargs.get("dimensions")
        assert dimensions is None or isinstance(dimensions, int), (
            "The `dimensions` argument must be an integer, "
            f"but got {type(dimensions)}: {dimensions}"
        )

        if (
            self.model_family.model_name == "jina-clip-v2"
            and self._model_spec.model_hub == "modelscope"
        ):
            _prepare_modelscope_jina_clip_v2(
                self._model_path, ModelArtifactSource("modelscope")
            )

        if openembed:
            self._validate_openembed_dimensions(dimensions)
            self._model = SentenceTransformer(
                self._model_path,
                device=self._device,
                trust_remote_code=False,
                model_kwargs={"dtype": torch_dtype or torch.bfloat16},
                processor_kwargs={"use_fast": False},
            )
        elif qwen3_vl:
            from sentence_transformers.sentence_transformer.modules.normalize import (
                Normalize,
            )

            model_kwargs = dict(self._kwargs.get("model_kwargs") or {})
            model_kwargs.setdefault("dtype", torch_dtype or "auto")
            for key in ("attn_implementation", "device_map"):
                if key in self._kwargs:
                    model_kwargs.setdefault(key, self._kwargs[key])
            self._model = SentenceTransformer(
                self._model_path,
                device=self._device,
                trust_remote_code=False,
                truncate_dim=dimensions,
                model_kwargs=model_kwargs,
            )
            self._model.max_seq_length = self._kwargs.get(
                "max_length", self.model_family.max_tokens
            )
            processor = self._model[0].processor
            min_pixels = self._kwargs.get("min_pixels")
            max_pixels = self._kwargs.get("max_pixels")
            if min_pixels is not None or max_pixels is not None:
                # Qwen's image processor expresses these limits as pixel areas.
                size = processor.image_processor.size
                if min_pixels is None:
                    min_pixels = size["shortest_edge"]
                if max_pixels is None:
                    max_pixels = max(size["longest_edge"], min_pixels)
                size["shortest_edge"] = min(min_pixels, max_pixels)
                size["longest_edge"] = max_pixels
            video_processor = processor.video_processor
            video_processor.fps = self._kwargs.get("fps", 1)
            video_processor.max_frames = self._kwargs.get("max_frames", 64)
            # Move normalization to encode() so callers can opt out or truncate first.
            if isinstance(self._model[-1], Normalize):
                del self._model[-1]
        elif (
            "gte" in self.model_family.model_name.lower()
            and "qwen2" in self.model_family.model_name.lower()
        ):
            model_kwargs = {"device_map": "auto"}
            if torch_dtype:
                model_kwargs["torch_dtype"] = torch_dtype
            self._model = XSentenceTransformer(
                self._model_path,
                device=self._device,
                model_kwargs=model_kwargs,
                truncate_dim=dimensions,
            )
        elif (
            "qwen3" in self.model_family.model_name.lower()
            or "r3-embedding" in self.model_family.model_name.lower()
        ):
            # qwen3 embedding (also covers R3-embedding, fine-tuned from Qwen3)
            flash_attn_enabled = self._kwargs.get(
                "enable_flash_attn", is_flash_attn_available()
            )
            model_kwargs = {"device_map": "auto"}
            tokenizer_kwargs = {}
            if flash_attn_enabled:
                model_kwargs["attn_implementation"] = "flash_attention_2"
                model_kwargs["torch_dtype"] = "bfloat16"
                tokenizer_kwargs["padding_side"] = "left"
            if torch_dtype:
                model_kwargs["torch_dtype"] = torch_dtype
            logger.debug(
                "Loading qwen3 embedding with model kwargs: %s, tokenizer kwargs: %s",
                model_kwargs,
                tokenizer_kwargs,
            )
            self._model = XSentenceTransformer(
                self._model_path,
                device=self._device,
                model_kwargs=model_kwargs,
                tokenizer_kwargs=tokenizer_kwargs,
                truncate_dim=dimensions,
            )
        else:
            model_kwargs = {"torch_dtype": torch_dtype} if torch_dtype else None
            # jina-embeddings-v5-omni: the model card recommends loading via
            # ``model_kwargs={"default_task": "retrieval"}`` so that the task
            # adapter is selected up-front and ``encode()`` works for image /
            # video / audio inputs (which cannot carry a ``task`` keyword).
            st_kwargs: Dict[str, Any] = {}
            if "jina-embeddings-v5-omni" in self.model_family.model_name.lower():
                st_kwargs["model_kwargs"] = {"default_task": "retrieval"}
                if model_kwargs:
                    st_kwargs["model_kwargs"].update(model_kwargs)
            else:
                st_kwargs["model_kwargs"] = model_kwargs
            self._model = SentenceTransformer(
                self._model_path,
                device=self._device,
                trust_remote_code=allow_trust_remote_code(self.model_family),
                truncate_dim=dimensions,
                **st_kwargs,
            )

        # Our encoding loop needs one padded row per input for token usage,
        # token embeddings and output ordering. Newer sentence-transformers
        # automatically packs FA2 inputs without an attention_mask. Keep its
        # padded layout while preserving the selected attention implementation.
        for module in self._model.modules():
            if hasattr(module, "unpad_inputs"):
                module.unpad_inputs = False

        if hasattr(self._model, "tokenizer"):
            self._tokenizer = self._model.tokenizer

        # The dimension getter includes the configured truncation. Query the
        # untruncated width once, before the model starts serving requests.
        get_dimension = getattr(self._model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = getattr(
                self._model, "get_sentence_embedding_dimension", None
            )
        if get_dimension is not None:
            truncate_dim = self._model.truncate_dim
            try:
                self._model.truncate_dim = None
                native_dimensions = get_dimension()
            finally:
                self._model.truncate_dim = truncate_dim
            self._native_embedding_dimensions = (
                native_dimensions or self.model_family.dimensions
            )

        if is_wemm_model(self.model_family.model_name) and dimensions is not None:
            self._validate_wemm_dimensions(dimensions)
        elif is_ovis_vl_model(self.model_family.model_name):
            validate_ovis_dimensions(dimensions, self._native_embedding_dimensions)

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

    def _truncate_value(self, value: Any, n_tokens: int) -> Any:
        if isinstance(value, (str, dict)) and is_openembed_model(
            self.model_family.model_name
        ):
            return truncate_openembed_input(
                value,
                n_tokens,
                lambda text, limit: self._truncate_text(
                    text, limit, add_special_tokens=False
                ),
            )
        return super()._truncate_value(value, n_tokens)

    def _validate_openembed_dimensions(self, dimensions: Optional[int]) -> None:
        if dimensions is not None and dimensions != self.model_family.dimensions:
            raise InvalidModelRequestError(
                f"{self.model_family.model_name} requires dimensions={self.model_family.dimensions}."
            )

    def _validate_wemm_dimensions(self, dimensions: int) -> None:
        assert self._model is not None
        config = self._model[0].auto_model.config
        supported = getattr(config, "matryoshka_dimensions", None)
        if supported is not None and dimensions not in supported:
            raise InvalidModelRequestError(
                f"WeMM-Embedding dimensions must be one of {list(supported)}, got {dimensions}."
            )

    def _create_embedding(
        self,
        sentences: Union[str, Dict[str, Any], List[Union[str, Dict[str, Any]]]],
        **kwargs,
    ):
        sentences = self._fix_langchain_openai_inputs(sentences)
        model_uid = kwargs.pop("model_uid", None)

        # Resolve Jina-style task parameter.
        task = kwargs.pop("task", None)
        jina_prompt_name, jina_task_passthrough = _resolve_jina_task(
            self._model_name, task
        )
        # v3/v4: put task back into kwargs for model.forward() to consume
        if jina_task_passthrough is not None:
            kwargs["task"] = jina_task_passthrough

        from sentence_transformers import SentenceTransformer

        kwargs.setdefault("normalize_embeddings", True)
        if kwargs.get("return_sparse", False):
            raise ValueError(
                "`return_sparse` is not supported for `sentence_transformers` backend, "
                "please use `flag` instead"
            )

        # copied from sentence-transformers, and modify it to return tokens num
        @no_type_check
        def encode(
            model: SentenceTransformer,
            sentences: Union[str, List[str]],
            prompt_name: Optional[str] = None,
            prompt: Optional[str] = None,
            batch_size: int = 32,
            show_progress_bar: bool = None,
            output_value: str = "sentence_embedding",
            convert_to_numpy: bool = True,
            convert_to_tensor: bool = False,
            device: str = None,
            normalize_embeddings: bool = False,
            dimensions: Optional[int] = None,
            **kwargs,
        ):
            """
            Computes sentence embeddings

            :param sentences: the sentences to embed
            :param batch_size: the batch size used for the computation
            :param show_progress_bar: Output a progress bar when encode sentences
            :param output_value:  Default sentence_embedding, to get sentence embeddings. Can be set to token_embeddings to get wordpiece token embeddings. Set to None, to get all output values
            :param convert_to_numpy: If true, the output is a list of numpy vectors. Else, it is a list of pytorch tensors.
            :param convert_to_tensor: If true, you get one large tensor as return. Overwrites any setting from convert_to_numpy
            :param device: Which torch.device to use for the computation
            :param normalize_embeddings: If set to true, returned vectors will have length 1. In that case, the faster dot-product (util.dot_score) instead of cosine similarity can be used.
            :param dimensions: Truncate each embedding to this many dimensions (OpenAI ``dimensions``), before normalization.

            :return:
               By default, a list of tensors is returned. If convert_to_tensor, a stacked tensor is returned. If convert_to_numpy, a numpy matrix is returned.
            """
            import torch
            from sentence_transformers.util import batch_to_device
            from tqdm.autonotebook import tqdm

            model.eval()
            if show_progress_bar is None:
                show_progress_bar = (
                    logger.getEffectiveLevel() == logging.INFO
                    or logger.getEffectiveLevel() == logging.DEBUG
                )

            if convert_to_tensor:
                convert_to_numpy = False

            truncate_dim = model.truncate_dim if dimensions is None else dimensions

            if output_value != "sentence_embedding":
                convert_to_tensor = False
                convert_to_numpy = False

            input_was_string = False
            if isinstance(sentences, str) or not hasattr(
                sentences, "__len__"
            ):  # Cast an individual sentence to a list with length 1
                sentences = [sentences]
                input_was_string = True

            if prompt is None:
                if prompt_name is not None:
                    try:
                        prompt = model.prompts[prompt_name]
                    except KeyError:
                        raise ValueError(
                            f"Prompt name '{prompt_name}' not found in the configured prompts dictionary with keys {list(model.prompts.keys())!r}."
                        )
                elif model.default_prompt_name is not None:
                    prompt = model.prompts.get(model.default_prompt_name, None)
            else:
                if prompt_name is not None:
                    logger.warning(
                        "Encode with either a `prompt`, a `prompt_name`, or neither, but not both. "
                        "Ignoring the `prompt_name` in favor of `prompt`."
                    )

            extra_features = {}
            if prompt is not None:
                sentences = [prompt + sentence for sentence in sentences]

                # Some models (e.g. INSTRUCTOR, GRIT) require removing the prompt before pooling
                # Tracking the prompt length allow us to remove the prompt during pooling
                tokenized_prompt = model.tokenize([prompt])
                if "input_ids" in tokenized_prompt:
                    extra_features["prompt_length"] = (
                        tokenized_prompt["input_ids"].shape[-1] - 1
                    )

            device = _resolve_sentence_transformer_device(model, device)

            if (
                "gte" in self.model_family.model_name.lower()
                and "qwen2" in self.model_family.model_name.lower()
            ):
                model.to(device)

            all_embeddings = []
            all_token_nums = 0
            token_counts = []
            length_sorted_idx = np.argsort(
                [-self._text_length(sen) for sen in sentences]
            )
            sentences_sorted = [sentences[idx] for idx in length_sorted_idx]

            batch_ranges = _get_sentence_batch_ranges(
                sentences_sorted,
                batch_size,
                split_by_length=(
                    output_value == "sentence_embedding"
                    and not self.model_family.model_ability
                ),
            )
            for start_index, end_index in tqdm(
                batch_ranges,
                desc="Batches",
                disable=not show_progress_bar,
            ):
                sentences_batch = sentences_sorted[start_index:end_index]
                features = model.tokenize(sentences_batch)
                features = batch_to_device(features, device)
                features.update(extra_features)
                # Retain counts from this encoding pass, before padding and
                # length sorting can obscure which request owns each token.
                if (
                    "clip" in self.model_family.model_name.lower()
                    or "jina-embeddings-v4" in self.model_family.model_name.lower()
                ):
                    # support input_ids and text_input_ids
                    for key in ["input_ids", "text_input_ids"]:
                        if key in features and hasattr(features[key], "numel"):
                            all_token_nums += features[key].numel()
                    if "pixel_values" in features and hasattr(
                        features["pixel_values"], "numel"
                    ):
                        all_token_nums += features["pixel_values"].numel()
                    token_counts.extend([-1] * len(sentences_batch))
                else:
                    all_token_nums += features["attention_mask"].sum().item()
                    token_counts.extend(features["attention_mask"].sum(1).tolist())

                with torch.no_grad():
                    out_features = model.forward(features, **kwargs)

                    from sentence_transformers.util import truncate_embeddings

                    out_features["sentence_embedding"] = truncate_embeddings(
                        out_features["sentence_embedding"], truncate_dim
                    )

                    if output_value == "token_embeddings":
                        embeddings = []
                        for token_emb, attention in zip(
                            out_features[output_value], out_features["attention_mask"]
                        ):
                            last_mask_id = len(attention) - 1
                            while (
                                last_mask_id > 0 and attention[last_mask_id].item() == 0
                            ):
                                last_mask_id -= 1

                            embeddings.append(token_emb[0 : last_mask_id + 1])
                    elif output_value is None:  # Return all outputs
                        embeddings = []
                        for sent_idx in range(len(out_features["sentence_embedding"])):
                            row = {
                                name: out_features[name][sent_idx]
                                for name in out_features
                            }
                            embeddings.append(row)
                    else:  # Sentence embeddings
                        embeddings = out_features[output_value]
                        embeddings = embeddings.detach()
                        if normalize_embeddings:
                            embeddings = torch.nn.functional.normalize(
                                embeddings, p=2, dim=1
                            )

                        # fixes for #522 and #487 to avoid oom problems on gpu with large datasets
                        if convert_to_numpy:
                            embeddings = embeddings.cpu()

                    all_embeddings.extend(embeddings)

            all_embeddings = [
                all_embeddings[idx] for idx in np.argsort(length_sorted_idx)
            ]
            token_counts = [token_counts[idx] for idx in np.argsort(length_sorted_idx)]

            if convert_to_tensor:
                if len(all_embeddings):
                    all_embeddings = torch.stack(all_embeddings)
                else:
                    all_embeddings = torch.Tensor()
            elif convert_to_numpy:
                all_embeddings = np.asarray([emb.numpy() for emb in all_embeddings])

            if input_was_string:
                all_embeddings = all_embeddings[0]

            return all_embeddings, all_token_nums, token_counts

        # seems already support prompt in embedding model
        if (
            "gte" in self.model_family.model_name.lower()
            and "qwen2" in self.model_family.model_name.lower()
        ):
            # Default to the query prompt, but let a request choose its own
            # (the model card encodes documents with no prompt). A null
            # `prompt` counts as unset.
            if kwargs.get("prompt") is None:
                kwargs.setdefault("prompt_name", "query")
            all_embeddings, all_token_nums, token_counts = encode(
                self._model,
                sentences,
                convert_to_numpy=False,
                **kwargs,
            )
        elif (
            "clip" in self.model_family.model_name.lower()
            or "jina-embeddings-v4" in self.model_family.model_name.lower()
        ):
            import base64
            import re
            from io import BytesIO

            from PIL import Image

            def base64_to_image(base64_str: str) -> Image.Image:
                # base64_data = re.sub("^data:image/.+;base64,", "", base64_str)
                base64_data = base64_str.split(",", 1)[1]
                byte_data = base64.b64decode(base64_data)
                image_data = BytesIO(byte_data)
                img = Image.open(image_data)
                return img

            objs: list[str] = []
            if isinstance(sentences, str):
                objs.append(sentences)
            else:
                for item in sentences:
                    if isinstance(item, dict):
                        if item.get("text") is not None:
                            objs.append(item["text"])
                        elif item.get("image") is not None:
                            if re.match(r"^data:image/.+;base64,", item["image"]):
                                image = base64_to_image(item["image"])
                                objs.append(image)
                            else:
                                objs.append(item["image"])
                        else:
                            raise ValueError("Please check the input data.")
                    elif isinstance(item, str):
                        objs.append(item)
                    else:
                        raise ValueError("Please check the input data.")

            encode_kwargs = _build_encode_kwargs(kwargs, jina_prompt_name)
            all_embeddings, all_token_nums, token_counts = encode(
                self._model,
                objs,
                **encode_kwargs,
            )
        elif is_openembed_model(self.model_family.model_name):
            self._validate_openembed_dimensions(kwargs.get("dimensions"))
            batch_size = kwargs.get("batch_size", 32)
            if (
                not isinstance(batch_size, int)
                or isinstance(batch_size, bool)
                or batch_size <= 0
            ):
                raise InvalidModelRequestError(
                    "The `batch_size` argument must be a positive integer."
                )
            if isinstance(sentences, (str, dict)):
                sentences = [sentences]
            openembed_inputs = [
                _openembed_sentence_input(sample, kwargs.get("prompt"))
                for sample in sentences
            ]
            assert self._model is not None
            with torch.inference_mode():
                # The published modules perform last-token pooling. Re-normalize
                # in FP32 to avoid returning BF16-rounded vector norms.
                vectors = self._model.encode(
                    openembed_inputs,
                    batch_size=batch_size,
                    convert_to_tensor=True,
                )
                all_embeddings = torch.nn.functional.normalize(
                    vectors.float(), dim=-1
                ).cpu()
            # Sentence Transformers encode does not return token counts.
            all_token_nums = -1 if openembed_inputs else 0
            token_counts = [-1] * len(openembed_inputs)
        elif self.model_family.model_name.startswith("Qwen3-VL-Embedding"):
            if isinstance(sentences, (str, dict)):
                sentences = [sentences]
            all_embeddings = self._encode_qwen3_vl(sentences, **kwargs)
            all_token_nums = -1 if sentences else 0
            token_counts = [-1] * len(sentences)
        elif is_ovis_vl_model(self.model_family.model_name):
            encode_kwargs = dict(kwargs)
            encode_kwargs.pop("convert_to_numpy", None)
            encode_kwargs.pop("return_sparse", None)
            encode_kwargs.pop("normalize_embedding", None)
            validate_ovis_dimensions(
                encode_kwargs.pop("dimensions", None),
                self._native_embedding_dimensions,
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
        elif is_wemm_model(self.model_family.model_name):
            # WeMM relies on Sentence Transformers 5.7's modality-aware
            # ``encode`` path. The local text-only helper above bypasses its
            # role/content conversion and vision preprocessing.
            input_was_single = isinstance(sentences, (str, dict))
            wemm_inputs = normalize_wemm_inputs(sentences)
            ensure_wemm_video_reader()

            wemm_kwargs = dict(kwargs)
            wemm_kwargs.pop("convert_to_numpy", None)
            wemm_kwargs.pop("return_sparse", None)
            if "normalize_embedding" in wemm_kwargs:
                wemm_kwargs["normalize_embeddings"] = wemm_kwargs.pop(
                    "normalize_embedding"
                )
            dimensions = wemm_kwargs.pop("dimensions", None)
            if dimensions is not None:
                wemm_kwargs["truncate_dim"] = dimensions
            wemm_kwargs.setdefault("batch_size", 1)

            assert self._model is not None
            with torch.inference_mode():
                wemm_out = self._model.encode(
                    wemm_inputs,
                    convert_to_numpy=True,
                    **wemm_kwargs,
                )
            if input_was_single:
                if hasattr(wemm_out, "ndim") and getattr(wemm_out, "ndim", 0) > 1:
                    all_embeddings = [wemm_out[0]]
                else:
                    all_embeddings = [wemm_out]
                sentences = [sentences]  # type: ignore[list-item]
            elif hasattr(wemm_out, "ndim") and getattr(wemm_out, "ndim", 0) == 1:
                all_embeddings = [wemm_out]
            else:
                all_embeddings = list(wemm_out)
            all_token_nums = len(wemm_inputs)
            token_counts = [1] * len(wemm_inputs)
        elif "jina-embeddings-v5-omni" in self.model_family.model_name.lower():
            # jina-embeddings-v5-omni accepts text, image, video and audio.
            # Per the model card, the SentenceTransformer wrapper auto-detects
            # the modality of each sentence: URLs / file paths / PIL.Image /
            # bytes / np.ndarray / torch.Tensor are routed to the matching
            # tower. We additionally accept dict inputs of the form
            # ``{"text": ...}`` / ``{"image": url_or_b64}`` /
            # ``{"video": url_or_path}`` / ``{"audio": url_or_path}`` so the
            # OpenAI-compatible HTTP API can express multimodal payloads.
            #
            # NOTE: we cannot reuse the local ``encode`` helper because it
            # calls ``model.tokenize`` -> ``model.forward`` and assumes text
            # input. Multimodal routing only happens inside
            # ``SentenceTransformer.encode``.
            import base64
            import re
            from io import BytesIO

            from PIL import Image

            def _b64_to_image(b64: str) -> Image.Image:
                payload = b64.split(",", 1)[1] if "," in b64 else b64
                return Image.open(BytesIO(base64.b64decode(payload)))

            def _coerce_omni_item(item: Any) -> Any:
                if isinstance(item, dict):
                    if item.get("text") is not None:
                        return item["text"]
                    img = item.get("image")
                    if img is not None:
                        if isinstance(img, str) and re.match(
                            r"^data:image/.+;base64,", img
                        ):
                            return _b64_to_image(img)
                        return img
                    video = item.get("video")
                    if video is not None:
                        return video
                    audio = item.get("audio")
                    if audio is not None:
                        return audio
                    raise ValueError(
                        "jina-embeddings-v5-omni input dict must contain one "
                        "of: text, image, video, audio."
                    )
                return item

            # Treat str and dict as single-item inputs; only true sequences
            # should be iterated. ``isinstance(sentences, dict)`` is critical:
            # without it, iterating a dict yields its keys (e.g. "image"),
            # which silently embeds the key name instead of the payload.
            if isinstance(sentences, (str, dict)):
                objs = [_coerce_omni_item(cast(Any, sentences))]
                input_was_single = True
            else:
                objs = [_coerce_omni_item(it) for it in cast(List[Any], sentences)]
                input_was_single = False

            omni_kwargs = dict(kwargs)
            omni_kwargs.pop("convert_to_numpy", None)
            # OpenAI's embedding API uses ``dimensions`` to request Matryoshka
            # truncation; v5-omni's encode() expects ``truncate_dim``.
            if "dimensions" in omni_kwargs and "truncate_dim" not in omni_kwargs:
                omni_kwargs["truncate_dim"] = omni_kwargs.pop("dimensions")
            else:
                omni_kwargs.pop("dimensions", None)
            if jina_prompt_name is not None:
                omni_kwargs["prompt_name"] = jina_prompt_name

            assert self._model is not None
            with torch.no_grad():
                omni_out = self._model.encode(
                    objs,
                    convert_to_numpy=True,
                    **omni_kwargs,
                )

            # ``encode`` on a single-item list returns either a 2-D ndarray of
            # shape (1, dim) or a 1-D ndarray of shape (dim,). The downstream
            # code below iterates ``all_embeddings`` and calls ``.tolist()`` on
            # each item, expecting a flat 1-D vector per input. Normalise both
            # shapes accordingly so the response stays ``[float, ...]`` rather
            # than the accidentally-nested ``[[float, ...]]``.
            if input_was_single:
                if hasattr(omni_out, "ndim") and getattr(omni_out, "ndim", 0) > 1:
                    all_embeddings = [omni_out[0]]
                else:
                    all_embeddings = [omni_out]
            elif hasattr(omni_out, "ndim") and getattr(omni_out, "ndim", 0) == 1:
                all_embeddings = [omni_out]
            else:
                all_embeddings = list(omni_out)
            # The shared tail below re-wraps ``all_embeddings`` when
            # ``sentences`` is a ``str``. We have already normalised the omni
            # output into ``[ndarray]``; promote ``sentences`` to a list so the
            # tail does not double-wrap it into ``[[ndarray]]`` and break the
            # subsequent ``data.tolist()`` call.
            if isinstance(sentences, (str, dict)):
                sentences = [sentences]
            # token accounting for multimodal inputs is not meaningful; report
            # the input item count so usage stays non-zero.
            all_token_nums = len(objs)
            token_counts = [1] * len(objs)
        else:
            encode_kwargs = _build_encode_kwargs(kwargs, jina_prompt_name)
            all_embeddings, all_token_nums, token_counts = encode(
                self._model,
                sentences,
                **encode_kwargs,
            )
        if isinstance(sentences, str):
            all_embeddings = [all_embeddings]
        embedding_list = []
        for index, data in enumerate(all_embeddings):
            embedding_list.append(
                EmbeddingData(index=index, object="embedding", embedding=data.tolist())
            )
        usage = EmbeddingUsage(
            prompt_tokens=all_token_nums, total_tokens=all_token_nums
        )
        result = Embedding(
            object="list",
            model=model_uid,
            model_replica=self._model_uid,
            data=embedding_list,
            usage=usage,
        )

        # clean cache if possible
        self._clean_cache_if_needed(all_token_nums)

        return self._with_token_counts(result, token_counts)

    def _encode_ovis_vl(
        self, sentences: EmbeddingInput, **kwargs: Any
    ) -> Tuple[Any, int]:
        model_name = self.model_family.model_name
        assert self._model is not None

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
                outputs = self._model.encode(inputs, convert_to_numpy=True, **kwargs)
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

    def _encode_qwen3_vl(self, samples: List[Any], **kwargs: Any) -> List[Any]:
        assert self._model is not None
        model_name = self.model_family.model_name
        batches: Dict[
            Tuple[Optional[str], Optional[float], Optional[int], bool],
            List[Tuple[int, List[Dict[str, Any]]]],
        ] = {}
        batch_size = kwargs.get("batch_size", 1)
        if type(batch_size) is not int or batch_size <= 0:
            raise InvalidModelRequestError(
                "The `batch_size` argument must be a positive integer."
            )

        try:
            with media_workspace() as workspace:
                for index, sample in enumerate(samples):
                    messages = self._qwen3_vl_messages(sample)
                    materialize_messages_media(messages, workspace)
                    video_paths = []
                    has_frame_list = False
                    for message in messages:
                        if not isinstance(message["content"], list):
                            continue
                        for item in message["content"]:
                            if item["type"] == "video":
                                video = item["video"]
                                if isinstance(video, str) and video.startswith("data:"):
                                    with tempfile.NamedTemporaryFile(
                                        dir=workspace, suffix=".mp4", delete=False
                                    ) as video_file:
                                        video_file.write(decode_data_uri(video))
                                    video = video_file.name
                                if isinstance(video, str):
                                    video = local_path(video)
                                    video_paths.append(video)
                                elif isinstance(video, list):
                                    has_frame_list = True
                                    frame_cap = self._kwargs.get("max_frames") or 64
                                    limit = min(
                                        self._kwargs.get("num_frames") or frame_cap,
                                        frame_cap,
                                    )
                                    if len(video) > limit:
                                        indices = np.linspace(
                                            0, len(video) - 1, limit, dtype=int
                                        )
                                        video = [video[i] for i in indices]
                                    video = self._prepare_qwen3_vl_frame_list(video)
                                item["video"] = video
                    options = sample if isinstance(sample, dict) else {}
                    instruction = options.get("instruction")
                    if instruction is not None and not isinstance(instruction, str):
                        raise ValueError("`instruction` must be a string.")
                    if instruction:
                        instruction = instruction.strip()
                        if instruction and not unicodedata.category(
                            instruction[-1]
                        ).startswith("P"):
                            instruction += "."
                    prompt = instruction or kwargs.get("prompt")
                    if prompt is None and kwargs.get("prompt_name") is None:
                        prompt = self._kwargs.get("default_instruction")

                    fps = options.get("fps") if video_paths else None
                    max_frames = options.get("max_frames") if video_paths else None
                    num_frames = None
                    if max_frames is not None:
                        if len(video_paths) != 1:
                            raise ValueError(
                                "`max_frames` applies to one video per input."
                            )
                        num_frames = self._qwen3_vl_video_frames(
                            video_paths[0],
                            fps or self._kwargs.get("fps", 1),
                            max_frames,
                        )
                        fps = None  # Transformers takes either fps or num_frames.
                    if has_frame_list and video_paths:
                        raise ValueError(
                            "Use video files or frame lists within one input."
                        )
                    batches.setdefault(
                        (prompt, fps, num_frames, has_frame_list), []
                    ).append((index, messages))

                # Per-item instructions and legacy video sampling options must
                # not leak into other samples in a merged Xinference batch.
                embeddings: List[Any] = [None] * len(samples)
                for (prompt, fps, num_frames, has_frame_list), batch in batches.items():
                    video_options: Dict[str, Any] = {}
                    if has_frame_list:
                        video_options.update(do_sample_frames=False, do_resize=False)
                    if fps is not None:
                        video_options["fps"] = fps
                    if num_frames is not None:
                        # Override the processor's default fps as well.
                        video_options.update(fps=None, num_frames=num_frames)
                    vectors = self._model.encode(
                        [messages for _, messages in batch],
                        prompt=prompt,
                        prompt_name=(
                            kwargs.get("prompt_name") if prompt is None else None
                        ),
                        batch_size=batch_size,
                        truncate_dim=kwargs.get("dimensions"),
                        normalize_embeddings=kwargs.get(
                            "normalize_embedding",
                            kwargs.get("normalize_embeddings", True),
                        ),
                        convert_to_tensor=True,
                        processing_kwargs=(
                            {"video": video_options} if video_options else None
                        ),
                    )
                    for (index, _), vector in zip(batch, vectors):
                        embeddings[index] = vector
                return embeddings
        except (HTTPError, OSError, TemplateError, TypeError, ValueError) as exc:
            raise InvalidModelRequestError(
                f"{model_name} could not process the input: {exc}"
            ) from exc

    def _prepare_qwen3_vl_frame_list(self, frames: List[str]) -> List["Image"]:
        from transformers.image_utils import load_image
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

        if not frames:
            raise ValueError(
                "Qwen3-VL video frame lists must contain at least one frame."
            )

        assert self._model is not None
        processor = self._model[0].processor.video_processor
        temporal_patch_size = processor.temporal_patch_size
        padding = -len(frames) % temporal_patch_size
        frame_count = len(frames) + padding

        total_pixels = self._kwargs.get("total_pixels")
        if total_pixels is None:
            total_pixels = _QWEN3_VL_DEFAULT_TOTAL_PIXELS
        # The legacy budget counts one frame per temporal patch. The native resize
        # uses the pixel area of all padded frames.
        max_pixels = min(
            total_pixels * temporal_patch_size, _QWEN3_VL_MAX_FRAME_PIXELS * frame_count
        )
        min_pixels = min(processor.size["shortest_edge"], max_pixels)
        factor = processor.patch_size * processor.merge_size

        # Choose one size from the first sampled frame so ST can stack the clip.
        target_size = None
        resized_frames = []
        for frame in frames:
            image = load_image(local_path(frame))
            if target_size is None:
                height, width = smart_resize(
                    num_frames=frame_count,
                    height=image.height,
                    width=image.width,
                    factor=factor,
                    temporal_factor=temporal_patch_size,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                )
                target_size = (width, height)
            if image.size != target_size:
                image = image.resize(target_size, resample=processor.resample)
            resized_frames.append(image)
        return resized_frames + [resized_frames[-1]] * padding

    def _qwen3_vl_messages(self, sample: Any) -> List[Dict[str, Any]]:
        if isinstance(sample, str) and not sample:
            sample = "NULL"
        if isinstance(sample, dict) and not (
            {"messages", "role", "content", "image_url", "video_url"}.intersection(
                sample
            )
        ):
            # Keep the legacy media order, and keep a list of frames as one video.
            content = [
                {"type": key, key: sample[key]}
                for key in ("video", "image", "text")
                if sample.get(key)
            ]
            sample = {
                "role": "user",
                "content": content or [{"type": "text", "text": "NULL"}],
            }
        return normalize_embedding_messages(
            sample, model_name=self.model_family.model_name
        )

    @staticmethod
    def _qwen3_vl_video_frames(path: str, fps: float, max_frames: int) -> int:
        if type(max_frames) is not int or max_frames < 1:
            raise ValueError("`max_frames` must be a positive integer.")
        import av

        with av.open(path) as container:
            if not container.streams.video:
                raise ValueError("The input file does not contain a video stream.")
            stream = container.streams.video[0]
            duration = (
                float(stream.duration * stream.time_base)
                if stream.duration and stream.time_base
                else (container.duration or 0) / av.time_base
            )
            return (
                min(max_frames, max(1, round(duration * fps)))
                if duration
                else max_frames
            )

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        return True

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        if model_family.model_name.startswith("Nemotron-3.5-Embed-"):
            return False, "Nemotron 3.5 Embed requires its modality-aware adapter"
        if model_family.model_name == "embeddinggemma-2":
            return False, "EmbeddingGemma 2 requires its modality-aware adapter"
        if is_openembed_model(model_family.model_name):
            if model_spec.model_format != "pytorch":
                return False, "OpenEmbed supports pytorch format only"
            if not virtual_env_allows_missing_engine():
                error = _openembed_version_error()
                if error is not None:
                    return False, error
            return True
        if model_family.model_name == "Ovis-Omni-Embedding-3B":
            return False, "Ovis-Omni-Embedding requires its Thinker adapter"
        if is_ovis_vl_model(model_family.model_name):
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
        if is_wemm_model(model_family.model_name):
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

        from ....constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        if model_family.model_name.startswith("Qwen3-VL-Embedding"):
            if model_spec.model_format != "pytorch":
                return False, "Qwen3-VL embedding supports pytorch format only"
            if not virtual_env_allows_missing_engine():
                if error := _qwen3_vl_version_error():
                    return False, error
            return True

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
