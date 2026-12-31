import asyncio
import gc
import inspect
import logging
import math
import os
import uuid
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union

from xoscar import extensible

from ....core.exceptions import InvalidModelRequestError
from ....core.replica_load import EngineLoad
from ....device_utils import empty_cache, is_vacc_available
from ....types import Document, DocumentObj, Meta, Rerank, RerankTokens
from ....utils import dependency_import_guard, make_hashable
from ...batch import BatchMixin, BatchRequestError
from ...utils import check_dependency_available
from ...vllm_load import VLLMPoolingLoad
from ..core import RerankModel, RerankModelFamilyV2, RerankSpecV1
from ..instinct import (
    INSTINCT_BATCH_SIZE,
    INSTINCT_MODELS,
    check_instinct_dependency,
    instinct_label_ids,
    instinct_prompts,
    require_instinct_version,
    validate_instinct_request,
)
from ..nemotron import (
    NEMOTRON_RERANK_MODELS,
    check_nemotron_dependencies,
    nemotron_content,
    nemotron_messages,
    validate_nemotron_dependencies,
    validate_nemotron_rerank_options,
)
from ..utils import (
    DEFAULT_RERANK_INSTRUCTION,
    YUANBAO_V15_DOCUMENT_TEMPLATE,
    YUANBAO_V15_QUERY_TEMPLATE,
    YUANBAO_V15_SUFFIX,
    is_yuanbao_reranker,
    is_yuanbao_v15_reranker,
)

QWEN3_RERANK_TEMPLATE = int(os.getenv("XINFERENCE_QWEN3_RERANK_TEMPLATE", "1"))
QWEN3_VL_RERANK_TEMPLATE_PATH = os.path.join(
    os.path.dirname(__file__), "qwen3_vl_reranker.jinja"
)
logger = logging.getLogger(__name__)
SUPPORTED_MODELS_PREFIXES = ["bge", "gte", "text2vec", "m3e", "Qwen3", "Yuanbao"]


def _reject_max_chunks_per_doc(max_chunks_per_doc: Optional[int]) -> None:
    # vLLM scores whole documents and never chunks them.
    if max_chunks_per_doc is not None:
        raise InvalidModelRequestError(
            "rerank hasn't support `max_chunks_per_doc` parameter."
        )


@dataclass(frozen=True)
class _PreparedNemotronPrompt:
    original: Any
    prompt: dict[str, Any]


@dataclass(frozen=True)
class _PreparedInstinctPrompt:
    original: str
    token_ids: list[int]


class VLLMRerankModel(RerankModel, BatchMixin):
    replica_autoscaling = "native"
    _pooling_load: Optional[VLLMPoolingLoad] = None

    # The backend can be either a synchronous LLM or an asynchronous engine.
    _model: Any

    def __init__(self, *args, **kwargs) -> None:
        RerankModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.rerank, **kwargs)  # type: ignore
        self._native_pooling = False

    def load(self):
        model_name = self.model_family.model_name
        is_nemotron = model_name in NEMOTRON_RERANK_MODELS
        if is_nemotron:
            validate_nemotron_dependencies("vllm", model_name)
        with dependency_import_guard("vllm"):
            if is_vacc_available():
                import vllm_vacc  # noqa: F401
            from packaging.version import Version
            from vllm import LLM
            from vllm import __version__ as vllm_version

        engine_version = Version(vllm_version)
        on_vacc = is_vacc_available()
        load = self._pooling_load
        if load is not None:
            if engine_version < Version("0.12.0") or on_vacc:
                raise ValueError(
                    "Rerank scheduler load reporting requires vLLM V1 "
                    "(vLLM >= 0.12, excluding VACC)"
                )
            self._kwargs["disable_log_stats"] = False
        self._kwargs.pop("batch_size", None)
        self._kwargs.pop("batch_interval", None)

        is_instinct = model_name in INSTINCT_MODELS
        if is_instinct:
            require_instinct_version("vllm", vllm_version)
            self._kwargs["runner"] = "generate"
            self._kwargs["logprobs_mode"] = "raw_logprobs"
            self._kwargs.setdefault("dtype", "bfloat16")
            self._kwargs.setdefault("max_model_len", self.model_family.max_tokens)
            self._kwargs.setdefault("language_model_only", True)
        if is_nemotron:
            self._kwargs["runner"] = "pooling"
            self._kwargs.setdefault("dtype", "bfloat16")
            self._kwargs.setdefault("max_model_len", self.model_family.max_tokens)
            self._kwargs.setdefault("limit_mm_per_prompt", {"image": 1})
            pooler_config = dict(self._kwargs.get("pooler_config") or {})
            pooler_config.update(seq_pooling_type="MEAN", use_activation=False)
            self._kwargs["pooler_config"] = pooler_config
        is_qwen3_vl_reranker = model_name.startswith("Qwen3-VL-Reranker")
        if model_name in {
            "Qwen3-Reranker-0.6B",
            "Qwen3-Reranker-4B",
            "Qwen3-Reranker-8B",
        } or is_yuanbao_reranker(model_name):
            if "hf_overrides" not in self._kwargs:
                self._kwargs["hf_overrides"] = {
                    "architectures": ["Qwen3ForSequenceClassification"],
                    "classifier_from_token": ["no", "yes"],
                    "is_original_qwen3_reranker": True,
                }
            elif isinstance(self._kwargs["hf_overrides"], dict):
                self._kwargs["hf_overrides"].update(
                    architectures=["Qwen3ForSequenceClassification"],
                    classifier_from_token=["no", "yes"],
                    is_original_qwen3_reranker=True,
                )

        self._qwen3_vl_reranker_template = None
        if is_qwen3_vl_reranker:
            if engine_version < Version("0.14.0"):
                raise ValueError("Qwen3-VL reranker requires vLLM>=0.14.0")
            hf_overrides = self._kwargs.get("hf_overrides", {})
            if not isinstance(hf_overrides, dict):
                raise ValueError("Qwen3-VL reranker hf_overrides must be a dictionary")
            hf_overrides.update(
                architectures=["Qwen3VLForSequenceClassification"],
                classifier_from_token=["no", "yes"],
                is_original_qwen3_reranker=True,
            )
            self._kwargs["hf_overrides"] = hf_overrides
            self._kwargs["runner"] = "pooling"
            with open(QWEN3_VL_RERANK_TEMPLATE_PATH, encoding="utf-8") as template:
                self._qwen3_vl_reranker_template = template.read()
        if (
            engine_version >= Version("0.19.0")
            and not on_vacc
            and not is_qwen3_vl_reranker
            and not is_nemotron
            and not is_instinct
        ):
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

            engine_args = AsyncEngineArgs(model=self._model_path, **self._kwargs)
            model_config = engine_args.create_model_config()
            if (
                model_config.score_type == "cross-encoder"
                and not model_config.is_multimodal_model
            ):
                if load is None:
                    self._model = AsyncLLM.from_engine_args(engine_args)
                else:
                    self._model = AsyncLLM.from_engine_args(
                        engine_args, stat_loggers=[load.stat_logger]
                    )
                self._tokenizer = self._model.get_tokenizer()
                self._native_pooling = True
                self.rerank = self._async_rerank
                return
        if engine_version >= Version("0.13.0"):
            self._model = LLM(model=self._model_path, **self._kwargs)
        else:
            self._model = LLM(model=self._model_path, task="score", **self._kwargs)
        self._tokenizer = self._model.get_tokenizer()
        if is_instinct:
            from vllm import SamplingParams

            self._instinct_yes_ids, self._instinct_no_ids = instinct_label_ids(
                self._tokenizer
            )
            self._instinct_params = SamplingParams(
                max_tokens=1,
                temperature=0,
                detokenize=False,
                logprob_token_ids=self._instinct_yes_ids + self._instinct_no_ids,
            )
        if load is not None:
            load.configure_sync(self._model)

    def enable_engine_load_reporting(self) -> None:
        self._pooling_load = VLLMPoolingLoad()

    def get_engine_load(self) -> Optional[EngineLoad]:
        load = self._pooling_load
        return load.get_engine_load(self._model) if load is not None else None

    def _rerank(
        self,
        documents: List[Any],
        query: Union[Any, List[Any]],
        top_n: Optional[int] = None,
        max_chunks_per_doc: Optional[int] = None,
        return_documents: Optional[bool] = None,
        return_len: Optional[bool] = None,
        **kwargs,
    ) -> list[Any]:
        """
        Rerank the documents based on the query using the VLLM model.

        Args:
            documents (List[str]): List of documents to be reranked.
            query (str): The query string to rank the documents against.
            top_n (Optional[int]): The number of top documents to return.
            max_chunks_per_doc (Optional[int]): Maximum chunks per document.
            return_documents (Optional[bool]): Whether to return the documents.
            return_len (Optional[bool]): Whether to return the length of the documents.
            enable_qwen3_rerank_template (passed by kwargs) : Whether to enable qwen3 rerank template. this is per request level, higher priority than global ENV.
        Returns:
            Rerank: The reranked results.
        """
        is_instinct = self.model_family.model_name in INSTINCT_MODELS
        instruction = kwargs.pop("instruction", None) if is_instinct else None
        query_list, documents = self._prepare_pairs(documents, query, **kwargs)
        is_nemotron = self.model_family.model_name in NEMOTRON_RERANK_MODELS
        if is_nemotron:
            validate_nemotron_rerank_options(max_chunks_per_doc)
        elif not is_instinct:
            _reject_max_chunks_per_doc(max_chunks_per_doc)
        if is_instinct and (
            not documents or not isinstance(documents[0], _PreparedInstinctPrompt)
        ):
            documents = self._prepare_instinct_documents(
                documents, query_list, instruction, max_chunks_per_doc
            )
        load = getattr(self, "_pooling_load", None)
        is_multimodal = self.model_family.model_name.startswith("Qwen3-VL-Reranker")
        with (
            load.sync_request(
                len(documents), sequence_limit=1 if is_multimodal else None
            )
            if load is not None
            else nullcontext(False)
        ) as progress:
            if is_nemotron:
                outputs = self._rerank_nemotron(
                    documents, query_list, progress=progress
                )
            elif is_instinct:
                outputs = self._rerank_instinct(documents, progress=progress)
            else:
                outputs = self._score_pairs(
                    query_list, documents, is_multimodal, progress
                )
        self._clean_cache_if_needed()
        return outputs

    def _score_pairs(self, query_list, documents, is_multimodal, progress):
        score_kwargs = {"use_tqdm": progress}
        if is_multimodal:
            query_list, documents = self._qwen3_vl_score_inputs(query_list, documents)
            if len(query_list) != len(documents):
                raise ValueError(
                    "Qwen3-VL reranker query and documents must have equal length"
                )
            score_kwargs["chat_template"] = self._qwen3_vl_reranker_template
            outputs = []
            for query, document in zip(query_list, documents):
                pair_outputs = self._model.score(query, document, **score_kwargs)
                if len(pair_outputs) != 1:
                    raise RuntimeError(
                        "Qwen3-VL reranker with vLLM must return one score per document"
                    )
                outputs.extend(pair_outputs)
        else:
            outputs = self._model.score(query_list, documents, **score_kwargs)
        return outputs

    def _build_nemotron_prompt(self, query: Any, document: Any) -> dict[str, Any]:
        messages = nemotron_messages(query, document)
        image = None
        for block in messages[1]["content"]:
            if block["type"] == "image":
                image = block.pop("image")
        prompt = {
            "prompt": self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        }
        if image is not None:
            prompt["multi_modal_data"] = {"image": image}
        return prompt

    def _prepare_nemotron_batch_documents(
        self, documents: List[Any], query: Any
    ) -> List[_PreparedNemotronPrompt]:
        from vllm.exceptions import VLLMValidationError

        if not documents:
            nemotron_content(query, query=True)
        prepared = []
        for document in documents:
            prompt = self._build_nemotron_prompt(query, document)
            # Use encode()'s renderer and tokenization defaults. Rendering
            # expands image placeholders. Use the separate processor-only
            # cache since these inputs aren't sent to the engine.
            try:
                (rendered,) = self._model.renderer.render_cmpl(
                    [prompt], skip_mm_cache=True
                )
            except VLLMValidationError as exc:
                # The renderer rejects text or token lists over the limit
                # itself, before the token count below is available.
                if getattr(exc, "parameter", None) in ("input_text", "input_tokens"):
                    raise InvalidModelRequestError(str(exc)) from exc
                raise
            token_count = len(rendered["prompt_token_ids"])
            max_model_len = self._model.model_config.max_model_len
            if token_count > max_model_len:
                raise InvalidModelRequestError(
                    f"Nemotron reranker input uses {token_count} tokens, exceeding "
                    f"vLLM max_model_len={max_model_len}; shorten the text or resize the image"
                )
            prepared.append(_PreparedNemotronPrompt(document, prompt))
        return prepared

    def _rerank_nemotron(
        self, documents: List[Any], queries: List[Any], *, progress: Any = False
    ) -> List[Any]:
        from vllm.outputs import ScoringRequestOutput

        if len(queries) != len(documents):
            raise ValueError(
                "Nemotron reranker query and documents must have equal length"
            )
        inputs = [
            (
                document.prompt
                if isinstance(document, _PreparedNemotronPrompt)
                else self._build_nemotron_prompt(query, document)
            )
            for query, document in zip(queries, documents)
        ]
        if not inputs:
            return []
        # score()/rerank() can misrender this checkpoint's image placeholders.
        # Use the model card's raw classification path for every modality.
        outputs = self._model.encode(inputs, pooling_task="classify", use_tqdm=progress)
        if len(outputs) != len(inputs):
            raise RuntimeError("Nemotron reranker must return one score per document")
        return [ScoringRequestOutput.from_base(output) for output in outputs]

    def _prepare_instinct_documents(
        self,
        documents: list[str],
        query: Union[str, list[str]],
        instruction: Optional[str],
        max_chunks_per_doc: Optional[int],
    ) -> list[_PreparedInstinctPrompt]:
        queries = query if isinstance(query, list) else [query]
        validate_instinct_request(queries, documents, instruction, max_chunks_per_doc)
        if not isinstance(query, list):
            queries = queries * len(documents)
        prompts = instinct_prompts(self._tokenizer, queries, documents, instruction)
        max_model_len = self._model.model_config.max_model_len
        output_tokens = self._instinct_params.max_tokens
        prepared = []
        for document, prompt in zip(documents, prompts):
            ids = self._tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) + output_tokens > max_model_len:
                raise InvalidModelRequestError(
                    f"ZooWork Instinct reranker prompt has {len(ids)} input tokens "
                    f"and needs {output_tokens} output token, exceeding vLLM "
                    f"max_model_len={max_model_len}"
                )
            prepared.append(_PreparedInstinctPrompt(document, ids))
        return prepared

    def _rerank_instinct(
        self,
        documents: list[_PreparedInstinctPrompt],
        *,
        progress: Any,
    ) -> list[Any]:
        from vllm.outputs import ScoringOutput, ScoringRequestOutput

        labels = self._instinct_yes_ids + self._instinct_no_ids
        order = sorted(range(len(documents)), key=lambda i: len(documents[i].token_ids))
        outputs: list[Any] = [None] * len(documents)
        for start in range(0, len(order), INSTINCT_BATCH_SIZE):
            chunk = order[start : start + INSTINCT_BATCH_SIZE]
            requests = [{"prompt_token_ids": documents[i].token_ids} for i in chunk]
            results = self._model.generate(
                requests, self._instinct_params, use_tqdm=False
            )
            if len(results) != len(requests):
                raise RuntimeError("vLLM returned an incomplete Instinct rerank batch")
            if progress:
                progress.update(len(requests))
            for i, result in zip(chunk, results):
                sample_logprobs = result.outputs[0].logprobs if result.outputs else None
                row = sample_logprobs[0] if sample_logprobs else None
                if row is None or any(label not in row for label in labels):
                    raise RuntimeError("vLLM omitted a ZooWork Instinct label logprob")
                logprobs = [row[label].logprob for label in labels]
                if not all(map(math.isfinite, logprobs)):
                    raise RuntimeError("vLLM returned a non-finite label logprob")
                maximum = max(logprobs)
                masses = [math.exp(logprob - maximum) for logprob in logprobs]
                score = sum(masses[: len(self._instinct_yes_ids)]) / sum(masses)
                outputs[i] = ScoringRequestOutput(
                    request_id=result.request_id,
                    outputs=ScoringOutput(score),
                    prompt_token_ids=documents[i].token_ids,
                    num_cached_tokens=result.num_cached_tokens or 0,
                    finished=result.finished,
                )
        return outputs

    def _prepare_pairs(
        self, documents: List[Any], query: Union[Any, List[Any]], **kwargs
    ) -> Tuple[List[Any], List[Any]]:
        enable_qwen3_rerank_template = kwargs.pop("enable_qwen3_rerank_template", None)
        is_yuanbao = is_yuanbao_reranker(self.model_family.model_name)
        instruction = kwargs.pop("instruction", None) if is_yuanbao else None
        if kwargs:
            raise RuntimeError("Unexpected keyword arguments: {}".format(kwargs))
        assert self._model is not None

        documents_size = len(documents)
        if isinstance(query, list):
            query_list = query
        else:
            query_list = [query] * documents_size

        if (
            self.model_family.model_name
            in {
                "Qwen3-Reranker-0.6B",
                "Qwen3-Reranker-4B",
                "Qwen3-Reranker-8B",
            }
            or is_yuanbao
        ):
            if enable_qwen3_rerank_template is False and not is_yuanbao:
                pass
            elif (
                is_yuanbao
                or enable_qwen3_rerank_template is True
                or QWEN3_RERANK_TEMPLATE
            ):
                is_yuanbao_v15 = is_yuanbao_v15_reranker(self.model_family.model_name)
                if instruction is None or (is_yuanbao_v15 and not instruction):
                    instruction = DEFAULT_RERANK_INSTRUCTION
                prefix = (
                    "<|im_start|>system\nJudge whether the Document meets the requirements based on"
                    " the Query and the Instruct provided. "
                    'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
                )
                suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                separator = "\n\n" if is_yuanbao else "\n"
                query_template = "{prefix}<Instruct>: {instruction}{separator}<Query>: {query}{separator}"
                document_template = "<Document>: {doc}{suffix}"
                if is_yuanbao_v15:
                    suffix = YUANBAO_V15_SUFFIX
                    query_template = "{prefix}" + YUANBAO_V15_QUERY_TEMPLATE
                    document_template = YUANBAO_V15_DOCUMENT_TEMPLATE + "{suffix}"
                processed_queries = [
                    query_template.format(
                        prefix=prefix,
                        instruction=instruction,
                        query=query,
                        separator=separator,
                    )
                    for query in query_list
                ]
                processed_documents = [
                    document_template.format(doc=doc, suffix=suffix)
                    for doc in documents
                ]
                query_list = processed_queries
                documents = processed_documents
                if is_yuanbao and len(query_list) in (1, len(documents)):
                    if len(query_list) == 1:
                        query_list = query_list * len(documents)
                    pairs = [
                        self._truncate_yuanbao_pair(q, d, suffix)
                        for q, d in zip(query_list, documents)
                    ]
                    query_list = [q for q, _ in pairs]
                    documents = [d for _, d in pairs]
        return query_list, documents

    def _truncate_yuanbao_pair(
        self, query: str, document: str, suffix: str
    ) -> Tuple[str, str]:
        max_length = self.model_family.max_tokens or 8192
        config = getattr(self._model, "model_config", None)
        engine_limit = getattr(config, "max_model_len", None)
        if isinstance(engine_limit, int):
            max_length = min(max_length, engine_limit)
        body_limit = max_length - len(
            self._tokenizer.encode(suffix, add_special_tokens=False)
        )
        if body_limit <= 0:
            raise ValueError(
                "Yuanbao-Reranker token limit must leave room for the scoring suffix"
            )

        body = query + document[: -len(suffix)]
        tokens = self._tokenizer.encode(body, add_special_tokens=False)
        if len(tokens) <= body_limit:
            return query, document
        if getattr(self._tokenizer, "is_fast", False):
            offsets = self._tokenizer(
                body, add_special_tokens=False, return_offsets_mapping=True
            )["offset_mapping"]
            body = body[: offsets[body_limit - 1][1]]
        else:
            body = self._tokenizer.decode(
                tokens[:body_limit], skip_special_tokens=False
            )
        # Re-tokenizing a truncated string can change a BPE boundary. Check the
        # complete prompt so vLLM never has to truncate away the scoring suffix.
        while (
            len(self._tokenizer.encode(body + suffix, add_special_tokens=False))
            > max_length
        ):
            body = body[:-1]
        return body, suffix

    def _prepare_native_inputs(
        self, documents: List[Any], query: Any, **kwargs
    ) -> List[Tuple[Any, Any]]:
        from packaging.version import Version
        from vllm import PoolingParams
        from vllm import __version__ as vllm_version

        queries, documents = self._prepare_pairs(documents, query, **kwargs)
        config = self._model.model_config
        if getattr(config.hf_config, "num_labels", 0) != 1:
            raise ValueError("Score API is only enabled for num_labels == 1.")
        if Version(vllm_version) >= Version("0.20.0"):
            try:
                from vllm.renderers.chat_utils import ChatTemplateConfig
            except ImportError:
                from vllm.entrypoints.chat_utils import ChatTemplateConfig
            from vllm.entrypoints.pooling.scoring.io_processor import (
                CrossEncoderIOProcessor,
            )
            from vllm.entrypoints.pooling.scoring.utils import compress_token_type_ids

            processor = CrossEncoderIOProcessor(
                self._model.vllm_config,
                self._model.renderer,
                ChatTemplateConfig(),
            )
            scoring_data = processor.valid_inputs(queries, documents)
            queries, documents = scoring_data.data_1, scoring_data.data_2
        else:
            from vllm.entrypoints.pooling.score.utils import (
                compress_token_type_ids,
                get_score_prompt,
                validate_score_input,
            )

            processor = None
            queries, documents = validate_score_input(
                queries,
                documents,
                is_multimodal_model=config.is_multimodal_model,
                architecture=config.architecture,
            )
        tok_kwargs = self._model.renderer.default_cmpl_tok_params.get_encode_kwargs()
        inputs = []
        for query, document in zip(queries, documents):
            if processor is not None:
                _, prompt = processor.get_score_prompt(
                    data_1=query, data_2=document, encode_kwargs=tok_kwargs
                )
            else:
                _, prompt = get_score_prompt(
                    model_config=config,
                    tokenizer=self._tokenizer,
                    tokenization_kwargs=tok_kwargs,
                    data_1=query,
                    data_2=document,
                )
            params = PoolingParams(task="classify")
            if token_type_ids := prompt.pop("token_type_ids", None):
                params.extra_kwargs = {
                    "compressed_token_type_ids": compress_token_type_ids(token_type_ids)
                }
            inputs.append((prompt, params))
        return inputs

    async def _async_rerank(
        self,
        documents: List[Any],
        query: Any,
        top_n: Optional[int] = None,
        max_chunks_per_doc: Optional[int] = None,
        return_documents: Optional[bool] = None,
        return_len: Optional[bool] = None,
        **kwargs,
    ) -> Rerank:
        from vllm.outputs import ScoringRequestOutput

        _reject_max_chunks_per_doc(max_chunks_per_doc)
        documents, query = self._unwrap_text_inputs(documents, query)
        inputs = await asyncio.to_thread(
            self._prepare_native_inputs, documents, query, **kwargs
        )
        request_id = uuid.uuid4().hex

        async def score(index: int, prompt: Any, params: Any):
            output = None
            async for output in self._model.encode(
                prompt, params, f"{request_id}-{index}"
            ):
                pass
            if output is None:
                raise RuntimeError("vLLM returned no scoring output")
            return ScoringRequestOutput.from_base(output)

        load = getattr(self, "_pooling_load", None)
        with load.native_request() if load is not None else nullcontext():
            tasks = [
                asyncio.create_task(score(i, prompt, params))
                for i, (prompt, params) in enumerate(inputs)
            ]
            try:
                outputs = await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        return self._format_rerank_outputs(
            documents, outputs, top_n, return_documents, return_len
        )

    def _qwen3_vl_score_inputs(self, query_list, documents):
        query_list = [self._to_score_multimodal_param(query) for query in query_list]
        documents = [
            self._to_score_multimodal_param(document) for document in documents
        ]
        for query, document in zip(query_list, documents):
            if self._is_vllm_media(query) and self._is_vllm_media(document):
                raise InvalidModelRequestError(
                    "Qwen3-VL reranker with vLLM does not support media in both query and document"
                )
        return query_list, documents

    @staticmethod
    def _to_score_multimodal_param(value: Any) -> Any:
        """Translate Xinference multimodal rerank inputs for vLLM score."""
        if isinstance(value, str):
            return value
        if not isinstance(value, dict):
            raise InvalidModelRequestError(
                "Qwen3-VL reranker inputs must be strings or multimodal dictionaries"
            )
        if "content" in value:
            content = value["content"]
            if not isinstance(content, list):
                raise InvalidModelRequestError(
                    "Qwen3-VL reranker content must be a list"
                )
        else:
            content = []
            if "text" in value:
                content.append({"type": "text", "text": value["text"]})
            for input_key, content_type, content_key in (
                ("image", "image_url", "image_url"),
                ("image_url", "image_url", "image_url"),
                ("video", "video_url", "video_url"),
                ("video_url", "video_url", "video_url"),
            ):
                if input_key not in value:
                    continue
                media = value[input_key]
                content.append(
                    {
                        "type": content_type,
                        content_key: (
                            media if isinstance(media, dict) else {"url": media}
                        ),
                    }
                )
        if len(content) != 1:
            raise InvalidModelRequestError(
                "Qwen3-VL reranker with vLLM supports one content item per input"
            )
        item = content[0]
        item_type = item.get("type") if isinstance(item, dict) else None
        if not isinstance(item_type, str) or item_type not in {
            "text",
            "image_url",
            "video_url",
        }:
            raise InvalidModelRequestError(
                "Qwen3-VL reranker content type is not supported by vLLM"
            )
        content_value: Any = item.get(item_type)
        if item_type != "text":
            if isinstance(content_value, str):
                # vLLM reads media from {"url": ...}; copy so the caller's
                # input (returned with return_documents) stays unchanged.
                item = {**item, item_type: {"url": content_value}}
                content_value = item[item_type]
            if isinstance(content_value, dict):
                content_value = content_value.get("url")
        if not isinstance(content_value, str):
            raise InvalidModelRequestError(
                f"Qwen3-VL reranker {item_type} input must be a string"
            )
        return {"content": [item]}

    @staticmethod
    def _is_vllm_media(value: Any) -> bool:
        return isinstance(value, dict) and value["content"][0]["type"] != "text"

    @extensible
    def rerank(
        self,
        documents: List[Any],
        query: Any,
        top_n: Optional[int] = None,
        max_chunks_per_doc: Optional[int] = None,
        return_documents: Optional[bool] = None,
        return_len: Optional[bool] = None,
        **kwargs,
    ) -> Rerank:
        """
        Rerank the documents based on the query using the VLLM model.

        Args:
            documents (List[str]): List of documents to be reranked.
            query (str): The query string to rank the documents against.
            top_n (Optional[int]): The number of top documents to return.
            max_chunks_per_doc (Optional[int]): Maximum chunks per document.
            return_documents (Optional[bool]): Whether to return the documents.
            return_len (Optional[bool]): Whether to return the length of the documents.

        Returns:
            Rerank: The reranked results.
        """
        documents, query = self._unwrap_text_inputs(documents, query)
        documents_size = len(documents)
        query_list = [query] * documents_size
        outputs = self._rerank(
            documents,
            query_list,
            top_n,
            max_chunks_per_doc,
            return_documents,
            return_len,
            **kwargs,
        )
        return self._format_rerank_outputs(
            documents, outputs, top_n, return_documents, return_len
        )

    @staticmethod
    def _format_rerank_outputs(
        documents: List[Any],
        outputs: List[Any],
        top_n: Optional[int],
        return_documents: Optional[bool],
        return_len: Optional[bool],
    ) -> Rerank:
        documents_size = len(documents)
        scores = map(lambda scoreoutput: scoreoutput.outputs.score, outputs)
        documents = list(map(lambda doc: Document(text=doc), documents))
        document_parts = list(zip(range(documents_size), scores, documents))
        document_parts.sort(key=lambda x: (math.isnan(score := float(x[1])), -score))
        if top_n is not None:
            document_parts = document_parts[:top_n]
        reranked_docs = list(
            map(
                lambda doc: DocumentObj(
                    index=doc[0],
                    relevance_score=doc[1],
                    document=doc[2] if return_documents else None,
                ),
                document_parts,
            )
        )
        tokens = sum(map(lambda x: len(x.prompt_token_ids), outputs))
        metadata = Meta(
            api_version=None,
            billed_units=None,
            tokens=(
                RerankTokens(input_tokens=tokens, output_tokens=tokens)
                if return_len
                else None
            ),
            warnings=None,
        )
        return Rerank(id=str(uuid.uuid4()), results=reranked_docs, meta=metadata)

    @rerank.batch  # type: ignore
    def rerank(self, args_list, kwargs_list):
        is_nemotron = self.model_family.model_name in NEMOTRON_RERANK_MODELS
        is_qwen3_vl = self.model_family.model_name.startswith("Qwen3-VL-Reranker")
        is_instinct = self.model_family.model_name in INSTINCT_MODELS
        results_with_index = []
        grouped = defaultdict(
            lambda: {
                "documents": [],
                "query": [],
                "offsets": [],
                "kwargs": None,
                "indices": [],
            }
        )

        # 1. Group by kwargs hash
        for i, (args, kwargs) in enumerate(zip(args_list, kwargs_list)):
            try:
                documents, query, extra_kwargs = self._extract_rerank_kwargs(
                    args, kwargs
                )
            except (KeyError, TypeError) as error:
                results_with_index.append((i, BatchRequestError(error)))
                continue
            documents, query = self._unwrap_text_inputs(documents, query)
            if not is_nemotron and not is_instinct:
                # Fail only this request instead of its whole kwargs group.
                try:
                    _reject_max_chunks_per_doc(extra_kwargs.get("max_chunks_per_doc"))
                except InvalidModelRequestError as error:
                    results_with_index.append((i, BatchRequestError(error)))
                    continue
            if is_nemotron:
                try:
                    validate_nemotron_rerank_options(
                        extra_kwargs.get("max_chunks_per_doc")
                    )
                    documents = self._prepare_nemotron_batch_documents(documents, query)
                except Exception as error:
                    results_with_index.append((i, BatchRequestError(error)))
                    continue
            elif is_qwen3_vl:
                # Reject one request's unsupported input without failing the
                # other requests scored in the same group.
                try:
                    self._qwen3_vl_score_inputs([query] * len(documents), documents)
                except Exception as error:
                    results_with_index.append((i, BatchRequestError(error)))
                    continue
            elif is_instinct:
                try:
                    documents = self._prepare_instinct_documents(
                        documents,
                        query,
                        extra_kwargs.get("instruction"),
                        extra_kwargs.get("max_chunks_per_doc"),
                    )
                except ValueError as error:
                    results_with_index.append((i, BatchRequestError(error)))
                    continue

            # Options that compare equal can differ in type (1, True, 1.0 or 0, False).
            key = tuple(
                (name, type(value), make_hashable(value))
                for name, value in sorted(extra_kwargs.items())
            )
            group = grouped[key]
            group["kwargs"] = extra_kwargs

            current_offset = len(group["documents"])
            documents_size = len(documents)
            group["offsets"].append((current_offset, documents_size))
            group["documents"].extend(documents)
            group["query"].extend([query] * documents_size)
            group["indices"].append(i)  # remember original position

        # 2. Process each group separately
        for key, group in grouped.items():
            documents = group["documents"]
            query = group["query"]
            kwargs = group["kwargs"]
            offsets = group["offsets"]
            indices = group["indices"]
            try:
                score_list = self._rerank(documents, query, **kwargs)
            except Exception as error:
                # Requests with other options are scored in their own group;
                # do not fail them with this group's error.
                results_with_index.extend(
                    (idx, BatchRequestError(error)) for idx in indices
                )
                continue

            top_n = kwargs.pop("top_n", None)
            return_documents = kwargs.pop("return_documents", None)
            return_len = kwargs.pop("return_len", None)

            # 3. Split and attach original index
            for (offset, n), idx in zip(offsets, indices):
                tmp_documents = group["documents"][offset : offset + n]
                if is_nemotron or is_instinct:
                    tmp_documents = [doc.original for doc in tmp_documents]
                data = score_list[offset : offset + n]
                scores = map(lambda scoreoutput: scoreoutput.outputs.score, data)
                tmp_documents = list(map(lambda doc: Document(text=doc), tmp_documents))
                document_parts = list(zip(range(n), scores, tmp_documents))
                document_parts.sort(
                    key=lambda x: (math.isnan(score := float(x[1])), -score)
                )
                if top_n is not None:
                    document_parts = document_parts[:top_n]
                reranked_docs = list(
                    map(
                        lambda doc: DocumentObj(
                            index=doc[0],
                            relevance_score=doc[1],
                            document=doc[2] if return_documents else None,
                        ),
                        document_parts,
                    )
                )
                tokens = sum(map(lambda x: len(x.prompt_token_ids), data))
                metadata = Meta(
                    api_version=None,
                    billed_units=None,
                    tokens=(
                        RerankTokens(input_tokens=tokens, output_tokens=tokens)
                        if return_len
                        else None
                    ),
                    warnings=None,
                )
                result = Rerank(
                    id=str(uuid.uuid4()), results=reranked_docs, meta=metadata
                )
                results_with_index.append((idx, result))

        # 4. Sort by original call order
        results_with_index.sort(key=lambda x: x[0])
        results = [r for _, r in results_with_index]
        return results

    def _extract_rerank_kwargs(self, args, kwargs):
        """
        Extract the 'documents' and 'query' argument and remaining kwargs from (*args, **kwargs)
        for a given function.

        This uses inspect.signature(func).bind_partial() to automatically match
        both positional and keyword arguments, while handling bound methods
        (functions with 'self' as the first parameter).

        Args:
            func: The target function whose parameters define how to bind args/kwargs.
            args: The positional arguments passed to the function.
            kwargs: The keyword arguments passed to the function.

        Returns:
            A tuple (documents, query, extra_kwargs), where:
              - documents: The extracted 'documents' argument (never None).
              - query: The extracted 'query' argument (never None).
              - extra_kwargs: Remaining keyword arguments excluding 'documents' and 'query'.

        Raises:
            KeyError: If 'documents' or 'query' argument is not found.
            TypeError: If args/kwargs do not match the function signature.
        """
        sig = inspect.signature(self._rerank)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()

        if "documents" not in bound.arguments or "query" not in bound.arguments:
            raise KeyError("'documents' or 'query' argument not found in args/kwargs")

        documents = bound.arguments["documents"]
        query = bound.arguments["query"]

        extra_args = {
            k: v
            for k, v in bound.arguments.items()
            if k not in ("documents", "query", "kwargs")
        }
        extra_kwargs = {**extra_args, **bound.arguments.get("kwargs", {})}
        return documents, query, extra_kwargs

    def _get_batch_size(self, *args, **kwargs) -> int:
        try:
            reranks = self._extract_rerank_kwargs(args, kwargs)[0]
        except (KeyError, TypeError):
            # Let the batch handler isolate binding errors to this caller.
            return 1
        if isinstance(reranks, list):
            return len(reranks)
        else:
            return 1

    def stop(self):
        logger.info("Stopping vLLM rerank engine")
        try:
            if self._model is None:
                return
            engine = getattr(self._model, "llm_engine", None) or getattr(
                self._model, "engine", None
            )
            if engine is not None and hasattr(engine, "shutdown"):
                engine.shutdown()
            if hasattr(self._model, "shutdown"):
                self._model.shutdown()
        finally:
            self._model = None
            gc.collect()
            empty_cache()

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        dep_check = check_dependency_available("vllm", "vLLM")
        if dep_check != True:
            return dep_check
        return True

    @classmethod
    def match_json(
        cls,
        model_family: RerankModelFamilyV2,
        model_spec: RerankSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        if model_family.model_name in INSTINCT_MODELS:
            if model_spec.model_format != "pytorch":
                return False, "vLLM rerank engine only supports pytorch format"
            return check_instinct_dependency("vllm")
        if model_family.model_name in NEMOTRON_RERANK_MODELS:
            if model_spec.model_format != "pytorch":
                return False, "vLLM rerank engine only supports pytorch format"
            return check_nemotron_dependencies("vllm", model_family.model_name)
        if model_family.model_name.startswith("Qwen3-VL-Reranker"):
            # In virtualenv mode vLLM (and a compatible version) can be
            # installed on demand, so only the missing-library / old-version
            # rejection is exempt here; the format/prefix compatibility checks
            # below still apply (virtualenv cannot make an incompatible spec
            # work).
            from ...utils import virtual_env_allows_missing_engine

            allow_missing_env = virtual_env_allows_missing_engine()
            try:
                import vllm
                from packaging import version
            except ImportError:
                if not allow_missing_env:
                    return False, "Qwen3-VL reranker requires vLLM>=0.14.0"
            else:
                if not allow_missing_env and version.parse(
                    vllm.__version__
                ) < version.parse("0.14.0"):
                    return (
                        False,
                        f"Qwen3-VL reranker requires vLLM>=0.14.0, current: {vllm.__version__}",
                    )
        if model_spec.model_format not in ["pytorch"]:
            return False, "vLLM rerank engine only supports pytorch format"
        prefix = model_family.model_name.split("-", 1)[0]
        if prefix not in SUPPORTED_MODELS_PREFIXES and not is_yuanbao_reranker(
            model_family.model_name
        ):
            return (
                False,
                f"Model family {model_family.model_name} is not supported by vLLM rerank engine",
            )
        return True
