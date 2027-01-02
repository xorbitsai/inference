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

from typing import Any, Callable, Dict, ForwardRef, Iterable, List, Optional, Union

from typing_extensions import Literal, NotRequired, TypedDict

from ._compat import (
    BaseModel,
    Field,
    create_model,
    create_model_from_typeddict,
    validate_arguments,
    validator,
)
from .fields import (
    echo_field,
    max_tokens_field,
    none_field,
    repeat_penalty_field,
    stop_field,
    stream_field,
    stream_interval_field,
    stream_option_field,
    temperature_field,
    top_k_field,
    top_p_field,
)
from .request_priority import (
    MAX_REQUEST_PRIORITY,
    MIN_REQUEST_PRIORITY,
    validate_request_priority,
)


class Image(TypedDict):
    url: Optional[str]
    b64_json: Optional[str]


class ImageList(TypedDict):
    created: int
    data: List[Image]


class ImageEditRequest(TypedDict, total=False):
    image: Union[Union[str, bytes], List[Union[str, bytes]]]
    mask: Optional[Union[str, bytes]]
    prompt: str
    n: int
    size: Optional[str]
    response_format: str


class ImageModelBatchingConfig(TypedDict, total=False):
    """Launch-time options for diffusers image continuous batching.

    Pass these to ``launch_model`` (they are engine kwargs, not request
    fields).  Batching is enabled by default for supported pipelines; pass
    ``enable_image_batching=0`` to disable it.  Requests that cannot be
    batched safely keep using the serial path.
    """

    enable_image_batching: bool
    batching_max_size: int
    batching_max_images: int
    batching_max_pixels: int
    batching_delay_ms: float
    batching_fusion_window_ms: float
    batching_embedding_cache_size: int
    batching_coalesce_text_encoder: bool
    batching_text_fusion_window_ms: float
    batching_vae_decode_overlap: bool


class SDAPIResult(TypedDict):
    images: List[str]
    parameters: dict
    info: dict


class Video(TypedDict):
    url: Optional[str]
    b64_json: Optional[str]


class VideoList(TypedDict):
    created: int
    data: List[Video]


class EmbeddingUsage(TypedDict):
    prompt_tokens: int
    total_tokens: int


class EmbeddingData(TypedDict):
    index: int
    object: str
    # Dense, sparse or token-level. Base64 encodes each dense row separately.
    embedding: Union[List[float], Dict[str, float], List[List[float]], str, List[str]]
    weights: NotRequired[List[float]]


class Embedding(TypedDict):
    object: Literal["list"]
    model: Optional[str]
    model_replica: str
    data: List[EmbeddingData]
    usage: EmbeddingUsage


class AudioEmbedding(TypedDict):
    object: Literal["embedding"]
    model: str
    dimensions: int
    embedding: List[float]


class Document(TypedDict):
    text: str


class DocumentObj(TypedDict):
    index: int
    relevance_score: float
    document: Optional[Document]


# Cohere API compatibility
class ApiVersion(TypedDict):
    version: str
    is_deprecated: bool
    is_experimental: bool


# Cohere API compatibility
class BilledUnit(TypedDict):
    input_tokens: int
    output_tokens: int
    search_units: int
    classifications: int


class RerankTokens(TypedDict):
    input_tokens: int
    output_tokens: int


class Meta(TypedDict):
    api_version: Optional[ApiVersion]
    billed_units: Optional[BilledUnit]
    tokens: Optional[RerankTokens]
    warnings: Optional[List[str]]


class Rerank(TypedDict):
    id: str
    results: List[DocumentObj]
    meta: Meta


class CompletionLogprobs(TypedDict):
    text_offset: List[int]
    token_logprobs: List[Optional[float]]
    tokens: List[str]
    top_logprobs: List[Optional[Dict[str, float]]]


class ChatCompletionTopLogprob(TypedDict):
    """A single alternative token in a chat ``logprobs.content[].top_logprobs`` entry.

    Distinct from the legacy parallel-list :class:`CompletionLogprobs`: chat
    completions expose per-token ``token`` / ``bytes`` / ``logprob`` objects so
    ``openai-python`` parses ``choice.logprobs.content`` instead of dropping the
    legacy fields as extras.
    """

    token: str
    bytes: Optional[List[int]]
    logprob: float


class ChatCompletionLogprob(TypedDict):
    """A token entry in chat completion ``logprobs.content[]``.

    ``logprob`` is required (non-optional): the OpenAI chat-completions schema
    mandates a ``float`` on every ``content[]`` entry, and ``openai-python``
    rejects ``null``. Tokens whose logprob is unknown (``None`` in the legacy
    ``CompletionLogprobs.token_logprobs`` shape) are omitted from ``content[]``
    by the chat builder rather than emitted with a null or fabricated logprob.
    """

    token: str
    bytes: Optional[List[int]]
    logprob: float
    top_logprobs: List[ChatCompletionTopLogprob]


class ChatCompletionLogprobs(TypedDict):
    """Chat Completions logprobs (``content`` list shape).

    vLLM emits logprobs in the legacy parallel-list :class:`CompletionLogprobs`
    shape; chat clients expect ``logprobs.content[]``. The chat builder converts
    at the boundary so the legacy shape never reaches a chat choice.
    """

    content: Optional[List[ChatCompletionLogprob]]


class ToolCallFunction(TypedDict):
    name: str
    arguments: str


class ToolCalls(TypedDict):
    id: str
    type: Literal["function"]
    function: ToolCallFunction


class ToolCallDeltaFunction(TypedDict, total=False):
    name: str
    arguments: str


class ToolCallDelta(TypedDict):
    index: int
    id: NotRequired[str]
    type: NotRequired[Literal["function"]]
    function: NotRequired[ToolCallDeltaFunction]


class CompletionChoice(TypedDict):
    text: NotRequired[str]
    index: int
    logprobs: Optional[CompletionLogprobs]
    finish_reason: Optional[str]
    stop_sequence: NotRequired[str]
    tool_calls: NotRequired[List[ToolCalls]]


class PromptTokensDetails(TypedDict):
    cached_tokens: int


class CompletionUsage(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: NotRequired[PromptTokensDetails]
    cache_creation_input_tokens: NotRequired[int]
    cache_creation: NotRequired[Dict[str, int]]


class CompletionChunk(TypedDict):
    prompt_logprobs: NotRequired[List[Optional[Dict[str, Any]]]]
    id: str
    object: Literal["text_completion"]
    created: int
    model: str
    choices: List[CompletionChoice]
    usage: NotRequired[CompletionUsage]


class Completion(TypedDict):
    prompt_logprobs: NotRequired[List[Optional[Dict[str, Any]]]]
    id: str
    object: Literal["text_completion"]
    created: int
    model: str
    choices: List[CompletionChoice]
    usage: CompletionUsage


class ChatCompletionAudio(TypedDict):
    id: str
    data: str
    expires_at: int
    transcript: str


class ChatCompletionMessage(TypedDict):
    role: str
    reasoning_content: NotRequired[str]
    content: Optional[str]
    audio: NotRequired[ChatCompletionAudio]
    user: NotRequired[str]
    tool_calls: NotRequired[List]


class ChatCompletionChoice(TypedDict):
    index: int
    message: ChatCompletionMessage
    logprobs: NotRequired[Optional[ChatCompletionLogprobs]]
    finish_reason: Optional[str]
    stop_sequence: NotRequired[str]


class ChatCompletion(TypedDict):
    prompt_logprobs: NotRequired[List[Optional[Dict[str, Any]]]]
    id: str
    object: Literal["chat.completion"]
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: CompletionUsage


class ChatCompletionChunkDelta(TypedDict):
    role: NotRequired[str]
    reasoning_content: NotRequired[Union[str, None]]
    content: NotRequired[Union[str, None]]
    tool_calls: NotRequired[List[ToolCallDelta]]


class ChatCompletionChunkChoice(TypedDict):
    index: int
    delta: ChatCompletionChunkDelta
    logprobs: NotRequired[Optional[ChatCompletionLogprobs]]
    finish_reason: Optional[str]
    stop_sequence: NotRequired[str]


class ChatCompletionChunk(TypedDict):
    prompt_logprobs: NotRequired[List[Optional[Dict[str, Any]]]]
    id: str
    model: str
    object: Literal["chat.completion.chunk"]
    created: int
    choices: List[ChatCompletionChunkChoice]
    usage: NotRequired[CompletionUsage]


StoppingCriteria = Callable[[List[int], List[float]], bool]


class StoppingCriteriaList(List[StoppingCriteria]):
    def __call__(self, input_ids: List[int], logits: List[float]) -> bool:
        return any([stopping_criteria(input_ids, logits) for stopping_criteria in self])


LogitsProcessor = Callable[[List[int], List[float]], List[float]]


class LogitsProcessorList(List[LogitsProcessor]):
    def __call__(self, input_ids: List[int], scores: List[float]) -> List[float]:
        for processor in self:
            scores = processor(input_ids, scores)
        return scores


class PytorchGenerateConfig(TypedDict, total=False):
    priority: int
    cache_salt: Optional[str]
    temperature: float
    repetition_penalty: float
    top_p: float
    top_k: int
    stream: bool
    max_tokens: int
    echo: bool
    stop: Optional[Union[str, List[str]]]
    stop_token_ids: Optional[Union[int, List[int]]]
    stream_interval: int
    model: Optional[str]
    tools: Optional[List[Dict]]
    tool_choice: Optional[Union[str, Dict[str, Any]]]
    parallel_tool_calls: bool
    chat_template_kwargs: Optional[Union[str, Dict[str, Any]]]
    lora_name: Optional[str]
    stream_options: Optional[Union[dict, None]]
    request_id: Optional[str]


class CogagentGenerateConfig(PytorchGenerateConfig, total=False):
    platform: Optional[Literal["Mac", "WIN", "Mobile"]]
    format: Optional[
        Literal[
            "(Answer in Action-Operation-Sensitive format.)",
            "(Answer in Status-Plan-Action-Operation format.)",
            "(Answer in Status-Action-Operation-Sensitive format.)",
            "(Answer in Status-Action-Operation format.)",
            "(Answer in Action-Operation format.)",
        ]
    ]


class PytorchModelConfig(TypedDict, total=False):
    revision: Optional[str]
    device: str
    gpus: Optional[str]
    num_gpus: int
    max_gpu_memory: str
    gptq_ckpt: Optional[str]
    gptq_wbits: int
    gptq_groupsize: int
    gptq_act_order: bool
    trust_remote_code: bool
    max_num_seqs: int
    # Chunked prefill / continuous batching tuning (transformers engine).
    max_num_batched_tokens: NotRequired[int]
    prefill_chunk_size: NotRequired[int]
    max_padding_ratio: NotRequired[float]
    kv_cache_block_size: NotRequired[int]
    enable_decode_cache: NotRequired[bool]
    enable_direct_prefill: NotRequired[bool]
    enable_prefix_cache: NotRequired[bool]
    enable_lpm_scheduling: NotRequired[bool]
    enable_overlap_scheduling: NotRequired[bool]
    prefill_schedule_policy: NotRequired[str]
    prefix_cache_max_bytes: NotRequired[int]
    prefix_cache_max_entries: NotRequired[int]
    prefix_cache_min_tokens: NotRequired[int]
    enable_chunked_prefill: NotRequired[bool]
    enable_tensorizer: Optional[bool]
    reasoning_content: bool
    enable_thinking: bool
    min_pixels: NotRequired[int]
    max_pixels: NotRequired[int]
    downsample_mode: NotRequired[str]
    max_slice_nums: NotRequired[int]
    quantization_config: NotRequired[Dict]
    context_length: NotRequired[int]
    torch_dtype: NotRequired[str]
    enable_flash_attn: NotRequired[bool]


def get_pydantic_model_from_method(
    meth,
    exclude_fields: Optional[Iterable[str]] = None,
    include_fields: Optional[Dict[str, Any]] = None,
) -> BaseModel:
    # The validate_arguments set Config.extra = "forbid" by default.
    f = validate_arguments(meth, config={"arbitrary_types_allowed": True})
    model = f.model
    model.Config.extra = "ignore"
    model.__fields__.pop("self", None)
    model.__fields__.pop("args", None)
    model.__fields__.pop("kwargs", None)
    pydantic_private_keys = [
        key for key in model.__fields__.keys() if key.startswith("v__")
    ]
    for key in pydantic_private_keys:
        model.__fields__.pop(key)
    if exclude_fields is not None:
        for key in exclude_fields:
            model.__fields__.pop(key, None)
    if include_fields is not None:
        dummy_model = create_model("DummyModel", **include_fields)
        model.__fields__.update(dummy_model.__fields__)
    return model


def fix_forward_ref(model):
    """
    pydantic in Python 3.8 generates ForwardRef field, we replace them
    by the Optional[Any]
    """
    exclude_fields = []
    include_fields = {}
    for key, field in model.__fields__.items():
        if isinstance(field.annotation, ForwardRef):
            exclude_fields.append(key)
            include_fields[key] = (Optional[Any], None)
    if exclude_fields:
        for key in exclude_fields:
            model.__fields__.pop(key, None)
    if include_fields:
        dummy_model = create_model("DummyModel", **include_fields)
        model.__fields__.update(dummy_model.__fields__)
    return model


class ModelAndPrompt(BaseModel):
    model: str
    prompt: str


class ModelAndMessages(BaseModel):
    model: str
    messages: List[Dict[str, Any]]


class CreateCompletionTorch(BaseModel):
    priority: int = Field(default=0, ge=MIN_REQUEST_PRIORITY, le=MAX_REQUEST_PRIORITY)

    _validate_priority = validator("priority", pre=True, allow_reuse=True)(
        validate_request_priority
    )

    echo: bool = echo_field
    prompt_logprobs: Optional[int] = Field(default=None, ge=0)

    @validator("prompt_logprobs", pre=True)
    def validate_prompt_logprobs(cls, value):
        if value is not None and type(value) is not int:
            raise ValueError("prompt_logprobs must be a non-negative integer")
        return value

    ignore_eos: bool = False
    max_tokens: Optional[int] = max_tokens_field
    repetition_penalty: float = repeat_penalty_field
    stop: Optional[Union[str, List[str]]] = stop_field
    stop_token_ids: Optional[Union[int, List[int]]] = none_field
    stream: bool = stream_field
    stream_options: Optional[Union[dict, None]] = stream_option_field
    stream_interval: int = stream_interval_field
    temperature: float = temperature_field
    top_p: float = top_p_field
    top_k: int = top_k_field
    lora_name: Optional[str]
    request_id: Optional[str]
    chat_template_kwargs: Optional[Union[str, Dict[str, Any]]]


# This type is for openai API compatibility
CreateCompletionOpenAI: BaseModel

from openai.types.completion_create_params import CompletionCreateParamsNonStreaming

CreateCompletionOpenAI = create_model_from_typeddict(
    CompletionCreateParamsNonStreaming,
)
CreateCompletionOpenAI = fix_forward_ref(CreateCompletionOpenAI)


class CreateCompletion(
    ModelAndPrompt,
    CreateCompletionTorch,
    CreateCompletionOpenAI,
):
    cache_salt: Optional[str] = None


class CreateChatModel(BaseModel):
    model: str


# Currently, chat calls generates, so the params share the same one.
CreateChatCompletionTorch = CreateCompletionTorch

from ._compat import CreateChatCompletionOpenAI


class CreateChatCompletion(  # type: ignore
    CreateChatModel,
    CreateChatCompletionTorch,
    CreateChatCompletionOpenAI,
):
    cache_salt: Optional[str] = None
    mm_processor_kwargs: Optional[Dict[str, Any]] = None
    # Validate model-specific values before generation, without coercing numbers or booleans.
    reasoning_effort: Optional[Any] = None
    thinking_budget: Optional[Any] = None


class LoRA:
    def __init__(self, lora_name: str, local_path: str, lora_scale: float = 1.0):
        self.lora_scale = lora_scale
        self.lora_name = lora_name
        self.local_path = local_path

    def to_dict(self):
        return {
            **({"lora_scale": self.lora_scale} if self.lora_scale != 1.0 else {}),
            "lora_name": self.lora_name,
            "local_path": self.local_path,
        }

    @classmethod
    def from_dict(cls, data: Dict):
        if not isinstance(data, dict):
            raise ValueError("Each LoRA in `lora_list` must be a JSON object.")
        missing = [key for key in ("lora_name", "local_path") if key not in data]
        if missing:
            raise ValueError(
                "Each LoRA in `lora_list` must specify " + ", ".join(missing) + "."
            )
        return cls(
            lora_scale=data.get("lora_scale", 1.0),
            lora_name=data["lora_name"],
            local_path=data["local_path"],
        )


class PeftModelConfig:
    def __init__(
        self,
        peft_model: Optional[List[LoRA]] = None,
        image_lora_load_kwargs: Optional[Dict] = None,
        image_lora_fuse_kwargs: Optional[Dict] = None,
    ):
        self.peft_model = peft_model
        self.image_lora_load_kwargs = image_lora_load_kwargs
        self.image_lora_fuse_kwargs = image_lora_fuse_kwargs

    def to_dict(self):
        return {
            "lora_list": (
                [lora.to_dict() for lora in self.peft_model]
                if self.peft_model
                else None
            ),
            "image_lora_load_kwargs": self.image_lora_load_kwargs,
            "image_lora_fuse_kwargs": self.image_lora_fuse_kwargs,
        }

    @classmethod
    def from_dict(cls, data: Dict):
        if not isinstance(data, dict):
            raise ValueError("`peft_model_config` must be a JSON object.")
        peft_model_list = data.get("lora_list", None)
        if peft_model_list is not None and not isinstance(peft_model_list, list):
            raise ValueError("`peft_model_config.lora_list` must be a list.")
        peft_model = (
            [LoRA.from_dict(lora_dict) for lora_dict in peft_model_list]
            if peft_model_list is not None
            else None
        )

        return cls(
            peft_model=peft_model,
            image_lora_load_kwargs=data.get("image_lora_load_kwargs"),
            image_lora_fuse_kwargs=data.get("image_lora_fuse_kwargs"),
        )


# This type is for Anthropic API compatibility
ANTHROPIC_AVAILABLE = False

try:
    from anthropic.types import ContentBlock, Usage

    ANTHROPIC_AVAILABLE = True
except ImportError:
    ContentBlock = None
    Usage = None

# Use TYPE_CHECKING to avoid runtime issues with mypy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # For type checking, define the types as if Anthropic is available
    from anthropic.types import ContentBlock as ContentBlock_
    from anthropic.types import Usage as Usage_

    class AnthropicMessage(TypedDict):
        id: str
        type: str
        role: str
        content: List[ContentBlock_]
        model: str
        stop_reason: str
        stop_sequence: str
        usage: Usage_
        container: Dict[str, Any]

    class MessageCreateParams(TypedDict):
        model: str
        messages: List[Dict[str, Any]]
        max_tokens: int
        stream: NotRequired[bool]
        temperature: NotRequired[float]
        top_p: NotRequired[float]
        top_k: NotRequired[int]
        stop_sequences: NotRequired[List[str]]
        metadata: NotRequired[Dict[str, Any]]
        tools: NotRequired[List[Dict[str, Any]]]
        tool_choice: NotRequired[Union[str, Dict[str, Any]]]

    CreateMessageAnthropic: BaseModel

    class CreateMessage(
        ModelAndMessages,
    ):
        pass

else:
    # Runtime definitions
    if ANTHROPIC_AVAILABLE:

        class AnthropicMessage(TypedDict):
            id: str
            type: str
            role: str
            content: List[ContentBlock]
            model: str
            stop_reason: str
            stop_sequence: str
            usage: Usage
            container: Dict[str, Any]

        class MessageCreateParams(TypedDict):
            model: str
            messages: List[Dict[str, Any]]
            max_tokens: int
            stream: NotRequired[bool]
            temperature: NotRequired[float]
            top_p: NotRequired[float]
            top_k: NotRequired[int]
            stop_sequences: NotRequired[List[str]]
            metadata: NotRequired[Dict[str, Any]]
            tools: NotRequired[List[Dict[str, Any]]]
            tool_choice: NotRequired[Union[str, Dict[str, Any]]]

        CreateMessageAnthropic: BaseModel = create_model_from_typeddict(
            MessageCreateParams,
        )
        CreateMessageAnthropic = fix_forward_ref(CreateMessageAnthropic)

        class CreateMessage(CreateMessageAnthropic):
            pass

    else:
        # Define dummy types when Anthropic is not available
        class AnthropicMessage:
            pass

        class MessageCreateParams:
            pass

        CreateMessageAnthropic = None

        class CreateMessage:
            pass
