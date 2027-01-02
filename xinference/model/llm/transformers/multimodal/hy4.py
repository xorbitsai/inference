# Copyright 2026 Xinference Holdings Pte. Ltd
from typing import Any, Dict, List, Tuple, Union

from .....core.exceptions import InvalidModelRequestError
from .....model.utils import select_device
from ....utils import virtual_env_allows_missing_engine
from ...core import chat_context_var
from ...llm_family import LLMFamilyV2, LLMSpecV1, register_transformer
from ...tool_controls import (
    convert_forced_completion,
    is_forced_tool_choice,
    iter_forced_completion,
    prepare_forced_tools,
    single_tool_chunks,
    single_tool_completion,
    validate_hy4_forced_tools,
)
from ...utils import (
    PROMPT_OPENS_REASONING_CONTEXT_KEY,
    _decode_image,
    prompt_opens_reasoning,
)
from ..core import register_non_default_model
from .core import PytorchMultiModalModel


def _check_runtime() -> None:
    try:
        from transformers import (  # noqa: F401
            HYV4VLForConditionalGeneration,
            HYV4VLProcessor,
        )
    except (ImportError, RuntimeError, OSError) as exc:
        raise ValueError(
            "Hy4 requires Transformers with HYV4VLForConditionalGeneration and HYV4VLProcessor"
        ) from exc


@register_transformer
@register_non_default_model("HYV4VLForConditionalGeneration")
class Hy4Model(PytorchMultiModalModel):
    """Use the checkpoint processor and Accelerate's multi-device dispatch."""

    @classmethod
    def match_json(
        cls, model_family: LLMFamilyV2, model_spec: LLMSpecV1, quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if not model_family.has_architecture("HYV4VLForConditionalGeneration"):
            return False, "Expected a Hy4 checkpoint"
        if (model_spec.model_format, quantization) not in (
            ("pytorch", "none"),
            ("fp8", "fp8"),
        ):
            return (
                False,
                "Hy4 Transformers requires BF16 or compressed-tensors FP8 weights",
            )
        try:
            cls.validate_launch(model_family)
        except ValueError as exc:
            return False, str(exc)
        return True

    @classmethod
    def validate_launch(cls, llm_family: LLMFamilyV2) -> None:
        if not virtual_env_allows_missing_engine():
            _check_runtime()

    def _sanitize_model_config(self, pytorch_model_config):
        config = dict(pytorch_model_config or {})
        config.setdefault("enable_thinking", True)
        config.setdefault("reasoning_content", True)
        return super()._sanitize_model_config(config)

    def _should_use_batching(self) -> bool:
        return False

    def decide_device(self) -> None:
        self._device = select_device(self._pytorch_model_config.get("device", "auto"))

    def load_processor(self) -> None:
        _check_runtime()
        from transformers import HYV4VLProcessor

        self._processor = HYV4VLProcessor.from_pretrained(self.model_path)
        self._tokenizer = self._processor.tokenizer

    def load_multimodal_model(self) -> None:
        from transformers import HYV4VLForConditionalGeneration

        device_map = self._pytorch_model_config.get("device", "auto")
        self._model = HYV4VLForConditionalGeneration.from_pretrained(
            self.model_path, device_map=device_map, dtype="auto"
        ).eval()
        self._device = self._model.device

    def get_stop_strs(self) -> List[str]:
        return ["<｜hy_end:opensource｜>"]

    def get_builtin_stop_token_ids(self) -> Tuple:
        return tuple(self.model_family.stop_token_ids or ())

    def build_generate_kwargs(self, generate_config: Dict) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "max_new_tokens": generate_config.get("max_tokens") or 512,
            "do_sample": generate_config.get("temperature") != 0
            and generate_config.get("do_sample", True),
        }
        if kwargs["do_sample"]:
            for key in ("temperature", "top_p", "top_k"):
                if generate_config.get(key) is not None:
                    kwargs[key] = generate_config[key]
        return kwargs

    def build_direct_chat_result(self, messages, generate_config=None):
        config = dict(generate_config or {})
        config.pop("_hy4_prefill_template", None)
        if config.get("tool_choice") == "none":
            config.pop("tools", None)
        forced = is_forced_tool_choice(config)
        if forced:
            validate_hy4_forced_tools(config)
            messages, config, validators = prepare_forced_tools(messages, config)
        elif (config.get("response_format") or {}).get("type") not in (
            "json_object",
            "json_schema",
        ):
            result = super().build_direct_chat_result(messages, config)
            if config.get("tools") and config.get("parallel_tool_calls") is False:
                if config.get("stream"):
                    return single_tool_chunks(result)
                return single_tool_completion(result)
            return result
        else:
            # XML tool tags inside constrained JSON are literal data.
            config.pop("tools", None)
            validators = None
        stream = config.pop("stream", False)
        include_usage = (config.get("stream_options") or {}).get("include_usage", False)
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, self.reasoning_parser
            )
            or {}
        )
        expose = context.get(
            "reasoning_content", self.reasoning_parser.reasoning_content
        )
        if messages and messages[-1].get("role") == "assistant":
            # Direct chat selects its stream parser before rendering the prompt.
            # Keep it available until we know whether this prefill needs it,
            # while rendering with the caller's original thinking controls.
            config["_hy4_prefill_template"] = context
            context = {**context, "enable_thinking": True, "reasoning_effort": "high"}
        config["chat_template_kwargs"] = {**context, "reasoning_content": True}
        if validators is None:
            config["stream"] = stream
            result = super().build_direct_chat_result(messages, config)
            if stream:
                return result if expose else self._hide_reasoning(result)
            completion = result
        else:
            result = super().build_direct_chat_result(messages, config)
            completion = convert_forced_completion(result, validators)
        if not expose:
            for choice in completion["choices"]:
                choice["message"].pop("reasoning_content", None)
        return (
            iter_forced_completion(completion, include_usage) if stream else completion
        )

    @staticmethod
    def _hide_reasoning(chunks):
        try:
            for chunk in chunks:
                for choice in chunk["choices"]:
                    choice["delta"].pop("reasoning_content", None)
                yield chunk
        finally:
            chunks.close()

    def _json_processor(self, response_format: Dict, thinking: bool):
        import xgrammar as xgr
        from xgrammar.contrib.hf import LogitsProcessor

        if response_format["type"] == "json_object":
            schema = {"type": "object", "additionalProperties": True}
        else:
            spec = response_format.get("json_schema") or {}
            schema = spec.get("schema", spec.get("schema_"))
            if not isinstance(schema, dict):
                raise InvalidModelRequestError(
                    "Hy4 json_schema requires a schema object"
                )
        info = xgr.TokenizerInfo.from_huggingface(
            self._tokenizer,
            vocab_size=self._model.config.get_text_config().vocab_size,
            stop_token_ids=list(self.get_builtin_stop_token_ids()),
        )
        grammar = xgr.GrammarCompiler(info).compile_json_schema(
            schema, strict_mode=False
        )
        return self._after_reasoning(LogitsProcessor(grammar), thinking)

    def _after_reasoning(self, processor, thinking: bool):
        if not thinking:
            return processor
        end = self._tokenizer.encode(
            self.model_family.reasoning_end_tag, add_special_tokens=False
        )
        if not end:
            raise InvalidModelRequestError("Hy4 tokenizer has no reasoning end marker")
        # The prompt opens reasoning. Start a fresh matcher at the first
        # answer token, then keep it active for the rest of this request.
        active = False

        def after_reasoning(input_ids, scores):
            nonlocal active
            if not active:
                active = input_ids[0, -len(end) :].tolist() == end
            return processor(input_ids, scores) if active else scores

        return after_reasoning

    def build_streaming_iter(self, messages: List[Dict], generate_config: Dict):
        from transformers import TextIteratorStreamer

        template = generate_config.pop("_hy4_prefill_template", None)
        if template is not None:
            generate_config["chat_template_kwargs"] = template
        inputs = self.build_inputs_from_messages(messages, generate_config)
        length = inputs["input_ids"].shape[-1]
        kwargs = self.build_generate_kwargs(generate_config)
        kwargs["max_new_tokens"] = self._cap_context_max_new_tokens(
            length, kwargs["max_new_tokens"]
        )
        # A prefilled turn can already be inside reasoning even when the
        # caller disabled thinking for new turns. Track the boundary separately.
        thinking = self.reasoning_parser.is_enable_thinking()
        opened = False
        if messages and messages[-1].get("role") == "assistant":
            prompt = self._tokenizer.decode(
                inputs["input_ids"][0], skip_special_tokens=False
            )
            opened = prompt_opens_reasoning(prompt, self.reasoning_parser)
        elif thinking:
            start = self._tokenizer.encode(
                self.model_family.reasoning_start_tag, add_special_tokens=False
            )
            opened = (
                bool(start) and inputs["input_ids"][0, -len(start) :].tolist() == start
            )
        # Direct chat owns this context for the lifetime of the request, including
        # each resume of its synchronous generator.
        context = chat_context_var.get(None)
        if context is not None:
            context[PROMPT_OPENS_REASONING_CONTEXT_KEY] = opened
            context["enable_thinking"] = thinking and opened
        fmt = generate_config.get("response_format") or {}
        if fmt.get("type") in ("json_object", "json_schema"):
            kwargs["logits_processor"] = [self._json_processor(fmt, opened)]
        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=False, timeout=60
        )
        return (
            self._start_streaming_thread({**inputs, **kwargs, "streamer": streamer}),
            length,
        )

    def build_inputs_from_messages(self, messages: List[Dict], generate_config: Dict):
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                generate_config, self.reasoning_parser
            )
            or {}
        )
        # Only the response parser consumes this request-local option.
        context.pop("reasoning_content", None)
        context["tools"] = (generate_config or {}).get("tools") or None
        context["chat_template"] = self.model_family.chat_template
        processed = self._transform_messages(messages)
        for message in processed:
            for part in message.get("content") or []:
                if part["type"] == "image":
                    part["image"] = _decode_image(part["image"])
                elif part["type"] != "text":
                    raise InvalidModelRequestError(
                        "Hy4 supports text and image_url inputs"
                    )
        return self._processor.apply_chat_template(
            processed,
            add_generation_prompt=context.pop("add_generation_prompt", True),
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            **context,
        ).to(self._device)
