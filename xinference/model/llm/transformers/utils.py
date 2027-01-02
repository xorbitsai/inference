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
import os
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union

import torch
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from ....device_utils import empty_cache
from ....types import (
    Completion,
    CompletionChoice,
    CompletionChunk,
    CompletionUsage,
    max_tokens_field,
)
from ...scheduler.request import InferenceRequest
from ..utils import get_context_length_from_config, normalize_stop_sequences

if TYPE_CHECKING:
    from ...llm.transformers.core import PytorchModel

logger = logging.getLogger(__name__)


def get_context_length(config) -> int:
    """Get the context length of a model from a huggingface model config."""
    return get_context_length_from_config(config)


def _use_repetition_penalty(penalty: float) -> bool:
    # Zero stays a no-op. Transformers rewards repeated tokens for 0 < penalty < 1.
    return penalty > 0.0 and penalty != 1.0


def prepare_logits_processor(
    temperature: float, repetition_penalty: float, top_p: float, top_k: int
) -> LogitsProcessorList:
    # Same order as Transformers' generate() and vLLM: the repetition penalty,
    # then temperature, then top-k, then top-p. Top-p must see the
    # distribution that top-k left, so nucleus mass is taken over the top-k
    # tokens rather than over the whole vocabulary.
    processor_list = LogitsProcessorList()
    if _use_repetition_penalty(repetition_penalty):
        processor_list.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))
    # TemperatureLogitsWarper doesn't accept 0.0, 1.0 makes it a no-op so we skip two cases.
    if temperature >= 1e-5 and temperature != 1.0:
        processor_list.append(TemperatureLogitsWarper(temperature))
    if top_k > 0:
        processor_list.append(TopKLogitsWarper(top_k))
    if 1e-8 <= top_p < 1.0:
        processor_list.append(TopPLogitsWarper(top_p))
    return processor_list


def _widen_fp16_scores(scores: torch.Tensor) -> torch.Tensor:
    # Dividing fp16 scores by a small temperature can pass the fp16 maximum
    # (65504). The inf turns the softmax into nan. bf16 and fp32 have the range
    # for it and are left alone.
    return scores.float() if scores.dtype == torch.float16 else scores


def _get_token_from_logits(
    req: InferenceRequest, i: int, logits, temperature, repetition_penalty, top_p, top_k
):
    logits_processor = prepare_logits_processor(
        temperature, repetition_penalty, top_p, top_k
    )

    last_token_logits = _widen_fp16_scores(logits[i : i + 1, -1, :])
    if logits_processor:
        if _use_repetition_penalty(repetition_penalty):
            tmp_output_ids = torch.as_tensor(
                [req.prompt_tokens + req.new_tokens], device=logits.device
            )
        else:
            tmp_output_ids = None
        last_token_logits = logits_processor(tmp_output_ids, last_token_logits)
    last_token_logits = last_token_logits[0]

    if temperature < 1e-5 or top_p < 1e-8:  # greedy
        _, indices = torch.topk(last_token_logits, 2)
    else:
        probs = torch.softmax(last_token_logits, dim=-1)
        indices = torch.multinomial(probs, num_samples=2)
    token = indices[0].int().item()
    return token


def _pad_to_max_length(x: List[int], max_len: int, pad: int) -> List[int]:
    assert len(x) <= max_len
    return [pad] * (max_len - len(x)) + x


def _pad_seqs_inplace(seqs: List[List[int]], reqs: List[InferenceRequest], pad: int):
    max_len = max(len(seq) for seq in seqs)
    n = len(seqs)
    i = 0
    while i < n:
        prev_seq_len = len(seqs[i])
        seqs[i] = _pad_to_max_length(seqs[i], max_len, pad)
        padding_len = len(seqs[i]) - prev_seq_len
        reqs[i].padding_len = padding_len
        i += 1


def get_max_src_len(context_len: int, r: InferenceRequest) -> int:
    # if max_tokens not set, we just treat max_src_len = context_len - 8
    max_new_tokens = int(
        r.sanitized_generate_config.get("max_tokens") or max_tokens_field.default or 0
    )
    return context_len - max_new_tokens - 8


def pad_prefill_tokens(
    input_ids: List[List[int]], context_len: int, req_list: List[InferenceRequest]
):
    prompt_tokens = []
    for i, input_id in enumerate(input_ids):
        req = req_list[i]
        max_src_len = get_max_src_len(context_len, req)
        req.prompt_tokens = input_id[-max_src_len:]
        prompt_tokens.append(req.prompt_tokens)
    _pad_seqs_inplace(prompt_tokens, req_list, 0)
    return prompt_tokens


def _get_completion(
    output: str,
    chunk_id: str,
    finish_reason: Optional[str],
    model_uid: str,
    r: InferenceRequest,
    completion_tokens: int,
    stop_sequence: Optional[str] = None,
):
    completion_choice = CompletionChoice(
        text=output, index=0, logprobs=None, finish_reason=finish_reason
    )
    if stop_sequence is not None:
        completion_choice["stop_sequence"] = stop_sequence

    completion_chunk = CompletionChunk(
        id=chunk_id,
        object="text_completion",
        created=int(time.time()),
        model=model_uid,
        choices=[completion_choice],
    )
    completion_usage = CompletionUsage(
        prompt_tokens=len(r.prompt_tokens),
        completion_tokens=completion_tokens,
        total_tokens=len(r.prompt_tokens) + completion_tokens,
    )
    completion = Completion(
        id=completion_chunk["id"],
        object=completion_chunk["object"],
        created=completion_chunk["created"],
        model=completion_chunk["model"],
        choices=completion_chunk["choices"],
        usage=completion_usage,
    )
    return completion


def _find_stop_sequence(text: str, stop_strings: List[str]) -> Optional[str]:
    """Return the earliest stop string present in decoded output."""
    matches = [
        (text.find(stop), stop)
        for stop in normalize_stop_sequences(stop_strings)
        if text.find(stop) >= 0
    ]
    return min(matches)[1] if matches else None


def _hold_stop_prefix(text: str, stop_strings: Union[str, List[str]]) -> str:
    """Drop the end of streamed text that could still grow into a stop string.

    The held characters are sent with a later chunk once the next tokens show
    they are not a stop string, or dropped with the stop string itself.

    Tokenization space cleanup can still rewrite the end of the text when the
    next token arrives. It can remove a space among the last four characters
    (" n '" becomes "n't" with a " t") or bring back the one before a final
    apostrophe (" ' " is cleaned to "'", but " ' !" to " '!"). The text before
    the first space or apostrophe among those characters no longer changes,
    so a stop string can only start in it if the rest of it is a prefix of
    that stop string.
    """
    stops = normalize_stop_sequences(stop_strings)
    stable = len(text)
    for index in range(max(0, len(text) - 4), len(text)):
        if text[index] in " '":
            stable = index
            break
    keep = stable
    for stop in stops:
        for size in range(min(len(stop), stable), 0, -1):
            if text.endswith(stop[:size], 0, stable):
                keep = min(keep, stable - size)
                break
    return text[:keep]


class _IncrementalDecoder:
    """Decode the generated tokens of one request as they grow.

    Decoding every generated token again on each step makes a step cost grow
    with the output length. With a byte-level BPE tokenizer (Qwen, Llama 3,
    DeepSeek, GLM and others) the text of a prefix that ends on a character
    boundary does not change when tokens are appended, so that text is kept
    and only the tokens after it are decoded, together with a few tokens
    before it as context. If the context comes out differently, for example
    because tokenization spaces were cleaned up across it, all tokens are
    decoded again. Other tokenizers always decode all tokens.
    """

    _CONTEXT_TOKENS = 8
    _MIN_CONTEXT_CHARS = 4

    def __init__(self, tokenizer, special_token_ids_to_skip: Optional[Set[int]] = None):
        self._tokenizer = tokenizer
        self._special_token_ids_to_skip = special_token_ids_to_skip
        try:
            from tokenizers.decoders import ByteLevel
        except ImportError:
            self._incremental = False
        else:
            backend = getattr(tokenizer, "backend_tokenizer", None)
            self._incremental = isinstance(getattr(backend, "decoder", None), ByteLevel)
        # Text of the tokens before the last character boundary that was kept,
        # and the text of the context tokens at the end of it.
        self._text = ""
        self._context_offset = 0
        self._context_text = ""

    def _decode(self, tokens: List[int]) -> str:
        skipped = self._special_token_ids_to_skip
        if skipped is not None:
            tokens = [token for token in tokens if token not in skipped]
        return self._tokenizer.decode(
            tokens,
            skip_special_tokens=skipped is None,
            spaces_between_special_tokens=False,
            clean_up_tokenization_spaces=True,
        )

    def decode(self, tokens: List[int], count: int) -> str:
        """Return the same text as decoding ``tokens[:count]``."""
        if not self._incremental or count <= 2 * self._CONTEXT_TOKENS:
            # Short outputs decode as fast in one call.
            return self._decode(tokens[:count])
        window = self._decode(tokens[self._context_offset : count])
        if window.startswith(self._context_text):
            text = self._text + window[len(self._context_text) :]
        else:
            text = self._decode(tokens[:count])
        if not text.endswith("�"):
            context_offset = max(0, count - self._CONTEXT_TOKENS)
            context_text = self._decode(tokens[context_offset:count])
            # Keep the context only if it is the end of the full text: space
            # cleanup can change depending on where a decode starts.
            if text.endswith(context_text) and (
                len(context_text) >= self._MIN_CONTEXT_CHARS or not context_offset
            ):
                self._text = text
                self._context_offset = context_offset
                self._context_text = context_text
        return text


def _decode_visible_tokens(
    r: InferenceRequest, tokenizer, count: Optional[int] = None
) -> str:
    if r.decoder is None:
        r.decoder = _IncrementalDecoder(tokenizer)
    if count is None:
        count = r.visible_new_tokens_count
    return r.decoder.decode(r.new_tokens, count)


def _get_pad_param(seq_len_idx: int, pad_len: int) -> Tuple:
    dimensions = [0] * 8
    dimensions[-2 * (seq_len_idx + 1)] = pad_len
    return tuple(dimensions)


def get_kv_cache_layer(kv, layer_idx: int):
    """Return one KV cache layer across Transformers cache layouts."""

    def _none_if_empty(tensor):
        if tensor is None:
            return None
        if isinstance(tensor, (list, tuple)) and not tensor:
            return None
        if hasattr(tensor, "numel") and tensor.numel() == 0:
            return None
        return tensor

    layers = getattr(kv, "layers", None)
    if layers is not None and layer_idx < len(layers):
        layer = layers[layer_idx]
        return _none_if_empty(getattr(layer, "keys", None)), _none_if_empty(
            getattr(layer, "values", None)
        )

    key_cache = getattr(kv, "key_cache", None)
    value_cache = getattr(kv, "value_cache", None)
    if key_cache is not None and layer_idx < len(key_cache):
        key = key_cache[layer_idx]
        value = (
            value_cache[layer_idx]
            if value_cache is not None and layer_idx < len(value_cache)
            else None
        )
        return _none_if_empty(key), _none_if_empty(value)

    return None, None


def get_linear_attention_states(
    kv, layer_idx: int
) -> Dict[Tuple[str, int], torch.Tensor]:
    """Return the conv and recurrent states of one KV cache layer.

    Hybrid models such as Qwen3-Next have them in their linear attention layers.
    """
    layers = getattr(kv, "layers", None)
    states = {}
    for name in ("conv_states", "recurrent_states"):
        if layers is None:
            # The cache class of Qwen3-Next in Transformers 4: a tensor per layer.
            tensors = dict(enumerate((getattr(kv, name, None) or [])[layer_idx:][:1]))
        elif layer_idx < len(layers):
            tensors = getattr(layers[layer_idx], name, None)
            if not isinstance(tensors, dict):
                # A layer had only one state before Transformers 5.14.
                tensors = {0: tensors}
        else:
            tensors = {}
        for state_idx, tensor in tensors.items():
            if tensor is not None:
                states[name, state_idx] = tensor
    return states


def set_kv_cache_layer(kv, layer_idx: int, key, value) -> None:
    """Set one KV cache layer across Transformers cache layouts."""
    layers = getattr(kv, "layers", None)
    if layers is not None and layer_idx < len(layers):
        layers[layer_idx].keys = key
        layers[layer_idx].values = value
        return

    key_cache = getattr(kv, "key_cache", None)
    value_cache = getattr(kv, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        key_cache[layer_idx] = key
        value_cache[layer_idx] = value
        return

    raise TypeError(f"Unsupported KV cache layout: {type(kv)!r}")


def get_kv_cache_seq_length(kv, layer_idx: int = 0) -> int:
    get_seq_length = getattr(kv, "get_seq_length", None)
    if get_seq_length is None:
        return 0
    try:
        return get_seq_length(layer_idx)
    except TypeError:
        # Some cache implementations only expose get_seq_length() without a layer index.
        return get_seq_length()


def get_first_populated_kv_cache_layer(kv):
    for layer_idx in range(len(kv)):
        key, value = get_kv_cache_layer(kv, layer_idx)
        if key is not None:
            return layer_idx, key, value
    return None, None, None


def get_batch_size_and_seq_len_from_kv_cache(kv, xinf_model_obj: "PytorchModel"):
    bs_idx, seq_len_idx = xinf_model_obj.get_batch_size_and_seq_len_indexes_from_kv()

    if kv is None:
        return 0, 0

    if hasattr(kv, "get_seq_length"):
        layer_idx, key, _ = get_first_populated_kv_cache_layer(kv)
        if key is None:
            return 0, get_kv_cache_seq_length(kv)
        return key.shape[bs_idx], get_kv_cache_seq_length(kv, layer_idx)

    return kv[0][0].shape[bs_idx], kv[0][0].shape[seq_len_idx] + 1


def convert_to_cache_cls(cache) -> DynamicCache:
    """Convert legacy ``past_key_values`` to the active Cache API.

    Transformers releases before the layer-based Cache API exposed
    ``DynamicCache.from_legacy_cache``. Newer releases removed that
    classmethod and accept legacy layer tuples through ``ddp_cache_data``.
    Support both APIs so model outputs can be passed back into the batching
    code across supported Transformers versions.
    """
    if isinstance(cache, (tuple, list)):
        if hasattr(DynamicCache, "from_legacy_cache"):
            return DynamicCache.from_legacy_cache(cache)
        try:
            return DynamicCache(ddp_cache_data=cache)
        except TypeError:
            cache_obj = DynamicCache()
            for layer_idx, (key, value) in enumerate(cache):
                cache_obj.update(key, value, layer_idx)
            return cache_obj
    return cache


@torch.inference_mode()
def _batch_inference_one_step_internal(
    xinf_model_obj: "PytorchModel",
    req_list: List[InferenceRequest],
    model_uid,
    model,
    tokenizer,
    decode_round: int = 16,
    bos_flag: str = "<bos_stream>",
    eos_flag: str = "<eos_stream>",
):
    from ..utils import generate_completion_chunk

    # need to judge stopped here,
    # since some requests state may change to stopped due to invalid parameters, e.g. max_src_len
    valid_req_list = [r for r in req_list if not r.stopped]
    if not valid_req_list:
        return
    generate_config_mapping: Dict[InferenceRequest, Tuple] = {
        r: r.get_generate_configs(
            tokenizer.eos_token_id, xinf_model_obj.get_builtin_stop_token_ids()
        )
        for r in valid_req_list
    }
    s_time = time.time()

    prefill_reqs = []
    prompts = []
    decode_reqs = []
    for r in valid_req_list:
        if r.is_prefill:
            prompts.append(r.full_prompt if r.full_prompt is not None else r.prompt)
            prefill_reqs.append(r)
        else:
            decode_reqs.append(r)

    prefill_kws = None
    if prompts:
        # Prompt tokens are populated while building prefill inputs. Resolve an
        # implicit max_tokens only after the actual prompt length is available.
        prefill_kws = xinf_model_obj.build_prefill_kwargs(prompts, prefill_reqs)

    for r, generate_config in generate_config_mapping.items():
        max_new_tokens = generate_config[0]
        if r.effective_max_new_tokens is None:
            if max_new_tokens == 0:
                max_new_tokens = xinf_model_obj.get_context_len() - len(r.prompt_tokens)
                logger.debug("No max_tokens set, setting to: %s", max_new_tokens)
            r.effective_max_new_tokens = max_new_tokens
        else:
            max_new_tokens = r.effective_max_new_tokens
        generate_config_mapping[r] = (max_new_tokens,) + generate_config[1:]

    stop_token_mapping: Dict[InferenceRequest, int] = {}
    stop_sequence_mapping: Dict[InferenceRequest, str] = {}
    output_mapping: Dict[InferenceRequest, str] = {}

    def check_stop(r: InferenceRequest, decode_step: int) -> Optional[str]:
        max_new_tokens, _, _, stop_str, stop_token_ids, *_ = generate_config_mapping[r]
        r.visible_new_tokens_count = min(len(r.new_tokens), max_new_tokens)
        visible_tokens = r.new_tokens[: r.visible_new_tokens_count]
        stop_token_hit = bool(visible_tokens) and visible_tokens[-1] in stop_token_ids
        output = None
        matched_stop = None

        # Like chunked prefill, a first-token stop ID has no text to match.
        if stop_str and (decode_step > 0 or not stop_token_hit):
            output = _decode_visible_tokens(r, tokenizer)
            stops = [stop_str] if isinstance(stop_str, str) else stop_str
            matched_stop = _find_stop_sequence(output, stops)
            if matched_stop is not None:
                output = output[: output.find(matched_stop)]
                output_mapping[r] = output
                stop_sequence_mapping[r] = matched_stop

        if stop_token_hit or matched_stop is not None:
            r.finish_reason = "stop"
        elif len(r.new_tokens) >= max_new_tokens:
            r.finish_reason = "length"
        else:
            r.finish_reason = None
        r.stopped = r.finish_reason is not None
        if r.stopped:
            stop_token_mapping[r] = decode_step
        return output

    if prefill_kws is not None:  # prefill first
        out = model(**prefill_kws, use_cache=True)

        logits = out.logits
        past_key_values = convert_to_cache_cls(out.past_key_values)

        for i, r in enumerate(prefill_reqs):
            (
                *_,
                temperature,
                repetition_penalty,
                top_p,
                top_k,
            ) = generate_config_mapping[r]

            token = _get_token_from_logits(
                r, i, logits, temperature, repetition_penalty, top_p, top_k
            )
            r.is_prefill = False
            r.append_new_token(token)
            check_stop(r, 0)

        if decode_reqs:
            # Ensure all decode requests have the same kv_cache reference
            # This prevents batch size mismatches during merging
            decode_kv = decode_reqs[0].kv_cache

            # prefill and decode kv cache need to be merged at `batch_size` and `seq_len` dimensions.
            merged_kv_cache = xinf_model_obj.merge_kv_cache(decode_kv, past_key_values)
            for r in valid_req_list:
                r.kv_cache = merged_kv_cache
            empty_cache()
        else:
            for r in valid_req_list:
                r.kv_cache = past_key_values

    past_key_values = valid_req_list[0].kv_cache
    # here, only decode phase, just run some rounds
    for _i in range(decode_round):
        batch_size, seq_len = get_batch_size_and_seq_len_from_kv_cache(
            past_key_values, xinf_model_obj
        )
        decode_tokens: List[List[int]] = [[r.new_tokens[-1]] for r in valid_req_list]
        inf_kws = xinf_model_obj.build_decode_kwargs(
            decode_tokens, valid_req_list, batch_size, seq_len
        )
        out = model(**inf_kws, use_cache=True, past_key_values=past_key_values)
        logits = out.logits
        past_key_values = convert_to_cache_cls(out.past_key_values)

        for i, r in enumerate(valid_req_list):
            (
                _,
                stream_interval,
                include_usage,
                stop_str,
                _,
                temperature,
                repetition_penalty,
                top_p,
                top_k,
            ) = generate_config_mapping[r]

            token = _get_token_from_logits(
                r, i, logits, temperature, repetition_penalty, top_p, top_k
            )
            r.kv_cache = past_key_values
            r.append_new_token(token)

            was_stopped = r.stopped
            output = output_mapping.get(r) if was_stopped else check_stop(r, _i + 1)
            # Deliver a prefill stop on the first decode round only. Its row
            # still advances the cache with the rest of the physical batch.
            stopped_in_prefill = _i == 0 and stop_token_mapping.get(r) == 0

            if r.stream:
                """
                Note that you can't just decode based on the newest r.new_tokens here,
                which may destroy the integrity of the parsed characters,
                and at the same time is not good at handling some special characters.
                So the implementation here is to take the text of all the tokens that have been generated
                each time, and then take the slice. _IncrementalDecoder keeps the text of earlier steps,
                so a step does not decode the whole output again.
                """
                if (not was_stopped or stopped_in_prefill) and (
                    r.stopped or r.visible_new_tokens_count % stream_interval == 0
                ):
                    if r.finish_reason == "stop" and r not in output_mapping:
                        # A stop token ends the output without being part
                        # of it, as in the non-streaming result.
                        output = _decode_visible_tokens(
                            r, tokenizer, r.visible_new_tokens_count - 1
                        )
                    elif output is None:
                        output = _decode_visible_tokens(r, tokenizer)

                    if not r.stream_started:
                        r.stream_started = True
                        r.completion.append(bos_flag)

                    # this special character is mainly for qwen
                    output = output.strip("�")
                    if stop_str and not r.stopped:
                        output = _hold_stop_prefix(output, stop_str)
                    output = output[r.last_output_length :]
                    r.last_output_length += len(output)
                    r.outputs.append(output)

                    completion_chunk = generate_completion_chunk(
                        chunk_text=output,
                        finish_reason=None,
                        chunk_id=r.chunk_id,
                        model_uid=model_uid,
                        prompt_tokens=len(r.prompt_tokens),
                        completion_tokens=r.visible_new_tokens_count,
                        total_tokens=len(r.prompt_tokens) + r.visible_new_tokens_count,
                    )
                    r.completion.append(completion_chunk)
                    if r.stopped:
                        # OpenAI compatible chunk
                        completion_chunk = generate_completion_chunk(
                            chunk_text="",
                            finish_reason=r.finish_reason,
                            chunk_id=r.chunk_id,
                            model_uid=model_uid,
                            prompt_tokens=len(r.prompt_tokens),
                            completion_tokens=r.visible_new_tokens_count,
                            total_tokens=len(r.prompt_tokens)
                            + r.visible_new_tokens_count,
                            stop_sequence=stop_sequence_mapping.get(r),
                        )
                        r.completion.append(completion_chunk)
                        r.completion.append(eos_flag)
                        r.outputs.append(eos_flag)

                # Append usage in the last decode round after all requests in
                # the physical batch have finished advancing their cache.
                if r.stopped and _i == decode_round - 1 and include_usage:
                    r.completion.append(
                        generate_completion_chunk(
                            chunk_text=None,
                            finish_reason=None,
                            chunk_id=r.chunk_id,
                            model_uid=model_uid,
                            prompt_tokens=len(r.prompt_tokens),
                            completion_tokens=r.visible_new_tokens_count,
                            total_tokens=len(r.prompt_tokens)
                            + r.visible_new_tokens_count,
                            has_choice=False,
                            has_content=False,
                        )
                    )
            else:
                # last round, handle non-stream result
                if r.stopped and _i == decode_round - 1:
                    invalid_token_num = (
                        (decode_round - stop_token_mapping[r] + 1)
                        if r.finish_reason == "stop"
                        else (decode_round - stop_token_mapping[r])
                    )
                    invalid_token_num = min(invalid_token_num, len(r.new_tokens))
                    visible_token_count = min(
                        len(r.new_tokens) - invalid_token_num,
                        r.visible_new_tokens_count,
                    )
                    outputs = (
                        _decode_visible_tokens(r, tokenizer, visible_token_count)
                        if r not in output_mapping
                        else output_mapping[r]
                    )
                    completion = _get_completion(
                        outputs,
                        r.chunk_id,
                        r.finish_reason,
                        model_uid,
                        r,
                        visible_token_count,
                        stop_sequence_mapping.get(r),
                    )
                    r.completion = [completion]

    e_time = time.time()
    elapsed = e_time - s_time
    if elapsed > 0:
        logger.debug(
            "Average throughput for a step: %s token/s.",
            (len(valid_req_list) * decode_round + len(prompts)) / elapsed,
        )


def batch_inference_one_step(
    xinf_model_obj: "PytorchModel",
    req_list: List[InferenceRequest],
    model_uid,
    model,
    tokenizer,
):
    from ....core.model import OutOfMemoryError

    try:
        _batch_inference_one_step_internal(
            xinf_model_obj, req_list, model_uid, model, tokenizer
        )
    except OutOfMemoryError:
        logger.exception(
            f"Batch inference out of memory. "
            f"Xinference will restart the model: {model_uid}. "
            f"Please be patient for a few moments."
        )
        # Just kill the process and let xinference auto-recover the model
        os._exit(1)
    except Exception as e:
        logger.exception(f"Internal error for batch inference: {e}.")
        # If internal error happens, just skip all the requests in this batch.
        # If not handle here, the client will hang.
        for r in req_list:
            r.stopped = True
            r.error_msg = str(e)
