# coding=utf-8
# Copyright 2026 The NetEase Youdao team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Youdao stable-prefix decoder, adapted for Xinference streaming backends."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import re

from qwen_asr.inference.qwen3_asr import Qwen3ASRModel
from qwen_asr.inference.utils import (
    SAMPLE_RATE,
    _ASR_TEXT_TAG,
    _LANG_PREFIX,
    normalize_language_name,
    parse_asr_output,
    validate_language,
)


_EN2ZH_PUNCT = {
    ",": "，",
    ".": "。",
    "!": "！",
    "?": "？",
    ";": "；",
    ":": "：",
    "(": "（",
    ")": "）",
}
_ZH2EN_PUNCT = {v: k for k, v in _EN2ZH_PUNCT.items()}
_ALL_PUNCT_PAT = re.compile(
    r"[,\.!?;:()\uff0c\u3002\uff01\uff1f\uff1b\uff1a\uff08\uff09]"
)


def _normalize_punct_by_context(text: str) -> str:
    """Normalize punctuation based on the character type before each mark:
    - If the preceding character is Chinese, replace it with Chinese punctuation.
    - If the preceding character is an English character or digit, replace it with English punctuation.
    - Preserve the original mark in all other cases.
    """

    def _replace(m):
        punct = m.group()
        pos = m.start()
        prev_char = ""
        for i in range(pos - 1, -1, -1):
            if not text[i].isspace():
                prev_char = text[i]
                break
        if not prev_char:
            return punct
        if "\u4e00" <= prev_char <= "\u9fff":
            return _EN2ZH_PUNCT.get(punct, punct)
        elif prev_char.isascii() and (prev_char.isalnum() or prev_char in "\"'"):
            return _ZH2EN_PUNCT.get(punct, punct)
        return punct

    return _ALL_PUNCT_PAT.sub(_replace, text)


def parse_language_output(
    raw: str,
    user_language: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Parse Qwen3-ASR raw output into (language, text).

    Cases:
      - With tag: "language Chinese<asr_text>...."
      - With newlines: "language Chinese\\n...\\n<asr_text>...."
      - No tag: treat whole string as text.
      - "language None<asr_text>": treat as empty audio -> ("", "")

    If user_language is provided, language is forced to user_language and raw is treated as text-only
    (the model is expected to output plain transcription without metadata).

    Args:
        raw: Raw decoded string.
        user_language: Canonical language name if user forced language.

    Returns:
        Tuple[str, str]: (language, text)
    """
    if raw is None:
        return "", ""
    if user_language == "English":
        s = str(raw).rstrip()
    else:
        s = str(raw).strip()
    if not s:
        return "", ""

    if user_language:
        # user explicitly forced language => model output is treated as pure text
        return user_language, s

    meta_part = s
    text_part = ""
    has_tag = _ASR_TEXT_TAG in s
    if has_tag:
        meta_part, text_part = s.split(_ASR_TEXT_TAG, 1)
    else:
        # no tag => pure text
        return "", s.strip()

    meta_lower = meta_part.lower()

    # empty audio heuristic
    if "language none" in meta_lower:
        t = text_part.strip()
        if not t:
            return "", ""
        # if model still returned something, keep it but language unknown
        return "", t

    # extract "language xxx" from meta
    lang = ""
    for line in meta_part.splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(_LANG_PREFIX):
            val = line[len(_LANG_PREFIX) :].strip()
            if val:
                lang = normalize_language_name(val)
            break

    return lang, text_part.strip()


@dataclass
class ASRStreamingState:
    """
    Streaming ASR state for one audio stream (single utterance).

    Attributes:
        unfixed_chunk_num (int):
            For the first N chunks, do not use previous ASR result as prefix prompt (reset prefix to "").
        unfixed_token_num (int):
            When chunk_id >= unfixed_chunk_num, rollback the last K tokens from the accumulated text
            before using it as prefix prompt, to reduce boundary jitter.
        chunk_size_sec (float):
            Chunk size in seconds. Audio will be fed to the model in increments of this length.
        chunk_size_samples (int):
            Chunk size in samples at 16kHz (derived from chunk_size_sec).
        chunk_id (int):
            Current chunk index (0-based).
        buffer (np.ndarray):
            Buffered PCM samples that are not yet consumed into a full chunk.
        audio_accum (np.ndarray):
            Accumulated audio from the beginning of the stream up to current time (no padding).
        prompt_raw (str):
            Base prompt generated by chat template (with generation prompt), without appended prefix text.
        context (str):
            Context string.
        force_language (Optional[str]):
            If provided, force output to be text-only by appending "language X<asr_text>" in prompt_raw,
            consistent with non-streaming transcribe().
        language (str):
            Latest parsed language (updated after each chunk decode). Empty if unknown/silent.
        text (str):
            Latest parsed transcription text (updated after each chunk decode).
        _raw_decoded (str):
            Internal accumulated decoded raw text (before parse_asr_output normalization).
            Used for rollback/token trimming and as prefix for prompting.
    """

    unfixed_chunk_num: int
    unfixed_token_num: int
    chunk_size_sec: float
    chunk_size_samples: int

    chunk_id: int
    buffer: np.ndarray
    audio_accum: np.ndarray

    prompt_raw: str
    context: str
    force_language: Optional[str]

    language: str
    text: str
    _raw_decoded: str


class R2T2ASRModel(Qwen3ASRModel):
    def _sampling_params(self, max_new_tokens):
        if max_new_tokens is None:
            return self.sampling_params
        from vllm import SamplingParams

        return SamplingParams(
            temperature=0.0, max_tokens=max_new_tokens, skip_special_tokens=True
        )

    def _decode(self, state, prefix, max_new_tokens):
        request = {
            "prompt": state.prompt_raw + prefix,
            "multi_modal_data": {"audio": [state.audio_accum]},
        }
        outputs = self.model.generate(
            [request],
            sampling_params=self._sampling_params(max_new_tokens),
            use_tqdm=False,
        )
        return _normalize_punct_by_context(outputs[0].outputs[0].text).replace(
            "\ufffd", ""
        )

    def init_streaming_state(
        self,
        context: str = "",
        language: Optional[str] = None,
        unfixed_chunk_num: int = 2,
        unfixed_token_num: int = 5,
        chunk_size_sec: float = 2.0,
    ) -> ASRStreamingState:
        """
        Initialize streaming ASR state for a single stream.

        Notes:
            - Streaming ASR is supported ONLY for vLLM backend.
            - Streaming ASR does NOT support timestamps (forced aligner is not used).
            - Batch inference is NOT supported.

        Args:
            context:
                Context string.
            language:
                Optional forced language. If provided, it must be in supported languages.
                Same behavior as transcribe(): forces text-only output via prompt suffix.
            unfixed_chunk_num:
                For the first N chunks, do not use previous output as prefix prompt (reset prefix to "").
            unfixed_token_num:
                Roll back the last K tokens from accumulated output when using it as prefix prompt
                after unfixed_chunk_num.
            chunk_size_sec:
                Chunk size in seconds (audio is 16k PCM). The function will internally convert it
                to sample count at 16kHz.

        Returns:
            ASRStreamingState: Mutable state object to be passed to streaming_transcribe() and
            finish_streaming_transcribe().

        Raises:
            ValueError:
                - If backend is not "vllm".
                - If chunk_size_sec <= 0.
                - If forced language is invalid (same validation rules as transcribe()).
        """
        if self.backend != "vllm":
            raise ValueError(
                "Streaming ASR is supported only for vLLM backend (backend='vllm')."
            )
        if chunk_size_sec is None or float(chunk_size_sec) <= 0:
            raise ValueError(f"chunk_size_sec must be > 0, got: {chunk_size_sec}")

        force_language = None
        if language is not None and str(language).strip() != "":
            ln = normalize_language_name(str(language))
            validate_language(ln)
            force_language = ln

        chunk_size_samples = int(round(float(chunk_size_sec) * SAMPLE_RATE))
        chunk_size_samples = max(1, chunk_size_samples)

        prompt_raw = self._build_text_prompt(
            context=context, force_language=force_language
        )

        return ASRStreamingState(
            unfixed_chunk_num=int(unfixed_chunk_num),
            unfixed_token_num=int(unfixed_token_num),
            chunk_size_sec=float(chunk_size_sec),
            chunk_size_samples=int(chunk_size_samples),
            chunk_id=0,
            buffer=np.zeros((0,), dtype=np.float32),
            audio_accum=np.zeros((0,), dtype=np.float32),
            prompt_raw=prompt_raw,
            context=context or "",
            force_language=force_language,
            language="",
            text="",
            _raw_decoded="",
        )

    def streaming_transcribe(
        self,
        pcm16k: np.ndarray,
        state: ASRStreamingState,
        max_new_tokens=None,
        rollback_punctuation: bool = False,
    ) -> Tuple[str, str]:
        """
        Streaming ASR decode step.

        This function accepts an arbitrary-length 16k PCM float numpy array (mono).
        It buffers incoming samples, and whenever enough samples are accumulated to form one
        full chunk (chunk_size_sec), it runs one incremental decode step and updates:

          - state.language
          - state.text

        The caller only needs to keep passing audio to this function and read state.language/state.text.

        Implementation details:
            - Each time a new chunk is ready, we append it to audio_accum and re-feed *all* audio seen
              so far to the model (no padding).
            - We update the prompt as: state.prompt_raw + prefix_text
            - Prefix rollback strategy:
                * If chunk_id < unfixed_chunk_num: prefix_text = ""
                * Else: rollback last unfixed_token_num tokens from previously accumulated decoded text.

        Notes:
            - No timestamps.
            - One stream per state (no batching).

        Args:
            pcm16k:
                16kHz mono PCM waveform (np.ndarray). Length can be any non-negative integer.
                dtype can be float32/float64/int16; it will be converted to float32.
            state:
                Streaming state returned by init_streaming_state().

        Returns:
            Tuple[str, str]: A tuple containing the latest transcription text
            (``state.text``) and the text finalized for the current update
            (``fixed_text``). The state object is mutated in place.

        Raises:
            ValueError:
                If backend is not "vllm" or state is invalid.
        """
        if self.backend != "vllm":
            raise ValueError(
                "streaming_transcribe() is supported only for vLLM backend (backend='vllm')."
            )
        if state is None:
            raise ValueError(
                "state must not be None. Call init_streaming_state() first."
            )
        if pcm16k is None:
            raise ValueError("pcm16k must not be None.")

        # Ensure 1D mono
        x = np.asarray(pcm16k)
        if x.ndim != 1:
            x = x.reshape(-1)

        # Convert to float32 PCM in [-1, 1] if int16 provided
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        else:
            x = x.astype(np.float32, copy=False)

        # Append to buffer
        if x.shape[0] > 0:
            state.buffer = np.concatenate([state.buffer, x], axis=0)

        # Consume full chunks
        fixed_text = (
            ""  # Initialize to avoid UnboundLocalError if the loop does not run
        )
        while state.buffer.shape[0] >= state.chunk_size_samples:
            chunk = state.buffer[: state.chunk_size_samples]
            state.buffer = state.buffer[state.chunk_size_samples :]

            # Accumulate audio (re-feed from start, no padding)
            if state.audio_accum.shape[0] == 0:
                state.audio_accum = chunk
            else:
                state.audio_accum = np.concatenate([state.audio_accum, chunk], axis=0)

            # Build prefix with rollback strategy
            prefix = ""
            if state.chunk_id < state.unfixed_chunk_num:
                prefix = ""
            else:
                state._raw_decoded = state._raw_decoded.split("|")[0]
                cur_ids = self.processor.tokenizer.encode(state._raw_decoded)
                if rollback_punctuation:
                    _punct = "，。！？、；：.!?;:"
                    raw_stripped = state._raw_decoded.strip()
                    if raw_stripped and raw_stripped[-1] in _punct:
                        k = 0
                    else:
                        k = int(state.unfixed_token_num)
                else:
                    k = int(state.unfixed_token_num)
                while True:
                    end_idx = max(0, len(cur_ids) - k)
                    prefix = (
                        self.processor.tokenizer.decode(cur_ids[:end_idx])
                        if end_idx > 0
                        else ""
                    )
                    if "\ufffd" not in prefix:
                        break
                    else:
                        if end_idx == 0:
                            prefix = ""
                            break
                        k += 1

            prefix = prefix.split("|")[0]

            gen_text = self._decode(state, prefix, max_new_tokens)
            state._raw_decoded = (prefix + gen_text) if prefix is not None else gen_text

            lang = None
            if state.force_language is None:
                lang, _ = parse_language_output(
                    state._raw_decoded, user_language=state.force_language
                )

            if state.force_language == "Chinese" or lang == "Chinese":
                # Remove extra spaces between adjacent Chinese characters; preserve English spaces in mixed-language text
                state._raw_decoded = re.sub(
                    r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])",
                    "",
                    state._raw_decoded,
                )
            lang, txt = parse_asr_output(
                state._raw_decoded, user_language=state.force_language
            )

            has_tag = "<asr_text>" in state._raw_decoded
            if has_tag:
                state._raw_decoded = (
                    state._raw_decoded.split("<asr_text>")[0] + "<asr_text>" + txt
                )
            else:
                state._raw_decoded = txt

            state._raw_decoded = state._raw_decoded.split("|")[0]
            cur_ids = self.processor.tokenizer.encode(state._raw_decoded)
            if rollback_punctuation:
                _punct = "，。！？、；：,.!?;:"
                raw_stripped = state._raw_decoded.strip()
                if raw_stripped and raw_stripped[-1] in _punct:
                    k = 0
                else:
                    k = int(state.unfixed_token_num)
            else:
                k = int(state.unfixed_token_num)

            has_tag = "<asr_text>" in state._raw_decoded
            if has_tag and state._raw_decoded.split("<asr_text>")[1] == "":
                k = 0
            while True:
                end_idx = max(0, len(cur_ids) - k)
                fixed_text = (
                    self.processor.tokenizer.decode(cur_ids[:end_idx])
                    if end_idx > 0
                    else ""
                )
                if "\ufffd" not in fixed_text:
                    break
                else:
                    if end_idx == 0:
                        fixed_text = ""
                        break
                    k += 1
            has_tag = "<asr_text>" in fixed_text
            if has_tag:
                _, fixed_text = fixed_text.split("<asr_text>", 1)
            fixed_text = fixed_text.split("|")[0]

            has_tag = "<asr_text>" in state._raw_decoded
            if not has_tag and state.force_language is None:
                state.text = ""
                fixed_text = ""
                continue

            state.language = lang
            state.text = txt.split("|")[0]

            state.chunk_id += 1

        return state.text, fixed_text

    def finish_streaming_transcribe(
        self,
        state: ASRStreamingState,
        max_new_tokens=None,
    ) -> str:
        """
        Finish streaming ASR.

        This function flushes the remaining buffered audio in state.buffer (tail audio).
        It sends the remaining samples to the model even if shorter than chunk_size_sec,
        without padding. Then it updates state.language/state.text one last time.

        Notes:
            - No timestamps.
            - Single stream only.

        Args:
            state:
                Streaming state returned by init_streaming_state().
            max_new_tokens:
                Optional maximum number of tokens to generate for the final
                decode.

        Returns:
            str: The latest transcription text (``state.text``). The state
            object is mutated in place and can be reused for subsequent
            streaming calls.

        Raises:
            ValueError:
                If backend is not "vllm" or state is invalid.
        """
        if self.backend != "vllm":
            raise ValueError(
                "finish_streaming_transcribe() is supported only for vLLM backend (backend='vllm')."
            )
        if state is None:
            raise ValueError("state must not be None.")

        # If no remaining buffer, still return state as-is.
        if state.buffer is None or state.buffer.shape[0] == 0:
            return state.text

        tail = state.buffer
        state.buffer = np.zeros((0,), dtype=np.float32)

        # Append tail to accumulated audio
        if state.audio_accum.shape[0] == 0:
            state.audio_accum = tail
        else:
            state.audio_accum = np.concatenate([state.audio_accum, tail], axis=0)

        # Prefix rollback strategy (same as per-chunk)
        prefix = ""
        if state.chunk_id < state.unfixed_chunk_num:
            prefix = ""
        else:
            cur_ids = self.processor.tokenizer.encode(state._raw_decoded)
            end_idx = max(1, len(cur_ids) - int(state.unfixed_token_num))
            prefix = self.processor.tokenizer.decode(cur_ids[:end_idx])

        prefix = prefix.split("|")[0]
        gen_text = self._decode(state, prefix, max_new_tokens)

        state._raw_decoded = (prefix + gen_text) if prefix is not None else gen_text
        state._raw_decoded = state._raw_decoded.split("|")[0]
        lang, txt = parse_asr_output(
            state._raw_decoded, user_language=state.force_language
        )

        state.language = lang
        state.text = txt.split("|")[0]
        state.chunk_id += 1
        return state.text
