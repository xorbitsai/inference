"""Vocabulary limits for the Flash text stages on vLLM's Model Runner V2.

The stage protocol restricts the ABC stage to text tokens (ids below
``<|endoftext|>``'s id, about 248k ids), and keeps the plan stage off the music tokens,
as the MLX and C++ runtimes do. On the V1 runner this was
``SamplingParams(allowed_token_ids=...)``; Model Runner V2 caps ``allowed_token_ids``
at 1024 ids (``MAX_NUM_ALLOWED_TOKEN_IDS``), so the same restriction is a custom V2
logits processor. A request opts in with ``extra_args={"ace_vocab_limit": limit}``
(every id >= limit is masked) or ``extra_args={"ace_vocab_block": [first, last]}``
(ids first..last are masked), and those logits are set to -inf. Masked tokens get zero
probability either way, so the sampled distribution is the same as with
``allowed_token_ids``.

Import-light, as the V2 interface requires (the frontend imports it too).
"""

from __future__ import annotations

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

KEY = "ace_vocab_limit"
BLOCK = "ace_vocab_block"
# The upper end of a limit: every id from the limit up.
END = 2**62


def requested_block(sampling_params) -> tuple[int, int]:
    """The id range ``(first, last)`` a request masks; ``(0, -1)`` masks nothing."""
    extra = sampling_params.extra_args or {}
    if extra.get(BLOCK) is not None:
        first, last = (int(value) for value in extra[BLOCK])
        return first, last
    limit = int(extra.get(KEY, 0) or 0)
    return (limit, END) if limit > 0 else (0, -1)


class TextVocabLimit(LogitsProcessor):
    """Mask logits at ids in the request's ``ace_vocab_block`` range, or at ids >= its
    ``ace_vocab_limit``; a request with neither is left alone."""

    def __init__(self, vllm_config, req_states):
        import numpy as np
        import torch

        self.device = req_states.device
        self.host = np.zeros((req_states.max_num_reqs, 2), dtype=np.int64)
        self.host[:, 1] = -1
        self.blocks = torch.from_numpy(self.host.copy()).to(self.device)
        self.dirty = False

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        extra = sampling_params.extra_args or {}
        if int(extra.get(KEY, 0) or 0) < 0:
            raise ValueError(f"{KEY} must be a positive token id limit")
        if extra.get(BLOCK) is not None:
            block = extra[BLOCK]
            if len(block) != 2 or not 0 <= int(block[0]) <= int(block[1]):
                raise ValueError(f"{BLOCK} must be [first, last] token ids with first <= last")

    def add_request(self, req_idx: int, sampling_params) -> bool:
        first, last = requested_block(sampling_params)
        self.host[req_idx] = (first, last)
        self.dirty = True
        return last >= first

    def apply_staged_writes(self) -> None:
        import torch

        if self.dirty:
            self.blocks.copy_(torch.from_numpy(self.host), non_blocking=False)
            self.dirty = False

    def apply(self, logits, ctx):
        import torch

        rows = self.host[ctx.idx_mapping_np]
        if not (rows[:, 1] >= rows[:, 0]).any():
            return logits
        # One logits row per draft token under speculative decoding.
        blocks = self.blocks[ctx.expanded_idx_mapping]
        columns = torch.arange(logits.shape[-1], device=logits.device)
        mask = (columns[None, :] >= blocks[:, :1]) & (columns[None, :] <= blocks[:, 1:])
        logits.masked_fill_(mask, float("-inf"))
        return logits
