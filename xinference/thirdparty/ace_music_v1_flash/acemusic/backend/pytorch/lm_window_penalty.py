"""Apply the Flash stage's frequency-powered repetition penalty before top-k / top-p."""

import numpy as np
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor


def penalize(logits, token_ids, valid, penalties):
    """Apply the same per-token window counts as the MLX sampled-round implementation."""
    import torch

    # At most 100 positions are compared. Equal token IDs receive equal counts,
    # so repeated scatter indices all write exactly the same adjusted logit.
    same_token = token_ids[:, :, None] == token_ids[:, None, :]
    count = (same_token & valid[:, None, :]).sum(dim=-1)
    values = torch.gather(logits, 1, token_ids).float()
    factor = torch.pow(penalties[:, None], count)
    adjusted = torch.where(values < 0, values * factor, values / factor)
    logits.scatter_(1, token_ids, adjusted.to(logits.dtype))
    return logits


class StageWindowPenalty(LogitsProcessor):
    """Gather the current stage's history across decode, speculation and user resume."""

    def __init__(self, vllm_config, req_states):
        import torch

        self.requests = req_states
        self.width = 100  # Longer of the two model sampling windows (ABC and music tokens).
        self.offsets = torch.arange(self.width, device=req_states.device)
        self.host = np.zeros((req_states.max_num_reqs, 3), dtype=np.int64)
        self.penalties = np.ones(req_states.max_num_reqs, dtype=np.float32)
        self.pending = set()
        self.settings = torch.zeros(self.host.shape, device=req_states.device, dtype=torch.int64)
        self.factors = torch.ones(req_states.max_num_reqs, device=req_states.device, dtype=torch.float32)

    @classmethod
    def validate_params(cls, params):
        """The limits here describe the two-window processor's actual capacity."""
        extra = params.extra_args or {}
        if not 0 <= extra.get("ace_window", 0) <= 100:
            raise ValueError("The Flash repetition window must fit in 100 tokens")

    def add_request(self, index, params):
        """Record stage settings; the runner writes the prompt length after admission."""
        extra = params.extra_args or {}
        self.host[index] = (extra.get("ace_window", 0), extra.get("ace_stage_history", 0), 0)
        self.penalties[index] = extra.get("ace_penalty", 1.0)
        self.pending.add(index)
        return bool(self.host[index, 0])

    def apply_staged_writes(self):
        """Upload changed settings outside the per-token path."""
        import torch

        if not self.pending:
            return
        indices = list(self.pending)
        # A resumed stage puts already emitted IDs at the end of the new prompt.
        self.host[indices, 2] = self.requests.prompt_len.np[indices] - self.host[indices, 1]
        self.settings.copy_(torch.from_numpy(self.host))
        self.factors.copy_(torch.from_numpy(self.penalties))
        self.pending.clear()

    def apply(self, logits, ctx):
        """Each speculative row sees the committed prefix and only its own draft prefix."""
        import torch

        if not self.host[ctx.idx_mapping_np, 0].any():
            return logits
        slots = ctx.expanded_idx_mapping.long()
        position = ctx.pos.long()
        windows = self.settings[slots, 0]
        starts = self.settings[slots, 2]
        # Positions run from position - width + 1 up to the row's input token.
        positions = position[:, None] + 1 - self.width + self.offsets
        valid = positions >= torch.maximum(starts, position + 1 - windows)[:, None]
        store = self.requests.all_token_ids.gpu
        previous = store[slots[:, None], positions.clamp(0, store.shape[1] - 1)]
        # Drafts live in ctx.input_ids until verified. Rows in a request are contiguous.
        local = ctx.expanded_local_pos.long()
        draft_start = position - local
        batch_row = torch.arange(len(slots), device=slots.device)
        input_row = batch_row[:, None] + positions - position[:, None]
        current = ctx.input_ids[input_row.clamp(0, len(slots) - 1)]
        tokens = torch.where(positions >= draft_start[:, None], current, previous).long()
        # Never index a padding/sentinel ID. Counts ignore the padding positions.
        tokens = torch.where(valid, tokens, 0)
        return penalize(logits, tokens, valid, self.factors[slots])
