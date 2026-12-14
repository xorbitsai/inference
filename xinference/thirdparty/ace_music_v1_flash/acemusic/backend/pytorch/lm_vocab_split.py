"""Keep the text rows of the tied embedding off the GPU while music tokens are generated.

The embedding table doubles as the output head: 280,845 rows of 2,048 BF16 values,
1.07 GiB. Rows below ``<|endoftext|>`` are text tokens (0.95 GiB); the rest are the
control tokens and the 32,768 music tokens (0.13 GiB). The music stage reads text rows
only once, for its prompt, and never needs them as outputs. This module therefore keeps

* the control and music rows on the GPU all the time;
* the text rows in host memory, with a GPU copy only while a text stage (plan, ABC) runs.

In the music stage the head scores the control and music rows and reports minus infinity
for every text token, so a text token can no longer be sampled there. The MLX runtime
restricts that stage in the same way. The text stages score the whole vocabulary.

Enabled by ``ACEMUSIC_SPLIT_VOCAB=1`` in the vLLM worker. The split needs the input
embeddings computed outside the compiled backbone, which vLLM does when
``enable_prompt_embeds`` is set.

A DSpark drafter embeds its inputs inside its own compiled graph, where rows cannot come
from host memory. The target therefore leaves ``tail_embedding`` in place of its
embedding module: a drafter without an embedding of its own (lm_reduce_drafter.py)
shares it and reads the control and music rows from the GPU. Text ids map to an
arbitrary row there, which only costs draft quality in the text stages, where a reduced
drafter's proposals are rejected anyway.

Import-light at module level: the V2 logits processor below is also imported by the
frontend process.
"""

from __future__ import annotations

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

KEY = "ace_stage"
TEXT_STAGES = ("plan", "abc")
# The stage of the most recently admitted request. The worker runs one request at a time.
_current = {"stage": None}


def current_stage():
    return _current["stage"]


class StageMarker(LogitsProcessor):
    """Tell the model which stage the admitted request belongs to. Changes no logits."""

    def __init__(self, vllm_config, req_states):
        pass

    def add_request(self, req_idx: int, sampling_params) -> bool:
        _current["stage"] = (sampling_params.extra_args or {}).get(KEY)
        return False

    def apply(self, logits, ctx):
        return logits


def tail_embedding(weight, limit):
    """An embedding over the rows from ``limit`` up, addressed by full token ids."""
    import torch
    import torch.nn.functional as F

    class TailEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = weight
            self.limit = limit

        def forward(self, input_ids):
            return F.embedding((input_ids - self.limit).clamp_min(0), self.weight)

    return TailEmbedding()


class VocabSplit:
    """The two halves of the embedding table and the input and output paths over them."""

    def __init__(self, weight, limit, vocab_size):
        self.limit = limit
        self.vocab_size = vocab_size
        self.device = weight.device
        # Clones, so the original 1.07 GiB parameter can be released.
        self.tail = weight[limit:vocab_size].clone()
        self.tail.requires_grad_(False)
        self.text_host = weight[:limit].to("cpu").clone()
        self.text_gpu = None
        self.moves = 0
        self.settled = False

    def _text_on_gpu(self, wanted):
        import torch

        if wanted and self.text_gpu is None:
            self.text_gpu = self.text_host.to(self.device)
            self.moves += 1
        elif not wanted and self.text_gpu is not None:
            self.text_gpu = None
            torch.cuda.empty_cache()

    def embed(self, input_ids):
        """Rows for ``input_ids``; text rows come from the GPU copy or from host memory."""
        import torch

        in_tail = input_ids >= self.limit
        tail_rows = self.tail[(input_ids - self.limit).clamp_min(0)]
        if self.text_gpu is not None:
            text_rows = self.text_gpu[input_ids.clamp_max(self.limit - 1)]
            return torch.where(in_tail[:, None], tail_rows, text_rows)
        if bool(in_tail.all()):
            return tail_rows
        text = (~in_tail).nonzero().squeeze(1)
        tail_rows[text] = self.text_host[input_ids[text].cpu()].to(self.device)
        return tail_rows

    def logits(self, hidden):
        """Full-vocabulary logits; text tokens are minus infinity in the music stage."""
        import gc

        import torch
        import torch.nn.functional as F

        if not self.settled:
            # Hand back what loading left behind, such as the table a drafter allocates and
            # then discards when it shares this model's embedding.
            self.settled = True
            gc.collect()
            torch.cuda.empty_cache()
        tail = F.linear(hidden, self.tail)
        if current_stage() == "music":
            # The music stage's prompt has been embedded by now; its text rows can leave.
            self._text_on_gpu(False)
            logits = hidden.new_full((*hidden.shape[:-1], self.vocab_size), float("-inf"))
            logits[..., self.limit :] = tail
            return logits
        self._text_on_gpu(True)
        return torch.cat((F.linear(hidden, self.text_gpu), tail), dim=-1)
