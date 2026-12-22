"""Keep the learned loop injection inside vLLM's native Qwen3.5 backbone.

The original adapter (``lm_loop``) replaces the top-level forward and
calls every decoder layer itself, which bypasses vLLM's compiled backbone
(``Qwen3_5Model`` carries ``@support_torch_compile``). These classes keep that
adapter's logical layer list, shared weights and per-visit cache slots, but
dispatch through the native backbone and apply the loop boundary operations as
forward pre-hooks at the start of each core visit.
"""

import gc

import torch
import torch.nn.functional as F
from .nvrtc import expose_nvrtc_builtins
from .loop_boundary import inject
from .lm_loop import AceLoopedQwen35ForConditionalGeneration, CORE
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration


class AceNativeFlashLoop2(AceLoopedQwen35ForConditionalGeneration):
    """Execute one to three core visits with separate cache slots on the native backbone.

    The first hook saves the prelude's projected write and starts from the position
    table. Later visits reuse that write and retain the previous visit's state.
    The checkpoint selects additive or orthogonal injection.
    """

    def __init__(self, *, vllm_config, prefix="model"):
        compiler_libraries = expose_nvrtc_builtins(vllm_config.model_config.quantization)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._compiler_libraries = compiler_libraries
        if self.depth < 1:
            raise ValueError("The native looped-model adapter needs at least one core visit")
        layers = self.language_model.model.layers
        # Quantized linear kernels (Marlin for compressed-tensors INT4/INT8) repack their
        # weights once in process_weights_after_loading. Repeated core visits must use the
        # very same linear modules as the first visit, or the shared parameters would be
        # repacked twice. Linear layers hold no per-visit state, so reuse is exact.
        from vllm.model_executor.layers.linear import LinearBase

        for index, physical in enumerate(self.layout):
            canonical = self.first_occurrence[physical]
            if index != canonical:
                for name, module in list(layers[canonical].named_modules()):
                    if isinstance(module, LinearBase):
                        layers[index].set_submodule(name, module)
        layers[CORE[0]].register_forward_pre_hook(self.inject, with_kwargs=True)
        for visit in range(1, self.depth):
            layers[CORE[0] + visit * len(CORE)].register_forward_pre_hook(self.reinject, with_kwargs=True)
        # Optional: text rows of the embedding leave the GPU in the music stage (lm_vocab_split).
        self.vocab_split_limit = getattr(vllm_config.model_config.hf_config, "ace_vocab_split_limit", None)
        self.vocab_split = None

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        if self.vocab_split_limit is not None:
            self.split_vocabulary()
        return loaded

    def split_vocabulary(self):
        """Replace the tied 1.07 GiB table by its two halves, before a drafter is loaded."""
        from .lm_vocab_split import VocabSplit, tail_embedding

        causal = self.language_model
        embedding = causal.model.embed_tokens
        table = embedding.weight.data
        self.vocab_split = VocabSplit(table, self.vocab_split_limit, causal.config.vocab_size)
        tail = torch.nn.Parameter(self.vocab_split.tail, requires_grad=False)
        # This class no longer reads the embedding module or the tied head. A drafter
        # without an embedding of its own shares the module and finds the tail rows.
        causal.model.embed_tokens = tail_embedding(tail, self.vocab_split_limit)
        causal.lm_head.weight = tail
        # vLLM keeps other references to the replaced module; it must not keep the table.
        embedding.weight = torch.nn.Parameter(table.new_empty((0, table.shape[1])), requires_grad=False)
        del table
        gc.collect()
        torch.cuda.empty_cache()

    def embed_input_ids(self, input_ids, *args, **kwargs):
        if self.vocab_split is None:
            return super().embed_input_ids(input_ids, *args, **kwargs)
        return self.vocab_split.embed(input_ids)

    def compute_logits(self, hidden_states):
        if self.vocab_split is None:
            return super().compute_logits(hidden_states)
        return self.vocab_split.logits(hidden_states)

    compute_logits_local = compute_logits

    def inject(self, _layer, args, kwargs):
        """First core visit: one pass through the core, keeping what it wrote for later visits."""
        hidden, residual, positions = (kwargs[name] for name in ("hidden_states", "residual", "positions"))
        token_positions = positions[0] if positions.ndim == 2 else positions
        write = F.linear(hidden + residual, self.injection_projection) * self.injection_scale
        self.loop_write = write
        kwargs["hidden_states"] = inject(self.initial_state[token_positions], self.injection_decay, write, self.ortho_eps)
        kwargs["residual"] = None
        return args, kwargs

    def reinject(self, _layer, args, kwargs):
        """Every later core visit: decay the previous visit's output and add the same write."""
        state = kwargs["hidden_states"] + kwargs["residual"]
        kwargs["hidden_states"] = inject(state, self.injection_decay, self.loop_write, self.ortho_eps)
        kwargs["residual"] = None
        return args, kwargs

    def forward(self, *args, **kwargs):
        return Qwen3_5ForConditionalGeneration.forward(self, *args, **kwargs)
