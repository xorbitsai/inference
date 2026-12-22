"""Flash Loop 2 on stock Transformers: the portable baseline for any device it supports.

The vLLM worker (``pytorch/lm.py``) needs Linux vLLM with its Model Runner V2 logits
processor API, and the MLX worker needs Apple silicon. This runtime loads the same released
checkpoint into an ordinary ``Qwen3_5ForCausalLM`` and decodes one token at a time with the
Transformers cache, so it runs wherever Transformers runs: CUDA, ROCm, MPS or the CPU.

It deliberately leaves the attention implementation to Transformers: the checkpoint's
Qwen3.5 text config is used as published, and the library picks its own kernel for the
device (SDPA, FlashAttention or eager) exactly as it does for any other model. Pass
``attn_implementation`` through the usual Transformers environment only if a platform needs it.

The loop is applied the way ``flash_loop.py`` does for mlx-lm: the 24 physical layers become
``8, 8-15 twice, 16-23`` and the learned injection rewrites the hidden state at the start of
each core visit, reusing the first visit's write. Every logical visit keeps its own cache
slot, which is what the Transformers cache indexes by layer.

Sampling is the released recipe of the other runtimes: the window repetition penalty, then
top-k with ties by id, then top-p. This is a correctness and portability baseline, not a
speed one: it decodes with no batching and no speculative draft model.
"""

import argparse
import inspect
import json
import math
from pathlib import Path
import re
from time import perf_counter

from ...lm.loop_config import loop_depth, ortho_epsilon
from ...host.accelerator import enable_gpu_compatibility
from .loop_boundary import inject

# Moore Threads: the compatibility layer must precede the first ``import torch`` below, or
# ``torch.cuda`` never points at the MUSA device.
enable_gpu_compatibility()

import torch
import torch.nn as nn

from ...lm import contract
from ...lm.stages import LMStages, Paused, serve
from ...host.logging_setup import get_logger

log = get_logger("lm/transformers")


# Physical layers of the released Qwen3.5-2B checkpoint and the visits of the Flash loop.
PREFIX = tuple(range(0, 8))
CORE = tuple(range(8, 16))
SUFFIX = tuple(range(16, 24))
CONTEXT = 24576
SAMPLES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
# ``_positions(size, device)`` cache: a stage scores the same number of rows every token.
_POSITIONS = {}


def logical_layout(depth):
    """The physical layer behind each logical visit, as ``flash_loop.py`` builds it."""
    return (*PREFIX, *(CORE * depth), *SUFFIX)


class LoopInjection(nn.Module):
    """The learned boundary of the loop: projection, step width and decay, and the table."""

    def __init__(self, directory, width, context, dtype):
        super().__init__()
        directory = Path(directory)
        self.ortho_eps = ortho_epsilon(directory)
        weights = directory / "weights.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"the loop's injection weights are missing: {weights}")
        from safetensors.torch import load_file

        saved = load_file(str(weights))
        if set(saved) != {"projection.weight", "log_a", "dt_bias"}:
            raise ValueError(f"unexpected Flash injection parameter names in {weights}: {sorted(saved)}")
        projection, log_a, dt_bias = (saved[name] for name in ("projection.weight", "log_a", "dt_bias"))
        if projection.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
            raise ValueError("the Flash injection dimensions differ from the decoder")
        if not all(torch.isfinite(value).all() for value in saved.values()):
            raise ValueError("the saved Flash injection contains nonfinite weights")
        step = torch.nn.functional.softplus(dt_bias.float())
        self.register_buffer("projection", projection.to(dtype).contiguous())
        self.register_buffer("scale", step.to(dtype))
        self.register_buffer("decay", torch.exp(-step * log_a.float().exp()).to(dtype))
        table = directory / "initial_state.safetensors"
        if table.is_file():
            from safetensors.torch import load_file as load_state

            initial = load_state(str(table))["initial_state"]
        else:
            # The released checkpoint carries no table; the reference builds it from this seed
            # exactly as the vLLM adapter does, so both runtimes start from the same state.
            generator = torch.Generator(device="cpu").manual_seed(42)
            initial = torch.randn(context, width, generator=generator) / math.sqrt(width)
        if initial.shape != (context, width):
            raise ValueError(f"the initial loop state must be ({context}, {width}), not {tuple(initial.shape)}")
        self.register_buffer("initial_state", initial.to(dtype).contiguous())
        self.write = None


class Boundary(nn.Module):
    """A core visit preceded by the loop boundary, as ``flash_loop.Boundary`` does it.

    The first visit writes ``P(hidden) * scale`` and starts from the position table; the
    second reuses that write and only decays the hidden state it was given.
    """

    def __init__(self, layer, loop, *, first):
        super().__init__()
        self.layer = layer
        self.loop = loop
        self.first = first

    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, **kwargs):
        loop = self.loop
        if self.first:
            loop.write = (hidden_states @ loop.projection.T) * loop.scale
            length = hidden_states.shape[1]
            # The first token of this call. The model hands every layer the text positions.
            start = int(position_ids[0, 0]) if position_ids is not None else 0
            state = loop.initial_state[start : start + length].to(hidden_states.dtype)
        else:
            if loop.write is None:
                raise RuntimeError("the second core visit ran without the first one in the same forward")
            state = hidden_states
        return self.layer(
            inject(state, loop.decay, loop.write, loop.ortho_eps),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )


def _checkpoint_state(checkpoint, device):
    """Every tensor of the checkpoint's top-level safetensors files, on ``device``."""
    from safetensors.torch import load_file

    shards = sorted(Path(checkpoint).glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no model.safetensors in {checkpoint}")
    state = {}
    for shard in shards:
        state.update(load_file(str(shard), device=str(device)))
    return state


def load_looped_model(checkpoint, *, device, dtype):
    """Build the released text checkpoint as a looped ``Qwen3_5ForCausalLM``.

    The checkpoint is the multimodal Qwen3.5 wrapper's text tower (``model.language_model.*``)
    and carries no vision weights, so the text-only causal class is used and the state dict's
    prefix is dropped. The config is passed unchanged apart from the loop's layer layout, which
    keeps Transformers' own attention-backend selection for the device.
    """
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    checkpoint = Path(checkpoint)
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    options = dict(raw.get("text_config") or raw)
    depth = loop_depth()
    types = options["layer_types"]
    if len(types) != len(PREFIX) + len(CORE) + len(SUFFIX):
        raise ValueError(f"the Flash loop needs the original 24-layer Qwen3.5-2B, not {len(types)} layers")
    layout = logical_layout(depth)
    options["layer_types"] = [types[layer] for layer in layout]
    options["num_hidden_layers"] = len(layout)
    options["dtype"] = dtype
    config = Qwen3_5TextConfig(**options)

    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)

    weights = _checkpoint_state(checkpoint, device)
    prefix = "model.language_model."
    canonical = {physical: layout.index(physical) for physical in layout}
    state, dropped = {}, []
    for name, value in weights.items():
        if name.startswith("model.visual."):
            # A checkpoint saved from the multimodal wrapper: this runtime runs the text tower.
            continue
        if not name.startswith(prefix):
            dropped.append(name)
            continue
        rest = name[len(prefix) :]
        match = re.match(r"layers\.(\d+)\.(.+)$", rest)
        # Only the first visit of a shared core layer is loaded; the second is aliased below.
        key = f"model.layers.{canonical[int(match[1])]}.{match[2]}" if match else f"model.{rest}"
        state[key] = value.to(dtype)
    if dropped:
        raise ValueError(f"the checkpoint holds weights this runtime does not use: {sorted(dropped)[:4]}")
    result = model.load_state_dict(state, strict=False, assign=True)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise ValueError(f"the checkpoint keys do not match Qwen3.5: {sorted(unexpected)[:4]}")

    layers = model.model.layers
    for logical, physical in enumerate(layout):
        first = canonical[physical]
        if logical == first:
            continue
        # The same weights, and the same linear modules, at a second cache slot.
        for name, parameter in layers[first].named_parameters():
            module_name, _, leaf = name.rpartition(".")
            layers[logical].get_submodule(module_name).register_parameter(leaf, parameter)
        for name, buffer in layers[first].named_buffers():
            module_name, _, leaf = name.rpartition(".")
            layers[logical].get_submodule(module_name).register_buffer(leaf, buffer)

    # The checkpoint ties the output head to the embedding and stores one table.
    model.lm_head.weight = model.model.embed_tokens.weight
    # The rotary tables are non-persistent buffers, so a meta build leaves them without data.
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    stray = [name for name, tensor in list(model.named_parameters()) + list(model.named_buffers()) if tensor.is_meta]
    if stray:
        raise RuntimeError(f"the checkpoint left these tensors uninitialized: {stray[:4]}")

    loop = LoopInjection(checkpoint / "loop", config.hidden_size, CONTEXT, dtype)
    # Only the first core layer carries the boundary; the rest of the core is shared as is.
    model.model.layers = nn.ModuleList(
        Boundary(layers[logical], loop, first=logical == canonical[CORE[0]]) if physical == CORE[0] else layers[logical]
        for logical, physical in enumerate(layout)
    )
    model.loop_injection = loop
    model.eval()
    model.requires_grad_(False)
    return model, config


def penalize(logits, history, penalty, window):
    """The Flash window repetition penalty on one row of logits.

    ``history`` is the stage's generated tokens (the prompt never counts). A token's logit is
    multiplied by ``penalty`` once per occurrence among the last ``window`` of them when it is
    negative, and divided otherwise, as in the MLX sampled round and the vLLM processor.

    The occurrences are counted in Python over the window — at most a hundred and twenty-eight
    integers — and only the tokens that occur are read and written back. Counting on the device
    needed ``torch.unique`` to size its output, and that synchronization cost more than the
    rest of the sampler together; counting over the whole score vector put a transcendental on
    every vocabulary item that was multiplied by one anyway.
    """
    if not window or penalty == 1 or not history:
        return logits
    counts = {}
    for token in history[-window:]:
        counts[token] = counts.get(token, 0) + 1
    return _apply_penalty(logits, list(counts), [float(penalty) ** count for count in counts.values()])


def _apply_penalty(logits, tokens, factors):
    """Scale the listed rows of one row of logits: negative ones up, positive ones down."""
    rows = torch.tensor(tokens, dtype=torch.long, device=logits.device)
    factor = torch.tensor(factors, dtype=torch.float32, device=logits.device)
    # float32 factors, as the reference computes them; the result is promoted to match.
    out = logits if logits.dtype == factor.dtype else logits.to(factor.dtype)
    values = out[rows]
    return out.index_put((rows,), torch.where(values < 0, values * factor, values / factor))


def cache_keyword(forward):
    """The keyword ``forward`` takes its cache under.

    Transformers renamed ``past_key_values`` to ``cache`` in 5.24, and the lock file pins 5.20.
    A keyword the model does not know is swallowed by its ``**kwargs``: the model then builds a
    fresh cache on every call, so each token after the prompt is predicted with no context.
    """
    parameters = inspect.signature(forward).parameters
    if "cache" in parameters:
        return "cache"
    if "past_key_values" in parameters:
        return "past_key_values"
    raise TypeError(f"{forward.__qualname__} takes neither `cache` nor `past_key_values`")


def _positions(size, device):
    """A cached ``arange``: the scored rows of a stage do not change between tokens."""
    key = (size, str(device))
    positions = _POSITIONS.get(key)
    if positions is None:
        positions = torch.arange(size, device=device)
        _POSITIONS[key] = positions
    return positions


def truncate(probs, top_p=1.0, top_k=0):
    """Top-k exactly, renormalize, then top-p, with ties kept by lowest token id.

    The rule of the reference decoder, the same as ``sampled_round.truncate`` and vLLM's
    kernels: of the tokens tied at the cut-off value, the lowest ids fill the places left.

    One stable descending sort answers both cuts, because a stable sort keeps equal values in
    ascending id order — the tie rule itself — so the kept set is a prefix of it. Both cuts
    are then comparisons against the cumulative mass, with no host round trip: a single
    ``int(...)`` here used to stop the device part-way through every token.
    """
    size = probs.numel()
    top_p = 1.0 if top_p is None else float(top_p)
    top_k = int(top_k or 0)
    limit = min(top_k, size) if 0 < top_k else size
    if limit == size and top_p >= 1.0:
        return probs
    values, indices = torch.sort(probs, descending=True, stable=True)
    order = _positions(size, probs.device)
    keep = order < limit
    if top_p < 1.0:
        # The token that crosses the threshold is kept, and so is the first one when the
        # nucleus holds less than the threshold's worth of mass on its own.
        before = torch.cumsum(values, 0) - values
        keep = keep & ((before < top_p * values.sum()) | (order == 0))
    kept = values * keep
    out = torch.zeros_like(probs)
    out[indices] = kept / kept.sum()
    return out


class AceMusicFlashTransformersLM(LMStages):
    """Serve the shared stage protocol from a plain Transformers model."""

    # One request at a time: this runtime runs a single sequence without batching.
    max_batch = 1

    def __init__(self, checkpoint, *, device=None, dtype="bfloat16", context=CONTEXT):
        from transformers import AutoTokenizer

        self.dtype = SAMPLES[dtype]
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        )
        checkpoint = Path(checkpoint)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, extra_special_tokens={})
        self.first, self.last = contract.validate_music_tokenizer(self.tokenizer)
        self.think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.text_limit = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.stops = contract.stop_token_ids(self.tokenizer)
        self.cot_stops = contract.cot_stop_token_ids(self.tokenizer)
        self.loop_depth = loop_depth()
        self.context = context
        self.weight_precision = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "FP32"}[self.dtype]
        log.info("building the Flash loop from {} onto {} as {}", checkpoint, self.device, self.weight_precision)
        self.model, self.config = load_looped_model(checkpoint, device=self.device, dtype=self.dtype)
        self.model.to(self.device)
        weights = sum(parameter.numel() * parameter.element_size() for parameter in self.model.parameters())
        log.info(
            "language model ready: {} logical layers over {} physical, {}, {:.2f} GiB of weights on {}, context {}",
            self.config.num_hidden_layers,
            len({*PREFIX, *CORE, *SUFFIX}),
            self.weight_precision,
            weights / 2**30,
            self.device,
            self.context,
        )
        self.cache_keyword = cache_keyword(self.model.forward)
        self.masks = {}

    def mask(self, stage):
        """Tokens the stage may emit, as a boolean row of forbidden ids.

        As on MLX and C++: the plan may write any token but a music token (it ends with
        ``</think>``, a control token above the text limit), the ABC stage only text.
        """
        if stage not in self.masks:
            allowed = torch.ones(self.config.vocab_size, dtype=torch.bool)
            if stage == "plan":
                allowed[self.first : self.last + 1] = False
            elif stage == "abc":
                allowed[self.text_limit :] = False
            elif stage == "music":
                allowed[:] = False
                allowed[self.first : self.last + 1] = True
                for token in self.stops:
                    allowed[token] = True
            self.masks[stage] = (~allowed).to(self.device)
        return self.masks[stage]

    def pick(self, logits, stage, recipe, history, generator):
        """One token from the stage distribution: mask, window penalty, top-k, top-p."""
        logits = logits.masked_fill(self.mask(stage), float("-inf"))
        logits = penalize(logits, history, recipe["penalty"], recipe["window"])
        logits = logits / max(float(recipe["temperature"]), 1e-5)
        probs = torch.softmax(logits, dim=-1)
        probs = truncate(probs, top_p=recipe["top_p"], top_k=recipe["top_k"])
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def sample(self, state: dict, *, seed: int, limit: int, cancel: Path, emit):
        """Prefill the stage's prefix once, then decode one token at a time."""
        from transformers import DynamicCache

        stage = state["stage"]
        prefix = state["prefix"] + state["ids"]
        remaining = min(limit - len(state["ids"]), self.context - len(prefix))
        if remaining <= 0:
            return "length", None
        recipe = self.sampling[stage]
        # The penalty window covers the stage's own tokens, including those of a resumed stage.
        history = list(state["ids"])
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        cache = DynamicCache(config=self.config)
        tokens = torch.tensor([prefix], dtype=torch.long, device=self.device)
        cached = {self.cache_keyword: cache, "use_cache": True, "logits_to_keep": 1}
        prefill_started = perf_counter()
        with torch.inference_mode():
            # Only the last position is sampled: the output head is the whole 1 GiB embedding
            # table, so asking for every prompt position would cost `seq * vocab` logits.
            logits = self.model(input_ids=tokens, **cached).logits[0, -1].float()
            prefill = perf_counter() - prefill_started
            log.info(
                "stage {}: prefilled {} tokens in {:.2f} s ({:.1f} tok/s), {} tokens to generate",
                stage,
                len(prefix),
                prefill,
                len(prefix) / prefill if prefill > 0 else 0.0,
                remaining,
            )
            emit("cache", stage=stage, candidate=len(prefix), hit=None, enabled=False)
            for index in range(remaining):
                if cancel.exists():
                    raise Paused
                token = self.pick(logits, stage, recipe, history, generator)
                history.append(token)
                state["ids"].append(token)
                if stage == "music":
                    codes = contract.raw_music_tokens_from_ids(
                        [token], music_token_id_offset=self.first, music_token_id_max=self.last
                    )
                    state["music_tokens"].extend(codes)
                    emit("delta", stage=stage, ids=[token], music_tokens=codes)
                    if token in self.stops:
                        return "stop", token
                else:
                    text = self.decode(state["ids"])
                    if stage == "abc":
                        if "</abc>" in text:
                            emit("delta", stage=stage, ids=[token], text=text)
                            return "stop", "</abc>"
                        emit("delta", stage=stage, ids=[token], text=text.removesuffix("</abc>"))
                        if token in self.cot_stops:
                            return "stop", token
                    else:
                        emit("delta", stage=stage, ids=[token], text=text)
                        if token in self.cot_stops:
                            return "stop", token
                if index + 1 < remaining:
                    step = torch.tensor([[token]], dtype=torch.long, device=self.device)
                    logits = self.model(input_ids=step, **cached).logits[0, -1].float()
        return "length", None

    def close(self):
        """Release the weights and the device's cached blocks."""
        log.info("releasing the language model weights")
        self.model = None
        self.config = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    """Start the resident Transformers language model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", help="Torch device; defaults to cuda, then mps, then cpu")
    parser.add_argument("--dtype", choices=tuple(SAMPLES), default="bfloat16")
    args = parser.parse_args()
    serve(
        lambda: AceMusicFlashTransformersLM(args.checkpoint, device=args.device, dtype=args.dtype),
        args.checkpoint,
        backend="transformers",
    )


if __name__ == "__main__":
    main()
