"""The looped language model on the fused ROCm Qwen3.5 backbone."""

from contextlib import contextmanager
import math
import re
from pathlib import Path

from ...lm.loop_config import ortho_epsilon
from .loop_boundary import inject

import torch
import torch.nn.functional as F
from .lm_loop import CORE, logical_layers


@contextmanager
def backbone_class(module, replacement):
    """Build the wrapper with the loop backbone in place of the module's Qwen3_5Model."""
    original = module.Qwen3_5Model
    module.Qwen3_5Model = replacement
    try:
        yield
    finally:
        module.Qwen3_5Model = original


def loop_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
    """Native backbone forward with the loop boundaries inline (TP1, no PP)."""
    if intermediate_tensors is not None:
        raise ValueError("Pipeline parallelism is outside the looped-model adapters")
    hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
    residual = None
    token_positions = positions[0] if positions.ndim == 2 else positions
    aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden, residual)
    write = None
    for index, layer in enumerate(self.layers):
        if index in self.loop_visit_starts:
            if write is None:
                write = F.linear(hidden + residual, self.loop_projection) * self.loop_scale
                state = self.loop_initial_state[token_positions]
            else:
                state = hidden + residual
            hidden, residual = inject(state, self.loop_decay, write, self.loop_ortho_eps), None
        hidden, residual = layer(positions=positions, hidden_states=hidden, residual=residual)
        self._maybe_add_hidden_state(aux_hidden_states, index + 1, hidden, residual)
    hidden = self.loop_final_norm(hidden, residual)
    if aux_hidden_states:
        return hidden, aux_hidden_states
    return hidden


def share_processed_weights(decoder):
    """Point repeated core visits at the first visit's processed parameters.

    The wrappers share parameter objects across logical layers before loading,
    which satisfies the loader's "every parameter loaded" check. Quantized
    linear kernels then repack weights in process_weights_after_loading and
    install new parameter objects on the first visit's modules; the repeated
    visits would keep the unprocessed originals. After processing, re-register the
    first visit's current parameters and buffers on every repeated visit. For
    BF16 the objects are already identical, so this changes nothing.
    """
    layout = logical_layers(decoder.loop_depth)
    first = {physical: layout.index(physical) for physical in set(layout)}
    for index, physical in enumerate(layout):
        canonical = first[physical]
        if index == canonical:
            continue
        source, target = decoder.layers[canonical], decoder.layers[index]
        for name, value in source.named_parameters():
            module_name, _, attr = name.rpartition(".")
            target.get_submodule(module_name).register_parameter(attr, value)
        for name, value in source.named_buffers():
            module_name, _, attr = name.rpartition(".")
            owner = target.get_submodule(module_name)
            if attr in owner._buffers:
                owner._buffers[attr] = value
    decoder.loop_weights_shared = True


def skip_shared_weight_processing(layer):
    """Repeated core visits must not post-process the parameters they share.

    Quantized linear kernels transform weights in process_weights_after_loading
    by assigning ``param.data`` in place (the ROCm Triton W4A16 kernel repacks
    [N, K/8] to [K, N/8]). The repeated visit shares the first visit's parameter
    objects, so processing it as well transforms the same tensor twice
    (27765: [8192, 256] -> [2048, 1024] -> [8192, 256]). The first visit's
    processing already covers the shared objects.
    """
    from vllm.model_executor.layers.linear import LinearBase

    for module in layer.modules():
        method = getattr(module, "quant_method", None)
        if isinstance(module, LinearBase) and method is not None:
            method.process_weights_after_loading = lambda _layer: None


def attach_loop(decoder, owner):
    """Give the backbone the owner's loop buffers (same tensors) and visit starts."""
    depth = (len(decoder.layers) - 16) // len(CORE)
    if depth < 1 or len(decoder.layers) != 16 + depth * len(CORE):
        raise ValueError("Unexpected Flash logical layer count")
    decoder.loop_visit_starts = frozenset(CORE[0] + visit * len(CORE) for visit in range(depth))
    decoder.loop_depth = depth
    decoder.loop_ortho_eps = owner.ortho_eps
    decoder.loop_weights_shared = False
    for name, source in (
        ("loop_projection", "injection_projection"),
        ("loop_scale", "injection_scale"),
        ("loop_decay", "injection_decay"),
        ("loop_initial_state", "initial_state"),
    ):
        decoder.register_buffer(name, getattr(owner, source), persistent=False)


# ---------------------------------------------------------------- generic (torch.compile)

try:  # The ROCm backbone is available in ROCm builds of vLLM.
    from vllm.models.qwen3_5.amd import model as amd_qwen35  # noqa: E402
except ImportError:
    amd_qwen35 = None


if amd_qwen35 is not None:

    class AmdFlashLoopBackbone(amd_qwen35.Qwen3_5Model):
        """ROCm Qwen3.5 backbone; only forward changes."""

        def loop_final_norm(self, hidden, residual):
            if self.mlp_output_is_partial:
                raise ValueError("TP1 only: the last MLP output must be complete")
            hidden, _ = self.norm(hidden, residual)
            return hidden

        def forward(self, *args, **kwargs):
            # Eager model: the first forward is the profiling run, after weight
            # processing and before CUDA graph capture.
            if not self.loop_weights_shared:
                share_processed_weights(self)
            return loop_forward(self, *args, **kwargs)

    class AceAmdFlashLoop2(amd_qwen35.Qwen3_5ForConditionalGeneration):
        """ROCm Qwen3.5 wrapper with the original adapter's sharing, buffers and remap.

        The sharing, injection loading and weight remap are copied from
        ``AceLoopedQwen35ForConditionalGeneration.__init__`` / ``load_weights``,
        which subclasses the generic wrapper and so cannot be reused here.
        """

        def __init__(self, *, vllm_config, prefix="model"):
            with backbone_class(amd_qwen35, AmdFlashLoopBackbone):
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            decoder = self.language_model.model
            assert isinstance(decoder, AmdFlashLoopBackbone)
            self.depth = (decoder.config.num_hidden_layers - 16) // len(CORE)
            self.layout = logical_layers(self.depth)
            self.first_occurrence = {layer: self.layout.index(layer) for layer in range(24)}
            if len(decoder.layers) != len(self.layout) or vllm_config.parallel_config.world_size != 1:
                raise ValueError("This adapter expects every logical layer on one GPU")
            for index, physical in enumerate(self.layout):
                canonical = self.first_occurrence[physical]
                if index == canonical:
                    continue
                source = dict(decoder.layers[canonical].named_parameters())
                target = decoder.layers[index]
                for name, value in source.items():
                    module_name, _, parameter_name = name.rpartition(".")
                    target.get_submodule(module_name).register_parameter(parameter_name, value)
                skip_shared_weight_processing(target)
            sample = next(decoder.parameters())
            width = decoder.config.hidden_size
            generator = torch.Generator(device=sample.device).manual_seed(42)
            state = torch.randn(
                vllm_config.model_config.max_model_len,
                width,
                dtype=sample.dtype,
                device=sample.device,
                generator=generator,
            ) / math.sqrt(width)
            self.register_buffer("initial_state", state, persistent=False)
            injection_path = getattr(vllm_config.model_config.hf_config, "ace_loop_injection_path", None)
            if injection_path is None:
                raise ValueError("The Flash learned injection path is required")
            from safetensors.torch import load_file

            self.ortho_eps = ortho_epsilon(Path(injection_path).parent)
            weights = load_file(injection_path)
            if set(weights) != {"projection.weight", "log_a", "dt_bias"}:
                raise ValueError("Unexpected Flash injection parameter names")
            projection, log_a, dt_bias = (weights[k] for k in ("projection.weight", "log_a", "dt_bias"))
            if projection.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
                raise ValueError("Flash injection parameter dimensions differ from the decoder")
            self.register_buffer("injection_projection", projection.to(sample), persistent=False)
            self.register_buffer("injection_scale", F.softplus(dt_bias.float()).to(sample), persistent=False)
            self.register_buffer(
                "injection_decay",
                torch.exp(-F.softplus(dt_bias.float()) * log_a.float().exp()).to(sample),
                persistent=False,
            )
            print(f"FLASH_LEARNED_INJECTION_LOADED {injection_path}", flush=True)
            attach_loop(decoder, self)

        def load_weights(self, weights):
            """Load the physical weights once and remap the coda into logical indices."""
            pattern = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..+)$")

            def remap():
                for name, value in weights:
                    match = pattern.match(name)
                    if match is not None:
                        head, index, tail = match.groups()
                        name = f"{head}{self.first_occurrence[int(index)]}{tail}"
                    yield name, value

            return super().load_weights(remap())
