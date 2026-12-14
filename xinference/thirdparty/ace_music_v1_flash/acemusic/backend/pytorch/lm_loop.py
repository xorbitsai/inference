"""Physical-to-logical layer mapping and checkpoint loading for the Flash vLLM adapters."""

import math
import re
from pathlib import Path

from ...lm.loop_config import ortho_epsilon

import torch
import torch.nn.functional as F
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration


ARCHITECTURE = "AceLoopedQwen35ForConditionalGeneration"
CORE = tuple(range(8, 16))


def logical_layers(depth):
    """Keep the physical prelude, core and coda fixed across loop depths."""
    return (*range(8), *(CORE * depth), *range(16, 24))


def configure_loop(config, *, depth=5, injection_path=None):
    """Give each logical visit a unique native cache slot before engine setup."""
    # vLLM first calls this on a dummy config to test model_type overrides.
    if not hasattr(config, "text_config"):
        return config
    text = config.text_config
    if text.num_hidden_layers != 24 or len(text.layer_types) != 24:
        raise ValueError("The loop probe requires the original 24-layer Qwen3.5-2B")
    layout = logical_layers(depth)
    types = tuple(text.layer_types)
    text.layer_types = [types[layer] for layer in layout]
    text.num_hidden_layers = len(layout)
    config.architectures = [ARCHITECTURE]
    config.ace_loop_injection_path = injection_path
    return config


class AceLoopedQwen35ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Reuse native Qwen3.5 kernels with shared weights and distinct depth states."""

    def __init__(self, *, vllm_config, prefix="model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        decoder = self.language_model.model
        self.depth = (decoder.config.num_hidden_layers - 16) // len(CORE)
        self.layout = logical_layers(self.depth)
        self.first_occurrence = {layer: self.layout.index(layer) for layer in range(24)}
        if len(decoder.layers) != len(self.layout) or vllm_config.parallel_config.world_size != 1:
            raise ValueError("This probe expects every logical layer on one GPU")
        for index, physical in enumerate(self.layout):
            canonical = self.first_occurrence[physical]
            if index == canonical:
                continue
            source = dict(decoder.layers[canonical].named_parameters())
            target = decoder.layers[index]
            for name, value in source.items():
                module_name, _, parameter_name = name.rpartition(".")
                target.get_submodule(module_name).register_parameter(parameter_name, value)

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
        # The loop state starts from an identity projection with e^-1 decay.
        # A fixed table keeps a position's random initial state stable across cache reuse.
        self.register_buffer("initial_state", state, persistent=False)
        self.register_buffer(
            "injection_projection",
            torch.eye(width, device=sample.device, dtype=sample.dtype),
            persistent=False,
        )
        injection_path = getattr(vllm_config.model_config.hf_config, "ace_loop_injection_path", None)
        self.ortho_eps = ortho_epsilon(Path(injection_path).parent) if injection_path else None
        scale = torch.ones(width, dtype=sample.dtype, device=sample.device)
        decay = torch.full_like(scale, math.exp(-1.0))
        if injection_path is not None:
            from safetensors.torch import load_file

            weights = load_file(injection_path)
            if set(weights) != {"projection.weight", "log_a", "dt_bias"}:
                raise ValueError("Unexpected Flash injection parameter names")
            projection, log_a, dt_bias = (weights[k] for k in ("projection.weight", "log_a", "dt_bias"))
            if projection.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
                raise ValueError("Flash injection parameter dimensions differ from the decoder")
            if not all(torch.isfinite(value).all() for value in weights.values()):
                raise ValueError("The saved Flash injection contains nonfinite weights")
            scale = F.softplus(dt_bias.float()).to(sample)
            decay = torch.exp(-F.softplus(dt_bias.float()) * log_a.float().exp()).to(sample)
            self.injection_projection.copy_(projection)
            print(f"FLASH_LEARNED_INJECTION_LOADED {injection_path}", flush=True)
        self.register_buffer("injection_scale", scale, persistent=False)
        self.register_buffer("injection_decay", decay, persistent=False)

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
