# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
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

"""Loader for the Tiny AutoEncoder for Flux.2 (TAEF2).

TAEF2 is the Flux.2 counterpart of madebyollin's TAESD family, distilled from
the official Flux.2 KL-VAE into a lightweight conv stack defined in
``nuwa/models/taesd.py``. It produces an f8c32 latent (8x spatial downsample,
32 channels) — the same latent grid as Flux.2's KL-VAE, just much cheaper to
encode/decode at training time.

This module provides:

- :class:`TAEF2Wrapper` — an ``nn.Module`` adapter that exposes the
  diffusers-style ``encode(x).latent`` / ``decode(z).sample`` interface used
  by ``DreamLiteTrainer._vae_encode``, plus a ``config`` namespace with
  ``scaling_factor`` (and optional ``shift_factor``) so the trainer's
  ``(latent - shift) * scaling`` normalization works unchanged.

- :func:`load_taef2` — convenience constructor used by ``build_vae``.

Latent normalization
--------------------
Official TAEF2 reconstruction code (see ``compare_vae_visual.py``) does **not**
apply any latent normalization — it just feeds the raw latent back to the
decoder. For diffusion training however we want roughly unit-variance latents,
so we plug a measured ``latent_std`` into ``config.scaling_factor`` following
the SDXL / DCAE convention::

    train_latent = (encode(x) - shift_factor) * scaling_factor

With ``scaling_factor = 1 / latent_std`` the training latent has std ≈ 1.

User-measured statistic for our pipeline (ImageNet 512px):
    latent_std ≈ 0.88,  shift = 0
=> ``scaling_factor = 1 / 0.88 ≈ 1.137``.

I/O convention
--------------
- ``encode``: input is in ``[-1, 1]`` (matching every other VAE in this repo,
  including DCAE / SDXL-KL). We internally rescale to ``[0, 1]`` because the
  TAEF2 encoder was distilled with ``[0, 1]`` inputs.
- ``decode``: output is rescaled back to ``[-1, 1]`` and clamped.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import safetensors.torch as stt

from .taesd import TAESD


# Diffusers' state_dict (used by AutoencoderTiny / pretrained safetensors)
# enumerates blocks starting at index 0 inside ``encoder.layers`` /
# ``decoder.layers``; the TAESD ``nn.Sequential`` encoders/decoders use a
# slightly different indexing (decoder is offset by +1 because of the leading
# ``Clamp`` module). This converter mirrors ``compare_vae_visual.py``.
def _convert_diffusers_sd_to_taesd(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        encdec, _layers, index, *suffix = k.split(".")
        offset = 1 if encdec == "decoder" else 0
        out[".".join([encdec, str(int(index) + offset), *suffix])] = v
    return out


class _DotDict(dict):
    """Lightweight ``argparse.Namespace``-like dict that supports attribute access."""

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class TAEF2Wrapper(nn.Module):
    """Diffusers-compatible wrapper around madebyollin's TAEF2.

    Expected by ``DreamLiteTrainer._vae_encode`` (vae_type='taef2'):
        - ``vae.encode(x).latent``         (deterministic; no KL distribution)
        - ``vae.decode(z).sample``         (for inference / debug)
        - ``vae.config.scaling_factor``    (multiplicative latent normalization)
        - ``vae.config.shift_factor``      (optional; defaults to 0.0)
        - ``vae.dtype``                    (so the trainer can ``.to`` images
                                            into the same dtype before encode)
        - ``vae.requires_grad_(False)``    (inherited from ``nn.Module``)
    """

    def __init__(
        self,
        model_path: str,
        scaling_factor: float = 1.137,
        shift_factor: float = 0.0,
        latent_channels: int = 32,
    ) -> None:
        super().__init__()

        # The TAESD module is stateless w.r.t. dtype/device; trainer-side
        # ``.to(dtype=...)`` will cascade into it via ``nn.Module``.
        self.taesd = TAESD(
            encoder_path=None,
            decoder_path=None,
            latent_channels=latent_channels,
            arch_variant="flux_2",
        )
        self._load_weights(model_path)

        # Diffusers-style config namespace consumed by the trainer.
        self.config = _DotDict(
            scaling_factor=float(scaling_factor),
            shift_factor=float(shift_factor),
            latent_channels=int(latent_channels),
        )

    # ------------------------------------------------------------------
    # weight loading
    # ------------------------------------------------------------------
    def _load_weights(self, model_path: str) -> None:
        """Load TAEF2 weights from a directory or a single safetensors/pth file.

        Supported layouts (mirroring ``compare_vae_visual.py``):
          - directory containing ``taef2_encoder.pth`` + ``taef2_decoder.pth``;
          - ``*.safetensors`` (diffusers AutoencoderTiny export, needs key remap);
          - ``*.pth``         (a flat ``state_dict``).
        """
        if os.path.isdir(model_path):
            encoder_path = os.path.join(model_path, "taef2_encoder.pth")
            decoder_path = os.path.join(model_path, "taef2_decoder.pth")
            if not os.path.exists(encoder_path):
                # tolerate slight naming variants, e.g. "taef2-encoder.pth"
                for f in os.listdir(model_path):
                    fl = f.lower()
                    if "encoder" in fl and fl.endswith(".pth"):
                        encoder_path = os.path.join(model_path, f)
                    if "decoder" in fl and fl.endswith(".pth"):
                        decoder_path = os.path.join(model_path, f)
            self.taesd.encoder.load_state_dict(
                torch.load(encoder_path, map_location="cpu", weights_only=True)
            )
            self.taesd.decoder.load_state_dict(
                torch.load(decoder_path, map_location="cpu", weights_only=True)
            )
            return

        if model_path.endswith(".safetensors"):
            self.taesd.load_state_dict(
                _convert_diffusers_sd_to_taesd(stt.load_file(model_path))
            )
            return

        if model_path.endswith(".pth"):
            self.taesd.load_state_dict(
                torch.load(model_path, map_location="cpu", weights_only=True)
            )
            return

        raise ValueError(
            f"TAEF2: unrecognized weight path '{model_path}'. "
            f"Expected a directory containing taef2_encoder.pth + taef2_decoder.pth, "
            f"a *.safetensors file, or a *.pth file."
        )

    # ------------------------------------------------------------------
    # convenience properties
    # ------------------------------------------------------------------
    @property
    def dtype(self) -> torch.dtype:
        # Read from a real parameter so it tracks ``self.to(dtype=...)``.
        return next(self.taesd.parameters()).dtype

    # ------------------------------------------------------------------
    # diffusers-style API
    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> Any:
        """Encode pixel tensor in ``[-1, 1]`` -> latent ``[B, 32, H/8, W/8]``.

        Returns an object exposing ``.latent`` (tensor), matching DCAE's
        ``EncoderOutput``-style API used by the trainer.
        """
        # [-1, 1] -> [0, 1] -> encoder; cast back to caller dtype.
        x_in = x.to(self.dtype).mul(0.5).add(0.5)
        latent = self.taesd.encoder(x_in).to(x.dtype)
        return _DotDict(latent=latent)

    def decode(self, z: torch.Tensor, return_dict: bool = True) -> Any:
        """Decode latent -> pixel tensor in ``[-1, 1]`` (clamped)."""
        out = self.taesd.decoder(z.to(self.dtype)).mul(2).sub(1).clamp(-1, 1).to(z.dtype)
        if return_dict:
            return _DotDict(sample=out)
        return (out,)


def load_taef2(
    model_path: str,
    scaling_factor: float = 1.137,
    shift_factor: float = 0.0,
    latent_channels: int = 32,
) -> TAEF2Wrapper:
    """Build a TAEF2 VAE adapter ready for the diffusers-style trainer."""
    return TAEF2Wrapper(
        model_path=model_path,
        scaling_factor=scaling_factor,
        shift_factor=shift_factor,
        latent_channels=latent_channels,
    )
