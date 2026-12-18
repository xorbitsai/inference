"""Logit-normal schedule and Euler flow-matching sampler."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LogitNormalSchedule:
  mean: float
  std: float = 1.0
  logsnr_min: float = -15.0
  logsnr_max: float = 18.0

  def __call__(self, t: torch.Tensor) -> torch.Tensor:
    t = t.to(torch.float64)
    z = torch.special.ndtri(t)
    y = self.mean + self.std * z
    t_ = torch.special.expit(y)
    t_ = 1 - t_
    t_min = 1.0 / (1 + math.exp(0.5 * self.logsnr_max))
    t_max = 1.0 / (1 + math.exp(0.5 * self.logsnr_min))
    return t_.clamp(t_min, t_max).to(torch.float32)


def get_schedule_for_resolution(
  image_resolution: tuple[int, int],
  known_resolution: tuple[int, int] = (512, 512),
  known_mean: float = 1.0,
  std: float = 1.0,
  alpha: float = 0.5,
) -> LogitNormalSchedule:
  """Resolution-aware schedule used at eval time.

  The mean is shifted by ``alpha * log(num_pixels / known_pixels)``.
  """
  num_pixels = image_resolution[0] * image_resolution[1]
  known_pixels = known_resolution[0] * known_resolution[1]
  mean = known_mean + alpha * math.log(num_pixels / known_pixels)
  return LogitNormalSchedule(mean=mean, std=std)


def make_step_intervals(num_steps: int) -> torch.Tensor:
  """Default linear step schedule."""
  return torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float32)


@dataclass(frozen=True, kw_only=True)
class CfgFreeSamplerParameters:
  """Sampling hyperparameters for a named Ideogram 4.6 dev preset.

  ``mu``, ``std`` and ``alpha`` are passed to ``get_schedule_for_resolution``
  (as ``known_mean``, ``std`` and ``alpha`` respectively).

  See ``ideogram4.sampler_configs.PRESETS_4_6`` for the named preset registry.
  """

  num_steps: int
  mu: float
  std: float
  alpha: float
