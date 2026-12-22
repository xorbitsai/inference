from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def diff_snapback(
  output: Image.Image,
  reference: Image.Image,
  mask: Image.Image | None = None,
  *,
  change_thr: float = CHANGE_THRESHOLD,
  blur: float = BLUR,
  feather: float = FEATHER,
  shade_match: bool = True,
  change_reference: Image.Image | None = None,
) -> Image.Image:
  """Restore the pixels of output that the edit did not change from reference."""
  out = np.asarray(output.convert("RGB"), np.float32)
  ref_img = reference.convert("RGB")
  if ref_img.size != output.size:
    ref_img = ref_img.resize(output.size, Image.Resampling.LANCZOS)
  ref = np.asarray(ref_img, np.float32)

  cref_img = (change_reference or reference).convert("RGB")
  if cref_img.size != output.size:
    cref_img = cref_img.resize(output.size, Image.Resampling.LANCZOS)
  cref = np.asarray(cref_img, np.float32)

  d: NDArray[Any] = np.abs(out - cref).mean(-1)
  if blur > 0:
    d = cv2.GaussianBlur(d, (0, 0), blur)
  core: NDArray[Any] = d >= change_thr
  if mask is not None:
    m = mask.convert("L")
    if m.size != output.size:
      m = m.resize(output.size, Image.Resampling.NEAREST)
    core = core | (np.asarray(m) > 127)
  core = core.astype(np.uint8)

  if feather > 0:
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    a = np.clip(1.0 - dist / feather, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
  else:
    a = core.astype(np.float32)

  if shade_match and core.any():
    ksz = 2 * max(int(round(feather)), 1) + 1
    ring = cv2.dilate(
      core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    ).astype(bool) & ~core.astype(bool)
    if ring.sum() > 50:
      lo_lab = _to_lab(out.astype(np.uint8))
      lr_lab = _to_lab(ref.astype(np.uint8))
      for c in range(3):
        lo_lab[..., c] += float(
          lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean()
        )
      out = np.asarray(_from_lab(lo_lab), np.float32)

  a = a[..., None]
  res = ref * (1 - a) + out * a
  return Image.fromarray(res.clip(0, 255).astype(np.uint8))


def _to_lab(rgb_uint8: NDArray[Any]) -> NDArray[Any]:
  return np.asarray(
    cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
  )


def _from_lab(lab: NDArray[Any]) -> NDArray[Any]:
  rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
  return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))
