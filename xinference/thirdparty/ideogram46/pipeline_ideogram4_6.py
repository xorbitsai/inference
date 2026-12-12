# Modified for Xinference to use relative imports.

"""Pipeline for Ideogram 4.6 dev"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from posixpath import dirname as _posix_dirname, join as _posix_join
from typing import Optional, Sequence

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from .autoencoder import (
  AutoEncoder,
  AutoEncoderParams,
  convert_diffusers_state_dict,
)
from .caption_verifier import CaptionVerifier
from .constants import (
  IMAGE_POSITION_OFFSET,
  INPUT_IMAGE_LATENT_INDICATOR,
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
  SEQUENCE_PADDING_INDICATOR,
  QWEN3_VL_ACTIVATION_LAYERS,
)
from .latent_norm import get_latent_norm
from .modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
from .quantized_loading import (
  FP8_TEXT_ENCODER_CONFIG_FLAG,
  is_bnb4bit_state_dict,
  is_fp8_state_dict,
  load_bnb4bit_state_dict,
  load_fp8_state_dict,
  swap_linears_to_bnb4bit,
  swap_linears_to_fp8,
)
from .scheduler import (
  LogitNormalSchedule,
  get_schedule_for_resolution,
  make_step_intervals,
)
from .snapback import diff_snapback


ReferenceImages = Optional[Sequence[Sequence[Image.Image]]]

# Raised when a component file is absent, whether the weights source is a hub
# repo (EntryNotFoundError) or a local directory (FileNotFoundError).
_WEIGHTS_FILE_NOT_FOUND = (EntryNotFoundError, FileNotFoundError)


def _resolve_weights_file(repo_or_path: str, filename: str) -> str:
  if os.path.isdir(repo_or_path):
    local_path = os.path.join(repo_or_path, filename)
    if not os.path.exists(local_path):
      raise FileNotFoundError(f"{filename} not found under {repo_or_path}")
    return local_path
  return hf_hub_download(repo_id=repo_or_path, filename=filename)


def _load_subfolder_state_dict(
  repo_id: str, subfolder: str, basename: str
) -> dict[str, torch.Tensor]:
  """Download a component's weights, whether sharded (index) or a single file.

  ``basename`` is the safetensors stem (``model`` for transformers components,
  ``diffusion_pytorch_model`` for diffusers ones).
  """
  prefix = f"{subfolder}/" if subfolder else ""
  index_filename = f"{prefix}{basename}.safetensors.index.json"
  try:
    return _load_sharded_state_dict(repo_id, index_filename)
  except _WEIGHTS_FILE_NOT_FOUND:
    single_path = _resolve_weights_file(repo_id, f"{prefix}{basename}.safetensors")
    return load_file(single_path)


def _load_fp8_text_encoder(
  repo_id: str,
  device: torch.device,
  dtype: torch.dtype,
  *,
  text_encoder_subfolder: str,
):
  """Rebuild the text encoder from its config and load weight-only FP8 weights.

  transformers' ``from_pretrained`` can't read our float8 layout, so we
  instantiate the architecture with ``from_config`` (which also computes the
  non-persistent buffers such as rotary caches), swap the quantized Linears, and
  load the FP8 state dict with ``assign=True``.
  """
  config = AutoConfig.from_pretrained(
    repo_id, subfolder=text_encoder_subfolder, trust_remote_code=True
  )
  model = AutoModel.from_config(config, trust_remote_code=True)
  state_dict = _load_subfolder_state_dict(repo_id, text_encoder_subfolder, "model")
  swap_linears_to_fp8(model, state_dict, compute_dtype=dtype)
  # assign=True so unquantized params take the loaded dtype and the computed
  # rotary buffers (absent from the checkpoint) survive; tied weights, if any,
  # surface as benign missing keys.
  load_fp8_state_dict(
    model, state_dict, device=device, dtype=dtype, assign=True, strict=False
  )
  model.eval()
  return model


def _load_qwen3_vl(
  repo_id: str,
  device: torch.device,
  dtype: torch.dtype,
  *,
  tokenizer_subfolder: str | None = None,
  text_encoder_subfolder: str | None = None,
):
  """Load the Qwen3-VL tokenizer + model, optionally from named subfolders of ``repo_id``.

  When the weights are published in diffusers layout the tokenizer lives at ``tokenizer/``
  and the model at ``text_encoder/`` within the same repo as the transformer weights, so
  there is no need to fetch them from a separate upstream repo.

  If the saved ``text_encoder/config.json`` carries a ``quantization_config`` (e.g.
  a bitsandbytes 4-bit checkpoint), transformers handles the bnb placement via
  ``device_map`` and we skip the explicit ``.to(device)`` move afterwards.
  """
  tokenizer_kwargs = {"subfolder": tokenizer_subfolder} if tokenizer_subfolder else {}
  model_kwargs = {"subfolder": text_encoder_subfolder} if text_encoder_subfolder else {}
  tokenizer = AutoTokenizer.from_pretrained(repo_id, **tokenizer_kwargs)

  cfg_path = _resolve_weights_file(
    repo_id,
    f"{text_encoder_subfolder}/config.json"
    if text_encoder_subfolder
    else "config.json",
  )
  with open(cfg_path) as f:
    cfg_data = json.load(f)
  is_quantized = "quantization_config" in cfg_data
  is_fp8 = bool(cfg_data.get(FP8_TEXT_ENCODER_CONFIG_FLAG, False))

  if is_fp8:
    model = _load_fp8_text_encoder(
      repo_id,
      device,
      dtype,
      text_encoder_subfolder=text_encoder_subfolder or "",
    )
  elif is_quantized:
    model = AutoModel.from_pretrained(
      repo_id,
      torch_dtype=dtype,
      trust_remote_code=True,
      device_map={"": device},
      **model_kwargs,
    )
    model.eval()
  else:
    model = AutoModel.from_pretrained(
      repo_id, torch_dtype=dtype, trust_remote_code=True, **model_kwargs
    )
    model.to(device)
    model.eval()
  return tokenizer, model


def _fuse_diffusers_attention_keys(
  state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
  """Map diffusers split-attention keys back to this module's fused layout.

  ``diffusers.Ideogram46Transformer2DModel`` checkpoints store ``to_q``/``to_k``/``to_v``
  and ``to_out.0``; ``Ideogram4_6Transformer`` fuses the first three into
  ``attention.qkv`` (row order [q; k; v]) and names the output projection
  ``attention.o``. All other keys are identical. Fused checkpoints pass through
  unchanged.
  """
  if not any(key.endswith(".attention.to_q.weight") for key in state_dict):
    return state_dict
  if is_bnb4bit_state_dict(state_dict) or is_fp8_state_dict(state_dict):
    raise ValueError(
      "Quantized checkpoints with split q/k/v projections cannot be re-fused "
      "tensor-wise; publish quantized 4.6 weights in the fused layout instead."
    )

  converted: dict[str, torch.Tensor] = {}
  split_qkv: dict[str, dict[str, torch.Tensor]] = {}
  for key, value in state_dict.items():
    for part in ("to_q", "to_k", "to_v"):
      suffix = f".attention.{part}.weight"
      if key.endswith(suffix):
        split_qkv.setdefault(key[: -len(suffix)], {})[part] = value
        break
    else:
      if key.endswith(".attention.to_out.0.weight"):
        converted[key[: -len(".to_out.0.weight")] + ".o.weight"] = value
      else:
        converted[key] = value
  for base, parts in split_qkv.items():
    missing = sorted({"to_q", "to_k", "to_v"} - parts.keys())
    if missing:
      raise KeyError(f"{base} is missing the split projections {missing}")
    converted[base + ".attention.qkv.weight"] = torch.cat(
      [parts["to_q"], parts["to_k"], parts["to_v"]], dim=0
    )
  return converted


def _build_transformer(
  transformer_config: "Ideogram4_6Config",
  state_dict: dict[str, torch.Tensor],
  device: torch.device,
  dtype: torch.dtype,
) -> "Ideogram4_6Transformer":
  state_dict = _fuse_diffusers_attention_keys(state_dict)
  model = Ideogram4_6Transformer(transformer_config)
  rotary_inv_freq = model.rotary_emb.inv_freq.clone()
  if is_bnb4bit_state_dict(state_dict):
    if device.type != "cuda":
      raise ValueError(f"bnb 4-bit weights require a CUDA device, got device={device}")
    swap_linears_to_bnb4bit(model, state_dict, compute_dtype=dtype)
    load_bnb4bit_state_dict(model, state_dict, device=device, dtype=dtype)
  elif is_fp8_state_dict(state_dict):
    # Weight-only FP8: cast the unquantized params to the compute dtype first,
    # then swap in Fp8Linear layers (which keep their weights as float8).
    model.to(dtype)
    swap_linears_to_fp8(model, state_dict, compute_dtype=dtype)
    load_fp8_state_dict(model, state_dict, device=device, dtype=dtype)
  else:
    model.load_state_dict(state_dict)
    model.to(device=device, dtype=dtype)
  # Casting the model to bfloat16 also rounds the rotary frequency table, and
  # image positions start at 65536, so their angles come out wrong. Put the
  # float32 table back.
  model.rotary_emb.inv_freq = rotary_inv_freq.to(device)
  model.eval()
  return model


def _load_autoencoder(weights_path: str, device: torch.device, dtype: torch.dtype):
  ae = AutoEncoder(AutoEncoderParams())
  state_dict = convert_diffusers_state_dict(load_file(weights_path))
  ae.load_state_dict(state_dict)
  ae.to(device=device, dtype=dtype)
  ae.eval()
  return ae


def _load_sharded_state_dict(
  repo_id: str, index_filename: str
) -> dict[str, torch.Tensor]:
  """Download a sharded safetensors checkpoint and merge it into one state dict.

  ``index_filename`` is the path of the safetensors index file inside the repo
  (e.g. ``conditional_model/model.safetensors.index.json``). Shard filenames in
  the index are interpreted relative to that index's directory, matching the
  layout written by ``huggingface_hub.save_torch_state_dict``.
  """
  index_path = _resolve_weights_file(repo_id, index_filename)
  with open(index_path) as f:
    index = json.load(f)
  weight_map: dict[str, str] = index["weight_map"]
  shard_dir = _posix_dirname(index_filename)
  shard_filenames = sorted(set(weight_map.values()))

  state_dict: dict[str, torch.Tensor] = {}
  for shard in shard_filenames:
    shard_repo_path = _posix_join(shard_dir, shard) if shard_dir else shard
    shard_path = _resolve_weights_file(repo_id, shard_repo_path)
    state_dict.update(load_file(shard_path))
  return state_dict


def _load_indexed_or_single_state_dict(
  repo_id: str, index_filename: str
) -> dict[str, torch.Tensor]:
  """Load a component whether published as a sharded index or a single file.

  Some repos publish each component as a single ``.safetensors`` file rather
  than a sharded checkpoint with an ``.index.json``. Try the index first and
  fall back to the single file (the index filename with ``.index.json``
  dropped) when it isn't present.
  """
  try:
    return _load_sharded_state_dict(repo_id, index_filename)
  except _WEIGHTS_FILE_NOT_FOUND:
    single_filename = index_filename.removesuffix(".index.json")
    single_path = _resolve_weights_file(repo_id, single_filename)
    return load_file(single_path)


@dataclass
class Ideogram4_6PipelineConfig:
  weights_repo: str = "ideogram-ai/Ideogram-4.6-dev"
  conditional_index_filename: str = (
    "transformer/diffusion_pytorch_model.safetensors.index.json"
  )
  autoencoder_filename: str = "vae/diffusion_pytorch_model.safetensors"
  text_encoder_subfolder: str = "text_encoder"
  tokenizer_subfolder: str = "tokenizer"
  patch_size: int = 2
  reference_patch_size: int = 4
  ae_scale_factor: int = 8
  max_text_tokens: int = 2048
  max_reference_tokens: int = 20480
  # A larger reference image is downscaled to this many pixels.
  max_reference_pixels: int = 4096 * 4096
  # Sizes the model supports, for the output image and for each reference image.
  min_image_side: int = 256
  max_image_side: int = 8192
  max_image_pixels: int = 4096 * 4096
  max_aspect_ratio: float = 6.0


def _check_image_size(
  config: Ideogram4_6PipelineConfig, name: str, width: int, height: int
) -> None:
  """Raise if a (width, height) is outside the sizes the model supports."""
  if (
    min(width, height) < config.min_image_side
    or max(width, height) > config.max_image_side
    or width * height > config.max_image_pixels
    or max(width, height) > config.max_aspect_ratio * min(width, height)
  ):
    raise ValueError(
      f"{name} is {width}x{height} (width x height), outside the sizes the model "
      f"supports: each side from {config.min_image_side} to {config.max_image_side} "
      f"pixels, at most {config.max_image_pixels} pixels in total and an aspect ratio "
      f"of at most {config.max_aspect_ratio:g}:1"
    )


def _snap_reference_size(
  config: Ideogram4_6PipelineConfig, size: tuple[int, int]
) -> tuple[int, int]:
  """Snap a reference image's (width, height) to the reference token grid.

  Both sides become multiples of ``ae_scale_factor * reference_patch_size``.
  """
  pixels_per_side = config.ae_scale_factor * config.reference_patch_size
  width, height = size
  scale = min(1.0, (config.max_reference_pixels / float(width * height)) ** 0.5)
  new_width = max(
    pixels_per_side, int(width * scale) // pixels_per_side * pixels_per_side
  )
  new_height = max(
    pixels_per_side, int(height * scale) // pixels_per_side * pixels_per_side
  )
  return new_width, new_height


def _size_from_references(reference_images: list[list[Image.Image]]) -> tuple[int, int]:
  """The (width, height) every prompt's first reference image has.

  Used as the output size when the caller gives none, so an edit comes back at
  the size of the image it edits.
  """
  if not reference_images or not all(reference_images):
    raise ValueError(
      "height and width are required for prompts without reference images"
    )
  sizes = {images[0].size for images in reference_images}
  if len(sizes) > 1:
    raise ValueError(
      "height and width are required when the prompts' first reference images "
      f"differ in size: {sorted(sizes)}"
    )
  return sizes.pop()


def _check_reference_sizes(
  config: Ideogram4_6PipelineConfig, images: Sequence[Image.Image]
) -> list[tuple[int, int]]:
  """Check one prompt's reference images; return their sizes snapped to the token grid."""
  pixels_per_side = config.ae_scale_factor * config.reference_patch_size
  sizes = [_snap_reference_size(config, image.size) for image in images]
  for i, (image, (w, h)) in enumerate(zip(images, sizes)):
    original = f"{image.size[0]}x{image.size[1]}"
    _check_image_size(config, f"reference image {i} ({original} before resizing)", w, h)
  num_tokens = sum((w // pixels_per_side) * (h // pixels_per_side) for w, h in sizes)
  if num_tokens > config.max_reference_tokens:
    raise ValueError(
      f"{len(images)} reference image(s) need {num_tokens} tokens at sizes {sizes}, "
      f"exceeding max_reference_tokens={config.max_reference_tokens}"
    )
  return sizes


def check_sizes(
  reference_images: ReferenceImages = None,
  *,
  height: int | None = None,
  width: int | None = None,
  config: Optional[Ideogram4_6PipelineConfig] = None,
) -> tuple[int, int]:
  """Check the output size and the reference images' sizes without loading the model.

  Raises ``ValueError`` for any size ``Ideogram4_6Pipeline.__call__`` would
  reject, so a caller can fail fast, before loading weights or running a magic
  prompt. ``reference_images`` takes one list per prompt, as the pipeline does.
  Returns the (width, height) the image will be generated at.
  """
  config = config or Ideogram4_6PipelineConfig()
  per_prompt = [list(images) for images in reference_images or []]
  if (height is None) != (width is None):
    raise ValueError("pass both height and width, or neither")
  if height is None or width is None:
    width, height = _snap_reference_size(config, _size_from_references(per_prompt))
  pixels_per_side = config.patch_size * config.ae_scale_factor
  if height % pixels_per_side != 0 or width % pixels_per_side != 0:
    raise ValueError(
      f"height and width must be multiples of {pixels_per_side}; got {width}x{height}"
    )
  _check_image_size(config, "the output image", width, height)
  for images in per_prompt:
    _check_reference_sizes(config, images)
  return width, height


class Ideogram4_6Pipeline:
  """Ideogram 4.6 dev text-to-image and image-to-image pipeline.

  Sampling runs one transformer pass per step, without classifier-free guidance.
  """

  def __init__(
    self,
    conditional_transformer: Ideogram4_6Transformer,
    text_encoder,
    text_tokenizer,
    autoencoder,
    config: Ideogram4_6PipelineConfig,
    device: torch.device,
    dtype: torch.dtype,
  ) -> None:
    self.conditional_transformer = conditional_transformer
    self.text_encoder = text_encoder
    self.text_tokenizer = text_tokenizer
    self.autoencoder = autoencoder
    self.config = config
    self.device = device
    self.dtype = dtype
    self.caption_verifier = CaptionVerifier()

    shift, scale = get_latent_norm()
    self.latent_shift = shift.to(device)
    self.latent_scale = scale.to(device)

  @classmethod
  def from_pretrained(
    cls,
    *,
    config: Optional[Ideogram4_6PipelineConfig] = None,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    transformer_config: Optional[Ideogram4_6Config] = None,
  ) -> "Ideogram4_6Pipeline":
    config = config or Ideogram4_6PipelineConfig()
    transformer_config = transformer_config or Ideogram4_6Config()
    device = torch.device(device)

    conditional_state_dict = _load_indexed_or_single_state_dict(
      config.weights_repo, config.conditional_index_filename
    )
    autoencoder_weights = _resolve_weights_file(
      config.weights_repo, config.autoencoder_filename
    )

    conditional_transformer = _build_transformer(
      transformer_config, conditional_state_dict, device, dtype
    )
    del conditional_state_dict

    text_tokenizer, text_encoder = _load_qwen3_vl(
      config.weights_repo,
      device,
      dtype,
      tokenizer_subfolder=config.tokenizer_subfolder,
      text_encoder_subfolder=config.text_encoder_subfolder,
    )
    autoencoder = _load_autoencoder(autoencoder_weights, device, dtype)

    return cls(
      conditional_transformer=conditional_transformer,
      text_encoder=text_encoder,
      text_tokenizer=text_tokenizer,
      autoencoder=autoencoder,
      config=config,
      device=device,
      dtype=dtype,
    )

  def _tokenize(
    self, prompt: str, *, add_generation_prompt: bool
  ) -> tuple[torch.Tensor, int]:
    """Build chat-formatted token ids for a single prompt."""
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if add_generation_prompt:
      text += "<|im_start|>assistant\n"
    encoded = self.text_tokenizer(text, return_tensors="pt", add_special_tokens=False)
    token_ids = encoded["input_ids"][0]
    num_text_tokens = int(token_ids.shape[0])
    if num_text_tokens > self.config.max_text_tokens:
      raise ValueError(
        f"prompt has {num_text_tokens} tokens, exceeds max_text_tokens={self.config.max_text_tokens}"
      )
    return token_ids, num_text_tokens

  @property
  def _ae_channels(self) -> int:
    return self.conditional_transformer.config.in_channels // self.config.patch_size**2

  @property
  def _reference_latent_dim(self) -> int:
    return self._ae_channels * self.config.reference_patch_size**2

  @property
  def _reference_pixels_per_side(self) -> int:
    """Pixels along one side covered by a single reference token."""
    return self.config.ae_scale_factor * self.config.reference_patch_size

  def _check_image_size(self, name: str, width: int, height: int) -> None:
    """Raise if a (width, height) is outside the sizes the model supports."""
    _check_image_size(self.config, name, width, height)

  def _snap_reference_size(self, size: tuple[int, int]) -> tuple[int, int]:
    return _snap_reference_size(self.config, size)

  def _encode_reference_image(self, image: Image.Image):
    """Encode one reference image into latents."""
    image = image.convert("RGB")
    target_size = self._snap_reference_size(image.size)
    if target_size != image.size:
      warnings.warn(
        f"reference image {image.size} resized to {target_size}: sides must be "
        f"multiples of {self._reference_pixels_per_side} and cover at most "
        f"max_reference_pixels={self.config.max_reference_pixels}",
        stacklevel=3,
      )
      image = image.resize(target_size, Image.Resampling.BICUBIC)

    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    pixels = pixels.view(image.size[1], image.size[0], 3)
    x = pixels.permute(2, 0, 1)[None].to(device=self.device, dtype=torch.float32)
    x = x / 127.5 - 1.0

    ae_channels = self._ae_channels
    moments = self.autoencoder.encoder(x.to(self.dtype))
    # The encoder emits mean and logvar concatenated on the channel axis. Only use the mean.
    z = moments[:, :ae_channels].to(torch.float32)

    # The latent statistics are per (patch_size, patch_size, ae_channels) slot, so undo
    # the packing to tile them over the latent grid.
    patch_size = self.config.patch_size
    shift = self.latent_shift.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
    scale = self.latent_scale.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
    _, _, latent_h, latent_w = z.shape
    tiles = (1, latent_h // patch_size, latent_w // patch_size)
    z = (z - shift.repeat(tiles)) / scale.repeat(tiles)

    reference_patch_size = self.config.reference_patch_size
    grid_h = latent_h // reference_patch_size
    grid_w = latent_w // reference_patch_size
    z = z.view(
      1, ae_channels, grid_h, reference_patch_size, grid_w, reference_patch_size
    )
    # (patch row, patch col, channel) fastest-last, matching the packing of the stored
    # latents (and the inverse of ``_decode``).
    z = z.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, self._reference_latent_dim)
    return z, (grid_h, grid_w)

  def _encode_reference_images(self, images: Sequence[Image.Image]):
    """Encode one sample's reference images into concatenated latent tokens + grids."""
    if not images:
      return None, []

    # Checked from the snapped sizes, before paying for the autoencoder.
    _check_reference_sizes(self.config, images)

    latents = []
    grids = []
    for image in images:
      z, grid = self._encode_reference_image(image)
      latents.append(z)
      grids.append(grid)
    return torch.cat(latents, dim=0), grids

  def _reference_position_ids(
    self, grids: list[tuple[int, int]], start_position: int
  ) -> torch.Tensor:
    """(t, h, w) positions for reference tokens, anchored just past the text tokens.

    Reproduces Qwen-VL mRoPE over a ``[vision_start, image tokens] * num_images``
    sequence: each reference's grid starts one position past the previous reference's
    block (the vision_start token consumes that one position), and the whole run is
    translated so the first reference lands on ``start_position``.
    """
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
      offset = next_start + 1
      h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
      w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
      t_idx = torch.zeros_like(h_idx)
      blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
      next_start = offset + max(grid_h, grid_w)
    position_ids = torch.cat(blocks, dim=0)
    return position_ids - int(position_ids.min()) + start_position

  def _build_inputs(
    self,
    prompts: list[str],
    reference_images: list[list[Image.Image]],
    height: int,
    width: int,
  ) -> dict[str, torch.Tensor]:
    """Build the packed sequence (text + reference latent + image tokens) for one batch."""

    tokenized = [
      self._tokenize(p, add_generation_prompt=not images)
      for p, images in zip(prompts, reference_images)
    ]
    batch_size = len(prompts)

    # Pixels along one side covered by a single output image token.
    pixels_per_side = self.config.patch_size * self.config.ae_scale_factor
    if height % pixels_per_side != 0 or width % pixels_per_side != 0:
      raise ValueError(
        f"height/width must be divisible by patch_size*ae_scale_factor={pixels_per_side}"
      )
    self._check_image_size("the output image", width, height)
    grid_h = height // pixels_per_side
    grid_w = width // pixels_per_side
    num_image_tokens = grid_h * grid_w

    encoded_refs = [
      self._encode_reference_images(images) for images in reference_images
    ]
    num_ref_tokens = [
      0 if latents is None else latents.shape[0] for latents, _ in encoded_refs
    ]

    # Conditioning region (text + reference tokens) is left-padded to a common length so
    # samples with differently sized references pack together.
    cond_len = max(
      num_text + num_ref for (_, num_text), num_ref in zip(tokenized, num_ref_tokens)
    )
    total_seq_len = cond_len + num_image_tokens

    # Image position ids (t=0, h, w) offset to keep them disjoint from text and reference
    # positions.
    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    t_idx = torch.zeros_like(h_idx)
    image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

    token_ids = torch.zeros(batch_size, total_seq_len, dtype=torch.long)
    text_position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long)
    position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long)

    segment_ids = torch.full(
      (batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long
    )
    indicator = torch.full(
      (batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long
    )
    ref_latents = torch.zeros(  # type: ignore[call-overload]
      batch_size,
      total_seq_len,
      self._reference_latent_dim,
      dtype=torch.float32,
      device=self.device,
    )

    for b, ((toks, num_text), (ref_z, ref_grids)) in enumerate(
      zip(tokenized, encoded_refs)
    ):
      num_ref = num_ref_tokens[b]
      pad_len = cond_len - num_text - num_ref

      # Layout: [pad_len] [text tokens] [reference latent tokens] [image tokens]
      text_start = pad_len
      ref_start = text_start + num_text
      token_ids[b, text_start:ref_start] = toks
      # Reference and image token slots stay at 0.

      text_pos = torch.arange(num_text)
      text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
      text_position_ids[b, text_start:ref_start] = text_pos_3d
      position_ids[b, text_start:ref_start] = text_pos_3d
      position_ids[b, cond_len:] = image_pos

      indicator[b, text_start:ref_start] = LLM_TOKEN_INDICATOR
      indicator[b, cond_len:] = OUTPUT_IMAGE_INDICATOR

      if num_ref:
        assert ref_z is not None
        # Reference positions continue right after this sample's text positions.
        position_ids[b, ref_start:cond_len] = self._reference_position_ids(
          ref_grids, start_position=num_text
        )
        indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
        ref_latents[b, ref_start:cond_len] = ref_z

      # Segment id 1 for the whole (text + references + image) sample; padding stays -1.
      segment_ids[b, text_start:] = 1

    inputs = {
      "token_ids": token_ids.to(self.device),
      "text_position_ids": text_position_ids.to(self.device),
      "position_ids": position_ids.to(self.device),
      "segment_ids": segment_ids.to(self.device),
      "indicator": indicator.to(self.device),
      "ref_latents": ref_latents,
      "num_image_tokens": num_image_tokens,  # type: ignore[dict-item]
      "grid_h": grid_h,  # type: ignore[dict-item]
      "grid_w": grid_w,  # type: ignore[dict-item]
      "cond_len": cond_len,  # type: ignore[dict-item]
    }
    return inputs  # type: ignore[return-value]

  def _get_qwen3_vl_embeddings(
    self,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pos_2d: torch.Tensor,
  ) -> list[torch.Tensor]:
    language_model = self.text_encoder.language_model

    inputs_embeds = language_model.embed_tokens(token_ids)

    position_ids_4d = pos_2d[None, ...].expand(4, pos_2d.shape[0], -1)
    text_position_ids = position_ids_4d[0]
    mrope_position_ids = position_ids_4d[1:]

    causal_mask = create_causal_mask(
      config=language_model.config,
      inputs_embeds=inputs_embeds,
      attention_mask=attention_mask,
      past_key_values=None,
      position_ids=text_position_ids,
    )
    position_embeddings = language_model.rotary_emb(inputs_embeds, mrope_position_ids)

    tap_set = set(QWEN3_VL_ACTIVATION_LAYERS)
    captured: dict[int, torch.Tensor] = {}
    hidden_states = inputs_embeds
    for layer_idx, decoder_layer in enumerate(language_model.layers):
      hidden_states = decoder_layer(
        hidden_states,
        attention_mask=causal_mask,
        position_ids=text_position_ids,
        past_key_values=None,
        position_embeddings=position_embeddings,
      )
      if layer_idx in tap_set:
        captured[layer_idx] = hidden_states

    return [captured[i] for i in QWEN3_VL_ACTIVATION_LAYERS]

  def _encode_text(
    self,
    token_ids: torch.Tensor,
    text_position_ids: torch.Tensor,
    indicator: torch.Tensor,
  ) -> torch.Tensor:
    """Run Qwen3-VL and stack hidden states from the activation layers.

    Returns a (B, L, hidden_size * num_layers) float32 tensor.
    """
    batch_size, seq_len = token_ids.shape

    # Real text positions are exactly the LLM_TOKEN_INDICATOR positions.
    attention_mask = (indicator == LLM_TOKEN_INDICATOR).to(torch.long)

    pos_2d = text_position_ids[..., 0].contiguous()

    with torch.no_grad():
      selected = self._get_qwen3_vl_embeddings(token_ids, attention_mask, pos_2d)
    stacked = torch.stack(selected, dim=0)  # (num_taps, B, L, H)
    stacked = torch.permute(stacked, (1, 2, 3, 0))
    stacked = stacked.reshape(batch_size, seq_len, -1)

    # Zero out non-LLM positions (left padding) so the transformer only sees real
    # text features at LLM_TOKEN_INDICATOR positions.
    text_mask = attention_mask.to(stacked.dtype).unsqueeze(-1)
    stacked = stacked * text_mask
    return stacked.to(torch.float32)

  def _verify_prompts(
    self, prompts: list[str], *, raise_on_issues: bool = True
  ) -> None:
    """Run each JSON prompt through the caption verifier.

    A prompt that is not a JSON object (it does not start with ``{``) is a
    natural-language prompt: the model accepts those, so it is not checked.

    Raises ``ValueError`` if any prompt has issues. When ``raise_on_issues``
    is False, issues are emitted as warnings instead.
    """
    messages: list[str] = []
    for i, prompt in enumerate(prompts):
      if not prompt.lstrip().startswith("{"):
        continue
      issues = self.caption_verifier.verify_raw(prompt)
      if not issues:
        continue
      messages.append(f"caption verifier flagged prompt[{i}]:\n" + "\n".join(issues))
    if not messages:
      return
    combined = "\n".join(messages)
    if raise_on_issues:
      raise ValueError(combined)
    warnings.warn(combined, stacklevel=2)

  def _check_reference_images(
    self,
    reference_images: ReferenceImages,
    batch_size: int,
  ) -> list[list[Image.Image]]:
    """Validate ``reference_images``: one list of reference images per prompt."""
    if reference_images is None:
      return [[] for _ in range(batch_size)]
    if len(reference_images) != batch_size:
      raise ValueError(
        f"reference_images has {len(reference_images)} entries, expected one list "
        f"per prompt ({batch_size})"
      )
    for i, images in enumerate(reference_images):
      if not isinstance(images, list) or not all(
        isinstance(image, Image.Image) for image in images
      ):
        raise TypeError(
          f"reference_images[{i}] must be a list of PIL images (possibly empty)"
        )
    return [list(images) for images in reference_images]

  @torch.no_grad()
  def __call__(
    self,
    prompts: str | list[str],
    *,
    reference_images: ReferenceImages = None,
    height: int | None = None,
    width: int | None = None,
    num_steps: int = 12,
    mu: float = 1.25,
    std: float = 2.25,
    alpha: float = 0.25,
    seed: Optional[int] = None,
    schedule: Optional[LogitNormalSchedule] = None,
    raise_on_caption_issues: bool = True,
    snapback: bool = True,
  ) -> list[Image.Image]:
    """Generate images for the given prompts.

    Sampling is CFG-free: each step is a single transformer pass. ``mu``, ``std``
    and ``alpha`` set the resolution-aware logit-normal schedule (see
    ``get_schedule_for_resolution``); the defaults are the recommended sampler.

    ``height`` and ``width`` are required for text-to-image. With reference
    images they may both be omitted: the image is then generated at the first
    reference image's size snapped to the reference token grid, and resized to
    that reference's exact size, so an edit lines up with the image it edits.

    With ``snapback`` (the default), when an output is the size of its prompt's
    first reference image, the pixels the edit did not change are restored from
    that reference. Other outputs, including text-to-image, are returned as
    generated.
    """
    if isinstance(prompts, str):
      prompts = [prompts]

    per_prompt_references = self._check_reference_images(reference_images, len(prompts))
    # Sizes first: cheap, and the most common mistake.
    output_size = None
    if height is None and width is None and all(per_prompt_references):
      output_size = _size_from_references(per_prompt_references)
    width, height = check_sizes(
      per_prompt_references, height=height, width=width, config=self.config
    )
    self._verify_prompts(prompts, raise_on_issues=raise_on_caption_issues)

    schedule = schedule or get_schedule_for_resolution(
      (height, width), known_mean=mu, std=std, alpha=alpha
    )
    step_intervals = make_step_intervals(num_steps).to(self.device)

    inputs = self._build_inputs(
      prompts, per_prompt_references, height=height, width=width
    )
    batch_size = len(prompts)
    num_image_tokens = inputs["num_image_tokens"]
    grid_h, grid_w = inputs["grid_h"], inputs["grid_w"]
    cond_len = inputs["cond_len"]
    latent_dim = self.conditional_transformer.config.in_channels

    llm_features = self._encode_text(
      inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"]
    )

    generator = torch.Generator(device=self.device)
    if seed is not None:
      generator.manual_seed(seed)
    z = torch.randn(  # type: ignore[call-overload]
      batch_size,
      num_image_tokens,
      latent_dim,
      dtype=torch.float32,
      device=self.device,
      generator=generator,
    )

    cond_z_padding = torch.zeros(  # type: ignore[call-overload]
      batch_size,
      cond_len,
      latent_dim,
      dtype=torch.float32,
      device=self.device,
    )

    for i in range(num_steps - 1, -1, -1):
      t_val = float(schedule(step_intervals[i + 1].unsqueeze(0)).item())
      s_val = float(schedule(step_intervals[i].unsqueeze(0)).item())
      t = torch.full((batch_size,), t_val, dtype=torch.float32, device=self.device)

      packed_z = torch.cat([cond_z_padding, z], dim=1)
      out = self.conditional_transformer(
        llm_features=llm_features,
        x=packed_z,
        ref_latents=inputs["ref_latents"],
        t=t,
        position_ids=inputs["position_ids"],
        segment_ids=inputs["segment_ids"],
        indicator=inputs["indicator"],
      )
      v = out[:, cond_len:]
      delta = s_val - t_val
      z = z + v * delta

    images = self._decode(z, grid_h=grid_h, grid_w=grid_w)  # type: ignore[arg-type]
    if output_size is not None and output_size != (width, height):
      images = [image.resize(output_size, Image.Resampling.BICUBIC) for image in images]
    if snapback:
      images = [
        diff_snapback(image, references[0])
        if references and image.size == references[0].size
        else image
        for image, references in zip(images, per_prompt_references)
      ]
    return images

  def _decode(self, z: torch.Tensor, *, grid_h: int, grid_w: int) -> list[Image.Image]:
    """Unpatch and run the autoencoder decoder."""
    batch_size = z.shape[0]
    patch_size = self.config.patch_size

    z = z * self.latent_scale + self.latent_shift

    ae_channels = z.shape[-1] // (patch_size * patch_size)
    z = z.view(batch_size, grid_h, grid_w, patch_size, patch_size, ae_channels)
    z = z.permute(0, 5, 1, 3, 2, 4).contiguous()
    z = z.view(batch_size, ae_channels, grid_h * patch_size, grid_w * patch_size)

    z = z.to(self.dtype)
    decoded = self.autoencoder.decoder(z)

    decoded = decoded.float().clamp(-1.0, 1.0)
    decoded = ((decoded + 1.0) * 127.5).round().to(torch.uint8)
    decoded = decoded.permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(arr) for arr in decoded]
