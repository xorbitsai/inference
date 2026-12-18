"""Run the DiT with the release weights and its flow sampler."""

from collections import OrderedDict
import json
import math
import os
import threading
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoTokenizer

from ...lm.conditions import Condition, format_condition
from ...host.accelerator import is_gpu_type
from ...host.logging_setup import get_logger
from ...timeline import WINDOW_FRAMES
from . import compiled
from . import encoder_quant
from .compiled import Compiled
from .dit_model import FlowText2Music
from .dit_noise import seeded_noise
from .dit_sampling import flow_sample
from .dit_tower import Tower, kernel_name, load_kernels
from .residency import Resident

log = get_logger("dit")


def map_tensors(path):
    """Map a safetensors file read-only and return zero-copy tensors.

    On Windows, safetensors' PyTorch loader slices a ``torch.UntypedStorage``
    file mapping, and reading such a slice of a file above 4 GiB is an access
    violation (torch 2.14, safetensors 0.8). A read-only NumPy mapping has no
    such limit and does not charge the whole file to the commit limit.
    """
    data = np.memmap(path, dtype=np.uint8, mode="r")
    length = int.from_bytes(data[:8].tobytes(), "little")
    header = json.loads(data[8 : 8 + length].tobytes())
    header.pop("__metadata__", None)
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}
    tensors = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the mapping is read-only by design
        for name, entry in header.items():
            begin, end = (8 + length + offset for offset in entry["data_offsets"])
            tensors[name] = torch.from_numpy(data[begin:end]).view(dtypes[entry["dtype"]]).reshape(entry["shape"])
    return tensors


class AceMusicFlashDiT:
    """Encode text conditions and predict a whole song or one streaming window."""

    def __init__(self, assets: Path, device):
        assets = Path(assets)
        self.device = torch.device(device)
        config = json.loads((assets / "config.json").read_text())
        if config["patch_size"] != 1:
            raise ValueError("Flash requires a Patch1 DiT checkpoint")
        self.settings = config["sampler"]
        self.patch = 1
        self.tokenizer = AutoTokenizer.from_pretrained(assets / "tokenizer", local_files_only=True)
        # ACEMUSIC_LOW_VRAM=1: the two text encoders (2.8 GiB) run once per song, so they
        # wait in host memory and visit the GPU only while a new condition is encoded.
        self.low_vram = is_gpu_type(self.device.type) and os.environ.get("ACEMUSIC_LOW_VRAM") == "1"
        kernels = load_kernels(self.device)
        self.gdn_backend = kernel_name(kernels[1])
        self.conv_backend = kernel_name(kernels[0]) if kernels[0] is not None else None
        self.text_cache = {"prompt": OrderedDict(), "lyric": OrderedDict()}

        if os.name == "nt":
            tensors = map_tensors(assets / "weights.safetensors")
        else:
            with safe_open(str(assets / "weights.safetensors"), framework="pt", device="cpu") as archive:
                tensors = {key: archive.get_tensor(key) for key in archive.keys()}

        def load_tower(prefix, norm, spec, *, bidirectional, host=False):
            # host=True keeps the weights where `tensors` has them (on Windows, the file mapping).
            place = (lambda tensor: tensor) if host else (lambda tensor: tensor.to(self.device))
            state = {
                key.removeprefix(prefix): place(tensors.pop(key)) for key in tuple(tensors) if key.startswith(prefix)
            }
            return Tower(
                spec,
                state,
                place(tensors.pop(norm)),
                self.device,
                bidirectional=bidirectional,
                kernels=kernels,
            )

        self.encoders = {}
        self._residents = {}
        # Every Linear of both encoders is stored at 4 bits by default (all of them; 8 bits
        # keeps ``mlp.down_proj`` wide), the token tables never quantized and always on the
        # host (encoder_quant.py).
        encoder_bits = encoder_quant.requested_bits() if encoder_quant.available() else 0
        for name, prefix in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
            # Low-VRAM mode: the encoders (2.8 GiB) run once per song. Their host copy is the
            # read-only file mapping itself, so they take no anonymous RAM. On this 16 GB
            # laptop the WSL LM pushes anonymous copies to the pagefile, and the first
            # upload of a song then waited 4.3 s on page-ins. A visit uploads the tower and
            # dropping the device tensors parks it; nothing is ever downloaded.
            tower = load_tower(
                f"{prefix}.transformer.",
                f"{prefix}.norm.weight",
                config["text_tower"],
                bidirectional=False,
                host=self.low_vram,
            )
            # The table stays on the host in every mode: it costs 485 MiB per encoder and a
            # song looks up a few hundred rows, so a lookup uploads those rows instead.
            embedding = nn.Embedding.from_pretrained(tensors.pop(f"{prefix}.embed_tokens.weight"))
            self.encoders[name] = (embedding, tower)
            if self.low_vram:
                self._residents[name] = Resident(tower, self.device, pin=False)
            if encoder_bits and not self.low_vram:
                # Parking already frees the whole tower, and bitsandbytes modules do not move
                # between devices cleanly, so the two are never combined.
                replaced = encoder_quant.quantize(tower, encoder_bits)
                log.debug("{} encoder: {} Linear layers at {} bits", name, replaced, encoder_bits)

        backbone = load_tower(
            "model.transformer.",
            "model.final_norm.weight",
            config["tower"],
            bidirectional=True,
        )
        # The empty-text embeddings serve guidance; generation here runs at guidance scale one.
        for key in ("prompt_null_emb", "lyrics_null_emb"):
            tensors.pop(key)
        self.silence = tensors.pop("silence_latents")[0].to(self.device)
        state = {key.removeprefix("model."): value for key, value in tensors.items()}
        with torch.device("meta"):
            model = FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], state)
        model.load_state_dict(state, strict=True, assign=True)
        model.transformer = backbone
        self.model = model.to(self.device).eval().requires_grad_(False)
        # TorchInductor only with ACEMUSIC_COMPILE=1 (compiled.py): the audio decoder
        # compiles by default, but prompt, lyrics and window lengths differ from song to
        # song, so here each new sequence length would cost a compile of its own.
        self.forward = Compiled(self.model, "DiT", dynamic=True) if compiled.enabled(self.device) else self.model

    def _park(self, name, device):
        """Move one text encoder between the GPU and host memory (low-VRAM mode)."""
        resident = self._residents.get(name)
        if resident is not None:
            resident.leave() if device == "cpu" else resident.enter()
        else:
            for module in self.encoders[name]:
                module.to(device)
        if device == "cpu":
            torch.cuda.empty_cache()

    def prefetch_condition(self):
        """Start paging the parked encoder towers in from their file mapping (low-VRAM mode).

        The coordinator calls this when a song starts, so the page-ins overlap the plan stage instead
        of delaying the first upload, which needs them right after the plan stage ends. It returns at
        once; a background thread reads the pages.
        """
        ranges = [
            (host.data_ptr(), host.numel() * host.element_size())
            for resident in self._residents.values()
            for _, _, host, _ in resident.slots
            if host.device.type == "cpu"
        ]
        if not ranges:
            return {"prefetch": False}
        thread = getattr(self, "_prefetching", None)
        if thread is not None and thread.is_alive():
            return {"prefetch": "running"}

        def read_pages():
            if os.name == "nt":
                # One prefetch request lets Windows issue large reads; touching then waits.
                import ctypes

                class Range(ctypes.Structure):
                    _fields_ = [("address", ctypes.c_void_p), ("size", ctypes.c_size_t)]

                entries = (Range * len(ranges))(*ranges)
                kernel32 = ctypes.WinDLL("kernel32")
                kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                kernel32.PrefetchVirtualMemory.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_ulong,
                ]
                kernel32.PrefetchVirtualMemory(kernel32.GetCurrentProcess(), len(ranges), entries, 0)
            for resident in self._residents.values():
                for _, _, host, _ in resident.slots:
                    if host.device.type == "cpu":
                        flat = host.view(-1)
                        flat[:: max(1, 4096 // flat.element_size())].sum()

        self._prefetching = threading.Thread(target=read_pages, name="encoder-prefetch", daemon=True)
        self._prefetching.start()
        return {"prefetch": True, "bytes": sum(size for _, size in ranges)}

    def _sync(self):
        if is_gpu_type(self.device.type):
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _conditions(self, request):
        """Tokenize and encode caption and lyrics with their respective causal towers."""
        texts = format_condition(Condition(**request))
        hidden = []
        hits = {}
        home = None
        if self.low_vram and any(text not in self.text_cache[name] for name, text in zip(("prompt", "lyric"), texts)):
            # An encoder takes the room of the DiT while it runs, then gives it back.
            home = next(self.model.parameters()).device
            self.model.to("cpu")
        # ACEMUSIC_PROFILE_CONDITION=1 synchronizes between phases to time them.
        profile = os.environ.get("ACEMUSIC_PROFILE_CONDITION") == "1"
        phases = self.condition_phases = {}

        def mark(label, began):
            if profile:
                self._sync()
                phases[label] = round(perf_counter() - began, 4)
            return perf_counter()

        for name, text, limit in zip(("prompt", "lyric"), texts, (512, 2048)):
            cache = self.text_cache[name]
            hits[name] = text in cache
            if not hits[name]:
                began = perf_counter()
                embed, tower = self.encoders[name]
                ids = self.tokenizer(
                    text, add_special_tokens=False, truncation=True, max_length=limit, return_tensors="pt"
                ).input_ids.to(embed.weight.device)
                began = mark(f"{name}_tokenize", began)
                if profile and name in self._residents:
                    # Read one element per 4 KiB page of the host copy: page-in cost alone.
                    for _, _, host, _ in self._residents[name].slots:
                        flat = host.view(-1)
                        flat[:: max(1, 4096 // flat.element_size())].float().sum()
                    began = mark(f"{name}_pagein", began)
                if self.low_vram:
                    self._park(name, self.device)
                began = mark(f"{name}_upload", began)
                tokens = embed(ids).to(self.device)
                encoded = tower(tokens, tower.positions(ids.shape[1], tokens.dtype))
                if not torch.isfinite(encoded).all():
                    # bitsandbytes' int8 path quantizes activations, and an activation large
                    # enough makes that GEMM return NaN without raising (encoder_quant.py).
                    raise RuntimeError(
                        f"The {name} encoder produced a non-finite condition with "
                        f"ACEMUSIC_ENCODER_BITS={encoder_quant.requested_bits()}; "
                        f"set it to 4 (the default) or 0 to keep the encoders in bfloat16"
                    )
                cache[text] = encoded
                began = mark(f"{name}_encode", began)
                if self.low_vram:
                    del tokens
                    self._park(name, "cpu")
                mark(f"{name}_park", began)
                if len(cache) > 8:
                    cache.popitem(last=False)
            cache.move_to_end(text)
            hidden.append(cache[text])
        if home is not None:
            self.model.to(home)
        return hidden, hits

    @torch.inference_mode()
    def prepare_condition(self, condition):
        """Warm the two encoders before the first music-token window arrives."""
        started = perf_counter()
        _, hits = self._conditions(condition)
        self._sync()
        finished = perf_counter()
        result = {"seconds": finished - started, "finished_at": finished, "cache_hits": hits}
        if self.condition_phases:
            result["phases"] = self.condition_phases
        return result

    @torch.inference_mode()
    def generate(
        self,
        music_tokens,
        condition,
        reference,
        *,
        seed=None,
        redo=0,
        steps=15,
        scale=1.0,
        sampler="ab3",
        full_context=False,
        noise=None,
    ):
        """Denoise a single music-token sequence. Session steps count solver intervals."""
        started = perf_counter()
        device = self.device
        frames = len(music_tokens)
        reference = torch.as_tensor(reference, device=device, dtype=torch.float32)
        if reference.ndim != 2 or reference.shape[1] != 128 or not 0 <= redo <= len(reference) < frames:
            raise ValueError("Invalid reference or overlap for DiT generation")
        if not full_context and frames > WINDOW_FRAMES:
            raise ValueError("music-token input exceeds one streaming window")
        if scale != 1.0:
            raise ValueError("The evaluated Flash DiT recipe uses guidance scale one")
        (prompt, lyric), hits = self._conditions(condition)
        self._sync()
        condition_seconds = perf_counter() - started

        # The full-song recipe repeats the final token and inserts one silence row for odd lengths.
        padded = frames + (frames % 2 if full_context else 0)
        source = self.silence.repeat(math.ceil(padded / len(self.silence)), 1)[:padded]
        codes = torch.as_tensor(music_tokens, dtype=torch.long, device=device)
        codes = torch.cat((codes, codes[-1:].expand(padded - frames)))
        if noise is None:
            rows = frames if full_context else WINDOW_FRAMES
            # Both release backends replay the same saved session seed.
            # A saved run can supply its exact noise through the noise argument.
            if seed is None:
                noise = torch.randn((rows, 128), device=device)[:frames]
            else:
                noise = seeded_noise(rows, seed).to(device)[:frames]
        else:
            noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
            if not full_context and noise.shape == (WINDOW_FRAMES, 128):
                noise = noise[:frames]
            if noise.shape != (frames, 128):
                raise ValueError("Expected one row of noise per music-token frame")
        initial = torch.cat((noise, source[frames:]))
        mask = torch.arange(padded, device=device) < frames
        chunk_mask = mask.long()
        locked = len(reference) - redo

        def velocity(x0, eps, raw_t):
            """State-pair callback, with the released overlap convention for continuation."""
            state = (1 - raw_t) * x0 + raw_t * eps
            if locked:
                state[:locked] = (1 - raw_t) * reference[:locked] + raw_t * noise[:locked]
            value = torch.where(mask[:, None], state, source)
            time = torch.tensor([raw_t], device=device)
            return self.forward(value, source, chunk_mask, codes, time, prompt, lyric).float()

        nfe = steps + int(sampler == "ab3")
        native_sampler = "euler" if sampler in ("euler16", "euler50") else sampler
        shift = self.settings["shift"]
        result = flow_sample(native_sampler, velocity, initial, nfe, shift)[:frames]
        result[:locked] = reference[:locked]
        if redo:
            blend = torch.linspace(0, 1, redo, device=device)[:, None]
            result[locked : len(reference)] = torch.lerp(reference[locked:], result[locked : len(reference)], blend)
        self._sync()
        return result, {
            "frames": frames,
            "model_frames": padded,
            "steps": steps,
            "nfe": nfe,
            "sampler": sampler,
            "condition_cache_hit": all(hits.values()),
            "condition_seconds": condition_seconds,
            "seconds": perf_counter() - started,
            "gdn_backend": self.gdn_backend,
            "conv_backend": self.conv_backend,
            "shift": shift,
            "guidance": "none",
            "cfg_scale": scale,
        }
