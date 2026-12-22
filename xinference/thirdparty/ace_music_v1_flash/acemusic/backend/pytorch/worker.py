"""Run the PyTorch DiT and spectral decoder for the music session coordinator."""

import argparse
import os
from pathlib import Path
import sys

from ...host.accelerator import enable_gpu_compatibility, is_gpu_type
from ...host.loading import model_load, report_model_loads
from ...host.encoding import utf8_streams
from ...host.logging_setup import configure, get_logger
from ..audio import audio_handler, serve_requests

# Moore Threads: load the compatibility layer before ``serve`` imports torch, so the audio
# models land on the MUSA device. This process never imports vLLM, so nothing else would.
enable_gpu_compatibility()

log = get_logger("audio/pytorch")


def select_device(name):
    """Use the PyTorch CUDA API for CUDA and ROCm, or Metal on an Apple GPU."""
    import torch

    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def take_turns(dit, decoder, device):
    """Low-VRAM mode: only one of the DiT and the audio decoder is on the GPU at a time.

    The two models alternate for every window, so each waits in host memory while the
    other runs. PCM leaves the GPU chunk by chunk and the allocator's cache is returned
    after each chunk: one chunk's activations are about 3 GiB.
    """
    import torch

    from .residency import Resident

    dit_weights = Resident(dit.model, device)
    decoder_weights = Resident(decoder.model, device)
    # Until its first window the DiT waits in host memory, like the text encoders.
    dit_weights.leave()
    torch.cuda.empty_cache()

    class Dit:
        @staticmethod
        def prefetch_condition():
            return dit.prefetch_condition()

        @staticmethod
        def prepare_condition(condition):
            # The text encoders visit next; the DiT's own copy must be the one in host memory.
            dit_weights.leave()
            return dit.prepare_condition(condition)

        @staticmethod
        def generate(*args, **kwargs):
            decoder_weights.leave()
            torch.cuda.empty_cache()
            dit_weights.enter()
            try:
                return dit.generate(*args, **kwargs)
            finally:
                torch.cuda.empty_cache()

    class Decoder:
        @staticmethod
        def iter_pcm(latent, *, start_sample=0):
            dit_weights.leave()
            torch.cuda.empty_cache()
            decoder_weights.enter()
            for piece in decoder.iter_pcm(latent, start_sample=start_sample):
                piece = piece.float().cpu()
                torch.cuda.empty_cache()
                yield piece

        @classmethod
        def decode(cls, latent, *, start_sample=0):
            pieces = list(cls.iter_pcm(latent, start_sample=start_sample))
            return torch.cat(pieces) if pieces else torch.empty((0, 2))

    return Dit, Decoder


def serve(args):
    """Load both models once. Keep model diagnostics off the JSON reply stream."""
    output = sys.stdout
    sys.stdout = sys.stderr
    # Loader events and replies are read as UTF-8 whatever the machine's code page is.
    utf8_streams(output, sys.stderr)
    configure("audio/pytorch")
    import torch

    from .audio_decoder import AceMusicFlashAudioDecoder
    from .dit import AceMusicFlashDiT

    device = select_device(args.device)
    log.info(
        "PyTorch audio worker on {}{}",
        device,
        f" ({torch.cuda.get_device_name(device)})" if is_gpu_type(device.type) else "",
    )
    low_vram = is_gpu_type(device.type) and os.environ.get("ACEMUSIC_LOW_VRAM") == "1"
    if low_vram:
        log.info("low-VRAM mode: the DiT and decoder take turns on {}", device)
        # One decoder chunk needs about 1.2 GiB of activations in float16, but the caching
        # allocator reserves several times that unless it is capped. Under the cap it frees
        # cached blocks before asking for more.
        budget = float(os.environ.get("ACEMUSIC_AUDIO_VRAM_GIB", "4")) * 2**30
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), device.index or 0)

    def synchronize():
        # Include device uploads in loader timing, even on asynchronous backends.
        if is_gpu_type(device.type):
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    with report_model_loads(output, "pytorch"):
        with model_load("DiT", args.dit):
            dit = AceMusicFlashDiT(args.dit, device=device)
            synchronize()
        with model_load("Audio decoder", args.decoder):
            decoder = AceMusicFlashAudioDecoder(args.decoder, device=device)
            synchronize()
    if low_vram:
        dit, decoder = take_turns(dit, decoder, device)

    handle = torch.inference_mode()(
        audio_handler(
            dit,
            decoder,
            backend="pytorch",
            to_array=lambda values: torch.from_numpy(values).to(device),
            to_numpy=lambda values: torch.as_tensor(values).float().cpu().numpy(),
        )
    )
    ready = {"ready": "audio", "backend": "pytorch", "device": str(device)}
    serve_requests(output, ready, handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--device", help="PyTorch audio device, for example cuda, mps or cpu")
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
