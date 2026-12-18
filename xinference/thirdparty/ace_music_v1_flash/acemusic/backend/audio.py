"""The resident audio worker: one request protocol for every backend.

A backend supplies its two models and the conversion between NumPy arrays and its own
tensors. The requests, the files they read and write and the replies are the same everywhere:

- ``{"prefetch_condition": true}`` starts reading parked text-encoder weights into memory
  when a song begins, and replies at once;
- ``{"prepare_condition": condition}`` encodes the text condition ahead of the first window;
- ``{"music_tokens": ..., "condition": ..., "reference": path, "out": path, ...}`` runs the DiT and saves
  the latent;
- ``{"latent": path, "out": path, ...}`` runs the audio decoder and saves stereo PCM.
"""

import json
import sys
from time import perf_counter
import traceback

import numpy as np

from ..solver import default_steps
from ..host.encoding import utf8_streams
from ..host.loading import WarmupTimer
from ..host.logging_setup import configure, get_logger
from ..timeline import SAMPLE_RATE

log = get_logger("audio")


def audio_handler(dit, decoder, *, backend, to_array, to_numpy, measure=None):
    """Answer the coordinator's requests with ``dit`` and ``decoder``.

    ``to_array`` moves a NumPy array to the backend's device and ``to_numpy`` brings a result
    back. ``measure`` returns extra fields for every reply, such as the device's memory use.
    """

    def denoise(request):
        sampler = request.get("sampler", "ab3")
        scale = request.get("cfg_scale")
        latent, metrics = dit.generate(
            request["music_tokens"],
            request["condition"],
            to_array(np.load(request["reference"], allow_pickle=False)),
            seed=request["seed"],
            redo=request["redo"],
            steps=request.get("steps") or default_steps(sampler),
            scale=1.0 if scale is None else scale,
            sampler=sampler,
            full_context=bool(request.get("full_context")),
        )
        np.save(request["out"], to_numpy(latent), allow_pickle=False)
        # The coordinator reports each window; this detail stays in the audio log.
        log.debug(
            "DiT: {} frames ({} padded), {} steps, {} in {:.2f} s",
            metrics.get("frames", len(request["music_tokens"])),
            metrics.get("model_frames", "?"),
            metrics.get("steps", "?"),
            metrics.get("sampler", sampler),
            metrics.get("seconds", 0.0),
        )
        return {**metrics, "backend": backend}

    def decode(request):
        started = perf_counter()
        latent = to_array(np.load(request["latent"], allow_pickle=False))
        start = request.get("pcm_start", 0)
        if request.get("first_piece"):
            # The first stable piece of a window, published while the rest is still decoding.
            audio = next(decoder.iter_pcm(latent, start_sample=start))
        else:
            audio = decoder.decode(latent, start_sample=start)
        pcm = to_numpy(audio)
        np.save(request["out"], pcm, allow_pickle=False)
        seconds = perf_counter() - started
        log.debug(
            "decoder: {} samples from sample {} in {:.2f} s ({:.1f}x realtime)",
            len(pcm),
            start,
            seconds,
            len(pcm) / SAMPLE_RATE / seconds if seconds > 0 else 0.0,
        )
        return {"samples": len(pcm), "seconds": seconds, "pcm_start": start, "codec_tail": 0, "backend": backend}

    def handle(request):
        if "prefetch_condition" in request:
            # Optional: backends without parked encoders have nothing to read ahead.
            prefetch = getattr(dit, "prefetch_condition", None)
            return prefetch() if prefetch is not None else {"prefetch": False}
        if "prepare_condition" in request:
            log.debug("encoding the text condition")
            result = dit.prepare_condition(request["prepare_condition"])
            log.debug("condition encoded in {:.2f} s (cache {})", result.get("seconds", 0.0), result.get("cache_hits"))
            return result
        result = decode(request) if "latent" in request else denoise(request)
        if measure is not None:
            result.update(measure())
        return result

    return handle


def serve_requests(output, ready, handle):
    """Publish readiness once and answer each coordinator request on the same stream."""
    # Replies carry paths and messages from any script; the parent reads UTF-8 everywhere.
    # ``output`` is named explicitly: a worker has already pointed sys.stdout at its stderr.
    utf8_streams(output, sys.stderr)
    configure(f"audio/{ready.get('backend', '?')}")
    log.debug("audio worker ready: {}", ready)
    print(json.dumps(ready), file=output, flush=True)
    warmup_timer = WarmupTimer(output)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            component = "decoder" if "latent" in request else "dit"
            with warmup_timer.measure(component, request.pop("_warmup", False)):
                reply = {"result": handle(request)}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            reply = {"error": str(error)}
        print(json.dumps(reply), file=output, flush=True)
