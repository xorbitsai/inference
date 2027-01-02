# SPDX-License-Identifier: BSD-2-Clause AND Apache-2.0
# `sinc_kernel` and `apply_sinc_kernel`:
# Vendored from torchaudio 2.9.1: torchaudio/functional/functional.py (_get_sinc_resample_kernel,
# _apply_sinc_resample_kernel; BSD-2-Clause, Copyright (c) 2017 Facebook Inc. (Soumith Chintala)); changes: renamed,
# `gcd` optional, deprecated method aliases dropped, the strided conv1d computed as a matmul of unfolded windows (no
# per-length cuDNN plan on CUDA). The rest of this file is original (Apache-2.0).
"""Audio I/O: WAV read/write, container decoding, sinc resampling (one-shot and streamed), response encoders.

Waveforms are mono ``float32`` tensors in [-1, 1]. Only ``decode_any`` (non-WAV input) and the compressed
``Encoder`` formats need PyAV, imported lazily.
"""

from __future__ import annotations

import ctypes
import io
import math
import os
import struct
from functools import lru_cache

import torch

from zonos3.config import SAMPLE_RATE

FORMATS = ("pcm", "wav", "mp3", "opus", "aac", "flac")
_CONTENT_TYPES = {
    "pcm": "audio/pcm", "wav": "audio/wav", "mp3": "audio/mpeg", "opus": "audio/ogg; codecs=opus",
    "aac": "audio/aac", "flac": "audio/flac",
}
# (container, codec) for the formats written through PyAV.
_AV_FORMATS = {"mp3": ("mp3", "libmp3lame"), "opus": ("ogg", "libopus"), "aac": ("adts", "aac"), "flac": ("flac", "flac")}
_OPUS_RATES = (8000, 12000, 16000, 24000, 48000)


def content_type(fmt: str) -> str:
    """HTTP ``Content-Type`` of an ``Encoder`` output format."""
    return _CONTENT_TYPES[fmt]


def default_rate(fmt: str) -> int:
    """Output rate when the caller does not request one: 24 kHz for raw ``pcm``, 44.1 kHz otherwise
    (Ogg Opus only carries 8/12/16/24/48 kHz, so it defaults to 48 kHz)."""
    return 24000 if fmt == "pcm" else 48000 if fmt == "opus" else SAMPLE_RATE


# ---------------------------------------------------------------------------------------------------------------
# WAV

_WAVE_PCM, _WAVE_FLOAT, _WAVE_EXTENSIBLE = 1, 3, 0xFFFE
_SUBTYPES = {"PCM_U8": (_WAVE_PCM, 8), "PCM_16": (_WAVE_PCM, 16), "PCM_24": (_WAVE_PCM, 24),
             "PCM_32": (_WAVE_PCM, 32), "FLOAT": (_WAVE_FLOAT, 32)}


class InvalidWav(ValueError):
    pass


def read_wav(src: str | os.PathLike | bytes) -> tuple[torch.Tensor, int]:
    """Decode a RIFF/WAVE file: PCM 8/16/24/32-bit, IEEE float 32/64-bit, WAVE_FORMAT_EXTENSIBLE; channels are
    averaged. Streamed files whose RIFF/data sizes are 0xFFFFFFFF (or 0) read to the end of the data."""
    if isinstance(src, (bytes, bytearray, memoryview)):
        data = bytes(src)
    else:
        with open(src, "rb") as f:
            data = f.read()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise InvalidWav("not a RIFF/WAVE file")
    pos, fmt = 12, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt ":
            tag, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", data, body)
            if tag == _WAVE_EXTENSIBLE and size >= 40:
                tag = struct.unpack_from("<H", data, body + 24)[0]
            fmt = (tag, channels, rate, bits)
        elif cid == b"data":
            if fmt is None:
                raise InvalidWav("data chunk before fmt chunk")
            end = len(data) if size in (0, 0xFFFFFFFF) else min(len(data), body + size)
            return _pcm_to_float(data[body:end], *fmt)
        pos = body + size + (size & 1)
    raise InvalidWav("no data chunk")


def _pcm_to_float(raw: bytes, tag: int, channels: int, rate: int, bits: int) -> tuple[torch.Tensor, int]:
    width = bits // 8
    if channels < 1 or width < 1 or rate < 1:
        raise InvalidWav(f"bad fmt chunk: channels={channels} bits={bits} rate={rate}")
    raw = raw[: len(raw) - len(raw) % (width * channels)]
    if not raw:
        return torch.zeros(0), rate
    u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    if tag == _WAVE_FLOAT and bits in (32, 64):
        x = u8.view(torch.float32 if bits == 32 else torch.float64).float()
    elif tag == _WAVE_PCM and bits == 8:
        x = (u8.float() - 128.0) / 128.0
    elif tag == _WAVE_PCM and bits == 16:
        x = u8.view(torch.int16).float() / 32768.0
    elif tag == _WAVE_PCM and bits == 24:
        b = u8.view(-1, 3).to(torch.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (v - ((v & 0x800000) << 1)).float() / 8388608.0
    elif tag == _WAVE_PCM and bits == 32:
        x = (u8.view(torch.int32).double() / 2147483648.0).float()
    else:
        raise InvalidWav(f"unsupported WAV encoding: format tag {tag}, {bits} bits")
    return x.view(-1, channels).mean(1), rate


def wav_header(sample_rate: int, *, frames: int | None = None, subtype: str = "PCM_16", channels: int = 1) -> bytes:
    """44-byte WAV header (WAVE_FORMAT_PCM/IEEE_FLOAT). ``frames=None`` writes 0xFFFFFFFF RIFF and data sizes,
    the convention for streamed WAV of unknown length."""
    tag, bits = _SUBTYPES[subtype]
    block = channels * bits // 8
    data = 0xFFFFFFFF if frames is None else frames * block
    riff = 0xFFFFFFFF if frames is None else 36 + data
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", riff, b"WAVE", b"fmt ", 16, tag, channels, sample_rate,
                       sample_rate * block, block, bits, b"data", data)


def _raw(t: torch.Tensor) -> bytes:
    """Bytes of a CPU tensor (copied once, no numpy)."""
    t = t.contiguous()
    n = t.numel() * t.element_size()
    return ctypes.string_at(t.data_ptr(), n) if n else b""


def _float_to_pcm(wave: torch.Tensor, subtype: str) -> bytes:
    x = wave.detach().to("cpu", torch.float32).reshape(-1)
    if subtype == "FLOAT":
        return _raw(x)
    bits = _SUBTYPES[subtype][1]
    scale = float(1 << (bits - 1))
    q = torch.round(x.double().clamp(-1.0, 1.0) * scale).clamp(-scale, scale - 1)
    if bits == 8:
        return _raw((q + 128).to(torch.uint8))
    if bits == 16:
        return _raw(q.to(torch.int16))
    q = q.to(torch.int32)
    if bits == 32:
        return _raw(q)
    return _raw(q.view(torch.uint8).view(-1, 4)[:, :3])


def pcm16(wave: torch.Tensor) -> bytes:
    """Little-endian signed 16-bit samples."""
    return _float_to_pcm(wave, "PCM_16")


def wav_bytes(wave: torch.Tensor, sample_rate: int, *, subtype: str = "PCM_16") -> bytes:
    """A complete WAV file (true sizes). ``subtype``: PCM_U8, PCM_16, PCM_24, PCM_32 or FLOAT."""
    pcm = _float_to_pcm(wave, subtype)
    return wav_header(sample_rate, frames=len(pcm) // (_SUBTYPES[subtype][1] // 8), subtype=subtype) + pcm


def write_wav(path: str | os.PathLike, wave: torch.Tensor, sample_rate: int, *, subtype: str = "PCM_16") -> None:
    with open(path, "wb") as f:
        f.write(wav_bytes(wave, sample_rate, subtype=subtype))


# ---------------------------------------------------------------------------------------------------------------
# Container decoding (PyAV)


def decode_any(data: bytes) -> tuple[torch.Tensor, int]:
    """Decode any audio container/codec to mono float32 at its native rate. WAV is parsed directly; everything
    else goes through PyAV. Raises ``ValueError`` when the bytes hold no decodable audio."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            return read_wav(data)
        except InvalidWav:
            pass  # e.g. a compressed codec inside RIFF: let FFmpeg try
    import av

    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.audio:
                raise ValueError("no audio stream")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="fltp")
            parts: list[torch.Tensor] = []
            rate = None
            for frame in container.decode(stream):
                rate = frame.sample_rate
                for out in resampler.resample(frame):
                    parts.append(_planes_mean(out))
            for out in resampler.resample(None):
                parts.append(_planes_mean(out))
    except av.FFmpegError as e:
        raise ValueError(f"could not decode audio: {e}") from e
    if rate is None:
        raise ValueError("audio stream holds no frames")
    return (torch.cat(parts) if parts else torch.zeros(0)), rate


def _planes_mean(frame) -> torch.Tensor:
    n = frame.samples
    chans = [torch.frombuffer(bytearray(memoryview(p)[: 4 * n]), dtype=torch.float32) for p in frame.planes]
    return chans[0] if len(chans) == 1 else torch.stack(chans).mean(0)


# ---------------------------------------------------------------------------------------------------------------
# Sinc resampling


def sinc_kernel(
    orig_freq: int,
    new_freq: int,
    gcd: int | None = None,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
    resampling_method: str = "sinc_interp_hann",
    beta: float | None = None,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, int]:
    if not (int(orig_freq) == orig_freq and int(new_freq) == new_freq):
        raise ValueError("Frequencies must be of integer type to ensure quality resampling computation.")
    if resampling_method not in ["sinc_interp_hann", "sinc_interp_kaiser"]:
        raise ValueError("Invalid resampling method: {}".format(resampling_method))
    if gcd is None:
        gcd = math.gcd(int(orig_freq), int(new_freq))

    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd

    if lowpass_filter_width <= 0:
        raise ValueError("Low pass filter width should be positive.")
    base_freq = min(orig_freq, new_freq)
    # This will perform antialiasing filtering by removing the highest frequencies.
    # At first I thought I only needed this when downsampling, but when upsampling
    # you will get edge artifacts without this, as the edge is equivalent to zero padding,
    # which will add high freq artifacts.
    base_freq *= rolloff

    # The key idea of the algorithm is that x(t) can be exactly reconstructed from x[i] (tensor)
    # using the sinc interpolation formula:
    #   x(t) = sum_i x[i] sinc(pi * orig_freq * (i / orig_freq - t))
    # We can then sample the function x(t) with a different sample rate:
    #    y[j] = x(j / new_freq)
    # or,
    #    y[j] = sum_i x[i] sinc(pi * orig_freq * (i / orig_freq - j / new_freq))

    # We see here that y[j] is the convolution of x[i] with a specific filter, for which
    # we take an FIR approximation, stopping when we see at least `lowpass_filter_width` zeros crossing.
    # But y[j+1] is going to have a different set of weights and so on, until y[j + new_freq].
    # Indeed:
    # y[j + new_freq] = sum_i x[i] sinc(pi * orig_freq * ((i / orig_freq - (j + new_freq) / new_freq))
    #                 = sum_i x[i] sinc(pi * orig_freq * ((i - orig_freq) / orig_freq - j / new_freq))
    #                 = sum_i x[i + orig_freq] sinc(pi * orig_freq * (i / orig_freq - j / new_freq))
    # so y[j+new_freq] uses the same filter as y[j], but on a shifted version of x by `orig_freq`.
    # This will explain the F.conv1d after, with a stride of orig_freq.
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    # If orig_freq is still big after GCD reduction, most filters will be very unbalanced, i.e.,
    # they will have a lot of almost zero values to the left or to the right...
    # There is probably a way to evaluate those filters more efficiently, but this is kept for
    # future work.
    idx_dtype = dtype if dtype is not None else torch.float64

    idx = torch.arange(-width, width + orig_freq, dtype=idx_dtype, device=device)[None, None] / orig_freq

    t = torch.arange(0, -new_freq, -1, dtype=dtype, device=device)[:, None, None] / new_freq + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)

    # we do not use built in torch windows here as we need to evaluate the window
    # at specific positions, not over a regular grid.
    if resampling_method == "sinc_interp_hann":
        window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    else:
        # sinc_interp_kaiser
        if beta is None:
            beta = 14.769656459379492
        beta_tensor = torch.tensor(float(beta))
        window = torch.i0(beta_tensor * torch.sqrt(1 - (t / lowpass_filter_width) ** 2)) / torch.i0(beta_tensor)

    t *= math.pi

    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernels *= window * scale

    if dtype is None:
        kernels = kernels.to(dtype=torch.float32)

    return kernels, width


def apply_sinc_kernel(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    gcd: int,
    kernel: torch.Tensor,
    width: int,
) -> torch.Tensor:
    if not waveform.is_floating_point():
        raise TypeError(f"Expected floating point type for waveform tensor, but received {waveform.dtype}.")

    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd

    # pack batch
    shape = waveform.size()
    waveform = waveform.view(-1, shape[-1])

    num_wavs, length = waveform.shape
    waveform = torch.nn.functional.pad(waveform, (width, width + orig_freq))
    windows = waveform.unfold(-1, kernel.shape[-1], orig_freq)            # [num_wavs, frames, taps]
    resampled = (windows @ kernel[:, 0].t()).reshape(num_wavs, -1)        # [num_wavs, frames * new_freq]
    target_length = torch.ceil(torch.as_tensor(new_freq * length / orig_freq)).long()
    resampled = resampled[..., :target_length]

    # unpack batch
    resampled = resampled.view(shape[:-1] + resampled.shape[-1:])
    return resampled


@lru_cache(maxsize=32)
def _kernel(sr_in: int, sr_out: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, int, int]:
    gcd = math.gcd(sr_in, sr_out)
    kernel, width = sinc_kernel(sr_in, sr_out, gcd, device=device, dtype=dtype)
    return kernel, width, gcd


def resample(wave: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    """Band-limited sinc (Hann window, width 6, rolloff 0.99) resampling along the last dimension; same output as
    ``torchaudio.functional.resample`` with its defaults."""
    if sr_in == sr_out:
        return wave
    kernel, width, gcd = _kernel(int(sr_in), int(sr_out), wave.device, wave.dtype)
    return apply_sinc_kernel(wave, sr_in, sr_out, gcd, kernel, width)


class StreamResampler:
    """Chunked ``resample`` of a mono float32 stream: ``feed`` returns every output sample whose filter support is
    complete, ``flush`` the rest. Concatenated outputs equal ``resample`` of the concatenated input; at most
    ``latency`` input samples are held back (``2·width + orig`` of the gcd-reduced rates: 171 samples ≈ 3.9 ms at
    44.1 → 24 kHz; 0 when the rates are equal)."""

    def __init__(self, sr_in: int, sr_out: int):
        self.sr_in, self.sr_out = int(sr_in), int(sr_out)
        self._identity = self.sr_in == self.sr_out
        self.latency = 0
        if self._identity:
            return
        self._kern, self._width, gcd = _kernel(self.sr_in, self.sr_out, torch.device("cpu"), torch.float32)
        self._orig, self._new = self.sr_in // gcd, self.sr_out // gcd
        self._buf = torch.zeros(self._width)  # left padding of the one-shot path
        self._seen = 0  # input samples fed
        self._made = 0  # output samples returned
        self.latency = 2 * self._width + self._orig

    def _blocks(self, buf: torch.Tensor) -> tuple[torch.Tensor, int]:
        span = 2 * self._width + self._orig
        n = (buf.numel() - span) // self._orig + 1 if buf.numel() >= span else 0
        if n <= 0:
            return buf.new_zeros(0), 0
        used = buf[: (n - 1) * self._orig + span]
        out = torch.nn.functional.conv1d(used[None, None], self._kern, stride=self._orig)
        return out[0].transpose(0, 1).reshape(-1), n

    def feed(self, wave: torch.Tensor) -> torch.Tensor:
        wave = wave.detach().to("cpu", torch.float32).reshape(-1)
        if self._identity:
            return wave
        self._seen += wave.numel()
        self._buf = torch.cat([self._buf, wave])
        out, n = self._blocks(self._buf)
        self._buf = self._buf[n * self._orig:]
        self._made += out.numel()
        return out

    def flush(self) -> torch.Tensor:
        if self._identity:
            return torch.zeros(0)
        buf = torch.cat([self._buf, self._buf.new_zeros(self._width + self._orig)])
        out, _ = self._blocks(buf)
        total = math.ceil(self._new * self._seen / self._orig)
        out = out[: max(0, total - self._made)]
        self._buf = self._buf.new_zeros(self._width)
        self._seen = self._made = 0
        return out


# ---------------------------------------------------------------------------------------------------------------
# Response encoders


class Encoder:
    """Incremental encoder of mono float32 PCM at ``input_rate`` into a response format.

    ``feed(pcm) -> bytes`` returns whatever encoded bytes are ready (possibly empty); ``close() -> bytes`` flushes.
    ``pcm`` = raw s16le; ``wav`` = s16 WAV, streamed (``stream=True``: header with 0xFFFFFFFF sizes up front) or
    buffered (``stream=False``: everything returned by ``close`` with true sizes); ``mp3``/``opus`` (Ogg)/``aac``
    (ADTS)/``flac`` through PyAV. ``sample_rate=None`` picks ``default_rate(fmt)``; Opus snaps an unsupported rate
    to 48 kHz."""

    def __init__(self, fmt: str, sample_rate: int | None = None, *, stream: bool = True,
                 input_rate: int = SAMPLE_RATE):
        if fmt not in FORMATS:
            raise ValueError(f"unsupported audio format {fmt!r}; expected one of {', '.join(FORMATS)}")
        rate = int(sample_rate) if sample_rate else default_rate(fmt)
        if fmt == "opus" and rate not in _OPUS_RATES:
            rate = 48000
        self.fmt, self.sample_rate, self.stream = fmt, rate, stream
        self._resampler = StreamResampler(input_rate, rate)
        self._started = False
        self._pcm: list[bytes] = []
        self._frames = 0
        self._av = None
        if fmt in _AV_FORMATS:
            self._av = _AvWriter(*_AV_FORMATS[fmt], rate)

    @property
    def content_type(self) -> str:
        return content_type(self.fmt)

    def feed(self, pcm: torch.Tensor) -> bytes:
        return self._emit(self._resampler.feed(pcm), final=False)

    def close(self) -> bytes:
        return self._emit(self._resampler.flush(), final=True)

    def _emit(self, x: torch.Tensor, final: bool) -> bytes:
        if self._av is not None:
            out = self._av.write(x) if x.numel() else b""
            return out + self._av.close() if final else out
        data = pcm16(x) if x.numel() else b""
        if self.fmt == "pcm":
            return data
        if not self.stream:  # buffered WAV: true sizes, emitted once
            self._pcm.append(data)
            self._frames += len(data) // 2
            if not final:
                return b""
            return wav_header(self.sample_rate, frames=self._frames) + b"".join(self._pcm)
        if not self._started:
            self._started = True
            return wav_header(self.sample_rate) + data
        return data


class _Sink:
    """Write-only file object for PyAV (no ``seek``, so muxers treat the output as a non-seekable stream)."""

    def __init__(self):
        self.buf = bytearray()

    def write(self, b) -> int:
        self.buf += b
        return len(b)

    def take(self) -> bytes:
        out = bytes(self.buf)
        self.buf.clear()
        return out


class _AvWriter:
    def __init__(self, container: str, codec: str, rate: int):
        import av

        self._av = av
        self._sink = _Sink()
        # Ogg buffers pages for up to 1 s by default; 20 ms pages let streamed Opus leave packet by packet.
        options = {"page_duration": "20000"} if container == "ogg" else {}
        self._out = av.open(self._sink, mode="w", format=container, options=options)
        self._stream = self._out.add_stream(codec, rate=rate, layout="mono")
        self._rate = rate
        self._pts = 0

    def write(self, x: torch.Tensor) -> bytes:
        frame = self._av.AudioFrame(format="flt", layout="mono", samples=x.numel())
        frame.planes[0].update(_raw(x.to(torch.float32)))
        frame.sample_rate = self._rate
        frame.pts = self._pts
        self._pts += x.numel()
        for packet in self._stream.encode(frame):
            self._out.mux(packet)
        return self._sink.take()

    def close(self) -> bytes:
        for packet in self._stream.encode(None):
            self._out.mux(packet)
        self._out.close()
        return self._sink.take()
