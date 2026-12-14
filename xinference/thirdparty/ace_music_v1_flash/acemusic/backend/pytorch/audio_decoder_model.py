"""Inference components from EAR_VAE2, Apache-2.0.

Source: Eps-Acoustic-Revolution-Lab/EAR_VAE2, revision
a0a2f6537037e86391c63e72915913c3d1c4d2ce. See audio_decoder_model.LICENSE.txt.
The spectral decoder uses the trained audio decoder's dimensions and its 4096-point FFT.
Only the decoder, its activations and inverse STFT are included.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


def istft_center_true(
    X: torch.Tensor, n_fft: int, hop_length: int, win_length: int, window: torch.Tensor, original_length: int
) -> torch.Tensor:
    """Reconstruct audio from the centered complex spectrogram.

    ``torch.istft(center=True)`` trims ``n_fft // 2`` from the head after
    overlap-add.  Requesting ``length = original_length + hop_length // 2``
    makes the trimmed output start exactly at the original sample 0; the
    trailing ``hop_length // 2`` padding samples are then dropped manually.

    Args:
        X: Complex STFT tensor of shape ``(B, n_fft // 2 + 1, T)``.
        n_fft: FFT size (must match the forward call).
        hop_length: Hop size (must match the forward call).
        win_length: Window length (must match the forward call).
        window: Window tensor (must match the forward call).
        original_length: Length in samples of the original signal.

    Returns:
        Reconstructed waveform of shape ``(B, original_length)``.
    """
    pad_right = hop_length // 2
    istft_length = original_length + pad_right
    wav = torch.istft(
        X,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=istft_length,
        onesided=True,
    )
    return wav[:, :original_length]


class SnakeBeta2d(nn.Module):
    """Frequency-bound SnakeBeta activation for spectrogram tensors ``[B, C, T, F]``.

    ``alpha`` / ``beta`` are learned per frequency bin (shared across channels
    by default), so each STFT bin — which maps to a fixed physical frequency —
    receives its own periodic-inductive bias.  Parameters are stored in
    log-scale for unconditional positivity.

    ``alpha`` is initialised from a log-frequency prior (higher bins start with
    a higher periodic response frequency); ``beta`` starts at zero (log-scale).
    """

    def __init__(
        self,
        in_channels: int,
        num_freq_bins: int | None = None,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = True,
        shared_across_channels: bool = True,
    ):
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.shared = shared_across_channels
        self.eps = 1e-9
        self.num_freq_bins = num_freq_bins
        self.in_channels = in_channels
        self.alpha_trainable = alpha_trainable
        self._initialize_params(num_freq_bins)

    def freq_aware_init(self, num_freq_bins: int, sample_rate: int) -> torch.Tensor:
        """Log-frequency prior for ``alpha`` (log-scale)."""
        freqs = torch.linspace(0, sample_rate / 2, num_freq_bins + 1)
        freqs = freqs[:-1]  # drop the Nyquist bin to match the STFT layout
        return torch.log(freqs / freqs.mean() + 1e-6)

    def _initialize_params(self, num_freq_bins: int) -> None:
        param_shape = (num_freq_bins,) if self.shared else (self.in_channels, num_freq_bins)
        if self.alpha_logscale:
            self.alpha = nn.Parameter(self.freq_aware_init(num_freq_bins, 48000) * 1.0)
            self.beta = nn.Parameter(torch.zeros(*param_shape) * 1.0)
        else:
            self.alpha = nn.Parameter(torch.ones(*param_shape) * 1.0)
            self.beta = nn.Parameter(torch.ones(*param_shape) * 1.0)
        self.alpha.requires_grad = self.alpha_trainable
        self.beta.requires_grad = self.alpha_trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The learned parameters belong to frequency bins, the last axis of [B, C, T, F],
        # so they broadcast where they are and no data has to be transposed.
        shape = (1, 1, 1, -1) if self.shared else (1, -1, 1, -1)
        a = self.alpha.view(shape)
        b = self.beta.view(shape)
        if self.alpha_logscale:
            a, b = torch.exp(a), torch.exp(b)
        # sin, its square, the scaling and the residual all run in place on the one
        # full-size tensor the activation needs: five temporaries would cost five times
        # the activation memory of the last decoder stages.
        y = x * a
        torch.sin(y, out=y)
        y.mul_(y).mul_(1.0 / (b + self.eps)).add_(x)
        return y


class SnakeBeta1d(nn.Module):
    """Per-channel SnakeBeta activation for 1-D feature maps ``[B, C, T]``.

    ``alpha`` / ``beta`` are learned per channel and stored in log-scale.
    """

    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True, alpha_logscale: bool = True):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if self.alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
            self.beta = nn.Parameter(torch.zeros(in_features) * alpha)
        else:
            self.alpha = nn.Parameter(torch.ones(in_features) * alpha)
            self.beta = nn.Parameter(torch.ones(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.view(1, -1, 1)
        beta = self.beta.view(1, -1, 1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        # One in-place tensor instead of five elementwise results.
        y = x * alpha
        torch.sin(y, out=y)
        y.mul_(y).mul_(1.0 / (beta + self.no_div_by_zero)).add_(x)
        return y


def _make_act(act_fn: str, out_channels: int, num_freq_bins: int | None):
    if act_fn == "snake":
        return SnakeBeta2d(out_channels, num_freq_bins=num_freq_bins)
    if act_fn == "silu":
        return nn.SiLU()
    if act_fn == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation {act_fn}")


class DecoderBlock(nn.Module):
    """Non-causal residual decoder block with symmetric padding.

    A 3x3 feature conv followed by a transposed conv that upsamples
    frequency/time, with a nearest-upsampled, projected shortcut.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride=(1, 1),
        num_freq_bins: int | None = None,
        act_fn: str = "snake",
    ):
        super().__init__()
        self.act = _make_act(act_fn, out_channels, num_freq_bins)
        time_stride, freq_stride = stride

        self.conv1 = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))

        def get_kernel_and_padding(s):
            k = max(3, 2 * s)
            pad = (k - s) // 2
            return k, pad

        kernel_size_t, padding_t = get_kernel_and_padding(time_stride)
        kernel_size_f, padding_f = get_kernel_and_padding(freq_stride)
        self.transposed_conv = weight_norm(
            nn.ConvTranspose2d(
                out_channels,
                out_channels,
                kernel_size=(kernel_size_t, kernel_size_f),
                padding=(padding_t, padding_f),
                stride=stride,
            )
        )

        self.has_shortcut = (in_channels != out_channels) or (time_stride != 1) or (freq_stride != 1)
        self.stride = (time_stride, freq_stride)
        if self.has_shortcut:
            self.projection = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A 1x1 convolution works on single pixels, so projecting at the input resolution
        # and repeating the result is the same as repeating the input and then projecting,
        # but it runs on a quarter (or a sixteenth) of the pixels and holds a smaller tensor
        # while the convolutions below run.
        shortcut = self.projection(x) if self.has_shortcut else x
        if self.stride != (1, 1):
            shortcut = F.interpolate(shortcut, scale_factor=self.stride, mode="nearest")

        # conv1 pads with zeros itself; F.pad would copy the whole activation first.
        x = self.conv1(self.act(x))
        x = self.transposed_conv(self.act(x))

        # Guard against off-by-one size drift from the transposed conv.
        if x.shape[2] != shortcut.shape[2] or x.shape[3] != shortcut.shape[3]:
            start_t = (x.shape[2] - shortcut.shape[2]) // 2
            start_f = (x.shape[3] - shortcut.shape[3]) // 2
            x = x[:, :, start_t : start_t + shortcut.shape[2], start_f : start_f + shortcut.shape[3]]
        return x + shortcut


class Bottleneck1D(nn.Module):
    """1-D residual bottleneck: two 1x1 convs with SnakeBeta1d activations."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        intermediate_channels = max(in_channels, out_channels)
        self.act = SnakeBeta1d(in_channels)
        self.conv1 = weight_norm(nn.Conv1d(in_channels, intermediate_channels, kernel_size=1))
        self.act2 = SnakeBeta1d(intermediate_channels)
        self.conv2 = weight_norm(nn.Conv1d(intermediate_channels, out_channels, kernel_size=1))
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        x = self.act(x)
        x = self.conv1(x)
        x = self.act2(x)
        x = self.conv2(x)
        return x + shortcut


class SpecDecoder(nn.Module):
    """Predict the left and right complex spectra from the shared audio latent."""

    def __init__(self, C0: int = 32, D: int = 128, n_fft: int = 4096, act_fn: str = "snake"):
        super().__init__()
        self.C0 = C0
        self.D = D
        self.raw_num_freq_bins = n_fft // 2
        self.act_fn = act_fn

        self.bottleneck_block = Bottleneck1D(D, 64 * C0)
        self.pre_split_block = DecoderBlock(
            8 * C0, 16 * C0, stride=(1, 1), num_freq_bins=self.raw_num_freq_bins // 256, act_fn=act_fn
        )

        rb = self.raw_num_freq_bins
        # Each stage lists its input/output channel multipliers, stride and
        # input frequency divisor. The seven stages mirror the encoder.
        decoder_specs = [
            (8, 8, (2, 2), 256),
            (8, 4, (2, 2), 128),
            (4, 4, (1, 2), 64),
            (4, 4, (1, 2), 32),
            (4, 2, (1, 4), 16),
            (2, 2, (1, 2), 4),
            (2, 1, (1, 2), 2),
        ]
        self.decoder_stream = nn.ModuleList(
            [
                DecoderBlock(im * C0, om * C0, stride=st, num_freq_bins=rb // fd, act_fn=act_fn)
                for im, om, st, fd in decoder_specs
            ]
        )

        self.output_conv = weight_norm(nn.Conv2d(C0, 2, kernel_size=(7, 7), padding=3))

    def forward(self, embedding: torch.Tensor):
        z = self.bottleneck_block(embedding)  # (B, 64*C0, T)
        B, _, T_out = z.shape
        # Split the bottleneck's channels into 8 frequency bins; reshaping the contiguous
        # output straight into that layout avoids the copy the permute-then-reshape pair made.
        z = z.reshape(B, 8 * self.C0, 8, T_out).permute(0, 1, 3, 2)  # (B, 8*C0, T, 8)
        z = self.pre_split_block(z)  # (B, 16*C0, T, 8)

        z_left, z_right = torch.chunk(z, 2, dim=1)  # each a view of (B, 8*C0, T, 8)
        # The two channels are independent, so one branch runs at a time: running them
        # together would hold both at full resolution, which is the peak of the whole model.
        return self._branch(z_left), self._branch(z_right)

    def _branch(self, z: torch.Tensor) -> torch.Tensor:
        """Take one stereo channel's spectrum through the shared decoder stages."""
        for block in self.decoder_stream:
            z = block(z)
        # The 7x7 head pads with zeros itself, which keeps the time and frequency sizes
        # and avoids copying the activation at full resolution first.
        return self.output_conv(z)
