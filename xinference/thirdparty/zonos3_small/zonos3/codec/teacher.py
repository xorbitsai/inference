# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (Zyphra zonos3 port): sglang_omni/models/zonos3/components/semantic_features.py; changes:
# Wav2Vec2BertModel.from_pretrained -> a parameter container built from the teacher config (exactly the modules
# teacher_states reads) loaded from the artifact's teacher.safetensors; the SeamlessM4TFeatureExtractor window and
# mel filters come from the artifact (fbank.window, fbank.mel_filters); torchaudio's Resample kernel ->
# zonos3.audio.sinc_kernel; the Triton launches -> the CuTe DSL wrappers of zonos3.codec.kernels.teacher_kernels.
"""The w2v-BERT teacher that maps a reference lane's filterbank to semantic features at codec frames."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from zonos3 import safetensors
from zonos3.audio import sinc_kernel
from zonos3.codec.codec_layers import sinc_resample
from zonos3.codec.kernels.codec_kernels import is_kernel_device
from zonos3.codec.kernels.teacher_kernels import gated_causal_depthwise_convolution, relative_key_attention
from zonos3.codec.kernels.teacher_norm_kernels import residual_layer_norm

TEACHER_FILE = "teacher.safetensors"
TEACHER_SAMPLE_RATE_HZ = 16000
# note (zhaochenyang20): The teacher's SeamlessM4TFeatureExtractor filterbank, computed in torch on the encoder's
# device; the extractor's per-frame numpy loop held the GIL for about 17% of the serving process.
INT16_FULL_SCALE = 32768
TEACHER_WINDOW_SAMPLES = 400
TEACHER_HOP_SAMPLES = 160
TEACHER_FFT_SAMPLES = 512
TEACHER_MEL_BINS = 80
TEACHER_PREEMPHASIS_COEFFICIENT = 0.97
TEACHER_MEL_FLOOR = 1.192092955078125e-07
TEACHER_NORMALIZATION_EPSILON = 1e-7
# Consecutive 80-bin filterbank frames stacked into one 160-dim teacher frame.
TEACHER_FRAME_STACK = 2
# Each codec frame averages the teacher frames under a centered window this many codec frames wide.
SEMANTIC_WINDOW_RATIO = 2.0
TEACHER_POSITION_EMBEDDINGS_TYPE = "relative_key"
TEACHER_HIDDEN_ACT = "swish"
# The conformer's half-step feed-forward residuals.
FEED_FORWARD_RESIDUAL_SCALE = 0.5
# The gated depthwise convolution kernel runs 64-channel blocks.
CONVOLUTION_BLOCK_CHANNELS = 64
FBANK_WINDOW = "fbank.window"
FBANK_MEL_FILTERS = "fbank.mel_filters"


class TeacherFeedForward(nn.Module):
    """Wav2Vec2BertFeedForward in eval mode: output_dense(silu(intermediate_dense(x)))."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.intermediate_dense = nn.Linear(hidden_size, intermediate_size)
        self.output_dense = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.output_dense(F.silu(self.intermediate_dense(hidden_states)))


class TeacherSelfAttention(nn.Module):
    """The relative-key self-attention parameters, query/key/value projections stacked."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = config["hidden_size"]
        self.num_heads: int = config["num_attention_heads"]
        self.head_size: int = hidden_size // self.num_heads
        self.scaling: float = self.head_size**-0.5
        self.left_max_position_embeddings: int = config["left_max_position_embeddings"]
        self.right_max_position_embeddings: int = config["right_max_position_embeddings"]
        self.query_key_value_weight = nn.Parameter(torch.empty(3 * hidden_size, hidden_size), requires_grad=False)
        self.query_key_value_bias = nn.Parameter(torch.empty(3 * hidden_size), requires_grad=False)
        self.distance_embedding = nn.Embedding(
            self.left_max_position_embeddings + self.right_max_position_embeddings + 1, self.head_size
        )
        self.linear_out = nn.Linear(hidden_size, hidden_size)


class TeacherConvolutionModule(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = config["hidden_size"]
        eps = config["layer_norm_eps"]
        kernel_size = config["conv_depthwise_kernel_size"]
        self.layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.pointwise_conv1 = nn.Conv1d(hidden_size, 2 * hidden_size, 1, bias=False)
        self.depthwise_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False)
        self.depthwise_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.pointwise_conv2 = nn.Conv1d(hidden_size, hidden_size, 1, bias=False)


class TeacherLayer(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = config["hidden_size"]
        eps = config["layer_norm_eps"]
        self.ffn1_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.ffn1 = TeacherFeedForward(hidden_size, config["intermediate_size"])
        self.self_attn_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.self_attn = TeacherSelfAttention(config)
        self.conv_module = TeacherConvolutionModule(config)
        self.ffn2_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.ffn2 = TeacherFeedForward(hidden_size, config["intermediate_size"])
        self.final_layer_norm = nn.LayerNorm(hidden_size, eps=eps)


class TeacherFeatureProjection(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(config["feature_projection_input_dim"], eps=config["layer_norm_eps"])
        self.projection = nn.Linear(config["feature_projection_input_dim"], config["hidden_size"])


class TeacherEncoder(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.layers = nn.ModuleList(TeacherLayer(config) for _ in range(config["num_hidden_layers"]))


class Wav2Vec2BertTeacher(nn.Module):
    """The parameters of a Wav2Vec2BertModel that teacher_states reads, under the transformers module names."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        assert config["position_embeddings_type"] == TEACHER_POSITION_EMBEDDINGS_TYPE, config
        assert config["hidden_act"] == TEACHER_HIDDEN_ACT, config
        assert not config.get("add_adapter") and not config.get("use_intermediate_ffn_before_adapter"), config
        assert config["hidden_size"] % CONVOLUTION_BLOCK_CHANNELS == 0, config["hidden_size"]
        self.config = config
        self.feature_projection = TeacherFeatureProjection(config)
        self.encoder = TeacherEncoder(config)


class W2vBertSemanticFeatures(nn.Module):
    """Frozen bf16 w2v-BERT teacher whose last hidden state is box-averaged to codec frames."""

    def __init__(
        self, teacher: Wav2Vec2BertTeacher, fbank_window: torch.Tensor, fbank_mel_filters: torch.Tensor,
        input_sample_rate_hz: int,
    ) -> None:
        super().__init__()
        self.input_sample_rate_hz: int = input_sample_rate_hz
        sample_indices = torch.arange(TEACHER_WINDOW_SAMPLES)
        frequency_bin_indices = torch.arange(TEACHER_FFT_SAMPLES // 2 + 1)
        phase_indices = sample_indices[:, None] * frequency_bin_indices % TEACHER_FFT_SAMPLES
        fourier_phases_radians = 2 * math.pi * phase_indices.double() / TEACHER_FFT_SAMPLES
        # note (zhaochenyang20): The windowed 512-point real DFT is one matmul; with torch.fft.rfft here, 3 of 8
        # SeedTTS EN servers hit a CUDA illegal memory access or CUFFT_INTERNAL_ERROR while the vocoder thread ran
        # istft.
        self.register_buffer(
            "windowed_fourier_basis",
            fbank_window.double()[:, None]
            * torch.cat([fourier_phases_radians.cos(), fourier_phases_radians.sin()], dim=1),
            persistent=False,
        )
        self.register_buffer("mel_filters", fbank_mel_filters.double(), persistent=False)
        self.teacher = teacher
        # A plain attribute, not a buffer: the teacher audio is resampled on the CPU with the float64-derived kernel
        # the codec was trained with.
        self.teacher_resample_kernel: torch.Tensor = sinc_kernel(input_sample_rate_hz, TEACHER_SAMPLE_RATE_HZ)[0]

    @classmethod
    def from_artifact(
        cls, artifact_directory: str | Path, device: torch.device | str, input_sample_rate_hz: int
    ) -> W2vBertSemanticFeatures:
        """Load teacher.safetensors (bf16 weights, float32 layer norms, float64 filterbank constants) and the teacher
        config embedded in the artifact's config.json under ``teacher``."""
        artifact_directory = Path(artifact_directory)
        teacher_config = json.loads((artifact_directory / "config.json").read_text())["teacher"]
        with safetensors.open(artifact_directory / TEACHER_FILE) as file:
            state = {name: file.read(name) for name in file.keys()}
        window = state.pop(FBANK_WINDOW)
        mel_filters = state.pop(FBANK_MEL_FILTERS)
        with torch.device("meta"):
            teacher = Wav2Vec2BertTeacher(teacher_config)
        teacher.load_state_dict(state, strict=True, assign=True)
        semantic_features = cls(teacher, window, mel_filters, input_sample_rate_hz)
        return semantic_features.to(device).eval().requires_grad_(False)

    def teacher_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        """The (1, samples) CPU waveform resampled to the teacher's 16 kHz on the CPU."""
        rate_divisor = math.gcd(self.input_sample_rate_hz, TEACHER_SAMPLE_RATE_HZ)
        return sinc_resample(
            waveform,
            self.teacher_resample_kernel,
            self.input_sample_rate_hz // rate_divisor,
            TEACHER_SAMPLE_RATE_HZ // rate_divisor,
        )

    def filterbank_features(self, teacher_waveform: torch.Tensor) -> torch.Tensor:
        """(1, teacher frames, 160) float32 features of a (1, samples) 16 kHz waveform, on the waveform's device.

        A lane always holds an even number of filterbank frames, so no stacked frame needs padding or masking.
        """
        assert teacher_waveform.shape[0] == 1, teacher_waveform.shape
        # note (zhaochenyang20): float64 throughout; TF32 on CUDA moved quiet mel bins of SeedTTS EN references by up
        # to 4.5 after normalization.
        analysis_frames = (teacher_waveform[0].double() * INT16_FULL_SCALE).unfold(
            0, TEACHER_WINDOW_SAMPLES, TEACHER_HOP_SAMPLES
        )
        analysis_frames = analysis_frames - analysis_frames.mean(1, keepdim=True)
        analysis_frames = torch.cat(
            [
                analysis_frames[:, :1] * (1 - TEACHER_PREEMPHASIS_COEFFICIENT),
                analysis_frames[:, 1:] - TEACHER_PREEMPHASIS_COEFFICIENT * analysis_frames[:, :-1],
            ],
            dim=1,
        )
        # The extractor stores the spectrum as complex64 before it squares the magnitude in float64.
        real_spectrum, imaginary_spectrum = (
            (analysis_frames @ self.windowed_fourier_basis).float().double().chunk(2, dim=1)
        )
        power_spectrum = real_spectrum**2 + imaginary_spectrum**2
        log_mel_energies = (power_spectrum @ self.mel_filters).clamp(min=TEACHER_MEL_FLOOR).log().float()
        normalized_log_mel = (log_mel_energies - log_mel_energies.mean(0)) / torch.sqrt(
            log_mel_energies.var(0, correction=1) + TEACHER_NORMALIZATION_EPSILON
        )
        return normalized_log_mel.reshape(1, -1, normalized_log_mel.shape[1] * TEACHER_FRAME_STACK)

    def teacher_states(self, input_features: torch.Tensor) -> torch.Tensor:
        """(batch, teacher frames, hidden) float32 last hidden states of (batch, teacher frames, 160) bfloat16
        features.

        The teacher's bf16 autocast pass with every lane frame attended: norms in float32, projections and
        convolutions in bfloat16, and a residual stream that is bfloat16 in the first layer and float32 after its
        final norm. Features off the kernels' devices run the attention and the gated convolution in torch ops.
        """
        # note (zhaochenyang20): fused norms, attention and depthwise convolution took one lane's semantic features
        # from 9.6 ms to 3.1 ms of CUDA graph replay on one H100.
        projection = self.teacher.feature_projection
        _, normalized_features, _ = residual_layer_norm(input_features, projection.layer_norm, torch.bfloat16)
        hidden_states = projection.projection(normalized_features)
        batch_size, frame_count, hidden_size = hidden_states.shape
        layers = self.teacher.encoder.layers
        _, normalized_states, _ = residual_layer_norm(hidden_states, layers[0].ffn1_layer_norm, torch.bfloat16)
        uses_kernels = is_kernel_device(normalized_states)
        for layer_index, layer in enumerate(layers):
            hidden_states, normalized_states, _ = residual_layer_norm(
                hidden_states,
                layer.self_attn_layer_norm,
                torch.bfloat16,
                layer.ffn1(normalized_states),
                FEED_FORWARD_RESIDUAL_SCALE,
            )
            attention = layer.self_attn
            query_key_value_states = F.linear(
                normalized_states, attention.query_key_value_weight, attention.query_key_value_bias
            )
            if uses_kernels:
                attention_output = relative_key_attention(
                    query_key_value_states,
                    attention.distance_embedding.weight,
                    torch.empty_like(normalized_states),
                    attention.scaling,
                    attention.num_heads,
                    attention.head_size,
                    attention.left_max_position_embeddings,
                    attention.right_max_position_embeddings,
                )
            else:
                query, key, value = query_key_value_states.view(
                    batch_size, frame_count, 3, attention.num_heads, attention.head_size
                ).permute(2, 0, 3, 1, 4)
                positions = torch.arange(frame_count, device=normalized_states.device)
                distance_indices = (positions[None, :] - positions[:, None]).clamp(
                    -attention.left_max_position_embeddings,
                    attention.right_max_position_embeddings,
                ) + attention.left_max_position_embeddings
                position_bias = (
                    (query @ attention.distance_embedding.weight.T)
                    .float()
                    .gather(-1, distance_indices.expand(*query.shape[:2], -1, -1))
                )
                probabilities = (
                    (query.float() @ key.float().transpose(-1, -2) + position_bias) * attention.scaling
                ).softmax(dim=-1)
                attention_output = (
                    (probabilities.to(value.dtype) @ value)
                    .transpose(1, 2)
                    .reshape(batch_size, frame_count, hidden_size)
                )
            hidden_states, normalized_states, _ = residual_layer_norm(
                hidden_states,
                layer.conv_module.layer_norm,
                torch.bfloat16,
                attention.linear_out(attention_output),
            )
            convolution = layer.conv_module
            kernel_size = convolution.depthwise_conv.kernel_size[0]
            projected_states = F.linear(normalized_states, convolution.pointwise_conv1.weight[..., 0])
            if uses_kernels:
                convolved_states = gated_causal_depthwise_convolution(
                    projected_states, convolution.depthwise_conv.weight, torch.empty_like(normalized_states)
                )
            else:
                projected_values, gates = projected_states.float().chunk(2, dim=-1)
                gated_states = (projected_values * torch.sigmoid(gates)).to(projected_states.dtype)
                convolved_states = (
                    F.conv1d(
                        F.pad(gated_states.float().transpose(1, 2), (kernel_size - 1, 0)),
                        convolution.depthwise_conv.weight.float(),
                        groups=hidden_size,
                    )
                    .transpose(1, 2)
                    .to(normalized_states.dtype)
                )
            _, activated_states, _ = residual_layer_norm(
                convolved_states,
                convolution.depthwise_layer_norm,
                torch.bfloat16,
                should_apply_silu=True,
            )
            hidden_states, normalized_states, _ = residual_layer_norm(
                hidden_states,
                layer.ffn2_layer_norm,
                torch.bfloat16,
                F.linear(activated_states, convolution.pointwise_conv2.weight[..., 0]),
            )
            # The final norm's float32 output is the next residual; the next layer's first norm reads it in the same
            # pass.
            _, hidden_states, normalized_states = residual_layer_norm(
                hidden_states,
                layer.final_layer_norm,
                torch.float32,
                layer.ffn2(normalized_states),
                FEED_FORWARD_RESIDUAL_SCALE,
                (layers[layer_index + 1].ffn1_layer_norm if layer_index + 1 < len(layers) else None),
            )
        return hidden_states

    @torch.inference_mode()
    def forward(self, teacher_waveform: torch.Tensor, frame_count: int) -> torch.Tensor:
        """Map a (1, samples) 16 kHz device waveform to (1, hidden, frame_count) float32 features.

        Each codec frame box-averages the teacher states under a centered window; its edges fall on fractional
        teacher frames, so boundary frames count in proportion to their overlap, via prefix sums.
        """
        filterbank_features = self.filterbank_features(teacher_waveform)
        device = filterbank_features.device
        input_features = filterbank_features.to(torch.bfloat16)
        teacher_hidden_states = self.teacher_states(input_features).transpose(1, 2)
        teacher_frame_count = teacher_hidden_states.shape[-1]
        ratio = teacher_frame_count / frame_count
        centers = (torch.arange(frame_count, device=device, dtype=torch.float32) + 0.5) * ratio
        half_width = 0.5 * SEMANTIC_WINDOW_RATIO * ratio
        window_bounds = torch.stack([centers - half_width, centers + half_width]).clamp(0, teacher_frame_count)
        bound_indices = window_bounds.floor().long()
        prefix_sums = F.pad(teacher_hidden_states.cumsum(dim=-1), (1, 0))
        bound_integrals = prefix_sums[..., bound_indices] + teacher_hidden_states[
            ..., bound_indices.clamp(max=teacher_frame_count - 1)
        ] * (window_bounds - bound_indices)
        return (bound_integrals[..., 1, :] - bound_integrals[..., 0, :]) / (window_bounds[1] - window_bounds[0])
