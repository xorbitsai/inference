# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (Zyphra zonos3 port): sglang_omni/models/zonos3/components/codec_encoder.py; changes: imports
# point at zonos3; from_model_directory -> from_artifact (strict assign-load of codec_encoder.safetensors and the
# teacher's teacher.safetensors; renames and dtype conversions moved to export_encoder.py); the platform check is the
# device check; the acoustic half of lane_codes is its own method (acoustic_latent); Encoder facade (int16 [F, 10]
# codes of a 44.1 kHz waveform) added.
"""Zonos3 codec encoder: 44.1 kHz reference audio to 10 x 4096 codes, with w2v-BERT semantic features."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from zonos3 import safetensors
from zonos3.codec.codec import (
    CODEBOOK_COUNT,
    CONVNEXT_DEPTH,
    CONVNEXT_HIDDEN_DIMENSION,
    EXTERNAL_RESAMPLE_RATIO,
    EXTERNAL_SAMPLES_PER_FRAME,
    INTERNAL_RESAMPLE_RATIO,
    INTERNAL_SAMPLES_PER_FRAME,
    LARGE_STAGE,
    SAMPLE_RATE_HZ,
    SEMANTIC_DIMENSION,
    SMALL_STAGE,
    STAGE_PATCH_SIZE,
    SemanticResidualQuantizer,
)
from zonos3.codec.codec_encoder_layers import (
    RESIDUAL_UNIT_DILATIONS,
    EncoderBlock,
    encoder_transformer_forward,
)
from zonos3.codec.codec_layers import (
    CausalConv1d,
    ConvNeXtBlock,
    patch_down,
    sinc_resample,
)
from zonos3.codec.codec_transformer import (
    ProjectedTransformer,
    rotary_tables,
)
from zonos3.codec.kernels.codec_encoder_kernels import biased_patch_down
from zonos3.codec.kernels.codec_kernels import is_kernel_device
from zonos3.codec.teacher import (
    TEACHER_SAMPLE_RATE_HZ,
    W2vBertSemanticFeatures,
)

ENCODER_FILE = "codec_encoder.safetensors"
TEACHER_HIDDEN_DIMENSION = 1024
# The encoder runs on zero-padded 20 s lanes; a clip longer than one lane continues on further lanes that each carry 10 s of real left context whose codes are discarded.
LANE_FRAMES = 300
LANE_CONTEXT_FRAMES = 150
# note (zhaochenyang20): Only the teacher sees the whole zero-padded lane; the acoustic encoder and the semantic modules are causal, so they run on the lane's real frames padded to a multiple of this many, one CUDA graph per length; on one H100 a 7.7 s reference encodes in 43 ms instead of the whole lane's 65 ms.
ENCODE_GRAPH_BUCKET_FRAMES = 8
TEACHER_LANE_SAMPLES = math.ceil(
    LANE_FRAMES * EXTERNAL_SAMPLES_PER_FRAME * TEACHER_SAMPLE_RATE_HZ / SAMPLE_RATE_HZ
)

ENCODER_INPUT_CHANNELS = 64
ENCODER_INPUT_KERNEL_SIZE = 7
# (input channels, output channels, stride) per waveform downsampling block.
ENCODER_BLOCK_SHAPES = ((64, 128, 2), (128, 256, 4))
WAVEFORM_PATCH_SIZE = 23
ENCODER_TRANSFORMER_STAGES = (
    replace(SMALL_STAGE, input_dimension=5888),
    SMALL_STAGE,
    SMALL_STAGE,
    replace(SMALL_STAGE, output_dimension=640, context_frames=300),
    LARGE_STAGE,
)
ENCODER_TRANSFORMER_CHECKPOINT_INDICES = (4, 6, 8, 10, 12)
# Every encoder stage attends with 64-dimensional heads; the first runs at 16 frames per codec frame.
ENCODER_HEAD_DIMENSION = 64
FIRST_STAGE_FRAMES_PER_CODE_FRAME = 16
RESIDUAL_UNIT_INFIX_RENAMES: list[tuple[str, str]] = [
    (
        f".block.{unit}.module.block.{checkpoint_index}.{checkpoint_suffix}",
        f".residual_units.{unit}.{module_name}.",
    )
    for unit in range(len(RESIDUAL_UNIT_DILATIONS))
    for checkpoint_index, checkpoint_suffix, module_name in (
        (0, "", "input_activation"),
        (1, "conv.", "dilated_conv"),
        (2, "", "output_activation"),
        (3, "conv.", "pointwise_conv"),
    )
] + [(".block.3.", ".activation."), (".block.4.conv.", ".downsample_conv.")]


@dataclass(frozen=True, kw_only=True)
class ReferenceLane:
    """One lane on the CPU: its internal-rate waveform zero padded to its length bucket, its whole zero-padded 16 kHz teacher waveform, and the frames it contributes.

    Lane frame f is clip frame source_frame + f; the lane contributes clip frames [output_start_frame, output_end_frame).
    """

    internal_waveform: torch.Tensor
    teacher_waveform: torch.Tensor
    source_frame: int
    output_start_frame: int
    output_end_frame: int


@dataclass(kw_only=True)
class ReferenceEncodeGraph:
    """A captured lane length bucket: replay reads the lane's waveforms and writes its codes in place."""

    graph: torch.cuda.CUDAGraph
    internal_waveform: torch.Tensor
    teacher_waveform: torch.Tensor
    codes: torch.Tensor


class Zonos3CodecEncoder(nn.Module):
    """Reference waveform to codes: acoustic encoder, w2v-BERT semantic codebook, residual RVQ.

    The acoustic encoder, semantic encoder and semantic head run under bf16 autocast, the quantizers in float32.
    """

    def __init__(
        self,
        semantic_features: W2vBertSemanticFeatures,
        to_internal_kernel: torch.Tensor,
    ) -> None:
        super().__init__()
        # A plain CPU attribute, not a buffer: the internal-rate waveform is resampled on the CPU, as the codec's training data pipeline did.
        self.to_internal_kernel: torch.Tensor = to_internal_kernel
        self.input_conv = CausalConv1d(
            1, ENCODER_INPUT_CHANNELS, ENCODER_INPUT_KERNEL_SIZE
        )
        self.downsample_blocks = nn.ModuleList(
            EncoderBlock(input_channels, output_channels, stride)
            for input_channels, output_channels, stride in ENCODER_BLOCK_SHAPES
        )
        self.transformer_stages = nn.ModuleList(
            ProjectedTransformer(spec) for spec in ENCODER_TRANSFORMER_STAGES
        )
        self.semantic_encoder = nn.Sequential(
            nn.Conv1d(TEACHER_HIDDEN_DIMENSION, SEMANTIC_DIMENSION, 1),
            *(
                ConvNeXtBlock(SEMANTIC_DIMENSION, CONVNEXT_HIDDEN_DIMENSION)
                for _ in range(CONVNEXT_DEPTH)
            ),
        )
        self.quantizer = SemanticResidualQuantizer()
        self.semantic_features = semantic_features
        self.encode_graphs: dict[int, ReferenceEncodeGraph] = {}
        # Plain attributes, set on the encoder's device after loading: RoPE tables of the longest lane's first stage, which every stage slices.
        self.rotary_cos: torch.Tensor | None = None
        self.rotary_signed_sin: torch.Tensor | None = None
        self.uses_fused_encoder: bool = False

    @classmethod
    def from_artifact(
        cls,
        artifact_directory: str | Path,
        device: torch.device | str,
        semantic_features: nn.Module | None = None,
    ) -> Zonos3CodecEncoder:
        """Load codec_encoder.safetensors (written by zonos3.codec.export_encoder.export_encoder) and the w2v-BERT
        teacher (teacher.safetensors) onto device.

        The file holds every tensor in the dtype the CUDA loader gives it: convolution and linear weights of the
        acoustic encoder, the semantic encoder and the semantic head bfloat16 (autocast would cast them on every
        call), norms, scales and the quantizers float32. ``semantic_features`` replaces the teacher (tests).
        """
        artifact_directory = Path(artifact_directory)
        device = torch.device(device)
        with safetensors.open(artifact_directory / ENCODER_FILE) as file:
            state = {name: file.read(name) for name in file.keys()}
        # A plain CPU attribute: the internal-rate waveform is resampled on the CPU.
        to_internal_kernel = state.pop("to_internal_kernel")
        with torch.device("meta"):
            encoder = cls(nn.Module(), to_internal_kernel)
        encoder.load_state_dict(state, strict=True, assign=True)
        encoder = encoder.eval().requires_grad_(False)
        # The channels-last convolutions read each (O, I, K) weight in (O, K, I) memory; .to() keeps the strides.
        for module in encoder.downsample_blocks.modules():
            if isinstance(module, CausalConv1d):
                module.weight = nn.Parameter(
                    module.weight.detach().transpose(1, 2).contiguous().transpose(1, 2),
                    requires_grad=False,
                )
            else:
                pass
        assert all(
            spec.model_dimension // spec.head_count == ENCODER_HEAD_DIMENSION
            for spec in ENCODER_TRANSFORMER_STAGES
        ), ENCODER_TRANSFORMER_STAGES
        encoder.place(device)
        encoder.semantic_features = (
            W2vBertSemanticFeatures.from_artifact(artifact_directory, device, SAMPLE_RATE_HZ)
            if semantic_features is None
            else semantic_features
        )
        return encoder

    def place(self, device: torch.device | str) -> None:
        """Move the encoder's modules to device and build the device-side caches: normalized codebooks, the RoPE
        tables of the longest lane's first stage, and whether the CuTe DSL kernels (sm_90a) run the fused path."""
        device = torch.device(device)
        self.to(device)
        for quantizer in (
            self.quantizer.semantic_quantizer,
            *self.quantizer.residual_quantizers,
        ):
            quantizer.cache_normalized_codebook()
        # note (zhaochenyang20): the tables depend only on the frame count, so one prefix-sliced pair replaces the ten small kernels each stage of every encode spent rebuilding them, bit for bit.
        self.rotary_cos, self.rotary_signed_sin = rotary_tables(
            torch.arange(
                LANE_FRAMES * FIRST_STAGE_FRAMES_PER_CODE_FRAME,
                device=device,
                dtype=torch.float32,
            ),
            ENCODER_HEAD_DIMENSION,
        )
        self.uses_fused_encoder = is_kernel_device(self.input_conv.weight)

    def acoustic_latent(self, internal_waveform: torch.Tensor) -> torch.Tensor:
        """(B, 1024, frames) bfloat16 acoustic latent of (B, samples) internal-rate device waveforms."""
        device_type = internal_waveform.device.type
        assert self.rotary_cos is not None and self.rotary_signed_sin is not None
        with torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False):
            hidden_states = F.conv1d(
                F.pad(internal_waveform[:, None], (self.input_conv.left_padding, 0)),
                self.input_conv.weight,
            )
            bias = self.input_conv.bias
            for block in self.downsample_blocks:
                hidden_states, bias = block(
                    hidden_states, bias, self.uses_fused_encoder
                )
            hidden_states = biased_patch_down(
                hidden_states, bias, WAVEFORM_PATCH_SIZE, self.uses_fused_encoder
            )
            for stage_index, stage in enumerate(self.transformer_stages):
                if stage_index == 0:
                    pass
                else:
                    hidden_states = patch_down(hidden_states, STAGE_PATCH_SIZE)
                hidden_states = encoder_transformer_forward(
                    stage,
                    hidden_states,
                    self.rotary_cos,
                    self.rotary_signed_sin,
                    self.uses_fused_encoder,
                )
        return hidden_states

    def lane_codes(
        self, internal_waveform: torch.Tensor, teacher_waveform: torch.Tensor
    ) -> torch.Tensor:
        """(10, bucket frames) codes of one lane's device waveforms; the teacher waveform always spans the whole lane."""
        device_type = internal_waveform.device.type
        hidden_states = self.acoustic_latent(internal_waveform)
        semantic_states = self.semantic_features(teacher_waveform, LANE_FRAMES)[
            ..., : hidden_states.shape[-1]
        ]
        with torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False):
            semantic_states = self.semantic_encoder(semantic_states)
        semantic_codes, semantic_quantized = self.quantizer.semantic_quantizer.encode(
            semantic_states.float()
        )
        with torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False):
            semantic_prediction = self.quantizer.semantic_head(semantic_quantized)
        residual_codes = self.quantizer.encode_residual(
            hidden_states, semantic_prediction
        )
        return torch.cat([semantic_codes[:, None], residual_codes], dim=1)[0]

    @torch.inference_mode()
    def capture_encode_graphs(self) -> None:
        """Capture every lane length bucket before serving, so no capture overlaps the vocoder's."""
        device = self.input_conv.weight.device
        graph_pool = torch.cuda.graph_pool_handle()
        graph_stream = torch.cuda.Stream(device=device)
        # note (zhaochenyang20): the graphs share one pool, so longest first each shorter bucket reuses blocks the longer ones freed; on one H100 the reference encoder reserved 8.8 GiB shortest first and 5.3 GiB longest first.
        for bucket_frames in reversed(
            (
                *range(
                    ENCODE_GRAPH_BUCKET_FRAMES, LANE_FRAMES, ENCODE_GRAPH_BUCKET_FRAMES
                ),
                LANE_FRAMES,
            )
        ):
            internal_waveform = torch.zeros(
                1, bucket_frames * INTERNAL_SAMPLES_PER_FRAME, device=device
            )
            teacher_waveform = torch.zeros(1, TEACHER_LANE_SAMPLES, device=device)
            graph_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(graph_stream):
                self.lane_codes(internal_waveform, teacher_waveform)
            torch.cuda.current_stream(device).wait_stream(graph_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=graph_pool,
                stream=graph_stream,
                capture_error_mode="thread_local",
            ):
                codes = self.lane_codes(internal_waveform, teacher_waveform)
            self.encode_graphs[bucket_frames] = ReferenceEncodeGraph(
                graph=graph,
                internal_waveform=internal_waveform,
                teacher_waveform=teacher_waveform,
                codes=codes,
            )

    def reference_lanes(self, waveform: torch.Tensor) -> list[ReferenceLane]:
        """Cut a (1, samples) 44.1 kHz CPU waveform into lanes; both resamplers run on the CPU here."""
        assert waveform.dim() == 2 and waveform.shape[0] == 1, waveform.shape
        waveform = waveform.float()
        frame_count = math.ceil(waveform.shape[-1] / EXTERNAL_SAMPLES_PER_FRAME)
        external_waveform = F.pad(
            waveform, (0, frame_count * EXTERNAL_SAMPLES_PER_FRAME - waveform.shape[-1])
        )
        internal_waveform = sinc_resample(
            waveform,
            self.to_internal_kernel,
            EXTERNAL_RESAMPLE_RATIO,
            INTERNAL_RESAMPLE_RATIO,
        )
        internal_waveform = F.pad(
            internal_waveform,
            (0, frame_count * INTERNAL_SAMPLES_PER_FRAME - internal_waveform.shape[-1]),
        )
        lanes: list[ReferenceLane] = []
        output_start_frame = 0
        while output_start_frame < frame_count:
            source_frame = max(output_start_frame - LANE_CONTEXT_FRAMES, 0)
            output_end_frame = min(frame_count, source_frame + LANE_FRAMES)
            lane_frames = output_end_frame - source_frame
            bucket_frames = min(
                math.ceil(lane_frames / ENCODE_GRAPH_BUCKET_FRAMES)
                * ENCODE_GRAPH_BUCKET_FRAMES,
                LANE_FRAMES,
            )
            lanes.append(
                ReferenceLane(
                    internal_waveform=F.pad(
                        internal_waveform[
                            :,
                            source_frame
                            * INTERNAL_SAMPLES_PER_FRAME : output_end_frame
                            * INTERNAL_SAMPLES_PER_FRAME,
                        ],
                        (0, (bucket_frames - lane_frames) * INTERNAL_SAMPLES_PER_FRAME),
                    ),
                    teacher_waveform=self.semantic_features.teacher_waveform(
                        F.pad(
                            external_waveform[
                                :,
                                source_frame
                                * EXTERNAL_SAMPLES_PER_FRAME : output_end_frame
                                * EXTERNAL_SAMPLES_PER_FRAME,
                            ],
                            (
                                0,
                                (LANE_FRAMES - lane_frames)
                                * EXTERNAL_SAMPLES_PER_FRAME,
                            ),
                        )
                    ),
                    source_frame=source_frame,
                    output_start_frame=output_start_frame,
                    output_end_frame=output_end_frame,
                )
            )
            output_start_frame = output_end_frame
        return lanes

    @torch.inference_mode()
    def encode_lanes(self, lanes: list[ReferenceLane]) -> torch.Tensor:
        """(10, frames) device codes of a clip's lanes, one graph replay of the lane's bucket (or an eager pass) each."""
        device = self.input_conv.weight.device
        codes = torch.empty(
            (CODEBOOK_COUNT, lanes[-1].output_end_frame),
            dtype=torch.int64,
            device=device,
        )
        for lane in lanes:
            encode_graph = self.encode_graphs.get(
                lane.internal_waveform.shape[1] // INTERNAL_SAMPLES_PER_FRAME
            )
            if encode_graph is None:
                lane_codes = self.lane_codes(
                    lane.internal_waveform.to(device),
                    lane.teacher_waveform.to(device),
                )
            else:
                encode_graph.internal_waveform.copy_(lane.internal_waveform)
                encode_graph.teacher_waveform.copy_(lane.teacher_waveform)
                encode_graph.graph.replay()
                lane_codes = encode_graph.codes
            codes[:, lane.output_start_frame : lane.output_end_frame] = lane_codes[
                :,
                lane.output_start_frame
                - lane.source_frame : lane.output_end_frame
                - lane.source_frame,
            ]
        return codes


class Encoder:
    """Reference encoding of 44.1 kHz mono waveforms to int16 (frames, 10) codes, frames = ceil(samples / 2940).

    Lanes of 20 s carry 10 s of left context after the first; graphs=True captures one CUDA graph per lane length
    bucket (about 5 GiB of graph memory), otherwise every lane runs eagerly.
    """

    def __init__(self, model: Zonos3CodecEncoder) -> None:
        self.model = model
        self.device = model.input_conv.weight.device

    @classmethod
    def from_artifact(
        cls, artifact_directory: str | Path, device: torch.device | str, graphs: bool = False
    ) -> Encoder:
        model = Zonos3CodecEncoder.from_artifact(artifact_directory, device)
        if graphs:
            model.capture_encode_graphs()
        else:
            pass
        return cls(model)

    def encode(self, wave: torch.Tensor) -> torch.Tensor:
        """int16 (ceil(n / 2940), 10) host codes of a float (n,) waveform at 44.1 kHz."""
        wave = wave.detach().to("cpu", torch.float32).reshape(1, -1)
        if wave.shape[-1] == 0:
            return torch.zeros((0, CODEBOOK_COUNT), dtype=torch.int16)
        codes = self.model.encode_lanes(self.model.reference_lanes(wave))
        return codes.t().to(torch.int16).cpu()
