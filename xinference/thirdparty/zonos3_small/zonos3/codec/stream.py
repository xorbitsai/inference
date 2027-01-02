# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (zyphra_routes, 2026-11-03): sglang_omni/models/zonos3/components/codec_stream.py
# (SlotPass, Zonos3DecoderStream, convnext_with_history, Zonos3DecoderSlots) and sglang_omni/models/zonos3/
# batched_decode.py (TAIL_CONTEXT_BLOCKS, synthesize_streams, emission with headroom gain and one pinned copy);
# changes: FA3 flash_attn_with_kvcache replaced by a ring-page write of the pass's rotated keys and values plus FA4 paged
# _flash_attn_fwd, slots are plain integers behind the CodecStreams API (acquire/release/push/finish) instead of the
# sglang-omni vocoder scheduler and message types, pass graphs may be captured lazily per bucket, rings are sized by the
# stage's module layers, device work runs on a private thread and CUDA stream, capture_all decodes a warm stream.
"""Zonos3 streams decoded as their codes arrive: a slot carries every causal layer's state, so each frame passes the codec trunk once.

``CodecStreams`` owns the slots of one device. ``push`` advances slots by their new frames in fixed-shape passes (one
CUDA graph per (rows, frames) bucket) and returns each slot's newly stable 44.1 kHz samples; ``finish`` returns the
held-back tail of a slot whose codes are complete.
"""

from __future__ import annotations

import bisect
import concurrent.futures
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from flash_attn.cute.interface import _flash_attn_fwd

from zonos3.codec.codec import (
    BOUNDARY_HOLDBACK_FRAMES,
    CODEBOOK_COUNT,
    CONVNEXT_DEPTH,
    EXTERNAL_RESAMPLE_RATIO,
    EXTERNAL_SAMPLES_PER_FRAME,
    HEAD_FRAMES_PER_CODE_FRAME,
    INTERNAL_RESAMPLE_RATIO,
    STAGE_PATCH_SIZE,
    TO_EXTERNAL_KERNEL_TAPS,
    Decoder,
    Zonos3CodecDecoder,
)
from zonos3.codec.codec_layers import ConvNeXtBlock, patch_up
from zonos3.codec.codec_transformer import rotary_tables
from zonos3.codec.istft_head import (
    ISTFT_FFT_SIZES,
    ISTFT_HOP_SAMPLES,
    ISTFT_MIXER_KERNEL_SIZE,
)
from zonos3.codec.kernels.codec_decoder_kernels import polyphase_resample

# note (zhaochenyang20): FA3 reads a slot's ring through a page table; 16-frame pages keep the tables small, and on one H100 a ring layer's append and window attention took 9-30 us against 35-100 us for index writes, gathers and masked memory-efficient attention.
RING_PAGE_FRAMES = 16
# Eager passes on the capture stream before each capture, so lazily initialized kernels and workspaces exist first.
GRAPH_WARMUP_ITERATIONS = 2
ROW_BUCKETS = (1, 2, 4, 8, 16, 32)
PASS_FRAME_BUCKETS = (1, 2, 4, 8, 16)
# The pushes of the warm stream capture_all decodes: a first request's start (1 frame, then 1 more for the first
# audio) and the growing chunks after it.
WARM_PUSH_FRAMES = (1, 1, 2, 4, 8, 16, 16)
# 600 s at 15 frames per second plus a margin: the page tables address this many frames per slot.
MAX_STREAM_FRAMES = 9600
# A resampler block holds INTERNAL_RESAMPLE_RATIO internal and EXTERNAL_RESAMPLE_RATIO external samples.
HEAD_FRAMES_PER_BLOCK = INTERNAL_RESAMPLE_RATIO // ISTFT_HOP_SAMPLES
# note (zhaochenyang20): The iSTFT half window, the mixer's half kernel and the resampler's half width reach 1184 internal samples back, so a slotted stream's tail is synthesized again from two blocks before its first unsent one.
TAIL_CONTEXT_BLOCKS = math.ceil(
    (
        max(ISTFT_FFT_SIZES) // 2
        + ISTFT_MIXER_KERNEL_SIZE // 2
        + (TO_EXTERNAL_KERNEL_TAPS - INTERNAL_RESAMPLE_RATIO) // 2
    )
    / INTERNAL_RESAMPLE_RATIO
)


@dataclass(kw_only=True)
class SlotPass:
    """Static inputs (rows, codebooks x frames + 2) of one fixed-shape pass: each row's codes, slot and real frame count.

    Once captured, replaying graph writes the rows' new complex spectra (rows, bins, frames x 16) into spectra.
    """

    inputs: torch.Tensor
    graph: torch.cuda.CUDAGraph | None = None
    spectra: list[torch.Tensor] = field(default_factory=list)


def pass_input_views(
    inputs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The codes (rows, codebooks, frames), slots (rows,) and real frame counts (rows,) packed in a pass's inputs."""
    return (
        inputs[:, :-2].unflatten(1, (CODEBOOK_COUNT, -1)),
        inputs[:, -2],
        inputs[:, -1],
    )


@dataclass(kw_only=True)
class Zonos3DecoderStream:
    """One stream's slot, the frames its slot has decoded, and its kept spectra (bins, head frames) per resolution.

    The spectra start at spectra_first_head_frame, early enough to synthesize every sample not yet sent;
    emitted_sample_count external samples have been returned.
    """

    slot: int
    pushed_frame_count: int = 0
    spectra: list[torch.Tensor] = field(default_factory=list)
    spectra_first_head_frame: int = 0
    emitted_sample_count: int = 0


def convnext_with_history(
    block: ConvNeXtBlock,
    hidden_states: torch.Tensor,
    history: torch.Tensor,
    valid_frame_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a causal ConvNeXt block on (B, C, T) states after each row's kept inputs; returns the states and the inputs to keep.

    A row's kept inputs end at its last real frame, valid_frame_counts (B,), so padded frames never enter them.
    """
    extended_states = torch.cat([history, hidden_states], dim=-1)
    convolved = F.conv1d(
        extended_states,
        block.dwconv.weight,
        block.dwconv.bias,
        groups=block.dwconv.groups,
    )
    history_indices = (
        valid_frame_counts[:, None]
        + torch.arange(history.shape[-1], device=extended_states.device)[None, :]
    )
    next_history = extended_states.gather(
        2, history_indices[:, None, :].expand(-1, extended_states.shape[1], -1)
    )
    return block.add_pointwise(hidden_states, convolved), next_history


class Zonos3DecoderSlots:
    """The decoder state of up to stream_slots streams in static buffers, advanced together by fixed-shape passes.

    A slot holds a stream's frame count, its ConvNeXt inputs and per-layer rings of rotated keys and values that FA4 reads through page tables; padding rows of a pass point at a scratch slot past the last, and every (rows, frames) pass is a captured graph.
    """

    def __init__(
        self,
        decoder: Zonos3CodecDecoder,
        *,
        stream_slots: int,
        row_buckets: tuple[int, ...],
        pass_frame_buckets: tuple[int, ...],
        max_stream_frames: int,
    ) -> None:
        self.decoder = decoder
        self.max_stream_frames = max_stream_frames
        self.device = decoder.to_external_kernel.device
        self.scratch_slot = stream_slots
        self.free_slots = list(range(stream_slots - 1, -1, -1))
        self.free_slots_lock = threading.Lock()
        self.row_buckets = row_buckets
        self.pass_frame_buckets = pass_frame_buckets
        self.graph_pool: tuple[int, int] | None = None
        self.capture_stream: torch.cuda.Stream | None = None
        buffer_count = stream_slots + 1
        semantic_block = decoder.quantizer.semantic_head[0]
        head_block = decoder.head.blocks[0]
        with torch.inference_mode():
            self.seen_frame_counts = torch.zeros(
                buffer_count, dtype=torch.long, device=self.device
            )
            self.quantizer_histories = torch.zeros(
                CONVNEXT_DEPTH,
                buffer_count,
                semantic_block.dwconv.in_channels,
                semantic_block.dwconv.left_padding,
                dtype=semantic_block.dwconv.weight.dtype,
                device=self.device,
            )
            self.head_histories = torch.zeros(
                len(decoder.head.blocks),
                buffer_count,
                head_block.dwconv.in_channels,
                head_block.dwconv.left_padding,
                dtype=head_block.dwconv.weight.dtype,
                device=self.device,
            )
            self.window_frames: list[int] = []
            self.page_tables: list[torch.Tensor] = []
            self.ring_keys: list[torch.Tensor] = []
            self.ring_values: list[torch.Tensor] = []
            for stage_index, stage in enumerate(decoder.transformer_stages):
                states_per_frame = STAGE_PATCH_SIZE**stage_index
                self.window_frames.append(stage.spec.context_frames - 1)
                # A ring holds the attention window plus the longest pass; a stage's page table maps position p to ring entry p mod the ring length.
                ring_pages = math.ceil(
                    (
                        self.window_frames[-1]
                        + max(pass_frame_buckets) * states_per_frame
                    )
                    / RING_PAGE_FRAMES
                )
                self.page_tables.append(
                    (
                        torch.arange(buffer_count, device=self.device)[:, None]
                        * ring_pages
                        + torch.arange(
                            # A pass appends its whole frame bucket, padded frames included, past the last real frame.
                            math.ceil(
                                (max_stream_frames + max(pass_frame_buckets))
                                * states_per_frame
                                / RING_PAGE_FRAMES
                            ),
                            device=self.device,
                        )[None, :]
                        % ring_pages
                    ).to(torch.int32)
                )
                for rings in (self.ring_keys, self.ring_values):
                    rings.append(
                        torch.zeros(
                            len(stage.layers),
                            buffer_count * ring_pages,
                            RING_PAGE_FRAMES,
                            stage.spec.head_count,
                            stage.spec.model_dimension // stage.spec.head_count,
                            dtype=stage.input_proj.weight.dtype,
                            device=self.device,
                        )
                    )
            self.passes: dict[tuple[int, int], SlotPass] = {}
            for row_count in row_buckets:
                for frame_count in pass_frame_buckets:
                    inputs = torch.zeros(
                        row_count, CODEBOOK_COUNT * frame_count + 2, dtype=torch.long
                    )
                    pass_input_views(inputs)[1].fill_(self.scratch_slot)
                    self.passes[(row_count, frame_count)] = SlotPass(
                        inputs=inputs.to(self.device)
                    )

    @torch.inference_mode()
    def acquire(self) -> Zonos3DecoderStream | None:
        """A stream in a free slot with empty state, or None when every slot is held; runs on the decode stream."""
        with self.free_slots_lock:
            if self.free_slots:
                slot = self.free_slots.pop()
            else:
                return None
        self.seen_frame_counts[slot].zero_()
        self.quantizer_histories[:, slot].zero_()
        self.head_histories[:, slot].zero_()
        return Zonos3DecoderStream(slot=slot)

    def release(self, decoder_stream: Zonos3DecoderStream) -> None:
        with self.free_slots_lock:
            assert decoder_stream.slot not in self.free_slots, decoder_stream.slot
            self.free_slots.append(decoder_stream.slot)

    @torch.inference_mode()
    def capture_pass(self, slot_pass: SlotPass) -> None:
        """Capture one pass over the scratch slot (its inputs still hold the scratch rows) into the shared pool."""
        current_stream = torch.cuda.current_stream(self.device)
        if self.capture_stream is None:
            self.capture_stream = torch.cuda.Stream(device=self.device)
            self.graph_pool = torch.cuda.graph_pool_handle()
        else:
            pass
        self.capture_stream.wait_stream(current_stream)
        with torch.cuda.stream(self.capture_stream):
            for _ in range(GRAPH_WARMUP_ITERATIONS):
                self.run_pass(slot_pass)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph,
            pool=self.graph_pool,
            stream=self.capture_stream,
            capture_error_mode="thread_local",
        ):
            slot_pass.spectra = self.run_pass(slot_pass)
        slot_pass.graph = graph
        current_stream.wait_stream(self.capture_stream)

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        """Capture every pass over the scratch slot, largest first so the shared pool grows once."""
        for row_count in reversed(self.row_buckets):
            for frame_count in reversed(self.pass_frame_buckets):
                slot_pass = self.passes[(row_count, frame_count)]
                if slot_pass.graph is None:
                    self.capture_pass(slot_pass)
                else:
                    pass
        torch.cuda.synchronize(self.device)

    def run_pass(self, slot_pass: SlotPass) -> list[torch.Tensor]:
        """Advance the rows' slots by the pass's codes; returns the complex spectra (rows, bins, frames x 16) per resolution.

        Only device tensors of fixed shapes take part, so the same code records a graph and runs eagerly.
        """
        quantizer = self.decoder.quantizer
        codes, row_slots, valid_frame_counts = pass_input_views(slot_pass.inputs)
        hidden_states = quantizer.semantic_quantizer.decode(codes[:, 0])
        quantizer_histories: list[torch.Tensor] = []
        for block_index, block in enumerate(quantizer.semantic_head[:CONVNEXT_DEPTH]):
            hidden_states, history = convnext_with_history(
                block,
                hidden_states,
                self.quantizer_histories[block_index, row_slots],
                valid_frame_counts,
            )
            quantizer_histories.append(history)
        self.quantizer_histories.index_copy_(
            1, row_slots, torch.stack(quantizer_histories)
        )
        hidden_states = quantizer.semantic_head[CONVNEXT_DEPTH](hidden_states)
        for codebook_index, residual_quantizer in enumerate(
            quantizer.residual_quantizers
        ):
            cb = codes[:, codebook_index + 1]
            hidden_states = hidden_states + residual_quantizer.decode(
                cb.clamp_min(0)
            ) * (cb >= 0).unsqueeze(1).to(hidden_states.dtype)
        seen_frame_counts = self.seen_frame_counts[row_slots]
        for stage_index, stage in enumerate(self.decoder.transformer_stages):
            if stage_index == 0:
                hidden_states = hidden_states.to(stage.input_proj.weight.dtype)
            else:
                hidden_states = patch_up(hidden_states, STAGE_PATCH_SIZE)
            hidden_states = stage.input_proj(hidden_states.transpose(1, 2))
            row_count, frame_count, model_dimension = hidden_states.shape
            head_count = stage.spec.head_count
            head_dimension = model_dimension // head_count
            first_positions = seen_frame_counts * STAGE_PATCH_SIZE**stage_index
            positions = (
                first_positions[:, None]
                + torch.arange(frame_count, device=self.device)[None, :]
            )
            rotary_cos, rotary_signed_sin = rotary_tables(
                positions[:, None].float(), head_dimension
            )
            page_table = self.page_tables[stage_index][row_slots]
            # Each row appends all its frames at its own positions; those past its real ones are overwritten by its next pass, and no real frame attends them.
            ring_rows = (
                page_table.gather(1, positions // RING_PAGE_FRAMES).long()
                * RING_PAGE_FRAMES
                + positions % RING_PAGE_FRAMES
            ).flatten()
            key_lengths = (first_positions + frame_count).to(torch.int32)
            for layer_index, layer in enumerate(stage.layers):
                # The rings hold keys rotated and rounded to the value dtype, the bits a whole decode's attention reads.
                query, key, value = layer.rotated_states(
                    hidden_states, rotary_cos, rotary_signed_sin, 0, frame_count
                )
                ring_keys = self.ring_keys[stage_index][layer_index]
                ring_values = self.ring_values[stage_index][layer_index]
                ring_keys.view(-1, head_count, head_dimension).index_copy_(
                    0, ring_rows, key.transpose(1, 2).reshape(-1, head_count, head_dimension)
                )
                ring_values.view(-1, head_count, head_dimension).index_copy_(
                    0, ring_rows, value.transpose(1, 2).reshape(-1, head_count, head_dimension)
                )
                attention = _flash_attn_fwd(
                    query.transpose(1, 2),
                    ring_keys,
                    ring_values,
                    seqused_k=key_lengths,
                    page_table=page_table,
                    causal=True,
                    window_size_left=self.window_frames[stage_index],
                    window_size_right=0,
                )[0]
                hidden_states = layer.add_attention(
                    hidden_states,
                    attention.reshape(row_count, frame_count, model_dimension),
                )
            if stage.output_proj is None:
                pass
            else:
                hidden_states = stage.output_proj(hidden_states)
            hidden_states = hidden_states.transpose(1, 2)
        head = self.decoder.head
        head_valid_frame_counts = valid_frame_counts * HEAD_FRAMES_PER_CODE_FRAME
        head_histories: list[torch.Tensor] = []
        for block_index, block in enumerate(head.blocks):
            hidden_states, history = convnext_with_history(
                block,
                hidden_states,
                self.head_histories[block_index, row_slots],
                head_valid_frame_counts,
            )
            head_histories.append(history)
        self.head_histories.index_copy_(1, row_slots, torch.stack(head_histories))
        self.seen_frame_counts.index_add_(0, row_slots, valid_frame_counts)
        return head.spectra(hidden_states.transpose(1, 2))

    def pass_for(self, row_count: int, frame_count: int) -> SlotPass:
        """The smallest pass bucket holding row_count rows of frame_count frames."""
        return self.passes[
            (
                self.row_buckets[bisect.bisect_left(self.row_buckets, row_count)],
                self.pass_frame_buckets[
                    bisect.bisect_left(self.pass_frame_buckets, frame_count)
                ],
            )
        ]

    @torch.inference_mode()
    def advance(
        self, decoder_streams: list[Zonos3DecoderStream], codes: list[torch.Tensor]
    ) -> None:
        """Run each stream's new (codebooks, frames) codes through its slot and append their spectra to its kept spectra.

        Streams go in passes of at most max(row_buckets) rows and max(pass_frame_buckets) frames each, on the caller's stream.
        """
        for decoder_stream, stream_codes in zip(decoder_streams, codes, strict=True):
            if (
                decoder_stream.pushed_frame_count + stream_codes.shape[1]
                > self.max_stream_frames
            ):
                raise ValueError(
                    f"Zonos3 decoder slots hold streams of at most {self.max_stream_frames} frames"
                )
            else:
                pass
        longest_pass_frames = self.pass_frame_buckets[-1]
        consumed_frame_counts = [0] * len(decoder_streams)
        while True:
            pending_indices = [
                index
                for index, stream_codes in enumerate(codes)
                if consumed_frame_counts[index] < stream_codes.shape[1]
            ]
            if not pending_indices:
                return
            else:
                pass
            for group_start in range(0, len(pending_indices), self.row_buckets[-1]):
                group_indices = pending_indices[
                    group_start : group_start + self.row_buckets[-1]
                ]
                group_frame_counts = [
                    min(
                        codes[index].shape[1] - consumed_frame_counts[index],
                        longest_pass_frames,
                    )
                    for index in group_indices
                ]
                slot_pass = self.pass_for(len(group_indices), max(group_frame_counts))
                if slot_pass.graph is None:
                    self.capture_pass(slot_pass)
                else:
                    pass
                host_inputs = torch.zeros(slot_pass.inputs.shape, dtype=torch.long)
                host_codes, host_row_slots, host_valid_frame_counts = pass_input_views(
                    host_inputs
                )
                host_row_slots.fill_(self.scratch_slot)
                for row, (index, row_frame_count) in enumerate(
                    zip(group_indices, group_frame_counts, strict=True)
                ):
                    first_frame = consumed_frame_counts[index]
                    host_codes[row, :, :row_frame_count] = codes[index][
                        :, first_frame : first_frame + row_frame_count
                    ]
                    host_row_slots[row] = decoder_streams[index].slot
                    host_valid_frame_counts[row] = row_frame_count
                # The caching host allocator keeps a pinned block until its copy has run.
                slot_pass.inputs.copy_(host_inputs.pin_memory(), non_blocking=True)
                assert slot_pass.graph is not None
                slot_pass.graph.replay()
                for row, (index, row_frame_count) in enumerate(
                    zip(group_indices, group_frame_counts, strict=True)
                ):
                    decoder_stream = decoder_streams[index]
                    new_spectra = [
                        spectrum[row, :, : row_frame_count * HEAD_FRAMES_PER_CODE_FRAME]
                        for spectrum in slot_pass.spectra
                    ]
                    if decoder_stream.spectra:
                        decoder_stream.spectra = [
                            torch.cat([kept, new], dim=-1)
                            for kept, new in zip(
                                decoder_stream.spectra, new_spectra, strict=True
                            )
                        ]
                    else:
                        decoder_stream.spectra = [
                            spectrum.clone() for spectrum in new_spectra
                        ]
                    decoder_stream.pushed_frame_count += row_frame_count
                    consumed_frame_counts[index] += row_frame_count


def synthesize_streams(
    decoder: Zonos3CodecDecoder,
    decoder_streams: list[Zonos3DecoderStream],
    sample_ranges: list[tuple[int, int]],
) -> list[torch.Tensor]:
    """Each stream's external samples [start, stop) from its kept spectra; start and stop lie on resampler blocks.

    A stop short of the stream's last frame leaves its held-back boundary unsent, so its window is right-padded to the longest and synthesized in one batch; a stream that sends its end is synthesized at its own length.
    """
    head = decoder.head
    window_first_blocks: list[int] = []
    windows: list[list[torch.Tensor]] = []
    for decoder_stream, (start_sample, stop_sample) in zip(
        decoder_streams, sample_ranges, strict=True
    ):
        assert start_sample % EXTERNAL_RESAMPLE_RATIO == 0, start_sample
        window_first_block = max(
            start_sample // EXTERNAL_RESAMPLE_RATIO - TAIL_CONTEXT_BLOCKS, 0
        )
        window_offset = (
            window_first_block * HEAD_FRAMES_PER_BLOCK
            - decoder_stream.spectra_first_head_frame
        )
        assert window_offset >= 0, window_offset
        # The kept spectra start at this call's window, so a call that fails later can be retried from the same start.
        decoder_stream.spectra = [
            spectrum[:, window_offset:] for spectrum in decoder_stream.spectra
        ]
        decoder_stream.spectra_first_head_frame = (
            window_first_block * HEAD_FRAMES_PER_BLOCK
        )
        window_first_blocks.append(window_first_block)
        windows.append(decoder_stream.spectra)
    window_head_frames = [window[0].shape[-1] for window in windows]
    batch_head_frames = max(window_head_frames)
    alone_rows = [
        row
        for row, (decoder_stream, (_, stop_sample)) in enumerate(
            zip(decoder_streams, sample_ranges, strict=True)
        )
        if stop_sample
        == decoder_stream.pushed_frame_count * EXTERNAL_SAMPLES_PER_FRAME
        and window_head_frames[row] < batch_head_frames
    ]
    shared_rows = [row for row in range(len(windows)) if row not in alone_rows]
    waveforms: dict[int, torch.Tensor] = {}
    for row_group, group_head_frames in [
        ([row], window_head_frames[row]) for row in alone_rows
    ] + [(shared_rows, batch_head_frames)]:
        if row_group:
            internal_waveform = head.synthesize(
                [
                    torch.stack(
                        [
                            F.pad(
                                windows[row][resolution],
                                (0, group_head_frames - window_head_frames[row]),
                            )
                            for row in row_group
                        ]
                    )
                    for resolution in range(len(ISTFT_FFT_SIZES))
                ],
                group_head_frames * ISTFT_HOP_SAMPLES,
            )
            waveforms.update(
                zip(
                    row_group,
                    polyphase_resample(
                        internal_waveform,
                        decoder.to_external_kernel,
                        INTERNAL_RESAMPLE_RATIO,
                        EXTERNAL_RESAMPLE_RATIO,
                    ),
                    strict=True,
                )
            )
        else:
            pass
    chunks: list[torch.Tensor] = []
    for row, (start_sample, stop_sample) in enumerate(sample_ranges):
        window_first_sample = window_first_blocks[row] * EXTERNAL_RESAMPLE_RATIO
        chunks.append(
            waveforms[row][
                start_sample
                - window_first_sample : stop_sample
                - window_first_sample
            ]
        )
    return chunks


def stable_sample_count(pushed_frame_count: int) -> int:
    """Samples that no later frame can change."""
    return (
        max(pushed_frame_count - BOUNDARY_HOLDBACK_FRAMES, 0)
        * EXTERNAL_SAMPLES_PER_FRAME
    )


class CodecStreams:
    """Streaming decode of up to max_slots concurrent streams on one device.

    ``push`` returns, per slot, the 44.1 kHz float32 samples (host tensors, headroom gain applied) that no later frame can
    change: all but the last pushed frame. ``finish`` returns that held-back frame. Calls must come from one thread at a
    time (the codec thread). All device work runs on the object's own worker thread and CUDA stream, so the warm-up of
    ``capture_all`` and serving share handles, plans and allocator pool; every call returns with its samples on the host.
    """

    def __init__(
        self,
        decoder: Decoder | str | Path,
        device: torch.device | str | None = None,
        max_slots: int = 16,
        *,
        max_stream_frames: int = MAX_STREAM_FRAMES,
        row_buckets: tuple[int, ...] = ROW_BUCKETS,
        pass_frame_buckets: tuple[int, ...] = PASS_FRAME_BUCKETS,
    ) -> None:
        if not isinstance(decoder, Decoder):
            assert device is not None, "loading the decoder needs a device"
            decoder = Decoder.load(decoder, device)
        else:
            pass
        self.decoder = decoder
        self.device = decoder.device
        # Buckets beyond the first that holds every slot are never used.
        largest_rows = row_buckets[min(bisect.bisect_left(row_buckets, max_slots), len(row_buckets) - 1)]
        self.slots = Zonos3DecoderSlots(
            decoder.model,
            stream_slots=max_slots,
            row_buckets=tuple(rows for rows in row_buckets if rows <= largest_rows),
            pass_frame_buckets=pass_frame_buckets,
            max_stream_frames=max_stream_frames,
        )
        self.streams: dict[int, Zonos3DecoderStream] = {}
        # Every device call runs on one private thread and CUDA stream, whatever thread calls: the per-thread cuBLAS and
        # cuDNN handles, cuFFT plans and allocator blocks the warm stream of capture_all creates are the ones serving
        # uses. (A first synthesis on a new thread spent 24 ms creating handles; measured on an H100.)
        self.stream = torch.cuda.Stream(self.device, priority=-1)
        self._worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="zonos3-codec")
        torch.cuda.synchronize(self.device)

    def _call(self, function, *args):
        """Run function(*args) on the private thread and stream; device work is complete when it returns."""

        def run():
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream), torch.inference_mode():
                return function(*args)

        return self._worker.submit(run).result()

    def close(self) -> None:
        self._worker.shutdown(wait=True)

    def acquire(self) -> int | None:
        """A free slot with empty state, or None when all are held."""
        decoder_stream = self._call(self.slots.acquire)
        if decoder_stream is None:
            return None
        self.streams[decoder_stream.slot] = decoder_stream
        return decoder_stream.slot

    def release(self, slot: int) -> None:
        self.slots.release(self.streams.pop(slot))

    def capture_all(self) -> None:
        """Capture every pass graph (longest first, one shared pool), then decode one warm stream through a slot.

        The warm stream runs everything a first request's pushes run after the graphs, on the thread and stream that
        serve them: the pinned input and output buffers, the inverse FFT plans of both resolutions (fixed batch, see
        istft_head.INVERSE_FFT_FRAMES), the cuDNN mixer and cuBLAS resampler handles, and the synthesis allocations.
        """
        self._call(self.slots.capture_graphs)
        slot = self.acquire()
        assert slot is not None, "capture_all needs a free slot"
        codes = torch.zeros((1, CODEBOOK_COUNT, sum(WARM_PUSH_FRAMES)), dtype=torch.long)
        position = 0
        for frame_count in WARM_PUSH_FRAMES:
            self.push([slot], codes[:, :, position : position + frame_count], [frame_count])
            position += frame_count
        self.finish(slot)
        self.release(slot)
        torch.cuda.synchronize(self.device)

    def push(
        self,
        slots: list[int],
        codes: torch.Tensor,
        valid_frames: torch.Tensor | list[int],
    ) -> list[torch.Tensor]:
        """Advance each slot by its first valid_frames[b] frames of codes (B, 10, F); returns each slot's new stable samples."""
        assert codes.dim() == 3 and codes.shape[:2] == (len(slots), CODEBOOK_COUNT), codes.shape
        valid_frames = [int(count) for count in valid_frames]
        codes = codes.to("cpu", torch.long)
        decoder_streams = [self.streams[slot] for slot in slots]
        return self._call(self._push, decoder_streams, codes, valid_frames)

    def _push(
        self, decoder_streams: list[Zonos3DecoderStream], codes: torch.Tensor, valid_frames: list[int]
    ) -> list[torch.Tensor]:
        self.slots.advance(
            decoder_streams,
            [codes[row, :, :count] for row, count in enumerate(valid_frames)],
        )
        return self._emit(
            decoder_streams,
            [stable_sample_count(stream.pushed_frame_count) for stream in decoder_streams],
        )

    def finish(self, slot: int) -> torch.Tensor:
        """The samples of a slot not returned yet, through its last pushed frame (the slot stays held until release)."""
        decoder_stream = self.streams[slot]
        [samples] = self._call(
            self._emit,
            [decoder_stream],
            [decoder_stream.pushed_frame_count * EXTERNAL_SAMPLES_PER_FRAME],
        )
        return samples

    @torch.inference_mode()
    def _emit(
        self, decoder_streams: list[Zonos3DecoderStream], stop_samples: list[int]
    ) -> list[torch.Tensor]:
        """Host samples [emitted, stop) of each stream, one device-to-host copy for all of them."""
        ready = [
            index
            for index, (stream, stop) in enumerate(zip(decoder_streams, stop_samples, strict=True))
            if stop > stream.emitted_sample_count
        ]
        sizes = [
            max(stop - stream.emitted_sample_count, 0)
            for stream, stop in zip(decoder_streams, stop_samples, strict=True)
        ]
        if not ready:
            return [torch.zeros(0) for _ in decoder_streams]
        chunks = synthesize_streams(
            self.decoder.model,
            [decoder_streams[index] for index in ready],
            [(decoder_streams[index].emitted_sample_count, stop_samples[index]) for index in ready],
        )
        for index in ready:
            decoder_streams[index].emitted_sample_count = stop_samples[index]
        samples = torch.cat(chunks) * self.decoder.headroom_gain
        # note (zhaochenyang20): The driver queues a pageable copy behind any other thread's, so the samples land in pinned memory.
        host_samples = torch.empty(samples.shape, dtype=samples.dtype, pin_memory=True)
        host_samples.copy_(samples, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        return list(host_samples.split(sizes))
