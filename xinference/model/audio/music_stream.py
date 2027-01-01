# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

_RATE = 48000
MUSIC_CODECS = {"wav": "pcm_s16le", "flac": "flac", "mp3": "libmp3lame"}


class _AudioSink:
    """Non-seekable FFmpeg output. Each drain continues the same container."""

    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, data: bytes) -> int:
        self.data.extend(data)
        return len(data)

    def drain(self) -> bytes:
        data = bytes(self.data)
        self.data.clear()
        return data


class MusicStreamEncoder:
    """Encode stereo 48 kHz audio as a single incrementally flushed stream."""

    def __init__(self, fmt: str):
        self.output = None
        self.sink = _AudioSink()
        if fmt != "pcm":
            import av

            self.output = av.open(
                self.sink, "w", format=fmt, options={"flush_packets": "1"}
            )
            self.stream = self.output.add_stream(MUSIC_CODECS[fmt], rate=_RATE)
            self.stream.layout = "stereo"
            if fmt == "mp3":
                self.stream.bit_rate = 320000

    def encode(self, audio) -> bytes:
        import numpy as np

        if not np.isfinite(audio).all():
            raise RuntimeError("Non-finite decoder PCM")
        pcm = np.rint(audio * 32768).clip(-32768, 32767).astype("<i2")
        return self.encode_pcm(pcm.tobytes())

    def encode_pcm(self, pcm: bytes) -> bytes:
        """Accept interleaved, signed 16-bit little-endian stereo frames."""
        if self.output is None:
            return pcm
        import av
        import numpy as np

        frame = av.AudioFrame.from_ndarray(
            np.frombuffer(pcm, dtype="<i2").reshape(1, -1),
            format="s16",
            layout="stereo",
        )
        frame.sample_rate = _RATE
        self.output.mux(self.stream.encode(frame))
        return self.sink.drain()

    def finish(self) -> bytes:
        if self.output is not None:
            self.output.mux(self.stream.encode(None))
            self.close()
        return self.sink.drain()

    def close(self) -> None:
        if self.output is not None:
            self.output.close()
            self.output = None
