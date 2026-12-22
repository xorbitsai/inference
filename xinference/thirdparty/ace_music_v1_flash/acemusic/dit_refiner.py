"""Validate the refiner in a Flash DiT checkpoint and compute its digest."""

import hashlib
import json

MISSING_REFINER = (
    "The DiT weights have no refiner (layers 18-23); without it the audio sounds wrong. "
    "Download the DiT weights again with `acemusic download`."
)


def refiner_digest(path):
    """Read only the safetensors header and the 18 small buffers, in stable order."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
        fields = ("refiner_key", "refiner_value", "refiner_scale")
        # Native projections live in submodules. Only the three refiner buffers
        # are stored directly on a backbone layer. Reject unknown direct tensors
        # so conversion cannot silently discard part of a checkpoint.
        suffixes = tuple("." + key for key in fields)
        found = {
            name for name in header
            if name.endswith(suffixes) or (name.startswith("model.transformer.layers.") and name.count(".") == 4)
        }
        if not found:
            raise ValueError(MISSING_REFINER)
        expected = {f"model.transformer.layers.{i}.{key}" for i in range(18, 24) for key in fields}
        if found != expected:
            raise ValueError("Incomplete or unexpected refiner buffers in DiT")
        digest = hashlib.sha256()
        for name in sorted(expected):
            spec = header[name]
            scalar = name.endswith(".refiner_scale")
            dtype, shape, length = ("F32", [], 4) if scalar else ("BF16", [16, 2048], 65536)
            lo, hi = spec["data_offsets"]
            if spec["shape"] != shape or spec["dtype"] != dtype or hi - lo != length:
                raise ValueError(f"Invalid refiner tensor {name}")
            stream.seek(8 + size + lo)
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError(f"Truncated refiner tensor {name}")
            digest.update(raw)
        return digest.hexdigest()
