"""OmniEVIE: multi-vector retrieval and evidence localization over text, image, document and video."""

from .index import ThreeStageIndex
from .localize import ImageLocalization, VideoLocalization, localize_image, localize_video

__all__ = [
    "DEFAULT_MODEL_ID",
    "EncodedQuery",
    "ImageLocalization",
    "OmniEVIE",
    "QueryGate",
    "ThreeStageIndex",
    "VideoLocalization",
    "localize_image",
    "localize_video",
]
__version__ = "1.0.0"


# Modified by Xinference to keep index-only clients independent of the encoder.
def __getattr__(name: str):
    if name in {"DEFAULT_MODEL_ID", "EncodedQuery", "OmniEVIE"}:
        from . import encoder

        return getattr(encoder, name)
    if name == "QueryGate":
        from .gate import QueryGate

        return QueryGate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
