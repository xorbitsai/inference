"""DT-OCR output types retained by Xinference for single-page inference."""

from dataclasses import dataclass


@dataclass
class Block:
    id: int
    type: str
    label: str
    bbox: list[int]
    polygon_px: list[list[float]]
    reading_order: int | None
    content: str
    layout_score: float | None
    retries: list[str]


@dataclass
class Page:
    page_id: int
    width: int
    height: int
    markdown: str
    blocks: list[Block]
