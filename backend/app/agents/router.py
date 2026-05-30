"""Routing logic: decide between the text-only and multimodal pipelines.

The decision combines two signals:
1. Whether the retrieved context contains any visual (image/table) chunks.
2. Whether the question explicitly references visual content.
"""
from __future__ import annotations

import re

from app.models.schemas import ChunkKind, ScoredChunk

_VISUAL_QUESTION_RE = re.compile(
    r"\b(chart|graph|figure|image|picture|photo|diagram|table|plot|"
    r"bar|pie|axis|legend|biểu đồ|hình|bảng|đồ thị)\b",
    re.IGNORECASE,
)


def question_mentions_visual(question: str) -> bool:
    return bool(_VISUAL_QUESTION_RE.search(question))


def decide_route(question: str, retrieved: list[ScoredChunk]) -> str:
    """Return ``"multimodal"`` or ``"text-only"``."""
    has_visual_context = any(
        sc.chunk.kind in (ChunkKind.IMAGE, ChunkKind.TABLE) for sc in retrieved
    )
    if question_mentions_visual(question) and has_visual_context:
        return "multimodal"
    # If the single best hit is a visual chunk, treat as multimodal too.
    if retrieved and retrieved[0].chunk.kind in (ChunkKind.IMAGE, ChunkKind.TABLE):
        return "multimodal"
    return "text-only"
