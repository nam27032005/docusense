"""Tests for the vision encoder and routing logic (mock mode)."""
from __future__ import annotations

import base64

from app.agents.router import decide_route, question_mentions_visual
from app.core.vision import describe_image
from app.models.schemas import Chunk, ChunkKind, ScoredChunk

# A 1x1 transparent PNG.
_PNG_1x1 = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
).decode()


def test_describe_image_mock_returns_text():
    desc = describe_image(_PNG_1x1, context="quarterly revenue table")
    assert isinstance(desc, str)
    assert desc  # non-empty
    assert "mock-vision" in desc


def test_question_mentions_visual():
    assert question_mentions_visual("What does the chart on page 2 show?")
    assert question_mentions_visual("Giá trị trong bảng là bao nhiêu?")
    assert not question_mentions_visual("What is the total amount due?")


def _visual_chunk():
    return ScoredChunk(
        chunk=Chunk(
            chunk_id="c1",
            document_id="d1",
            kind=ChunkKind.IMAGE,
            page=2,
            content="A bar chart of revenue by quarter.",
        ),
        score=0.9,
    )


def _text_chunk():
    return ScoredChunk(
        chunk=Chunk(
            chunk_id="c2",
            document_id="d1",
            kind=ChunkKind.TEXT,
            page=1,
            content="Total amount due is $4,250.",
        ),
        score=0.8,
    )


def test_route_multimodal_when_visual_question_and_context():
    route = decide_route("What does the chart show?", [_visual_chunk(), _text_chunk()])
    assert route == "multimodal"


def test_route_text_only_for_plain_question():
    route = decide_route("What is the total amount due?", [_text_chunk()])
    assert route == "text-only"
