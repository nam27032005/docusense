"""Pydantic data models shared across the application."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ─── Auth ──────────────────────────────────────────────────────
class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


# ─── Documents ─────────────────────────────────────────────────
class DocumentStatus(str, Enum):
    PENDING = "pending"
    PARSING = "parsing"
    EMBEDDING = "embedding"
    READY = "ready"
    FAILED = "failed"


class ChunkKind(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    status: DocumentStatus
    message: str


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    status: DocumentStatus
    num_pages: int = 0
    num_text_chunks: int = 0
    num_visual_chunks: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    error: Optional[str] = None


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


# ─── Parsing / chunks ──────────────────────────────────────────
class ParsedImage(BaseModel):
    """An image/figure/table extracted from a PDF page."""

    page: int
    index: int
    # Base64-encoded PNG bytes of the image.
    image_b64: str
    bbox: Optional[list[float]] = None


class ParsedPage(BaseModel):
    page: int
    text: str
    images: list[ParsedImage] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    document_id: str
    filename: str
    pages: list[ParsedPage] = Field(default_factory=list)

    @property
    def num_pages(self) -> int:
        return len(self.pages)


class Chunk(BaseModel):
    """A retrievable unit: a text passage or a vision-described visual."""

    chunk_id: str
    document_id: str
    kind: ChunkKind
    page: int
    content: str  # text passage OR vision-generated description
    # For visual chunks we keep the source image so the UI can render it.
    image_b64: Optional[str] = None


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


# ─── Chat ──────────────────────────────────────────────────────
class Citation(BaseModel):
    document_id: str
    page: int
    kind: ChunkKind
    snippet: str
    score: float


class ChatRequest(BaseModel):
    session_id: str
    question: str
    document_ids: Optional[list[str]] = None  # restrict to these docs


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    route: Literal["text-only", "multimodal"] = "text-only"


class WSMessageType(str, Enum):
    TOKEN = "token"
    CITATIONS = "citations"
    ROUTE = "route"
    DONE = "done"
    ERROR = "error"


class WSMessage(BaseModel):
    type: WSMessageType
    data: Any = None
