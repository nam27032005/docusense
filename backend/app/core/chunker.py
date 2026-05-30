"""Text chunking using LangChain's recursive splitter.

Produces overlapping text chunks plus one chunk per vision-described visual.
"""
from __future__ import annotations

import logging
import uuid

from app.core.vision import describe_image
from app.models.schemas import Chunk, ChunkKind, ParsedDocument

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 150


def _splitter():
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _new_id() -> str:
    return uuid.uuid4().hex


def chunk_document(
    parsed: ParsedDocument,
    tables: dict[int, list[str]] | None = None,
) -> list[Chunk]:
    """Split a parsed document into retrievable chunks (text + visual + table)."""
    tables = tables or {}
    chunks: list[Chunk] = []

    try:
        splitter = _splitter()
        split_fn = splitter.split_text
    except Exception as exc:  # noqa: BLE001 - fallback to naive split
        logger.warning("LangChain splitter unavailable (%s); using naive split.", exc)
        split_fn = _naive_split

    for page in parsed.pages:
        # ── text chunks ──
        if page.text:
            for passage in split_fn(page.text):
                passage = passage.strip()
                if not passage:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=_new_id(),
                        document_id=parsed.document_id,
                        kind=ChunkKind.TEXT,
                        page=page.page,
                        content=passage,
                    )
                )

        # ── table chunks (extracted text representation) ──
        for tbl in tables.get(page.page, []):
            if tbl.strip():
                chunks.append(
                    Chunk(
                        chunk_id=_new_id(),
                        document_id=parsed.document_id,
                        kind=ChunkKind.TABLE,
                        page=page.page,
                        content=f"Table on page {page.page}:\n{tbl}",
                    )
                )

        # ── visual chunks (vision-described images) ──
        for image in page.images:
            description = describe_image(image.image_b64, context=page.text[:300])
            chunks.append(
                Chunk(
                    chunk_id=_new_id(),
                    document_id=parsed.document_id,
                    kind=ChunkKind.IMAGE,
                    page=page.page,
                    content=description,
                    image_b64=image.image_b64,
                )
            )

    logger.info(
        "Document %s -> %d chunks (text/table/image).",
        parsed.document_id,
        len(chunks),
    )
    return chunks


def _naive_split(text: str) -> list[str]:
    """Fixed-size character split fallback."""
    out: list[str] = []
    step = _CHUNK_SIZE - _CHUNK_OVERLAP
    for i in range(0, len(text), step):
        out.append(text[i : i + _CHUNK_SIZE])
    return out
