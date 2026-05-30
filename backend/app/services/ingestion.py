"""Document ingestion pipeline: parse → chunk → embed → index.

Orchestrates the core modules and records document metadata in the cache so the
API can report status and list documents.
"""
from __future__ import annotations

import logging
from datetime import datetime

from app.core.chunker import chunk_document
from app.core.parser import extract_tables, parse_pdf
from app.core.retriever import get_retriever
from app.models.schemas import ChunkKind, DocumentInfo, DocumentStatus
from app.services.cache import get_cache
from app.services.observability import get_observability

logger = logging.getLogger(__name__)

_DOC_KEY = "doc:{}"
_DOC_SET = "documents"


def _save_info(info: DocumentInfo) -> None:
    cache = get_cache()
    cache.set(_DOC_KEY.format(info.document_id), info.model_dump(mode="json"))
    cache.sadd(_DOC_SET, info.document_id)


def get_document(document_id: str) -> DocumentInfo | None:
    raw = get_cache().get(_DOC_KEY.format(document_id))
    return DocumentInfo(**raw) if raw else None


def list_documents() -> list[DocumentInfo]:
    cache = get_cache()
    out: list[DocumentInfo] = []
    for doc_id in cache.smembers(_DOC_SET):
        raw = cache.get(_DOC_KEY.format(doc_id))
        if raw:
            out.append(DocumentInfo(**raw))
    out.sort(key=lambda d: d.created_at, reverse=True)
    return out


def ingest_document(document_id: str, filename: str, pdf_bytes: bytes) -> DocumentInfo:
    """Run the full ingestion pipeline for a single PDF."""
    obs = get_observability()
    info = DocumentInfo(
        document_id=document_id,
        filename=filename,
        status=DocumentStatus.PARSING,
        created_at=datetime.utcnow(),
    )
    _save_info(info)

    try:
        with obs.span("ingest", document_id=document_id, filename=filename):
            # 1. parse text + images
            parsed = parse_pdf(document_id, filename, pdf_bytes)
            tables = extract_tables(pdf_bytes)
            info.num_pages = parsed.num_pages
            info.status = DocumentStatus.EMBEDDING
            _save_info(info)

            # 2. chunk (includes vision descriptions for images)
            chunks = chunk_document(parsed, tables=tables)
            info.num_text_chunks = sum(
                1 for c in chunks if c.kind == ChunkKind.TEXT
            )
            info.num_visual_chunks = sum(
                1 for c in chunks if c.kind in (ChunkKind.IMAGE, ChunkKind.TABLE)
            )

            # 3. embed + index
            get_retriever().index(chunks)

            info.status = DocumentStatus.READY
            _save_info(info)
            logger.info(
                "Ingested %s: %d pages, %d text, %d visual chunks.",
                filename,
                info.num_pages,
                info.num_text_chunks,
                info.num_visual_chunks,
            )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Ingestion failed for %s", document_id)
        info.status = DocumentStatus.FAILED
        info.error = str(exc)
        _save_info(info)

    return info
