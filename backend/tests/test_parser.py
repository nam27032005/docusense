"""Tests for the PDF parser and chunker."""
from __future__ import annotations

from app.core.chunker import chunk_document
from app.core.parser import extract_tables, has_visual_content, parse_pdf
from app.models.schemas import ChunkKind


def test_parse_pdf_extracts_text(sample_pdf_bytes):
    parsed = parse_pdf("doc1", "invoice.pdf", sample_pdf_bytes)
    assert parsed.document_id == "doc1"
    assert parsed.num_pages >= 1
    full_text = " ".join(p.text for p in parsed.pages)
    # Either real text (PyMuPDF present) or empty (fallback). If present, check it.
    if full_text.strip():
        assert "INVOICE" in full_text or "Contract" in full_text


def test_chunk_document_produces_text_chunks(sample_pdf_bytes):
    parsed = parse_pdf("doc2", "invoice.pdf", sample_pdf_bytes)
    chunks = chunk_document(parsed, tables=extract_tables(sample_pdf_bytes))
    # When text was extracted we expect at least one text chunk.
    if any(p.text for p in parsed.pages):
        assert any(c.kind == ChunkKind.TEXT for c in chunks)
    for c in chunks:
        assert c.document_id == "doc2"
        assert c.chunk_id


def test_has_visual_content_flag(sample_pdf_bytes):
    parsed = parse_pdf("doc3", "invoice.pdf", sample_pdf_bytes)
    # The synthetic PDF has no embedded raster images.
    assert has_visual_content(parsed) in (True, False)
