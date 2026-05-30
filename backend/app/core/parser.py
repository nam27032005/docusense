"""PDF parsing: extracts text and images/figures separately.

Uses PyMuPDF (fitz) for fast text + raster image extraction. When PyMuPDF is
not installed (e.g. minimal CI), a best-effort plain-text fallback is used so
the pipeline still runs.
"""
from __future__ import annotations

import base64
import logging
from typing import Optional

from app.models.schemas import ParsedDocument, ParsedImage, ParsedPage

logger = logging.getLogger(__name__)

# Skip tiny images (icons, bullets, separators) that add noise, not signal.
_MIN_IMAGE_BYTES = 3_000
_MIN_IMAGE_DIM = 64


def _png_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def parse_pdf(document_id: str, filename: str, pdf_bytes: bytes) -> ParsedDocument:
    """Parse a PDF into pages of text + extracted images."""
    try:
        return _parse_with_pymupdf(document_id, filename, pdf_bytes)
    except ImportError:
        logger.warning("PyMuPDF unavailable; falling back to text-only parse.")
        return _parse_text_fallback(document_id, filename, pdf_bytes)


def _parse_with_pymupdf(
    document_id: str, filename: str, pdf_bytes: bytes
) -> ParsedDocument:
    import fitz  # PyMuPDF

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[ParsedPage] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text("text").strip()
        images: list[ParsedImage] = []

        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            try:
                pix = fitz.Pixmap(doc, xref)
                if pix.n - pix.alpha >= 4:  # CMYK / other -> convert to RGB
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                if pix.width < _MIN_IMAGE_DIM or pix.height < _MIN_IMAGE_DIM:
                    continue
                png_bytes = pix.tobytes("png")
                if len(png_bytes) < _MIN_IMAGE_BYTES:
                    continue
                images.append(
                    ParsedImage(
                        page=page_index + 1,
                        index=img_index,
                        image_b64=_png_b64(png_bytes),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping image xref=%s on page %s: %s", xref, page_index, exc)
            finally:
                pix = None  # release

        pages.append(ParsedPage(page=page_index + 1, text=text, images=images))

    doc.close()
    return ParsedDocument(document_id=document_id, filename=filename, pages=pages)


def _parse_text_fallback(
    document_id: str, filename: str, pdf_bytes: bytes
) -> ParsedDocument:
    """Very small fallback that tries pdfplumber, else returns empty pages."""
    try:
        import io

        import pdfplumber

        pages: list[ParsedPage] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = (page.extract_text() or "").strip()
                pages.append(ParsedPage(page=i + 1, text=text, images=[]))
        return ParsedDocument(document_id=document_id, filename=filename, pages=pages)
    except Exception as exc:  # noqa: BLE001
        logger.error("Text fallback parse failed: %s", exc)
        return ParsedDocument(document_id=document_id, filename=filename, pages=[])


def has_visual_content(parsed: ParsedDocument) -> bool:
    """Whether any page contains extractable images (drives routing)."""
    return any(page.images for page in parsed.pages)


def extract_tables(pdf_bytes: bytes) -> dict[int, list[str]]:
    """Extract tables per page as markdown-ish strings using pdfplumber.

    Returns a mapping of 1-based page number -> list of table strings.
    """
    tables: dict[int, list[str]] = {}
    try:
        import io

        import pdfplumber

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                page_tables = page.extract_tables() or []
                rendered: list[str] = []
                for tbl in page_tables:
                    rendered.append(_render_table(tbl))
                if rendered:
                    tables[i + 1] = rendered
    except Exception as exc:  # noqa: BLE001
        logger.debug("Table extraction skipped: %s", exc)
    return tables


def _render_table(rows: list[list[Optional[str]]]) -> str:
    """Render a raw table (list of rows) as a pipe-delimited markdown table."""
    cleaned = [[(cell or "").strip().replace("\n", " ") for cell in row] for row in rows]
    if not cleaned:
        return ""
    lines = ["| " + " | ".join(cleaned[0]) + " |"]
    lines.append("| " + " | ".join("---" for _ in cleaned[0]) + " |")
    for row in cleaned[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
