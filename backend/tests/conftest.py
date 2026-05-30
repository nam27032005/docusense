"""Shared test fixtures and environment setup."""
from __future__ import annotations

import os

# Force fully offline, deterministic behavior for the test suite.
os.environ.setdefault("MOCK_LLM", "true")
os.environ.setdefault("OPENAI_API_KEY", "")
os.environ.setdefault("APP_ENV", "test")

import io

import pytest


def _make_sample_pdf() -> bytes:
    """Create a tiny multi-page PDF in memory using PyMuPDF if available."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open()
        page1 = doc.new_page()
        page1.insert_text(
            (72, 72),
            "INVOICE 2026-001\nVendor: Acme Corp\nTotal amount due: $4,250.00\n"
            "Payment terms: net 30 days.",
        )
        page2 = doc.new_page()
        page2.insert_text(
            (72, 72),
            "Contract clause 7: The parties agree to a confidentiality period "
            "of five years from the effective date.",
        )
        data = doc.tobytes()
        doc.close()
        return data
    except Exception:
        # Minimal valid-ish PDF bytes; parser will fall back gracefully.
        return b"%PDF-1.4\n%%EOF\n"


@pytest.fixture(scope="session")
def sample_pdf_bytes() -> bytes:
    return _make_sample_pdf()


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def auth_headers(client):
    resp = client.post("/auth/token", json={"username": "demo", "password": "demo"})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
