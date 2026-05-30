"""End-to-end API tests against the FastAPI app (mock LLMs, fallback infra)."""
from __future__ import annotations

import time


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mock_llm"] is True


def test_auth_required_for_upload(client):
    resp = client.post("/upload", files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")})
    assert resp.status_code == 401


def test_auth_token_bad_credentials(client):
    resp = client.post("/auth/token", json={"username": "demo", "password": "wrong"})
    assert resp.status_code == 401


def test_full_flow_upload_then_chat(client, auth_headers, sample_pdf_bytes):
    # 1. Upload
    resp = client.post(
        "/upload",
        headers=auth_headers,
        files={"file": ("invoice.pdf", sample_pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    document_id = resp.json()["document_id"]

    # 2. Wait for background ingestion to finish (status READY).
    status = None
    for _ in range(50):
        detail = client.get(f"/documents/{document_id}", headers=auth_headers)
        assert detail.status_code == 200
        status = detail.json()["status"]
        if status in ("ready", "failed"):
            break
        time.sleep(0.1)
    assert status == "ready", f"ingestion did not complete: {status}"

    # 3. Documents listing includes it.
    listing = client.get("/documents", headers=auth_headers)
    assert listing.status_code == 200
    ids = [d["document_id"] for d in listing.json()["documents"]]
    assert document_id in ids

    # 4. Ask a question via REST chat.
    chat = client.post(
        "/chat",
        headers=auth_headers,
        json={
            "session_id": "test-session",
            "question": "What is the total amount due?",
            "document_ids": [document_id],
        },
    )
    assert chat.status_code == 200, chat.text
    body = chat.json()
    assert body["answer"]
    assert body["route"] in ("text-only", "multimodal")
    # Citations should reference the uploaded document when text was extracted.
    for c in body["citations"]:
        assert c["document_id"] == document_id


def test_ws_chat_requires_token(client):
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
