"""Thin HTTP/WebSocket client for the DocuSense backend."""
from __future__ import annotations

import json
import os

import httpx

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")


class DocuSenseClient:
    """Wraps backend auth, upload, listing and chat calls."""

    def __init__(self, base_url: str = BACKEND_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self._token: str | None = None

    # ─── auth ──────────────────────────────────────────────────
    def login(self, username: str, password: str) -> str:
        resp = httpx.post(
            f"{self.base_url}/auth/token",
            json={"username": username, "password": password},
            timeout=15,
        )
        resp.raise_for_status()
        self._token = resp.json()["access_token"]
        return self._token

    @property
    def token(self) -> str | None:
        return self._token

    def _headers(self) -> dict:
        if not self._token:
            raise RuntimeError("Not authenticated. Call login() first.")
        return {"Authorization": f"Bearer {self._token}"}

    # ─── documents ─────────────────────────────────────────────
    def upload(self, file_path: str) -> dict:
        with open(file_path, "rb") as fh:
            files = {"file": (os.path.basename(file_path), fh, "application/pdf")}
            resp = httpx.post(
                f"{self.base_url}/upload",
                headers=self._headers(),
                files=files,
                timeout=60,
            )
        resp.raise_for_status()
        return resp.json()

    def list_documents(self) -> list[dict]:
        resp = httpx.get(
            f"{self.base_url}/documents", headers=self._headers(), timeout=15
        )
        resp.raise_for_status()
        return resp.json()["documents"]

    def get_document(self, document_id: str) -> dict:
        resp = httpx.get(
            f"{self.base_url}/documents/{document_id}",
            headers=self._headers(),
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()

    # ─── chat ──────────────────────────────────────────────────
    def chat(self, session_id: str, question: str, document_ids: list[str] | None) -> dict:
        resp = httpx.post(
            f"{self.base_url}/chat",
            headers=self._headers(),
            json={
                "session_id": session_id,
                "question": question,
                "document_ids": document_ids,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()
