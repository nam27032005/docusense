"""MinIO / S3 object storage for raw uploaded files.

Falls back to a local on-disk store when MinIO is unreachable so the app keeps
working in environments without the infra stack running.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)

_LOCAL_DIR = Path(__file__).resolve().parents[3] / "data" / "uploads"


class StorageService:
    """Stores and retrieves raw file bytes."""

    def __init__(self) -> None:
        self._client = None
        self._use_local = False
        self._bucket = settings.minio_bucket
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            from minio import Minio

            self._client = Minio(
                settings.minio_endpoint,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key,
                secure=settings.minio_secure,
            )
            if not self._client.bucket_exists(self._bucket):
                self._client.make_bucket(self._bucket)
            logger.info("StorageService using MinIO at %s", settings.minio_endpoint)
        except Exception as exc:  # noqa: BLE001 - graceful local fallback
            logger.warning("MinIO unavailable (%s); using local disk store.", exc)
            self._use_local = True
            _LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> str:
        """Store bytes and return the storage key."""
        if self._use_local:
            path = _LOCAL_DIR / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return key

        self._client.put_object(
            self._bucket,
            key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        return key

    def get(self, key: str) -> Optional[bytes]:
        """Retrieve bytes for a key, or None if missing."""
        if self._use_local:
            path = _LOCAL_DIR / key
            return path.read_bytes() if path.exists() else None

        try:
            response = self._client.get_object(self._bucket, key)
            try:
                return response.read()
            finally:
                response.close()
                response.release_conn()
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to read %s from MinIO: %s", key, exc)
            return None


_storage: Optional[StorageService] = None


def get_storage() -> StorageService:
    global _storage
    if _storage is None:
        _storage = StorageService()
    return _storage
