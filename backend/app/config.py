"""Application configuration loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central settings object, populated from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ─── LLM / Vision ──────────────────────────────────────────
    openai_api_key: str = ""
    google_api_key: str = ""
    llm_provider: Literal["openai", "gemini"] = "openai"
    openai_chat_model: str = "gpt-4o"
    openai_vision_model: str = "gpt-4o"
    openai_embed_model: str = "text-embedding-3-small"
    gemini_model: str = "gemini-1.5-pro"
    # When true, no external LLM API is called (deterministic stubs).
    mock_llm: bool = True
    # Embedding dimensionality (text-embedding-3-small -> 1536).
    embed_dim: int = 1536

    # ─── Auth ──────────────────────────────────────────────────
    jwt_secret: str = "change-me-in-production-please"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    demo_username: str = "demo"
    demo_password: str = "demo"

    # ─── Rate limiting ─────────────────────────────────────────
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60

    # ─── Qdrant ────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "docusense"

    # ─── Redis ─────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ─── MinIO ─────────────────────────────────────────────────
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "docusense"
    minio_secure: bool = False

    # ─── Langfuse ──────────────────────────────────────────────
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # ─── App ───────────────────────────────────────────────────
    app_env: str = "development"
    backend_url: str = "http://localhost:8000"
    log_level: str = "INFO"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
