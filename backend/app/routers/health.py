"""Health / readiness endpoints."""
from __future__ import annotations

from fastapi import APIRouter

from app import __version__
from app.config import settings

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    """Liveness probe with basic capability flags."""
    return {
        "status": "ok",
        "version": __version__,
        "env": settings.app_env,
        "mock_llm": settings.mock_llm,
        "llm_provider": settings.llm_provider,
    }
