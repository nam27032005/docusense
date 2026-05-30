"""Simple fixed-window rate limiting backed by the cache service."""
from __future__ import annotations

from fastapi import HTTPException, Request, status

from app.config import settings
from app.services.cache import get_cache


def _client_key(request: Request) -> str:
    # Prefer the authenticated subject if present, else fall back to client IP.
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return f"rl:token:{auth[7:][:32]}"
    client = request.client.host if request.client else "unknown"
    return f"rl:ip:{client}"


async def rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing a per-client request quota."""
    cache = get_cache()
    key = _client_key(request)
    count = cache.incr_with_ttl(key, settings.rate_limit_window_seconds)
    if count > settings.rate_limit_requests:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Slow down and try again shortly.",
            headers={"Retry-After": str(settings.rate_limit_window_seconds)},
        )
