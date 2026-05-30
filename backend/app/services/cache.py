"""Redis-backed session + document metadata store.

Falls back to an in-process dictionary when Redis is unavailable so the app and
tests run without the infra stack.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

from app.config import settings

logger = logging.getLogger(__name__)


class CacheService:
    """Thin key/value wrapper with a graceful in-memory fallback."""

    def __init__(self) -> None:
        self._client = None
        self._mem: dict[str, str] = {}
        self._mem_expiry: dict[str, float] = {}
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import redis

            self._client = redis.from_url(
                settings.redis_url, decode_responses=True, socket_connect_timeout=2
            )
            self._client.ping()
            logger.info("CacheService using Redis at %s", settings.redis_url)
        except Exception as exc:  # noqa: BLE001 - graceful fallback
            logger.warning("Redis unavailable (%s); using in-memory cache.", exc)
            self._client = None

    # ─── primitive get/set ─────────────────────────────────────
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        payload = json.dumps(value)
        if self._client is not None:
            self._client.set(key, payload, ex=ttl)
            return
        self._mem[key] = payload
        if ttl:
            self._mem_expiry[key] = time.time() + ttl

    def get(self, key: str) -> Optional[Any]:
        if self._client is not None:
            raw = self._client.get(key)
            return json.loads(raw) if raw is not None else None

        expiry = self._mem_expiry.get(key)
        if expiry is not None and time.time() > expiry:
            self._mem.pop(key, None)
            self._mem_expiry.pop(key, None)
            return None
        raw = self._mem.get(key)
        return json.loads(raw) if raw is not None else None

    def delete(self, key: str) -> None:
        if self._client is not None:
            self._client.delete(key)
            return
        self._mem.pop(key, None)
        self._mem_expiry.pop(key, None)

    # ─── set membership (for tracking document ids) ────────────
    def sadd(self, key: str, member: str) -> None:
        if self._client is not None:
            self._client.sadd(key, member)
            return
        current = set(json.loads(self._mem.get(key, "[]")))
        current.add(member)
        self._mem[key] = json.dumps(sorted(current))

    def smembers(self, key: str) -> list[str]:
        if self._client is not None:
            return sorted(self._client.smembers(key))
        return sorted(set(json.loads(self._mem.get(key, "[]"))))

    # ─── atomic counter (rate limiting) ────────────────────────
    def incr_with_ttl(self, key: str, ttl: int) -> int:
        """Increment a counter and (re)set its TTL on first increment."""
        if self._client is not None:
            pipe = self._client.pipeline()
            pipe.incr(key)
            pipe.expire(key, ttl)
            count, _ = pipe.execute()
            return int(count)

        now = time.time()
        expiry = self._mem_expiry.get(key)
        if expiry is None or now > expiry:
            self._mem[key] = "0"
            self._mem_expiry[key] = now + ttl
        count = int(self._mem[key]) + 1
        self._mem[key] = str(count)
        return count


_cache: Optional[CacheService] = None


def get_cache() -> CacheService:
    global _cache
    if _cache is None:
        _cache = CacheService()
    return _cache
