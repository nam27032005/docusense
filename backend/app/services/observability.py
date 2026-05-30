"""Langfuse observability wrapper.

Provides a no-op tracer when Langfuse is not configured so call sites stay
clean regardless of environment.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from app.config import settings

logger = logging.getLogger(__name__)


class _NoOpSpan:
    def update(self, **_: Any) -> None:  # noqa: D401
        pass

    def end(self, **_: Any) -> None:
        pass


class Observability:
    """Minimal facade over Langfuse with a no-op fallback."""

    def __init__(self) -> None:
        self._client = None
        if settings.langfuse_enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                logger.info("Langfuse tracing enabled.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse init failed (%s); tracing disabled.", exc)
        else:
            logger.info("Langfuse not configured; tracing disabled.")

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @contextmanager
    def span(self, name: str, **metadata: Any) -> Iterator[Any]:
        """Context manager that yields a span (or a no-op)."""
        if self._client is None:
            yield _NoOpSpan()
            return

        trace = self._client.trace(name=name, metadata=metadata or None)
        span = trace.span(name=name)
        try:
            yield span
        finally:
            span.end()

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()


_obs: Optional[Observability] = None


def get_observability() -> Observability:
    global _obs
    if _obs is None:
        _obs = Observability()
    return _obs
