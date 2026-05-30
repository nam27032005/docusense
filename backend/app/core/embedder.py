"""Embedding generation (OpenAI) with a deterministic mock fallback.

The mock embedder is a hashed bag-of-words projection — stable across runs and
good enough for local retrieval demos without API calls.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Sequence

from app.config import settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed a batch of texts into dense vectors."""
    if not texts:
        return []
    if settings.mock_llm or not settings.openai_api_key:
        return [_mock_embed(t) for t in texts]
    try:
        return _embed_openai(list(texts))
    except Exception as exc:  # noqa: BLE001
        logger.error("OpenAI embedding failed (%s); using mock embeddings.", exc)
        return [_mock_embed(t) for t in texts]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def _embed_openai(texts: list[str]) -> list[list[float]]:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    resp = client.embeddings.create(model=settings.openai_embed_model, input=texts)
    return [item.embedding for item in resp.data]


def _mock_embed(text: str) -> list[float]:
    """Hashed token-frequency vector, L2-normalized to ``embed_dim`` dims."""
    dim = settings.embed_dim
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 1) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec
