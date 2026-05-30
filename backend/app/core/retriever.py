"""Qdrant-backed hybrid retriever with an in-memory fallback.

Stores dense embeddings plus a lightweight sparse (keyword) representation and
combines them for hybrid search. When Qdrant is unreachable, an in-process
index provides the same interface so the app/tests run standalone.
"""
from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from typing import Optional

from app.config import settings
from app.core.embedder import embed_query, embed_texts
from app.models.schemas import Chunk, ChunkKind, ScoredChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _sparse(text: str) -> dict[str, float]:
    counts: dict[str, float] = defaultdict(float)
    for tok in _TOKEN_RE.findall(text.lower()):
        counts[tok] += 1.0
    return dict(counts)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _sparse_score(q: dict[str, float], d: dict[str, float]) -> float:
    if not q or not d:
        return 0.0
    common = set(q) & set(d)
    if not common:
        return 0.0
    dot = sum(q[t] * d[t] for t in common)
    nq = math.sqrt(sum(v * v for v in q.values()))
    nd = math.sqrt(sum(v * v for v in d.values()))
    return dot / (nq * nd) if nq and nd else 0.0


class Retriever:
    """Hybrid retriever over chunk embeddings."""

    def __init__(self) -> None:
        self._qdrant = None
        self._collection = settings.qdrant_collection
        # In-memory store: chunk_id -> (Chunk, dense_vec, sparse_vec)
        self._mem: dict[str, tuple[Chunk, list[float], dict[str, float]]] = {}
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=3.0,
            )
            existing = {c.name for c in client.get_collections().collections}
            if self._collection not in existing:
                client.create_collection(
                    collection_name=self._collection,
                    vectors_config=VectorParams(
                        size=settings.embed_dim, distance=Distance.COSINE
                    ),
                )
            self._qdrant = client
            logger.info("Retriever using Qdrant at %s", settings.qdrant_url)
        except Exception as exc:  # noqa: BLE001 - graceful fallback
            logger.warning("Qdrant unavailable (%s); using in-memory index.", exc)
            self._qdrant = None

    # ─── indexing ──────────────────────────────────────────────
    def index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = embed_texts([c.content for c in chunks])

        if self._qdrant is not None:
            self._index_qdrant(chunks, vectors)
        for chunk, vec in zip(chunks, vectors):
            self._mem[chunk.chunk_id] = (chunk, vec, _sparse(chunk.content))

    def _index_qdrant(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vec,
                payload={
                    "document_id": chunk.document_id,
                    "kind": chunk.kind.value,
                    "page": chunk.page,
                    "content": chunk.content,
                    "has_image": chunk.image_b64 is not None,
                },
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        self._qdrant.upsert(collection_name=self._collection, points=points)

    # ─── search ────────────────────────────────────────────────
    def search(
        self,
        query: str,
        top_k: int = 6,
        document_ids: Optional[list[str]] = None,
        alpha: float = 0.6,
    ) -> list[ScoredChunk]:
        """Hybrid search. ``alpha`` weights dense vs sparse (1.0 = dense only)."""
        q_dense = embed_query(query)
        q_sparse = _sparse(query)

        # We always score against the in-memory store (kept in sync). It holds
        # the full Chunk objects including image bytes for the UI.
        if self._qdrant is not None and not self._mem:
            self._hydrate_from_qdrant()

        scored: list[ScoredChunk] = []
        for chunk, dvec, svec in self._mem.values():
            if document_ids and chunk.document_id not in document_ids:
                continue
            dense = _cosine(q_dense, dvec)
            sparse = _sparse_score(q_sparse, svec)
            score = alpha * dense + (1 - alpha) * sparse
            scored.append(ScoredChunk(chunk=chunk, score=score))

        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]

    def _hydrate_from_qdrant(self) -> None:
        """Rebuild the in-memory index from Qdrant (e.g. after a restart)."""
        try:
            offset = None
            while True:
                points, offset = self._qdrant.scroll(
                    collection_name=self._collection,
                    with_vectors=True,
                    with_payload=True,
                    limit=256,
                    offset=offset,
                )
                for p in points:
                    payload = p.payload or {}
                    chunk = Chunk(
                        chunk_id=str(p.id),
                        document_id=payload.get("document_id", ""),
                        kind=ChunkKind(payload.get("kind", "text")),
                        page=payload.get("page", 0),
                        content=payload.get("content", ""),
                    )
                    self._mem[chunk.chunk_id] = (
                        chunk,
                        list(p.vector or []),
                        _sparse(chunk.content),
                    )
                if offset is None:
                    break
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to hydrate from Qdrant: %s", exc)


_retriever: Optional[Retriever] = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever
