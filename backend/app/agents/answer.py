"""Answer generation + lightweight reranking over retrieved chunks."""
from __future__ import annotations

import logging
import re
from typing import Iterable

from app.config import settings
from app.models.schemas import Citation, ScoredChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_ANSWER_SYSTEM = (
    "You are DocuSense, a careful document analyst. Answer the user's question "
    "using ONLY the provided context, which may include text passages, table "
    "renderings, and descriptions of figures/charts. Cite the page numbers you "
    "used like [p.3]. If the answer is not in the context, say you could not "
    "find it in the document. Be concise and precise with numbers and dates."
)


def rerank(query: str, candidates: list[ScoredChunk], top_k: int = 5) -> list[ScoredChunk]:
    """Re-score candidates by blending retrieval score with token overlap.

    A cheap, dependency-free cross-encoder stand-in that rewards lexical
    overlap with the query on top of the dense/sparse retrieval score.
    """
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    reranked: list[ScoredChunk] = []
    for sc in candidates:
        c_tokens = set(_TOKEN_RE.findall(sc.chunk.content.lower()))
        overlap = len(q_tokens & c_tokens) / (len(q_tokens) or 1)
        blended = 0.7 * sc.score + 0.3 * overlap
        reranked.append(ScoredChunk(chunk=sc.chunk, score=blended))
    reranked.sort(key=lambda s: s.score, reverse=True)
    return reranked[:top_k]


def _build_context(chunks: Iterable[ScoredChunk]) -> str:
    blocks = []
    for sc in chunks:
        tag = sc.chunk.kind.value.upper()
        blocks.append(f"[p.{sc.chunk.page} | {tag}]\n{sc.chunk.content}")
    return "\n\n---\n\n".join(blocks)


def build_citations(chunks: list[ScoredChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for sc in chunks:
        snippet = sc.chunk.content.strip().replace("\n", " ")
        citations.append(
            Citation(
                document_id=sc.chunk.document_id,
                page=sc.chunk.page,
                kind=sc.chunk.kind,
                snippet=(snippet[:200] + "…") if len(snippet) > 200 else snippet,
                score=round(sc.score, 4),
            )
        )
    return citations


def generate_answer(question: str, context_chunks: list[ScoredChunk]) -> str:
    """Generate a grounded answer from reranked context chunks."""
    if not context_chunks:
        return (
            "I couldn't find anything relevant in the uploaded documents to "
            "answer that. Try rephrasing or uploading the relevant file."
        )

    context = _build_context(context_chunks)
    if settings.mock_llm or not settings.openai_api_key:
        return _mock_answer(question, context_chunks)
    try:
        return _answer_openai(question, context)
    except Exception as exc:  # noqa: BLE001
        logger.error("OpenAI answer generation failed (%s); using mock.", exc)
        return _mock_answer(question, context_chunks)


def _answer_openai(question: str, context: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    resp = client.chat.completions.create(
        model=settings.openai_chat_model,
        messages=[
            {"role": "system", "content": _ANSWER_SYSTEM},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.1,
        max_tokens=700,
    )
    return (resp.choices[0].message.content or "").strip()


def _mock_answer(question: str, chunks: list[ScoredChunk]) -> str:
    pages = sorted({sc.chunk.page for sc in chunks})
    cite = " ".join(f"[p.{p}]" for p in pages)
    top = chunks[0].chunk.content.strip().replace("\n", " ")
    preview = (top[:280] + "…") if len(top) > 280 else top
    return (
        f"[mock-answer] Based on the most relevant passages {cite}, here is what "
        f"the document says regarding \"{question}\":\n\n{preview}\n\n"
        f"(Set MOCK_LLM=false and provide an API key for full LLM answers.)"
    )
