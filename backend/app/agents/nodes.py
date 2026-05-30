"""LangGraph node functions and shared graph state.

Each node is a pure-ish function taking the graph state dict and returning a
partial state update. They are intentionally framework-agnostic so they can be
unit-tested directly and reused whether or not LangGraph is installed.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, TypedDict

from app.agents.answer import build_citations, generate_answer, rerank
from app.agents.router import decide_route
from app.core.retriever import get_retriever
from app.models.schemas import Citation, ScoredChunk

logger = logging.getLogger(__name__)


class GraphState(TypedDict, total=False):
    """State threaded through the orchestration graph."""

    question: str
    document_ids: Optional[list[str]]
    retrieved: list[ScoredChunk]
    reranked: list[ScoredChunk]
    route: str
    answer: str
    citations: list[Citation]


# ─── nodes ─────────────────────────────────────────────────────
def retrieve_node(state: GraphState) -> dict[str, Any]:
    retriever = get_retriever()
    hits = retriever.search(
        state["question"],
        top_k=8,
        document_ids=state.get("document_ids"),
    )
    logger.debug("retrieve_node: %d hits", len(hits))
    return {"retrieved": hits}


def route_node(state: GraphState) -> dict[str, Any]:
    route = decide_route(state["question"], state.get("retrieved", []))
    logger.debug("route_node: %s", route)
    return {"route": route}


def rerank_node(state: GraphState) -> dict[str, Any]:
    reranked = rerank(state["question"], state.get("retrieved", []), top_k=5)
    return {"reranked": reranked}


def answer_node(state: GraphState) -> dict[str, Any]:
    chunks = state.get("reranked") or state.get("retrieved", [])
    answer = generate_answer(state["question"], chunks)
    citations = build_citations(chunks)
    return {"answer": answer, "citations": citations}


def route_selector(state: GraphState) -> str:
    """Conditional-edge selector used by LangGraph."""
    return state.get("route", "text-only")
