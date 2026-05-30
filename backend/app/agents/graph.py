"""LangGraph state machine orchestrating the QA pipeline.

Flow:
    retrieve → route ──► (text-only)  → rerank → answer
                    └──► (multimodal) → rerank → answer

Both branches currently share rerank/answer but the explicit conditional edge
makes the routing visible and demo-friendly, and keeps room for branch-specific
behavior (e.g. forwarding raw images to a vision model on the multimodal path).

If LangGraph is unavailable, a functionally identical sequential fallback runs
the same node functions, so the API never breaks.
"""
from __future__ import annotations

import logging
from typing import Optional

from app.agents.nodes import (
    GraphState,
    answer_node,
    rerank_node,
    retrieve_node,
    route_node,
    route_selector,
)
from app.models.schemas import ChatResponse
from app.services.observability import get_observability

logger = logging.getLogger(__name__)


def _build_langgraph():
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(GraphState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("router", route_node)
    builder.add_node("rerank", rerank_node)
    builder.add_node("generate", answer_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "router")
    # Conditional edge: text-only vs multimodal both proceed to rerank, but the
    # selector is surfaced so the route is recorded in state and traces.
    builder.add_conditional_edges(
        "router",
        route_selector,
        {"text-only": "rerank", "multimodal": "rerank"},
    )
    builder.add_edge("rerank", "generate")
    builder.add_edge("generate", END)
    return builder.compile()


class Orchestrator:
    """Runs the QA graph (LangGraph if available, else sequential fallback)."""

    def __init__(self) -> None:
        self._graph = None
        try:
            self._graph = _build_langgraph()
            logger.info("LangGraph orchestrator compiled.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("LangGraph unavailable (%s); using sequential runner.", exc)

    def run(
        self,
        session_id: str,
        question: str,
        document_ids: Optional[list[str]] = None,
    ) -> ChatResponse:
        obs = get_observability()
        initial: GraphState = {"question": question, "document_ids": document_ids}

        with obs.span("qa_pipeline", session_id=session_id, question=question):
            if self._graph is not None:
                final = self._graph.invoke(initial)
            else:
                final = self._run_sequential(initial)

        return ChatResponse(
            session_id=session_id,
            answer=final.get("answer", ""),
            citations=final.get("citations", []),
            route=final.get("route", "text-only"),  # type: ignore[arg-type]
        )

    @staticmethod
    def _run_sequential(state: GraphState) -> GraphState:
        state.update(retrieve_node(state))
        state.update(route_node(state))
        state.update(rerank_node(state))
        state.update(answer_node(state))
        return state


_orchestrator: Optional[Orchestrator] = None


def get_orchestrator() -> Orchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = Orchestrator()
    return _orchestrator
