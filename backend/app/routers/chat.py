"""Chat router: REST + WebSocket streaming QA over documents."""
from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.agents.graph import get_orchestrator
from app.auth.jwt import decode_token, get_current_user
from app.auth.rate_limit import rate_limit
from app.models.schemas import ChatRequest, ChatResponse, WSMessage, WSMessageType
from app.services.cache import get_cache

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

_HISTORY_KEY = "session:{}:history"
_HISTORY_TTL = 60 * 60 * 6  # 6 hours


def _append_history(session_id: str, role: str, content: str) -> None:
    cache = get_cache()
    key = _HISTORY_KEY.format(session_id)
    history = cache.get(key) or []
    history.append({"role": role, "content": content})
    cache.set(key, history[-20:], ttl=_HISTORY_TTL)


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
async def chat(body: ChatRequest, user: str = Depends(get_current_user)) -> ChatResponse:
    """Synchronous QA endpoint (non-streaming)."""
    orchestrator = get_orchestrator()
    response = await asyncio.to_thread(
        orchestrator.run, body.session_id, body.question, body.document_ids
    )
    _append_history(body.session_id, "user", body.question)
    _append_history(body.session_id, "assistant", response.answer)
    return response


@router.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket) -> None:
    """Streaming chat over a WebSocket.

    Auth: pass ``?token=<jwt>`` as a query param. The client sends JSON
    ``{"session_id": ..., "question": ..., "document_ids": [...]}`` and receives
    a stream of ``WSMessage`` frames (route, tokens, citations, done).
    """
    token = websocket.query_params.get("token")
    if not token or decode_token(token) is None:
        await websocket.close(code=4401)  # unauthorized
        return

    await websocket.accept()
    orchestrator = get_orchestrator()

    try:
        while True:
            payload = await websocket.receive_json()
            question = (payload or {}).get("question", "").strip()
            session_id = (payload or {}).get("session_id") or uuid.uuid4().hex
            document_ids = (payload or {}).get("document_ids")

            if not question:
                await _send(websocket, WSMessageType.ERROR, "Empty question.")
                continue

            response = await asyncio.to_thread(
                orchestrator.run, session_id, question, document_ids
            )

            # Surface the routing decision first (nice for demos).
            await _send(websocket, WSMessageType.ROUTE, response.route)

            # Stream the answer word-by-word to simulate token streaming.
            for word in response.answer.split(" "):
                await _send(websocket, WSMessageType.TOKEN, word + " ")
                await asyncio.sleep(0.01)

            await _send(
                websocket,
                WSMessageType.CITATIONS,
                [c.model_dump(mode="json") for c in response.citations],
            )
            await _send(websocket, WSMessageType.DONE, session_id)

            _append_history(session_id, "user", question)
            _append_history(session_id, "assistant", response.answer)
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("WebSocket error")
        try:
            await _send(websocket, WSMessageType.ERROR, str(exc))
        except Exception:  # noqa: BLE001
            pass


async def _send(ws: WebSocket, msg_type: WSMessageType, data) -> None:
    await ws.send_json(WSMessage(type=msg_type, data=data).model_dump(mode="json"))
