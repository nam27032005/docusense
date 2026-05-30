"""Gradio 'Chat' tab — ask questions over ingested documents."""
from __future__ import annotations

import uuid

import gradio as gr

from components.client import DocuSenseClient


def _format_citations(citations: list[dict]) -> str:
    if not citations:
        return "_No citations._"
    lines = ["**Sources**", ""]
    for c in citations:
        lines.append(
            f"- `p.{c['page']}` · *{c['kind']}* · score {c['score']:.2f} — "
            f"{c['snippet']}"
        )
    return "\n".join(lines)


def build_chat_tab(client: DocuSenseClient):
    with gr.Tab("💬 Chat"):
        gr.Markdown(
            "Ask questions about your uploaded documents. The orchestrator routes "
            "between a **text-only** and a **multimodal** pipeline automatically."
        )
        session_state = gr.State(uuid.uuid4().hex)

        with gr.Row():
            doc_filter = gr.Dropdown(
                label="Restrict to documents (optional)",
                multiselect=True,
                choices=[],
                value=[],
            )
            refresh_docs = gr.Button("🔄", scale=0)

        chatbot = gr.Chatbot(label="DocuSense", height=420, type="messages")
        route_badge = gr.Markdown("")
        citations_md = gr.Markdown("")

        with gr.Row():
            question = gr.Textbox(
                placeholder="e.g. What is the total amount due? What does the chart on page 2 show?",
                label="Your question",
                scale=4,
            )
            ask_btn = gr.Button("Ask", variant="primary", scale=1)

        def _doc_choices():
            try:
                docs = client.list_documents()
                return gr.update(
                    choices=[
                        (f"{d['filename']} ({d['document_id'][:8]})", d["document_id"])
                        for d in docs
                    ]
                )
            except Exception:  # noqa: BLE001
                return gr.update(choices=[])

        def do_ask(message, history, session_id, selected_docs):
            history = history or []
            if not message.strip():
                return history, "", "", "", session_id
            history.append({"role": "user", "content": message})
            try:
                res = client.chat(
                    session_id, message, selected_docs or None
                )
                answer = res["answer"]
                route = res.get("route", "text-only")
                badge = (
                    f"🧭 Route: **{route}**"
                    + (" 🖼️" if route == "multimodal" else " 📝")
                )
                citations = _format_citations(res.get("citations", []))
            except Exception as exc:  # noqa: BLE001
                answer = f"❌ Error: {exc}"
                badge = ""
                citations = ""
            history.append({"role": "assistant", "content": answer})
            return history, "", badge, citations, session_id

        ask_btn.click(
            do_ask,
            inputs=[question, chatbot, session_state, doc_filter],
            outputs=[chatbot, question, route_badge, citations_md, session_state],
        )
        question.submit(
            do_ask,
            inputs=[question, chatbot, session_state, doc_filter],
            outputs=[chatbot, question, route_badge, citations_md, session_state],
        )
        refresh_docs.click(_doc_choices, outputs=[doc_filter])
