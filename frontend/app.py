"""DocuSense Gradio frontend.

Run with:  python app.py
Make sure the backend is running at BACKEND_URL (default http://localhost:8000).
"""
from __future__ import annotations

import os

import gradio as gr

from components.chat_tab import build_chat_tab
from components.client import DocuSenseClient
from components.upload_tab import build_upload_tab

DEMO_USER = os.environ.get("DEMO_USERNAME", "demo")
DEMO_PASS = os.environ.get("DEMO_PASSWORD", "demo")

client = DocuSenseClient()


def _bootstrap_login() -> str:
    """Log in with demo credentials so the UI is usable out of the box."""
    try:
        client.login(DEMO_USER, DEMO_PASS)
        return "🟢 Connected to backend."
    except Exception as exc:  # noqa: BLE001
        return f"🔴 Backend not reachable ({exc}). Start it: `uvicorn app.main:app`."


def build_app() -> gr.Blocks:
    with gr.Blocks(title="DocuSense", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🔍📄 DocuSense\n"
            "Multimodal document intelligence — upload PDFs with images & tables "
            "and ask questions over their content."
        )
        conn_status = gr.Markdown(_bootstrap_login())

        with gr.Tabs():
            build_upload_tab(client)
            build_chat_tab(client)

        demo.load(lambda: _bootstrap_login(), outputs=[conn_status])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860)
