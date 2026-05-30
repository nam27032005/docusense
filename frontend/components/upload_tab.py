"""Gradio 'Upload & Documents' tab."""
from __future__ import annotations

import gradio as gr

from components.client import DocuSenseClient


def _format_docs(docs: list[dict]) -> list[list]:
    rows = []
    for d in docs:
        rows.append(
            [
                d.get("filename", ""),
                d.get("status", ""),
                d.get("num_pages", 0),
                d.get("num_text_chunks", 0),
                d.get("num_visual_chunks", 0),
                d.get("document_id", "")[:8],
            ]
        )
    return rows


def build_upload_tab(client: DocuSenseClient):
    """Build the upload tab. Returns the components other tabs need."""
    with gr.Tab("📤 Upload & Documents"):
        gr.Markdown(
            "Upload a PDF (invoice, contract, report). DocuSense will parse the "
            "text **and** the figures/tables, then make it queryable in the Chat tab."
        )
        with gr.Row():
            file_in = gr.File(label="PDF file", file_types=[".pdf"], type="filepath")
            upload_btn = gr.Button("Upload & Ingest", variant="primary")

        status_md = gr.Markdown(visible=True)
        refresh_btn = gr.Button("🔄 Refresh document list")
        docs_table = gr.Dataframe(
            headers=["File", "Status", "Pages", "Text chunks", "Visual chunks", "ID"],
            datatype=["str", "str", "number", "number", "number", "str"],
            interactive=False,
            label="Ingested documents",
        )

        def do_upload(file_path):
            if not file_path:
                return "⚠️ Please choose a PDF file first.", _format_docs(
                    _safe_list(client)
                )
            try:
                res = client.upload(file_path)
                msg = (
                    f"✅ Uploaded **{res['filename']}** "
                    f"(id `{res['document_id'][:8]}`). Ingestion running in the "
                    f"background — click *Refresh* until status is `ready`."
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"❌ Upload failed: {exc}"
            return msg, _format_docs(_safe_list(client))

        def do_refresh():
            return _format_docs(_safe_list(client))

        upload_btn.click(do_upload, inputs=[file_in], outputs=[status_md, docs_table])
        refresh_btn.click(do_refresh, outputs=[docs_table])

    return docs_table


def _safe_list(client: DocuSenseClient) -> list[dict]:
    try:
        return client.list_documents()
    except Exception:  # noqa: BLE001
        return []
