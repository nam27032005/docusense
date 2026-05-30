<div align="center">

# 🔍📄 DocuSense

**Multimodal document intelligence — ask questions over your PDFs, including the images, tables and charts inside them.**

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1f7a5c)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-vector_store-DC244C?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-F97316?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Tests](https://img.shields.io/badge/tests-12%20passing-brightgreen)](backend/tests)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Overview](#-overview) · [Features](#-features) · [Architecture](#%EF%B8%8F-architecture) · [Quick start](#-quick-start) · [Usage](#-usage) · [API](#-api-reference) · [Testing](#-testing--evaluation) · [Roadmap](#-roadmap--known-limitations)

</div>

---

## 📖 Overview

Classic RAG pipelines only read the **text layer** of a document and silently
ignore everything visual — the revenue chart, the line-item table, the scanned
signature. DocuSense closes that gap.

When you upload a PDF, DocuSense:

1. **Splits** each page into its text and its visual elements (figures, tables, embedded images).
2. **Describes** every visual with a Vision LLM (GPT-4o / Gemini 1.5 Pro) so a chart becomes searchable text.
3. **Indexes** text and visual descriptions together in a hybrid (dense + sparse) vector store.
4. **Routes** each question through a LangGraph state machine that decides whether a *text-only* or *multimodal* answer path is needed.
5. **Answers** with citations back to the exact page and element it used.

Typical use cases: querying **invoices** (totals, line items), **contracts**
(clauses, dates, parties), and **reports** (numbers inside charts and tables).

> **Runs offline out of the box.** Every external dependency (OpenAI, Qdrant,
> Redis, MinIO, Langfuse) has a graceful fallback, and `MOCK_LLM=true` is the
> default — so you can clone, run, and pass the test suite with **zero API keys
> and zero infra**. Flip one flag to go live.

---

## ✨ Features

- 🧩 **Multimodal parsing** — text *and* images/tables extracted separately (PyMuPDF + pdfplumber).
- 👁️ **Vision understanding** — figures, charts and tables described by GPT-4o / Gemini 1.5 Pro.
- 🔀 **Hybrid retrieval** — dense embeddings + sparse keyword scoring over Qdrant for better recall.
- 🧠 **Stateful orchestration** — a LangGraph graph: `retrieve → route → rerank → generate`.
- 📑 **Grounded answers** — lightweight reranking + source citations (`[p.3]`).
- 📡 **Streaming chat** — REST endpoint and a token-streaming WebSocket.
- 🔐 **Production-minded backend** — FastAPI with JWT auth and per-client rate limiting.
- 📊 **Full observability** — every LLM call traceable in Langfuse (no-op when unconfigured).
- 🖥️ **Zero-frontend-skills UI** — a Gradio app for upload, document status, and chat.
- ✅ **Tested** — unit + end-to-end suite that runs fully offline.

---

## 🏗️ Architecture

```
        ┌─────────────────────────────┐
        │   Frontend — Gradio (7860)   │  upload · document list · chat
        └──────────────┬──────────────┘
                       │ REST + WebSocket
        ┌──────────────▼──────────────┐
        │   FastAPI backend (8000)     │  JWT auth · rate limiting
        └──────────────┬──────────────┘
                       │
        ┌──────────────▼──────────────────────────────────┐
        │        LangGraph Orchestrator                    │
        │   retrieve → route → rerank → generate           │
        │            (text-only ⇆ multimodal)              │
        └───┬───────────┬───────────┬──────────────┬───────┘
            │           │           │              │
    ┌───────▼──┐  ┌─────▼─────┐  ┌──▼───────┐  ┌───▼────────┐
    │  Parser  │  │  Vision   │  │ Chunker  │  │  Langfuse  │
    │ PyMuPDF  │  │ encoder   │  │ LangChain│  │ (tracing)  │
    │pdfplumber│  │GPT-4o/Gem.│  │ splitter │  └────────────┘
    └────┬─────┘  └─────┬─────┘  └────┬─────┘
         └──────────────┼─────────────┘
                        ▼
            ┌───────────────────────┐
            │  Embedder + Retriever │
            └───┬───────┬───────┬───┘
                ▼       ▼       ▼
            ┌───────┐┌──────┐┌──────────┐
            │Qdrant ││Redis ││MinIO / S3│
            │vectors││cache ││raw files │
            └───────┘└──────┘└──────────┘
```

Each storage/LLM box falls back to an in-process implementation when the real
service is unavailable, so the system degrades gracefully instead of crashing.

---

## 🧱 Tech stack

| Layer          | Technology                | Why                                       |
| -------------- | ------------------------- | ----------------------------------------- |
| Vision LLM     | GPT-4o / Gemini 1.5 Pro   | reads images & tables in PDFs             |
| Orchestration  | LangGraph                 | stateful graph, easy to reason about      |
| Vector store   | Qdrant                    | hybrid search (dense + sparse)            |
| PDF parsing    | PyMuPDF + pdfplumber      | accurate image + text + table extraction  |
| Embeddings     | OpenAI `text-embedding-3` | strong defaults (mock fallback for offline) |
| Backend        | FastAPI + Uvicorn         | async, WebSocket, production-ready        |
| Frontend       | Gradio                    | fast, clean, no JS required               |
| Storage        | MinIO                     | S3-compatible, runs locally               |
| Cache/sessions | Redis                     | session history + counters                |
| Observability  | Langfuse                  | trace every LLM call                      |
| Testing        | Pytest (+ RAGAS notebook) | e2e + faithfulness / answer-relevancy     |

---

## 🚀 Quick start

### Prerequisites

- **Python 3.11+**
- **Docker + Docker Compose v2** (for the infra stack; optional thanks to fallbacks)
- An **OpenAI** or **Google** API key *(optional — only for real, non-mock answers)*

### 1. Clone & configure

```bash
git clone https://github.com/<you>/docusense.git
cd docusense
cp .env.example .env
# (optional) edit .env: add OPENAI_API_KEY and set MOCK_LLM=false for real answers
```

### 2. Create a virtual environment & install deps

On Debian/Ubuntu, the system Python is "externally managed" (PEP 668), so a
virtual environment is the recommended (and cleanest) approach:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

### 3. Start the infrastructure (optional but recommended)

```bash
docker compose up -d        # Qdrant · Redis · MinIO · Langfuse
```

> No Docker? Skip this step. DocuSense will automatically use in-memory
> equivalents for Qdrant/Redis and a local-disk store for MinIO.

### 4. Run the backend

```bash
uvicorn app.main:app --reload --port 8000 --app-dir backend
# API docs:   http://localhost:8000/docs
# health:     http://localhost:8000/health
```

### 5. Run the frontend

```bash
python frontend/app.py
# open http://localhost:7860
```

The Gradio app auto-logs-in with the demo credentials (`demo` / `demo`) so it's
usable immediately.

> 💡 A `Makefile` wraps these: `make install`, `make infra-up`, `make backend`,
> `make frontend`, `make test`.

---

## 🎮 Usage

### Via the UI

1. Open **http://localhost:7860**.
2. **Upload & Documents** tab → choose a PDF → **Upload & Ingest**.
3. Click **Refresh document list** until `Status` shows `ready`.
4. **Chat** tab → (optional) restrict to specific documents → ask a question.
5. The answer shows the **route** taken (text-only / multimodal) and **citations** with page numbers.

### Via the API

```bash
# 1. Get a token
TOKEN=$(curl -s -X POST http://localhost:8000/auth/token \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo","password":"demo"}' | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

# 2. Upload a PDF (ingestion runs in the background)
curl -s -X POST http://localhost:8000/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@/path/to/report.pdf"

# 3. List documents and check status
curl -s http://localhost:8000/documents -H "Authorization: Bearer $TOKEN"

# 4. Ask a question
curl -s -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"s1","question":"What is the total amount due?"}'
```

---

## 🔌 API reference

| Method | Path                     | Auth | Description                               |
| ------ | ------------------------ | :--: | ----------------------------------------- |
| GET    | `/`                      |  —   | Service info                              |
| GET    | `/health`                |  —   | Liveness probe + capability flags         |
| POST   | `/auth/token`            |  —   | Issue a demo JWT                          |
| POST   | `/upload`                |  ✅  | Upload a PDF, kick off background ingestion |
| GET    | `/documents`             |  ✅  | List ingested documents + status          |
| GET    | `/documents/{id}`        |  ✅  | Status/metadata for one document          |
| POST   | `/chat`                  |  ✅  | Synchronous grounded QA                   |
| WS     | `/ws/chat?token=<jwt>`   |  ✅  | Streaming QA (route → tokens → citations) |

Interactive Swagger UI is available at `/docs`, ReDoc at `/redoc`.

---

## ⚙️ Configuration

All settings come from `.env` (see [`.env.example`](.env.example)). Key ones:

| Variable             | Default                      | Description                                    |
| -------------------- | ---------------------------- | ---------------------------------------------- |
| `MOCK_LLM`           | `true`                       | `true` = no external LLM calls (offline demo)  |
| `LLM_PROVIDER`       | `openai`                     | `openai` or `gemini`                           |
| `OPENAI_API_KEY`     | —                            | Required when `MOCK_LLM=false` and provider is OpenAI |
| `OPENAI_CHAT_MODEL`  | `gpt-4o`                     | Answer-generation model                        |
| `OPENAI_VISION_MODEL`| `gpt-4o`                     | Vision/description model                        |
| `QDRANT_URL`         | `http://localhost:6333`      | Vector store endpoint                          |
| `REDIS_URL`          | `redis://localhost:6379/0`   | Cache/session store                            |
| `MINIO_ENDPOINT`     | `localhost:9000`             | Object storage endpoint                        |
| `JWT_SECRET`         | `change-me-…`                | **Change in production**                       |
| `RATE_LIMIT_REQUESTS`| `60`                         | Requests per window per client                 |

---

## 📊 Observability

DocuSense traces every ingestion and QA pipeline run in **Langfuse** when keys
are present:

1. Open http://localhost:3000, create an account/project.
2. Copy the project's public + secret keys into `.env`
   (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`).
3. Restart the backend — traces appear under the project.

Without keys, tracing is a silent no-op.

---

## 🧪 Testing & evaluation

```bash
source .venv/bin/activate
cd backend && pytest -q          # 12 unit + e2e tests, fully offline
```

The suite covers PDF parsing, chunking, the vision encoder (mock), routing
logic, and a full upload→ingest→chat flow against the FastAPI app.

Retrieval-quality evaluation (RAGAS faithfulness & answer relevancy) lives in
[`notebooks/03_retrieval_eval.ipynb`](notebooks/03_retrieval_eval.ipynb).

---

## 🗂️ Project structure

```
docusense/
├── docker-compose.yml          # qdrant + redis + minio + langfuse
├── Makefile                    # common dev tasks
├── .env.example
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI entrypoint
│   │   ├── config.py           # pydantic-settings
│   │   ├── routers/            # health · auth · upload · chat
│   │   ├── core/               # parser · vision · chunker · embedder · retriever
│   │   ├── agents/             # graph · nodes · router · answer (LangGraph)
│   │   ├── services/           # storage(MinIO) · cache(Redis) · ingestion · observability
│   │   ├── auth/               # jwt · rate_limit
│   │   └── models/schemas.py   # Pydantic models
│   ├── tests/                  # test_parser · test_vision · test_e2e
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                  # Gradio UI
│   └── components/             # client · upload_tab · chat_tab
├── notebooks/                  # parsing · vision · RAGAS eval
└── infra/                      # qdrant · langfuse notes
```

---

## 🛣️ Roadmap & known limitations

DocuSense is a working reference implementation; a few honest caveats and next steps:

- **Visual extraction covers raster images**, not vector graphics. Charts drawn
  as PDF vectors (e.g. matplotlib/TikZ output) aren't captured by the current
  `get_images()` path — page rasterization is on the roadmap.
- **Table detection relies on ruled borders** (pdfplumber). Borderless,
  whitespace-aligned tables may be read as plain text.
- **The default mock embedder** (hashed bag-of-words) is for offline demos;
  use real embeddings (`MOCK_LLM=false`) for production-quality retrieval.
- Planned: page-image rendering for vision, streaming answers from the LLM,
  multi-user document isolation, and a Helm chart for k8s.

---

## 🔒 Security notes

This repo is configured for **local development / demos**:

- Demo credentials (`demo`/`demo`) and a placeholder `JWT_SECRET`.
- CORS is wide open (`allow_origins=["*"]`).

Before any real deployment: set a strong `JWT_SECRET`, replace demo auth with a
real user store, restrict CORS, and put the API behind TLS.

---

## 🤝 Contributing

Issues and pull requests are welcome. Please run `pytest -q` before opening a PR.

## 📝 License

[MIT](LICENSE) © 2026 DocuSense
