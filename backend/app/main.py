"""DocuSense FastAPI application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.config import settings
from app.routers import auth, chat, health, upload

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("docusense")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("DocuSense backend starting (env=%s, mock_llm=%s)", settings.app_env, settings.mock_llm)
    # Warm up singletons so the first request is fast and config errors surface early.
    from app.core.retriever import get_retriever
    from app.services.cache import get_cache
    from app.services.storage import get_storage

    get_cache()
    get_storage()
    get_retriever()
    yield
    logger.info("DocuSense backend shutting down.")
    from app.services.observability import get_observability

    get_observability().flush()


app = FastAPI(
    title="DocuSense API",
    version=__version__,
    description="Multimodal document intelligence: ask questions over PDFs with images & tables.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo only; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(upload.router)
app.include_router(chat.router)


@app.get("/", tags=["root"])
async def root() -> dict:
    return {
        "name": "DocuSense",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
    }
