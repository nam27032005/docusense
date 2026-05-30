"""Upload router: accept a PDF, store it, and ingest it."""
from __future__ import annotations

import uuid

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)

from app.auth.jwt import get_current_user
from app.auth.rate_limit import rate_limit
from app.models.schemas import (
    DocumentInfo,
    DocumentList,
    DocumentStatus,
    UploadResponse,
)
from app.services.ingestion import get_document, ingest_document, list_documents
from app.services.storage import get_storage

router = APIRouter(tags=["documents"])

_MAX_BYTES = 25 * 1024 * 1024  # 25 MB


@router.post(
    "/upload",
    response_model=UploadResponse,
    dependencies=[Depends(rate_limit)],
)
async def upload(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    user: str = Depends(get_current_user),
) -> UploadResponse:
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )

    data = await file.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file."
        )
    if len(data) > _MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds 25 MB limit.",
        )

    document_id = uuid.uuid4().hex
    storage_key = f"{document_id}/{file.filename}"
    get_storage().put(storage_key, data, content_type="application/pdf")

    # Ingest in the background so the request returns quickly.
    background.add_task(ingest_document, document_id, file.filename or "document.pdf", data)

    return UploadResponse(
        document_id=document_id,
        filename=file.filename or "document.pdf",
        status=DocumentStatus.PENDING,
        message="Upload received. Ingestion started.",
    )


@router.get("/documents", response_model=DocumentList)
async def documents(user: str = Depends(get_current_user)) -> DocumentList:
    return DocumentList(documents=list_documents())


@router.get("/documents/{document_id}", response_model=DocumentInfo)
async def document_detail(
    document_id: str, user: str = Depends(get_current_user)
) -> DocumentInfo:
    info = get_document(document_id)
    if info is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    return info
