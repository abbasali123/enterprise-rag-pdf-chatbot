"""FastAPI service.  Run:  uvicorn rag_chatbot.api.app:app --reload"""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_chatbot import __version__
from rag_chatbot.config import Settings, get_settings
from rag_chatbot.errors import IngestError, NotFoundError, RagError
from rag_chatbot.schemas import Answer, DocumentInfo
from rag_chatbot.service import RagService, get_service

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=100)
    doc_ids: list[str] | None = Field(default=None, max_length=50)


class SummarizeRequest(BaseModel):
    doc_id: str


class CompareRequest(BaseModel):
    doc_ids: list[str] = Field(min_length=2, max_length=10)
    aspect: str = Field(min_length=2, max_length=2000)


class SummaryResponse(BaseModel):
    doc_id: str
    summary: str


def create_app(service: RagService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if service is None:  # fail fast on bad config
            _app.state.service = get_service()
        yield

    app = FastAPI(title="Enterprise RAG PDF Chatbot", version=__version__, lifespan=lifespan)
    if service is not None:
        app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["X-API-Key", "Content-Type"],
    )

    def get_svc() -> RagService:
        return app.state.service

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        expected = settings.api_key.get_secret_value()
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key.")

    secured = [Depends(require_key)]

    @app.exception_handler(RagError)
    async def rag_error_handler(_request, exc: RagError):
        from fastapi.responses import JSONResponse

        code = (
            404 if isinstance(exc, NotFoundError) else 422 if isinstance(exc, IngestError) else 400
        )
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "demo_mode": settings.demo_mode}

    @app.post("/documents", response_model=DocumentInfo, status_code=201, dependencies=secured)
    def upload(file: UploadFile = File(...), svc: RagService = Depends(get_svc)) -> DocumentInfo:
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")
        return svc.ingest_pdf(file.filename or "document.pdf", data)

    @app.get("/documents", response_model=list[DocumentInfo], dependencies=secured)
    def documents(svc: RagService = Depends(get_svc)) -> list[DocumentInfo]:
        return svc.list_documents()

    @app.delete("/documents/{doc_id}", status_code=204, dependencies=secured)
    def delete_document(doc_id: str, svc: RagService = Depends(get_svc)) -> None:
        svc.delete_document(doc_id)

    @app.post("/chat", response_model=Answer, dependencies=secured)
    def chat(req: ChatRequest, svc: RagService = Depends(get_svc)) -> Answer:
        return svc.ask(req.question, req.session_id, req.doc_ids)

    @app.delete("/chat/{session_id}", status_code=204, dependencies=secured)
    def reset(session_id: str, svc: RagService = Depends(get_svc)) -> None:
        svc.reset_session(session_id)

    @app.post("/summarize", response_model=SummaryResponse, dependencies=secured)
    def summarize(req: SummarizeRequest, svc: RagService = Depends(get_svc)) -> SummaryResponse:
        return SummaryResponse(doc_id=req.doc_id, summary=svc.summarize(req.doc_id))

    @app.post("/compare", response_model=Answer, dependencies=secured)
    def compare(req: CompareRequest, svc: RagService = Depends(get_svc)) -> Answer:
        return svc.compare(req.doc_ids, req.aspect)

    return app


app = create_app()
