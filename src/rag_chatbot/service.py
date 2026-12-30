"""Application service: ingestion, chat, summarization and comparison."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from rag_chatbot.config import Settings, configure_environment, get_settings
from rag_chatbot.errors import NotFoundError, RagError
from rag_chatbot.generation import ABSTAIN_TEXT, generate_answer
from rag_chatbot.graph import build_rag_graph
from rag_chatbot.ingestion.loader import chunk_pages, compute_doc_id, extract_pages, safe_filename
from rag_chatbot.llm import get_embeddings, get_llm
from rag_chatbot.prompts import COMPARE_SYSTEM, SUMMARY_FINAL_SYSTEM, SUMMARY_PARTIAL_SYSTEM
from rag_chatbot.retrieval.hybrid import HybridRetriever
from rag_chatbot.retrieval.rerank import LLMReranker
from rag_chatbot.schemas import Answer, DocumentInfo, ScoredChunk, Turn
from rag_chatbot.sessions import SessionStore
from rag_chatbot.store import VectorStore

logger = logging.getLogger(__name__)

MIN_QUESTION, MAX_QUESTION = 2, 2000
SUMMARY_MAX_CHUNKS, SUMMARY_GROUP = 24, 6
COMPARE_PER_DOC = 3


class RagService:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        problems = settings.missing_credentials()
        if problems and (llm is None or embeddings is None):
            raise RagError("Configuration error: " + "; ".join(problems))
        configure_environment(settings)
        self.settings = settings
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm or get_llm(settings)
        self.store = VectorStore(settings, embeddings or get_embeddings(settings))
        self.retriever = HybridRetriever(self.store, settings)
        self.reranker = LLMReranker(self.llm, settings)
        self.graph = build_rag_graph(self.llm, self.retriever, self.reranker, settings)
        self.sessions = SessionStore(settings.history_turns)

    # ---------- documents ----------
    def ingest_pdf(self, filename: str, data: bytes) -> DocumentInfo:
        filename = safe_filename(filename)
        doc_id = compute_doc_id(data)
        existing = self.store.get_document(doc_id)
        if existing:
            logger.info("document %s already ingested", doc_id)
            return existing
        pages = extract_pages(data, self.settings)
        chunks = chunk_pages(doc_id, filename, pages, self.settings)
        uploaded_at = datetime.now(UTC).isoformat(timespec="seconds")
        self.store.add_chunks(chunks, uploaded_at)
        logger.info("ingested %s: %d pages, %d chunks", filename, len(pages), len(chunks))
        return DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            pages=len(pages),
            chunks=len(chunks),
            uploaded_at=uploaded_at,
        )

    def list_documents(self) -> list[DocumentInfo]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> None:
        if not self.store.get_document(doc_id):
            raise NotFoundError(f"Document {doc_id} not found.")
        self.store.delete_document(doc_id)

    def _require_docs(self, doc_ids: list[str] | None) -> None:
        if not doc_ids:
            return
        known = {d.doc_id for d in self.store.list_documents()}
        missing = [d for d in doc_ids if d not in known]
        if missing:
            raise NotFoundError(f"Unknown document id(s): {', '.join(missing)}")

    # ---------- chat ----------
    def ask(
        self, question: str, session_id: str = "default", doc_ids: list[str] | None = None
    ) -> Answer:
        question = " ".join(question.split())
        if not MIN_QUESTION <= len(question) <= MAX_QUESTION:
            raise RagError(f"Question must be {MIN_QUESTION}-{MAX_QUESTION} characters.")
        self._require_docs(doc_ids)
        if not self.store.list_documents():
            return Answer(answer="No documents uploaded yet. Upload a PDF first.", abstained=True)
        config = {
            "run_name": "rag-chat",
            "tags": ["rag-chatbot"],
            "metadata": {"session": session_id},
        }
        try:
            state = self.graph.invoke(
                {
                    "question": question,
                    "history": self.sessions.get(session_id),
                    "doc_ids": doc_ids or None,
                },
                config=config,
            )
        except Exception as exc:
            logger.exception("chat failed")
            raise RagError(f"Answering failed: {exc}") from exc
        answer = Answer(
            answer=state["answer"],
            citations=state.get("citations", []),
            abstained=state.get("abstained", False),
            grounded=state.get("grounded", True),
            standalone_question=state.get("standalone", question),
        )
        self.sessions.append(session_id, Turn(question=question, answer=answer.answer))
        return answer

    def reset_session(self, session_id: str) -> None:
        self.sessions.clear(session_id)

    # ---------- summarize ----------
    def summarize(self, doc_id: str) -> str:
        doc = self.store.get_document(doc_id)
        if not doc:
            raise NotFoundError(f"Document {doc_id} not found.")
        chunks = self.store.chunks_for([doc_id])
        if len(chunks) > SUMMARY_MAX_CHUNKS:  # even sample across the document
            step = len(chunks) / SUMMARY_MAX_CHUNKS
            chunks = [chunks[int(i * step)] for i in range(SUMMARY_MAX_CHUNKS)]
        partials = []
        for i in range(0, len(chunks), SUMMARY_GROUP):
            group = chunks[i : i + SUMMARY_GROUP]
            text = "\n\n".join(f"(page {c.page}) {c.text}" for c in group)
            reply = self.llm.invoke([SystemMessage(SUMMARY_PARTIAL_SYSTEM), HumanMessage(text)])
            partials.append(str(reply.content))
        reply = self.llm.invoke(
            [
                SystemMessage(SUMMARY_FINAL_SYSTEM),
                HumanMessage(f"Document: {doc.filename}\n\nNotes:\n" + "\n\n".join(partials)),
            ]
        )
        return str(reply.content).strip()

    # ---------- compare ----------
    def compare(self, doc_ids: list[str], aspect: str) -> Answer:
        doc_ids = list(dict.fromkeys(doc_ids))
        if len(doc_ids) < 2:
            raise RagError("Select at least two documents to compare.")
        aspect = " ".join(aspect.split())
        if not MIN_QUESTION <= len(aspect) <= MAX_QUESTION:
            raise RagError("Describe what to compare (2-2000 characters).")
        self._require_docs(doc_ids)
        contexts: list[ScoredChunk] = []
        for doc_id in doc_ids:
            candidates = self.retriever.retrieve(aspect, [doc_id])
            contexts += self.reranker.rerank(aspect, candidates)[:COMPARE_PER_DOC]
        if not contexts:
            return Answer(answer=ABSTAIN_TEXT, abstained=True)
        text, citations = generate_answer(
            self.llm, f"Compare the documents on: {aspect}", contexts, COMPARE_SYSTEM, True
        )
        return Answer(answer=text, citations=citations, standalone_question=aspect)


@lru_cache
def get_service() -> RagService:
    return RagService(get_settings())
