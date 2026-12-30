"""Chroma-backed vector store wrapper with document-level filtering."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from rag_chatbot.config import Settings
from rag_chatbot.schemas import Chunk, DocumentInfo

logger = logging.getLogger(__name__)
_BATCH = 100


class VectorStore:
    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self._db = Chroma(
            collection_name=settings.collection_name,
            embedding_function=embeddings,
            persist_directory=str(settings.chroma_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._lock = threading.RLock()
        self.version = 0  # bumped on every write; used to invalidate BM25 caches

    @property
    def _col(self):
        return self._db._collection

    # ---- writes ----
    def add_chunks(self, chunks: list[Chunk], uploaded_at: str) -> None:
        with self._lock:
            for i in range(0, len(chunks), _BATCH):
                batch = chunks[i : i + _BATCH]
                self._db.add_texts(
                    texts=[c.text for c in batch],
                    ids=[c.id for c in batch],
                    metadatas=[
                        {
                            "doc_id": c.doc_id,
                            "filename": c.filename,
                            "page": c.page,
                            "index": c.index,
                            "uploaded_at": uploaded_at,
                        }
                        for c in batch
                    ],
                )
            self.version += 1

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._col.delete(where={"doc_id": doc_id})
            self.version += 1

    # ---- reads ----
    def list_documents(self) -> list[DocumentInfo]:
        data = self._col.get(include=["metadatas"])
        grouped: dict[str, dict] = defaultdict(lambda: {"pages": set(), "chunks": 0})
        for meta in data["metadatas"] or []:
            g = grouped[meta["doc_id"]]
            g.update(filename=meta["filename"], uploaded_at=meta.get("uploaded_at", ""))
            g["pages"].add(meta["page"])
            g["chunks"] += 1
        return sorted(
            (
                DocumentInfo(
                    doc_id=doc_id,
                    filename=g["filename"],
                    pages=max(g["pages"]),
                    chunks=g["chunks"],
                    uploaded_at=g["uploaded_at"],
                )
                for doc_id, g in grouped.items()
            ),
            key=lambda d: (d.filename.lower(), d.doc_id),
        )

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        return next((d for d in self.list_documents() if d.doc_id == doc_id), None)

    @staticmethod
    def _where(doc_ids: list[str] | None) -> dict | None:
        if not doc_ids:
            return None
        return {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}

    def chunks_for(self, doc_ids: list[str] | None = None) -> list[Chunk]:
        data = self._col.get(where=self._where(doc_ids), include=["documents", "metadatas"])
        chunks = [
            Chunk(
                id=cid,
                doc_id=m["doc_id"],
                filename=m["filename"],
                page=m["page"],
                index=m["index"],
                text=text,
            )
            for cid, text, m in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
        ]
        return sorted(chunks, key=lambda c: (c.doc_id, c.index))

    def vector_search(
        self, query: str, k: int, doc_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        if self._col.count() == 0:
            return []
        # Raw distances (lower = closer); only the ranking is used downstream.
        results = self._db.similarity_search_with_score(query, k=k, filter=self._where(doc_ids))
        out: list[tuple[Chunk, float]] = []
        for doc, score in results:
            m = doc.metadata
            chunk = Chunk(
                id=doc.id or f"{m['doc_id']}:{m['index']}",
                doc_id=m["doc_id"],
                filename=m["filename"],
                page=m["page"],
                index=m["index"],
                text=doc.page_content,
            )
            out.append((chunk, -float(score)))
        return out
