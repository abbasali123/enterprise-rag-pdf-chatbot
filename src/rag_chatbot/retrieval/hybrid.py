"""Hybrid retrieval: dense vectors + BM25 keywords, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
import re
import threading

from rank_bm25 import BM25Okapi

from rag_chatbot.config import Settings
from rag_chatbot.schemas import Chunk, ScoredChunk
from rag_chatbot.store import VectorStore

logger = logging.getLogger(__name__)

RRF_K = 60
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf_fuse(rankings: dict[str, list[Chunk]], k: int = RRF_K) -> list[ScoredChunk]:
    """Reciprocal Rank Fusion over named ranked lists (best first)."""
    fused: dict[str, ScoredChunk] = {}
    for source, ranked in rankings.items():
        for rank, chunk in enumerate(ranked, start=1):
            entry = fused.setdefault(chunk.id, ScoredChunk(chunk=chunk))
            entry.score += 1.0 / (k + rank)
            entry.sources.append(source)
    return sorted(fused.values(), key=lambda s: s.score, reverse=True)


class HybridRetriever:
    def __init__(self, store: VectorStore, settings: Settings) -> None:
        self._store = store
        self._s = settings
        self._lock = threading.Lock()
        self._cache: dict[tuple, tuple[list[Chunk], BM25Okapi | None]] = {}

    def _bm25_index(self, doc_ids: list[str] | None) -> tuple[list[Chunk], BM25Okapi | None]:
        key = (self._store.version, tuple(sorted(doc_ids)) if doc_ids else None)
        with self._lock:
            if key not in self._cache:
                if len(self._cache) > 16:  # stale versions / filter combos
                    self._cache.clear()
                chunks = self._store.chunks_for(doc_ids)
                corpus = [tokenize(c.text) for c in chunks]
                self._cache[key] = (chunks, BM25Okapi(corpus) if chunks else None)
            return self._cache[key]

    def bm25_search(self, query: str, doc_ids: list[str] | None) -> list[Chunk]:
        chunks, index = self._bm25_index(doc_ids)
        tokens = tokenize(query)
        if index is None or not tokens:
            return []
        scores = index.get_scores(tokens)
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [c for c, s in ranked[: self._s.bm25_k] if s > 0]

    def retrieve(self, query: str, doc_ids: list[str] | None = None) -> list[ScoredChunk]:
        vector = [c for c, _ in self._store.vector_search(query, self._s.vector_k, doc_ids)]
        keyword = self.bm25_search(query, doc_ids)
        fused = rrf_fuse({"vector": vector, "bm25": keyword})[: self._s.fused_k]
        logger.info("retrieved vector=%d bm25=%d fused=%d", len(vector), len(keyword), len(fused))
        return fused
