"""LLM reranker: scores candidate passages 0-10 and drops irrelevant ones."""

from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from rag_chatbot.config import Settings
from rag_chatbot.prompts import RERANK_SYSTEM
from rag_chatbot.schemas import RerankScores, ScoredChunk

logger = logging.getLogger(__name__)

PASSAGE_CHARS = 700


class LLMReranker:
    def __init__(self, llm: BaseChatModel, settings: Settings) -> None:
        self._structured = llm.with_structured_output(RerankScores)
        self._s = settings

    def rerank(self, question: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Return relevant passages (score >= MIN_RELEVANCE), best first, max RERANK_TOP_N."""
        if not candidates:
            return []
        passages = "\n\n".join(
            f"[{i}] {c.chunk.text[:PASSAGE_CHARS]}" for i, c in enumerate(candidates)
        )
        try:
            result: RerankScores = self._structured.invoke(
                [
                    SystemMessage(RERANK_SYSTEM),
                    HumanMessage(f"Question: {question}\n\nPassages:\n{passages}"),
                ]
            )
        except Exception as exc:  # fail open on fused order rather than losing recall
            logger.warning("rerank failed (%s); falling back to fused order", exc)
            return candidates[: self._s.rerank_top_n]
        scores = {s.index: s.score for s in result.scores if 0 <= s.index < len(candidates)}
        kept = []
        for i, cand in enumerate(candidates):
            score = scores.get(i, 0)
            if score >= self._s.min_relevance:
                kept.append(cand.model_copy(update={"score": float(score)}))
        kept.sort(key=lambda c: c.score, reverse=True)  # stable: ties keep fused order
        return kept[: self._s.rerank_top_n]
