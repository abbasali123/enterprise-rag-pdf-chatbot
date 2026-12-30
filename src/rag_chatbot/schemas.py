"""Pydantic models shared across ingestion, retrieval, graph, API and UI."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    doc_id: str
    filename: str
    page: int  # 1-based
    index: int  # chunk index within the document
    text: str


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float = 0.0
    sources: list[str] = Field(default_factory=list)  # which retrievers found it


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    uploaded_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


class Citation(BaseModel):
    n: int
    doc_id: str
    filename: str
    page: int
    snippet: str


class Answer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    grounded: bool = True
    standalone_question: str = ""


class Turn(BaseModel):
    question: str
    answer: str


# ---- structured LLM outputs ----
class PassageScore(BaseModel):
    index: int = Field(description="Index of the passage as given in the prompt.")
    score: int = Field(ge=0, le=10, description="0 = irrelevant, 10 = directly answers.")


class RerankScores(BaseModel):
    scores: list[PassageScore]


class Grounding(BaseModel):
    supported: bool = Field(description="True only if every claim is backed by the context.")
    unsupported_claims: list[str] = Field(default_factory=list)
