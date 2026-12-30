"""Grounded answer generation and deterministic citation handling."""

from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from rag_chatbot.prompts import ANSWER_SYSTEM
from rag_chatbot.schemas import Citation, ScoredChunk

ABSTAIN_TEXT = "I don't know based on the uploaded documents."
_CITE = re.compile(r"\[(\d+)\]")
SNIPPET_CHARS = 240


def build_context(contexts: list[ScoredChunk], label_docs: bool = False) -> str:
    blocks = []
    for i, ctx in enumerate(contexts, start=1):
        c = ctx.chunk
        head = f"[{i}] ({c.filename}, page {c.page})" if label_docs else f"[{i}] (page {c.page})"
        blocks.append(f"{head}\n{c.text}")
    return "\n\n".join(blocks)


def resolve_citations(answer: str, contexts: list[ScoredChunk]) -> tuple[str, list[Citation]]:
    """Keep only valid [n] markers; return citations in order of first use."""
    used: list[int] = []

    def _sub(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if 1 <= n <= len(contexts):
            if n not in used:
                used.append(n)
            return m.group(0)
        return ""  # drop hallucinated citation numbers

    cleaned = _CITE.sub(_sub, answer)
    citations = []
    for n in used:
        c = contexts[n - 1].chunk
        snippet = " ".join(c.text.split())[:SNIPPET_CHARS]
        citations.append(
            Citation(n=n, doc_id=c.doc_id, filename=c.filename, page=c.page, snippet=snippet)
        )
    return cleaned.strip(), citations


def generate_answer(
    llm: BaseChatModel,
    question: str,
    contexts: list[ScoredChunk],
    system: str = ANSWER_SYSTEM,
    label_docs: bool = False,
) -> tuple[str, list[Citation]]:
    reply = llm.invoke(
        [
            SystemMessage(system),
            HumanMessage(
                f"Context:\n{build_context(contexts, label_docs)}\n\nQuestion: {question}"
            ),
        ]
    )
    return resolve_citations(str(reply.content), contexts)
