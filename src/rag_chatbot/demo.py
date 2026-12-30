"""Offline demo mode.

Ingestion and retrieval (BM25 + vectors + RRF + reranking) are REAL; only the language model is
replaced by a deterministic extractive stand-in and embeddings by hashed bag-of-words vectors.
Answers in demo mode quote the best passage instead of being written by an LLM.
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag_chatbot.schemas import Grounding, PassageScore, RerankScores

_STOP = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "my",
        "our",
        "your",
        "we",
        "you",
        "they",
        "them",
        "many",
        "much",
        "get",
        "per",
        "any",
        "about",
        "into",
        "than",
        "then",
        "also",
        "not",
        "no",
        "yes",
        "if",
        "so",
        "up",
        "out",
        "over",
        "under",
        "between",
        "both",
        "each",
        "other",
    ]
)
_WORD = re.compile(r"[a-z0-9]+")
DIM = 512


def terms(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        if w in _STOP or len(w) < 2:
            continue
        for suffix in ("ing", "ed", "es", "s"):  # crude stemmer
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


class DemoEmbeddings(Embeddings):
    """Deterministic hashed bag-of-words embeddings (L2-normalised)."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for t in terms(text):
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)  # noqa: S324 - not security related
            vec[h % DIM] += 1.0 if (h >> 20) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 20]


_BLOCK = re.compile(r"\[(\d+)\] \(([^)]*)\)\n(.*?)(?=\n\n\[\d+\] \(|\n\nQuestion:|\Z)", re.S)


class DemoLLM:
    """Scripted stand-in implementing the subset of the chat-model API this app uses."""

    def invoke(self, messages):
        system, human = str(messages[0].content), str(messages[-1].content)
        if "standalone question" in system:
            return AIMessage(human.rsplit("Latest question:", 1)[-1].strip())
        if "enterprise document assistant" in system:
            return AIMessage(self._answer(human))
        if "compare documents" in system.lower():
            return AIMessage(self._compare(human))
        if "Combine the partial notes" in system:
            body = human.split("Notes:", 1)[-1].strip().splitlines()
            return AIMessage("**Overview (demo summary)**\n\n" + "\n".join(body[:8]))
        # partial summary
        sents = [s for p in human.split("\n\n") for s in _sentences(p)][:5]
        return AIMessage("\n".join(f"- {s}" for s in sents))

    def _answer(self, human: str) -> str:
        question = human.rsplit("Question:", 1)[-1]
        q_terms = set(terms(question))
        best = None
        for n, _head, body in _BLOCK.findall(human):
            for s in _sentences(body):
                overlap = len(q_terms & set(terms(s)))
                if best is None or overlap > best[0]:
                    best = (overlap, n, s)
        if not best or best[0] == 0:
            return "I don't know based on the uploaded documents."
        return f"{best[2]} [{best[1]}]"

    def _compare(self, human: str) -> str:
        lines = ["**Comparison (demo mode: key excerpt per document)**", ""]
        for n, head, body in _BLOCK.findall(human):
            sents = _sentences(body)
            if sents:
                lines.append(f"- **{head}**: {sents[0]} [{n}]")
        return "\n".join(lines)

    def with_structured_output(self, schema):
        if schema is RerankScores:
            return RunnableLambda(self._rerank)
        if schema is Grounding:
            return RunnableLambda(lambda _m: Grounding(supported=True))
        raise ValueError(f"unsupported schema {schema}")

    @staticmethod
    def _rerank(messages) -> RerankScores:
        text = str(messages[-1].content)
        question, _, passages = text.partition("\n\nPassages:\n")
        q_terms = set(terms(question.removeprefix("Question: ")))
        found = [
            (int(m.group(1)), set(terms(m.group(2))))
            for m in re.finditer(r"\[(\d+)\] (.*?)(?=\n\n\[\d+\] |\Z)", passages, re.S)
        ]
        # IDF weights over the candidate set: rare query terms matter more than "company".
        n = len(found) or 1
        weight = {t: math.log(1 + n / (sum(t in toks for _, toks in found) + 0.5)) for t in q_terms}
        total = sum(weight.values()) or 1.0
        scores = [
            PassageScore(
                index=idx,
                score=round(10 * sum(weight[t] for t in q_terms if t in toks) / total),
            )
            for idx, toks in found
        ]
        return RerankScores(scores=scores)
