"""LangGraph RAG pipeline.

condense -> retrieve -> rerank --(no relevant context)--> abstain -> END
                           |
                           v
                       generate -> verify --(unsupported & strict)--> abstain
                                      |
                                      v
                                     END
"""

from __future__ import annotations

import logging
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_chatbot.config import Settings
from rag_chatbot.generation import ABSTAIN_TEXT, build_context, generate_answer
from rag_chatbot.prompts import CONDENSE_SYSTEM, VERIFY_SYSTEM
from rag_chatbot.retrieval.hybrid import HybridRetriever
from rag_chatbot.retrieval.rerank import LLMReranker
from rag_chatbot.schemas import Citation, Grounding, ScoredChunk, Turn

logger = logging.getLogger(__name__)


class RagState(TypedDict, total=False):
    question: str
    history: list[Turn]
    doc_ids: list[str] | None
    standalone: str
    candidates: list[ScoredChunk]
    contexts: list[ScoredChunk]
    answer: str
    citations: list[Citation]
    grounded: bool
    abstained: bool


def build_rag_graph(
    llm: BaseChatModel,
    retriever: HybridRetriever,
    reranker: LLMReranker,
    settings: Settings,
) -> CompiledStateGraph:
    verifier = llm.with_structured_output(Grounding)

    def condense(state: RagState) -> dict:
        history = state.get("history") or []
        if not history:
            return {"standalone": state["question"]}
        transcript = "\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in history)
        reply = llm.invoke(
            [
                SystemMessage(CONDENSE_SYSTEM),
                HumanMessage(
                    f"Chat history:\n{transcript}\n\nLatest question: {state['question']}"
                ),
            ]
        )
        standalone = str(reply.content).strip() or state["question"]
        logger.info("condensed question: %r", standalone)
        return {"standalone": standalone}

    def retrieve(state: RagState) -> dict:
        return {"candidates": retriever.retrieve(state["standalone"], state.get("doc_ids"))}

    def rerank(state: RagState) -> dict:
        return {"contexts": reranker.rerank(state["standalone"], state.get("candidates", []))}

    def route_after_rerank(state: RagState) -> str:
        return "generate" if state.get("contexts") else "abstain"

    def generate(state: RagState) -> dict:
        answer, citations = generate_answer(llm, state["standalone"], state["contexts"])
        return {"answer": answer, "citations": citations, "abstained": False}

    def verify(state: RagState) -> dict:
        answer = state["answer"]
        if answer.strip().startswith("I don't know"):
            return {"abstained": True, "grounded": True, "citations": []}
        result: Grounding = verifier.invoke(
            [
                SystemMessage(VERIFY_SYSTEM),
                HumanMessage(f"CONTEXT:\n{build_context(state['contexts'])}\n\nANSWER:\n{answer}"),
            ]
        )
        if not result.supported:
            logger.warning("unsupported claims: %s", result.unsupported_claims)
        return {"grounded": result.supported}

    def route_after_verify(state: RagState) -> str:
        if state.get("abstained"):
            return "end"
        if not state.get("grounded", True) and settings.strict_grounding:
            return "abstain"
        return "end"

    def abstain(_state: RagState) -> dict:
        return {"answer": ABSTAIN_TEXT, "citations": [], "abstained": True, "grounded": True}

    builder = StateGraph(RagState)
    for name, fn in [
        ("condense", condense),
        ("retrieve", retrieve),
        ("rerank", rerank),
        ("generate", generate),
        ("verify", verify),
        ("abstain", abstain),
    ]:
        builder.add_node(name, fn)
    builder.add_edge(START, "condense")
    builder.add_edge("condense", "retrieve")
    builder.add_edge("retrieve", "rerank")
    builder.add_conditional_edges("rerank", route_after_rerank, ["generate", "abstain"])
    builder.add_edge("generate", "verify")
    builder.add_conditional_edges("verify", route_after_verify, {"abstain": "abstain", "end": END})
    builder.add_edge("abstain", END)
    return builder.compile()
