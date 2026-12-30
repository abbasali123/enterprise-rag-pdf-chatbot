"""Model factories (provider-agnostic)."""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from rag_chatbot.config import Settings


def get_llm(settings: Settings) -> BaseChatModel:
    if settings.demo_mode:
        from rag_chatbot.demo import DemoLLM

        return DemoLLM()  # type: ignore[return-value]
    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        temperature=settings.llm_temperature,
        max_retries=3,
        timeout=90,
    )


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.demo_mode:
        from rag_chatbot.demo import DemoEmbeddings

        return DemoEmbeddings()
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model, max_retries=3)
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
