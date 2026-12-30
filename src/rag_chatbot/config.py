"""Typed, validated application settings loaded from environment / .env."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "google_genai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # Models
    llm_provider: Provider = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(0.0, ge=0.0, le=2.0)
    embedding_provider: Provider = "openai"
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None

    # Storage
    chroma_dir: Path = Path("data/chroma")
    collection_name: str = "documents"

    # Ingestion
    chunk_size: int = Field(1000, ge=200, le=4000)
    chunk_overlap: int = Field(150, ge=0, le=1000)
    max_upload_mb: int = Field(25, ge=1, le=200)
    max_pages: int = Field(500, ge=1, le=5000)

    # Retrieval
    vector_k: int = Field(10, ge=1, le=50)
    bm25_k: int = Field(10, ge=1, le=50)
    fused_k: int = Field(8, ge=1, le=30)
    rerank_top_n: int = Field(4, ge=1, le=10)
    min_relevance: int = Field(4, ge=0, le=10)
    history_turns: int = Field(6, ge=0, le=20)
    strict_grounding: bool = True

    # API
    api_key: SecretStr | None = None
    cors_origins: str = "http://localhost:8501"

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "enterprise-rag-chatbot"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    log_level: str = "INFO"
    demo_mode: bool = False

    @field_validator(
        "openai_api_key", "google_api_key", "api_key", "langsmith_api_key", mode="before"
    )
    @classmethod
    def _blank_secret_is_none(cls, value):
        """`KEY=` in .env means 'not set', not an empty secret."""
        return None if isinstance(value, str) and not value.strip() else value

    def missing_credentials(self) -> list[str]:
        if self.demo_mode:
            return []
        problems: list[str] = []
        for role, provider in (("LLM", self.llm_provider), ("embedding", self.embedding_provider)):
            if provider == "openai" and not self.openai_api_key:
                problems.append(f"OPENAI_API_KEY is not set (needed for {role} provider)")
            if provider == "google_genai" and not self.google_api_key:
                problems.append(f"GOOGLE_API_KEY is not set (needed for {role} provider)")
        if self.langsmith_tracing and not self.langsmith_api_key:
            problems.append("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set")
        return list(dict.fromkeys(problems))


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_environment(settings: Settings) -> None:
    """Export keys that LangChain / LangSmith SDKs read from os.environ."""
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    for name, secret in {
        "OPENAI_API_KEY": settings.openai_api_key,
        "GOOGLE_API_KEY": settings.google_api_key,
        "LANGSMITH_API_KEY": settings.langsmith_api_key,
    }.items():
        if secret:
            os.environ[name] = secret.get_secret_value()
    os.environ["LANGSMITH_TRACING"] = "true" if settings.langsmith_tracing else "false"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # chromadb telemetry off
