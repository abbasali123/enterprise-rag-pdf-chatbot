from __future__ import annotations

from pathlib import Path

import pytest

from rag_chatbot.config import Settings
from rag_chatbot.service import RagService

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for var in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, demo_mode=True, chroma_dir=tmp_path / "chroma")


@pytest.fixture
def service(settings) -> RagService:
    return RagService(settings)


@pytest.fixture
def loaded_service(service) -> RagService:
    for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
        service.ingest_pdf(pdf.name, pdf.read_bytes())
    return service
