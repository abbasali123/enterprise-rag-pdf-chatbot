"""PDF -> page-aware chunks."""

from __future__ import annotations

import hashlib
import logging
from io import BytesIO
from pathlib import PurePosixPath, PureWindowsPath

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from rag_chatbot.config import Settings
from rag_chatbot.errors import IngestError
from rag_chatbot.schemas import Chunk

logger = logging.getLogger(__name__)


def safe_filename(name: str) -> str:
    base = PureWindowsPath(PurePosixPath(name).name).name
    cleaned = "".join(c for c in base if c.isprintable() and c not in '<>:"|?*\\/')[:150]
    return cleaned or "document.pdf"


def compute_doc_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def extract_pages(data: bytes, settings: Settings) -> list[str]:
    """Validate and return text per page (index 0 == page 1)."""
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise IngestError(f"File exceeds the {settings.max_upload_mb} MB limit.")
    if not data.lstrip()[:5] == b"%PDF-":
        raise IngestError("Not a valid PDF file.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise IngestError("Encrypted PDFs are not supported.")
        if len(reader.pages) > settings.max_pages:
            raise IngestError(f"PDF has more than {settings.max_pages} pages.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except IngestError:
        raise
    except (PyPdfError, ValueError, KeyError, OSError) as exc:
        raise IngestError(f"Could not read PDF: {exc}") from exc
    if not any(pages):
        raise IngestError("No extractable text found (scanned PDF? OCR is not supported).")
    return pages


def chunk_pages(doc_id: str, filename: str, pages: list[str], settings: Settings) -> list[Chunk]:
    """Split each page separately so every chunk keeps an exact page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks: list[Chunk] = []
    for page_no, text in enumerate(pages, start=1):
        if not text:
            continue
        for piece in splitter.split_text(text):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc_id}:{idx}",
                    doc_id=doc_id,
                    filename=filename,
                    page=page_no,
                    index=idx,
                    text=piece,
                )
            )
    return chunks
