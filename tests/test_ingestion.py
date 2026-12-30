import pytest

from rag_chatbot.config import Settings
from rag_chatbot.errors import IngestError
from rag_chatbot.ingestion.loader import chunk_pages, extract_pages, safe_filename
from tests.conftest import SAMPLE_DIR


def test_extract_and_chunk_keep_page_numbers():
    s = Settings(_env_file=None)
    data = (SAMPLE_DIR / "acme_employee_handbook.pdf").read_bytes()
    pages = extract_pages(data, s)
    assert len(pages) == 4
    chunks = chunk_pages("doc", "h.pdf", pages, s)
    assert {c.page for c in chunks} == {1, 2, 3, 4}
    assert any("24 days" in c.text and c.page == 1 for c in chunks)


def test_rejects_non_pdf_and_oversize():
    s = Settings(_env_file=None, max_upload_mb=1)
    with pytest.raises(IngestError, match="valid PDF"):
        extract_pages(b"hello world", s)
    with pytest.raises(IngestError, match="limit"):
        extract_pages(b"%PDF-" + b"0" * (1024 * 1024 + 1), s)


def test_rejects_corrupt_pdf():
    with pytest.raises(IngestError):
        extract_pages(b"%PDF-1.4 garbage", Settings(_env_file=None))


def test_safe_filename_strips_paths():
    assert safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert safe_filename("C:\\x\\y\\report.pdf") == "report.pdf"
    assert safe_filename("") == "document.pdf"
