import pytest

from rag_chatbot.config import Settings
from rag_chatbot.errors import NotFoundError, RagError
from rag_chatbot.service import RagService
from tests.conftest import SAMPLE_DIR


def test_ingest_is_idempotent_and_listed(service):
    data = (SAMPLE_DIR / "acme_travel_policy.pdf").read_bytes()
    a = service.ingest_pdf("t.pdf", data)
    b = service.ingest_pdf("renamed.pdf", data)
    assert a.doc_id == b.doc_id
    assert len(service.list_documents()) == 1
    assert a.pages == 3


def test_answer_has_citation_with_page(loaded_service):
    ans = loaded_service.ask("How many vacation days do employees get?")
    assert not ans.abstained
    assert "24 days" in ans.answer
    assert ans.citations[0].filename == "acme_employee_handbook.pdf"
    assert ans.citations[0].page == 1


def test_abstains_when_not_in_documents(loaded_service):
    ans = loaded_service.ask("What is the CEO's annual salary?")
    assert ans.abstained and ans.citations == []
    assert "don't know" in ans.answer


def test_document_filter_changes_answer(loaded_service):
    docs = {d.filename: d.doc_id for d in loaded_service.list_documents()}
    ans = loaded_service.ask(
        "What are the remote work rules?", doc_ids=[docs["acme_security_policy.pdf"]]
    )
    assert all(c.filename == "acme_security_policy.pdf" for c in ans.citations)


def test_no_documents_message(service):
    ans = service.ask("anything at all")
    assert ans.abstained and "Upload" in ans.answer


def test_unknown_document_and_bad_question(loaded_service):
    with pytest.raises(NotFoundError):
        loaded_service.ask("valid question", doc_ids=["nope"])
    with pytest.raises(RagError):
        loaded_service.ask("x")


def test_conversation_memory_is_recorded_and_bounded(loaded_service):
    for i in range(10):
        loaded_service.ask(f"How many vacation days do employees get? {i}", session_id="s")
    assert len(loaded_service.sessions.get("s")) == loaded_service.settings.history_turns
    loaded_service.reset_session("s")
    assert loaded_service.sessions.get("s") == []


def test_delete_document_removes_it_from_search(loaded_service):
    docs = {d.filename: d.doc_id for d in loaded_service.list_documents()}
    loaded_service.delete_document(docs["acme_employee_handbook.pdf"])
    ans = loaded_service.ask("How many vacation days do employees get?")
    assert ans.abstained
    with pytest.raises(NotFoundError):
        loaded_service.delete_document(docs["acme_employee_handbook.pdf"])


def test_summarize_and_compare(loaded_service):
    docs = {d.filename: d.doc_id for d in loaded_service.list_documents()}
    assert loaded_service.summarize(docs["acme_security_policy.pdf"])
    cmp = loaded_service.compare(
        [docs["acme_employee_handbook.pdf"], docs["acme_security_policy.pdf"]], "remote work VPN"
    )
    assert {c.filename for c in cmp.citations} == {
        "acme_employee_handbook.pdf",
        "acme_security_policy.pdf",
    }
    with pytest.raises(RagError):
        loaded_service.compare([docs["acme_employee_handbook.pdf"]], "x y")


def test_missing_credentials_fail_fast(tmp_path):
    with pytest.raises(RagError, match="OPENAI_API_KEY"):
        RagService(Settings(_env_file=None, chroma_dir=tmp_path / "c"))


def test_strict_grounding_replaces_unsupported_answer(loaded_service):
    from rag_chatbot.schemas import Grounding

    class Unsupported:
        def __init__(self, inner):
            self.inner = inner

        def invoke(self, m):
            return Grounding(supported=False, unsupported_claims=["made up"])

    import rag_chatbot.graph as graph_mod

    svc = loaded_service
    real = svc.llm.with_structured_output

    def patched(schema):
        from rag_chatbot.schemas import Grounding as G

        return Unsupported(None) if schema is G else real(schema)

    svc.llm.with_structured_output = patched
    svc.graph = graph_mod.build_rag_graph(svc.llm, svc.retriever, svc.reranker, svc.settings)
    ans = svc.ask("How many vacation days do employees get?")
    assert ans.abstained and ans.citations == []


def test_blank_secrets_in_env_are_treated_as_unset():
    s = Settings(_env_file=None, api_key="", openai_api_key="  ")
    assert s.api_key is None and s.openai_api_key is None
