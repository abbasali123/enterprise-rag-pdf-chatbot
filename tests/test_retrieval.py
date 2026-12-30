from rag_chatbot.retrieval.hybrid import rrf_fuse
from rag_chatbot.schemas import Chunk


def _c(i):
    return Chunk(id=str(i), doc_id="d", filename="f.pdf", page=1, index=i, text=str(i))


def test_rrf_prefers_items_found_by_both():
    fused = rrf_fuse({"vector": [_c(1), _c(2), _c(3)], "bm25": [_c(3), _c(2)]})
    ids = [s.chunk.id for s in fused]
    assert ids[0] in {"2", "3"} and ids.index("1") == 2
    both = next(s for s in fused if s.chunk.id == "2")
    assert sorted(both.sources) == ["bm25", "vector"]


def test_hybrid_finds_exact_keyword(loaded_service):
    hits = loaded_service.retriever.retrieve("multi-factor authentication")
    assert hits and hits[0].chunk.filename == "acme_security_policy.pdf"


def test_doc_filter_restricts_results(loaded_service):
    docs = {d.filename: d.doc_id for d in loaded_service.list_documents()}
    hits = loaded_service.retriever.retrieve("remote", [docs["acme_travel_policy.pdf"]])
    assert all(h.chunk.filename == "acme_travel_policy.pdf" for h in hits)


def test_empty_store_returns_nothing(service):
    assert service.retriever.retrieve("anything") == []
