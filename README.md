# 📚 Enterprise PDF Chatbot (RAG)

A production-style **RAG system for PDFs**: upload documents, ask questions, and get **grounded answers with page-level citations**. It combines **hybrid retrieval (vector + BM25)**, **LLM reranking**, a **groundedness check**, conversation memory, document filtering, summarization and comparison, a **FastAPI** backend, a **Streamlit** UI, and an **evaluation harness** that gates CI on retrieval quality.

[![CI](https://github.com/abbasali123/enterprise-rag-pdf-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/abbasali123/enterprise-rag-pdf-chatbot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Screenshots

> Captured in **demo mode** (`DEMO_MODE=true`) on the fictional sample PDFs in [`data/sample`](data/sample). PDF ingestion, chunking, hybrid retrieval, reranking and citations are the real code paths; only the language model is replaced by a deterministic extractive stand-in (answers quote the best passage), so no API keys are needed.

| Cited answer | Abstains when not in the documents |
|---|---|
| ![Chat](docs/screenshots/02-chat-citations.png) | ![Abstain](docs/screenshots/03-abstains.png) |

| Summarize | Compare documents |
|---|---|
| ![Summarize](docs/screenshots/04-summarize.png) | ![Compare](docs/screenshots/05-compare.png) |

Try it with no keys: `DEMO_MODE=true make ui`, then upload the PDFs from `data/sample/`.

## Features

| Capability | Implementation |
|---|---|
| Multi-PDF upload, dedupe by content hash | [`ingestion/loader.py`](src/rag_chatbot/ingestion/loader.py), [`service.py`](src/rag_chatbot/service.py) |
| **Exact page numbers** in citations | chunks are split per page, so every chunk keeps its page |
| **Hybrid search** (dense vectors + BM25 → Reciprocal Rank Fusion) | [`retrieval/hybrid.py`](src/rag_chatbot/retrieval/hybrid.py) |
| **Reranking** with relevance threshold | [`retrieval/rerank.py`](src/rag_chatbot/retrieval/rerank.py) |
| **"I don't know"** when evidence is missing | abstain branch in [`graph.py`](src/rag_chatbot/graph.py) |
| **Hallucination guard**: verifier node + deterministic citation validation | `verify` node, [`generation.py`](src/rag_chatbot/generation.py) |
| Conversation memory with follow-up rewriting | `condense` node, bounded [`sessions.py`](src/rag_chatbot/sessions.py) |
| Document-level filtering | Chroma metadata filter on `doc_id` |
| Summarize a document (map-reduce) / compare documents | `RagService.summarize/compare` |
| REST API with API-key auth, upload limits, CORS | [`api/app.py`](src/rag_chatbot/api/app.py) |
| Evaluation: Hit@k, MRR, abstention accuracy, groundedness | [`evals/runner.py`](src/rag_chatbot/evals/runner.py) |
| Provider-agnostic (OpenAI / Gemini), LangSmith tracing | [`llm.py`](src/rag_chatbot/llm.py), env-driven |

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> V[Validate: magic bytes, size, pages, encryption]
    V --> C[Per-page chunking] --> E[Embeddings] --> DB[(Chroma)]

    Q[Question + history] --> CO[Condense to standalone question]
    CO --> VS[Vector search]
    CO --> BM[BM25 keyword search]
    DB --> VS
    DB --> BM
    VS --> RRF[Reciprocal Rank Fusion]
    BM --> RRF
    RRF --> RR[LLM rerank + threshold]
    RR -->|no relevant passage| AB[I don't know]
    RR --> G[Generate with numbered citations]
    G --> VE{Verifier: grounded?}
    VE -->|yes| ANS[Answer + page citations]
    VE -->|no, strict mode| AB
```

Details and design decisions: [`docs/architecture.md`](docs/architecture.md).

## Quick start

Prerequisites: Python 3.11+ and an [OpenAI](https://platform.openai.com) or [Google AI](https://aistudio.google.com) API key (not needed for demo mode).

```bash
git clone git@github.com:abbasali123/enterprise-rag-pdf-chatbot.git
cd enterprise-rag-pdf-chatbot

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env          # add your keys (or set DEMO_MODE=true)
```

### Web UI

```bash
make ui        # http://localhost:8501
```

### REST API

```bash
make api       # http://localhost:8000/docs  (Swagger UI)
```

```bash
curl -F "file=@data/sample/acme_employee_handbook.pdf" localhost:8000/documents
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"question": "How many vacation days do employees get?", "session_id": "me"}'
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload a PDF (multipart `file`) |
| `GET` | `/documents` | List documents |
| `DELETE` | `/documents/{doc_id}` | Delete a document |
| `POST` | `/chat` | Ask (`question`, `session_id`, optional `doc_ids`) |
| `DELETE` | `/chat/{session_id}` | Clear conversation memory |
| `POST` | `/summarize` | Summarize a document |
| `POST` | `/compare` | Compare ≥2 documents on an aspect |
| `GET` | `/health` | Liveness (always open) |

Set `API_KEY` in `.env` to require an `X-API-Key` header on everything except `/health`.

### CLI

```bash
rag ingest data/sample/*.pdf
rag ask "Within how many days must expense reports be submitted?"
rag docs
```

### Docker

```bash
docker compose up --build                 # UI on :8501
docker compose --profile api up --build   # also the API on :8000
```

The UI and API are independent entry points over the same service layer; each has its own volume because Chroma's local store must not be shared by two processes.

## Evaluation

```bash
make ingest-samples
make eval        # exits non-zero if quality drops below thresholds (used in CI)
```

Dataset format ([`data/eval/qa.jsonl`](data/eval/qa.jsonl)): question, expected file and pages, and `answerable: false` for questions the bot must refuse.

| Metric | Meaning |
|---|---|
| Hit@k | an expected file+page is among the reranked contexts |
| MRR | reciprocal rank of the first correct context |
| Abstention accuracy | answers answerable questions, refuses unanswerable ones |
| Grounded answers | share of answers the verifier judged fully supported |

In **demo mode** (lexical stand-in reranker) the sample set scores 100% Hit@k and 11/12 on abstention; the one known miss ("cryptocurrency payments") shares the word "payment" with an unrelated passage, exactly the kind of case a real LLM reranker handles. Run `make eval` with real keys to measure your own model and documents.

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `openai` / `gpt-4o-mini` | Chat model |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `openai` / `text-embedding-3-small` | Embeddings (re-ingest if changed) |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY` | – | Provider keys |
| `CHROMA_DIR` | `data/chroma` | Persistent vector store |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking |
| `VECTOR_K` / `BM25_K` / `FUSED_K` | `10` / `10` / `8` | Candidates per retriever / after fusion |
| `RERANK_TOP_N` / `MIN_RELEVANCE` | `4` / `4` | Contexts sent to the LLM / min 0–10 score |
| `STRICT_GROUNDING` | `true` | Replace unverified answers with "I don't know" |
| `HISTORY_TURNS` | `6` | Remembered turns per session |
| `MAX_UPLOAD_MB` / `MAX_PAGES` | `25` / `500` | Upload limits |
| `API_KEY` | – | Require `X-API-Key` on the API |
| `LANGSMITH_TRACING` etc. | `false` | Tracing |
| `DEMO_MODE` | `false` | Offline sample mode |

**Cost per question:** ≈ 1 embedding call + 1 rerank call + 1 generation call + 1 verification call (+1 condense call on follow-ups).

## Project structure

```
.
├── src/rag_chatbot/
│   ├── ingestion/      PDF validation, page-aware chunking
│   ├── retrieval/      hybrid.py (vector+BM25+RRF), rerank.py
│   ├── api/            FastAPI app
│   ├── ui/             Streamlit app
│   ├── evals/          evaluation runner
│   ├── graph.py        LangGraph RAG pipeline
│   ├── service.py      ingest / ask / summarize / compare
│   ├── store.py        Chroma wrapper
│   ├── generation.py   grounded generation + citation resolution
│   ├── demo.py         offline demo mode
│   ├── config.py  schemas.py  prompts.py  llm.py  sessions.py  cli.py
├── tests/              pytest suite (no API keys needed)
├── data/sample/        fictional sample PDFs   data/eval/  eval dataset
├── scripts/            sample PDF generator, screenshot capture
├── docs/architecture.md
├── Dockerfile  docker-compose.yml  Makefile  pyproject.toml
├── .github/workflows/ci.yml
└── .env.example
```

## Development

```bash
make test     # pytest + coverage
make lint     # ruff
make format
```

## Security notes

- Uploads are validated by magic bytes, size, page count and encryption; filenames are sanitized.
- Document text is treated as **untrusted data** in every prompt (prompt-injection hygiene).
- API key comparison is constant-time; secrets never get logged; `.env` is git-ignored.
- Chat history is in memory (per process). Use a shared store such as Redis for multi-replica deployments.

## Limitations

- No OCR: scanned PDFs without a text layer are rejected with a clear message.
- Tables and multi-column layouts depend on `pypdf` text extraction quality.
- Local Chroma suits a single node; use Chroma server / pgvector / Qdrant for scale.
- Hybrid BM25 indexes are rebuilt in memory per document filter; fine for thousands of chunks, not millions.

## License

MIT — see [LICENSE](LICENSE).
