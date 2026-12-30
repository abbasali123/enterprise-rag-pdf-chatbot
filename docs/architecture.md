# Architecture

## Query pipeline (LangGraph)

| Node | What it does |
|---|---|
| `condense` | Rewrites a follow-up ("what about contractors?") into a standalone question using recent history. Skipped on the first turn. |
| `retrieve` | Dense vector search + BM25 over the (optionally filtered) chunks, fused with **Reciprocal Rank Fusion** (`score = Σ 1/(60 + rank)`). |
| `rerank` | LLM scores each candidate 0-10; passages below `MIN_RELEVANCE` are dropped, the best `RERANK_TOP_N` kept. Fails open to fused order if the model errors. |
| `generate` | Answers from numbered excerpts only; `[n]` markers are validated against the excerpt list and hallucinated numbers are stripped. |
| `verify` | A second LLM pass checks every claim against the excerpts. In strict mode an unsupported answer becomes "I don't know". |
| `abstain` | Reached when nothing relevant is retrieved (no generation call is made) or verification fails. |

## Design decisions

- **Why hybrid?** Dense vectors catch paraphrases; BM25 catches exact terms (IDs, policy names, numbers). RRF needs no score calibration between the two.
- **Why per-page chunking?** Citations must carry a trustworthy page number, so chunks never span pages. The trade-off is a small loss of cross-page context.
- **Refusing is a feature.** Abstaining before generation saves cost and removes the main source of hallucination (answering from weak context). Abstention accuracy is part of the eval suite.
- **Deterministic citation handling.** The model only emits `[n]`; code maps numbers to file+page+snippet, so the UI can never show a source the retriever did not return.
- **Content-hash document ids.** Re-uploading the same bytes is a no-op; the same filename with different content is a new document.
- **Dependency injection.** `RagService(settings, llm=..., embeddings=...)` lets tests and the evaluator run the real graph and the real Chroma store with scripted models.
- **Untrusted text.** Retrieved text is labelled untrusted in every prompt; no tools with side effects are exposed to the model.

## Demo mode

`DEMO_MODE=true` swaps the chat model for a deterministic extractive stand-in and the embeddings for hashed bag-of-words vectors. Everything else (validation, chunking, Chroma, BM25, RRF, reranking flow, citations, graph routing, API, UI) is the production code path. The stand-in reranker is lexical (IDF-weighted term overlap), so it is weaker than an LLM reranker; the README documents the one known miss on the sample set.

## Scaling notes

| Concern | Today | Next step |
|---|---|---|
| Vector store | Chroma on local disk | Chroma server / pgvector / Qdrant |
| Sessions | in-memory, bounded | Redis |
| Ingestion | synchronous in the request | background worker + job status endpoint |
| BM25 | rebuilt per (store version, filter) and cached | persistent keyword index (OpenSearch / Postgres FTS) |
| Streaming | none | stream `generate` tokens over SSE |
