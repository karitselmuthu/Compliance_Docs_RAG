# Architecture

## Data Flow

### Ingestion (`POST /api/v1/ingest`)

```
{file_path, document_id, category, effective_date, version}
        │
        ▼
[validator.py]        ← validate_metadata(): required fields, category, date format
        │
        ▼
[pdf_loader.load_txt]  ← strip `key: value` header, read body as a single-page doc
        │
        ▼
[validator.py]        ← validate_content(): UTF-8, non-empty, ~8000 token cap
        │
        ▼
[preprocessor.py]     ← normalize dates/currency, collapse noise
        │
        ▼
[chunker.py]          ← default: split on headers → newlines → words (2000 chars,
        │                300 overlap). Pass `chunking_strategy` in the request to use
        │                one of the 10 strategies in chunking_strategies.py instead
        │                (see "Chunking Strategies" below). Every chunk is tagged
        │                with category, effective_date, version regardless of path.
        ▼
[embedder.py]         ← OpenAI text-embedding-3-small
        │
        ▼
[vector_store.py]     ← ChromaDB upsert (collection: compliance_docs)
```

Re-ingesting the same `document_id` + `version` is a no-op (`skipped: true`) — see the
dedup check in `routes.py::ingest_document`.

### Query (`POST /api/v1/query`)

```
{query, session_id?, doc_id?, top_k?}
        │
        ▼
[retriever.py]          ← embed query → ChromaDB cosine search → filter by
        │                  similarity_threshold (0.3)
        │                  RETRIEVAL_MODE=hyde: embed an LLM-written hypothetical
        │                  passage instead (search only, never evidence) —
        │                  see HYDE_EVALUATION.md
        │                  RETRIEVAL_MODE=adaptive: route per query — policy ID
        │                  or confident standard (top ≥ 0.45) → standard,
        │                  otherwise escalate to HyDE (route_and_retrieve)
        ▼
[reranker.py]           ← keyword-overlap boost, keep top 5
        │
        ▼
[prompt_builder.py]     ← inject chunks as {doc_id, section, version, text};
        │                  system prompt enforces cite/no-hallucinate/exact-terms
        ▼
[llm_client.py]         ← OpenAI Responses API (gpt-6.3-astra)
        │
        ▼
[hallucination_check.py] ← embed each response sentence, cosine-compare to
        │                   context chunks, flag sentences below threshold (0.5)
        ▼
[citation_formatter.py]  ← parse [Source: doc_id vX.Y], validate against chunks
        │                   actually retrieved, derive confidence (HIGH/MEDIUM/LOW)
        ▼
{response, citations[], confidence, hallucination_flags[], sources[]}
```

`compliance_engine.py::ComplianceEngine` is the orchestrator that wires these
five steps together; `routes.py` just calls `ComplianceEngine.query()`.

## Component Interaction

```
routes.py
   ├─ ingest_document()  → validator, pdf_loader, preprocessor, chunker, vector_store
   └─ query_documents()  → ComplianceEngine
                              ├─ retriever.retrieve()       → hyde.hyde_search_text() when RETRIEVAL_MODE=hyde
                              ├─ reranker.rerank()
                              ├─ llm_client.answer_query()  → prompt_builder.build_prompt()
                              ├─ HallucinationDetector.detect_hallucinations()
                              └─ CitationFormatter.format_citations()
```

`ComplianceEngine` takes `retrieve_fn`/`rerank_fn`/`answer_fn` as constructor
parameters (defaulting to the real pipeline functions). This is what lets
`tests/test_compliance_engine.py` and the module's own `demo()` run without a
populated ChromaDB or API keys — no mocking of the module's own dotted path
needed (see the note in `compliance_engine.py` about why that approach breaks
under `python -m`).

## Document Metadata Schema

Compliance `.txt` files start with a header block, blank line, then the body:

```
document_id: FEE-407
title: Late Payment Fee Schedule
category: BILLING
effective_date: 2026-08-11
version: 1.0

## Overview
... document body ...
```

- `DocMetadata` (`src/utils/doc_metadata.py`) — document-level: id, title,
  category, effective_date, version, author, checksum.
- `ChunkMetadata` — chunk-level: chunk_id, document_id, section_name, page_num,
  char_offset. In practice this is stored as a plain dict on each `Chunk`
  (see `chunker.py`), not a separate DB table — ChromaDB metadata is
  schemaless, so the dataclass is a typed reference rather than a stored row.

## Chunking Strategies

`src/ingestion/chunking_strategies.py` is a ported library of ten
independent, agent-callable chunking functions (`fixed`, `recursive`,
`semantic`, `document`, `agentic`, `context`, `sliding`, `hierarchical`,
`late`, `hybrid` — full descriptions via `GET /api/v1/strategies`). Each
returns a generic `ChunkingResult` — `{strategy, chunks: [{index, text,
char_count, token_estimate, metadata, children?}], stats}` — independent of
this project's `PDFDocument`/`Chunk` types.

`chunker.py::chunk_document_with_strategy(doc, strategy, chunk_size?,
chunk_overlap?)` is the bridge: it runs the requested strategy per page,
flattens any parent/child hierarchy (`hierarchical` is the only strategy that
nests), and wraps each leaf in this project's `Chunk` dataclass — same shape
`vector_store.upsert_chunks()` already expects, so nothing downstream of
chunking needed to change. `chunk_document()` (the original header-aware
splitter) is untouched and stays the default when `chunking_strategy` is
omitted from an ingest request — this is an additive opt-in, not a
behavior change.

Two strategies (`semantic`, `late`) lazily import `sentence-transformers`
only when called — not a hard dependency of this project, install it only if
you use one of those two. `agentic` calls Gemini if `GEMINI_API_KEY` is set,
otherwise falls back to a deterministic sentence-grouping heuristic and
always succeeds either way.

## Compliance Rules Enforced

1. **Cite sources** — every claim in the system prompt must carry
   `[Source: doc_id vX.Y]`; `CitationFormatter` validates each citation
   against the chunks that were actually retrieved (fabricated doc IDs are
   marked `valid: false` and drag confidence to LOW).
2. **No hallucination** — `HallucinationDetector` embeds each response
   sentence and compares it against context chunk embeddings; sentences with
   max cosine similarity below `threshold` (default 0.5) are flagged in
   `hallucination_flags` (the response itself isn't rewritten — the caller
   decides how to surface the flag).
3. **Exact terminology / show formulas / flag ambiguity / preserve intent** —
   enforced via the system prompt in `prompt_builder.py`; there's no code-level
   check for these (would require a second LLM pass — not built, see
   USAGE_GUIDE.md for the manual-review workaround).

## Configuration

All of these are in `src/utils/config.py` (env-overridable via `.env`):

| Setting | Default | Purpose |
|---|---|---|
| `chunk_size` / `chunk_overlap` | 2000 / 300 chars | set in `chunker.py`, not env-configurable |
| `embedding_model` | text-embedding-3-small | OpenAI embeddings |
| `llm_model` | gpt-6.3-astra | OpenAI Responses API |
| `top_k_results` | 10 | chunks pulled from ChromaDB before rerank |
| `similarity_threshold` | 0.3 | minimum cosine similarity to keep a hit |
| `hyde_similarity_threshold` | 0.45 | same, in hyde mode (falls back to 0.3 if HyDE generation fails) |
| `lexical_rescue_floor` | 0.2 | raw-question searches: if nothing clears the threshold, keep the best BM25 keyword match when its dense score is at least this |
| `retrieval_mode` | standard | `standard` \| `hyde` \| `adaptive` (per-query router) |
| `adaptive_confidence` | 0.45 | adaptive mode: standard top score needed to skip HyDE |
| `hyde_model` / `hyde_reasoning_effort` / `hyde_max_tokens` | gpt-6-luna / none / 300 | HyDE passage generation only; answers keep `llm_model` |
| `chroma_collection_name` | compliance_docs | ChromaDB collection |

`GET /api/v1/config` returns the live values.

## Deployment Options

Only the local path is implemented:

- **Vector store**: ChromaDB, persisted to `data/vector_db/` (`chromadb.PersistentClient`).
- **Embeddings**: OpenAI API (`OPENAI_API_KEY`).
- **LLM**: OpenAI API (same `OPENAI_API_KEY`).

Swapping ChromaDB for a hosted store (Pinecone, etc.) or the LLM/embedder for
a local model (Ollama) would mean replacing `vector_store.py` / `embedder.py`
/ `llm_client.py` respectively — none of the other modules touch those
libraries directly. Not built here; add if you actually need to run offline
or at a scale ChromaDB's local file store won't handle.
