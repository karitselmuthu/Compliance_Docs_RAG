# API Reference

Base URL: `http://localhost:8000/api/v1`
Interactive docs: `http://localhost:8000/docs`

---

## `POST /ingest`

Validate, chunk, embed, and store a compliance `.txt` document.

**Request**
```json
{
  "file_path": "./data/raw/FEE-407.txt",
  "document_id": "FEE-407",
  "category": "BILLING",
  "effective_date": "2026-08-11",
  "version": "1.0"
}
```

| Field | Type | Notes |
|---|---|---|
| `file_path` | string | path to a `.txt` file on the server's filesystem |
| `document_id` | string | unique document identifier |
| `category` | string | one of `BILLING`, `OPERATIONS`, `REGULATORY`, `PROCEDURE` |
| `effective_date` | string | `YYYY-MM-DD` |
| `version` | string | free-form, e.g. `"1.0"` |
| `chunking_strategy` | string \| null | one of the ids from `GET /strategies` (`fixed`, `recursive`, `semantic`, `document`, `agentic`, `context`, `sliding`, `hierarchical`, `late`, `hybrid`). Omit for the default header-aware chunker. |
| `chunk_size` | int \| null | overrides the strategy's default chunk size (ignored if `chunking_strategy` is omitted) |
| `chunk_overlap` | int \| null | overrides the strategy's default overlap (ignored if `chunking_strategy` is omitted) |

**Response — 200 (ingested)**
```json
{
  "status": "success",
  "document_id": "FEE-407",
  "chunks_created": 6,
  "skipped": false,
  "message": "Document ingested successfully"
}
```

**Response — 200 (already ingested at this version)**
```json
{
  "status": "success",
  "document_id": "FEE-407",
  "chunks_created": 0,
  "skipped": true,
  "message": "Already ingested at this version"
}
```

**Errors**
| Status | Cause |
|---|---|
| 400 | metadata failed validation (missing field / bad category / bad date) or content failed validation (empty / not UTF-8 / over ~8000 tokens) |
| 404 | `file_path` doesn't exist |
| 500 | embedding or ChromaDB write failed |

---

## `POST /query`

Ask a natural-language question over ingested documents.

**Request**
```json
{
  "query": "What is the late payment fee?",
  "doc_id": null,
  "top_k": 10
}
```

| Field | Type | Notes |
|---|---|---|
| `query` | string | required |
| `session_id` | string \| null | accepted, currently unused (no multi-turn memory — see LANGFLOW_SETUP.md Flow 5) |
| `doc_id` | string \| null | restrict search to one document |
| `top_k` | int \| null | overrides `settings.top_k_results` for this call |

**Response — 200**
```json
{
  "response": "The late payment fee is 2% of the outstanding balance [Source: FEE-407 v1.0].",
  "citations": [
    {
      "text": "[Source: FEE-407 v1.0]",
      "doc_id": "FEE-407",
      "version": "1.0",
      "valid": true,
      "chunk_id": "FEE-407_p1_c2"
    }
  ],
  "confidence": "MEDIUM",
  "hallucination_flags": [],
  "sources": ["FEE-407"],
  "query": "What is the late payment fee?"
}
```

- `confidence`: `HIGH` (2+ distinct cited documents), `MEDIUM` (1), `LOW` (0 valid citations, or nothing retrieved).
- `hallucination_flags`: response sentences whose embedding wasn't similar enough to any retrieved chunk. Non-empty doesn't mean the response is rejected — the flag is informational, surfaced to the caller.
- If nothing clears `similarity_threshold`, `response` is exactly `"Not found in provided documents."` with empty `citations`/`sources`.

**Errors**
| Status | Cause |
|---|---|
| 500 | retrieval, LLM call, or guardrail step raised |

---

## `GET /health`

```json
{ "status": "ok", "version": "1.0.0", "chromadb_ok": true, "embedder_ok": true }
```

`chromadb_ok`/`embedder_ok` are currently static `true` placeholders — wire up
real checks (e.g. `collection.count()`, a cheap embed call) before relying on
this for uptime monitoring.

---

## `GET /config`

Returns the live configuration — useful for a Langflow flow to self-configure
instead of hardcoding values.

```json
{
  "chunk_size": 2000,
  "chunk_overlap": 300,
  "embedding_model": "text-embedding-3-small",
  "llm_model": "gpt-6.3-astra",
  "top_k_results": 10,
  "similarity_threshold": 0.3,
  "hyde_similarity_threshold": 0.45,
  "retrieval_mode": "standard",
  "allowed_categories": ["BILLING", "OPERATIONS", "REGULATORY", "PROCEDURE"],
  "allowed_chunking_strategies": ["fixed", "recursive", "semantic", "document", "agentic", "context", "sliding", "hierarchical", "late", "hybrid"]
}
```

---

## `GET /strategies`

Full detail on every chunking strategy `/ingest`'s `chunking_strategy` field
accepts — name, description, and default `chunk_size`/`chunk_overlap`.

```json
{
  "strategies": {
    "hybrid": {
      "name": "Hybrid Chunking",
      "description": "Splits along the document's structure (headings/paragraphs), refines oversized sections by size, then merges undersized adjacent chunks within the same section — so every chunk is as close to the target size as its structure allows.",
      "defaults": {"chunk_size": 1500, "chunk_overlap": 0},
      "needs": null
    },
    "semantic": {
      "name": "Semantic Chunking",
      "description": "Embeds each sentence and starts a new chunk where the meaning shifts (embedding similarity drops). Chunk size acts as an upper cap.",
      "defaults": {"chunk_size": 1500, "chunk_overlap": 0},
      "needs": "embeddings"
    }
    // ... 8 more — see docs/ARCHITECTURE.md "Chunking Strategies" for the full list
  }
}
```

`needs`: `null` (no extra dependency), `"embeddings"` (`semantic`/`late` —
lazily imports `sentence-transformers`, not installed by default), or
`"llm"` (`agentic` — uses `GEMINI_API_KEY` if set, otherwise a keyless
rule-based fallback).

---

## Rate Limits

None implemented. This is a local single-user tool; add a rate limiter (e.g.
`slowapi`) only if you actually expose this beyond localhost.
