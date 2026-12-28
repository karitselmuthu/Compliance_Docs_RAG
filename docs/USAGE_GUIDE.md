# Usage Guide

## 1. Installation & Setup

```bash
cd ~/Documents/Learning/Projects/Compliance_Docs_RAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This gets you the FastAPI backend, fully working, without Langflow. Langflow
is deliberately not in `requirements.txt` — see the comment above the
`requests` line in that file for why — install it separately, only when
you're ready to build flows:

```bash
uv pip install langflow==1.11.2   # not plain pip — see docs/LANGFLOW_SETUP.md
```

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

## 2. Configure Embeddings

Only OpenAI is implemented (`src/embedding/embedder.py` calls
`OpenAI().embeddings.create`). Set:

```env
OPENAI_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536
```

An Ollama-backed embedder (e.g. `mxbai-embed-large`) isn't built — the
original handoff mentioned it as an option, but there's no local-embedding
code path in this repo. Add one only if you need to run without an OpenAI
key: it would mean swapping `embed_texts`/`embed_query` in `embedder.py` for
calls to Ollama's `/api/embeddings` endpoint; nothing else in the pipeline
depends on OpenAI specifically (chunks/vectors are opaque `list[float]`).

## 3. Configure the LLM

Answers (and HyDE passages) are generated via the OpenAI Responses API
(`src/generation/llm_client.py`), using the same `OPENAI_API_KEY` as embeddings:

```env
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-6.3-astra
LLM_MAX_TOKENS=4096        # counts reasoning tokens too
# LLM_TEMPERATURE=0.0      # leave unset for the model default; some models reject other values
```

Same caveat as embeddings — Ollama support isn't built. Swap `_call_llm` in
`llm_client.py` if you need it.

### Retrieval mode (optional HyDE)

```env
RETRIEVAL_MODE=standard    # or: hyde, adaptive (HyDE only when standard isn't confident)
```

`hyde` asks the LLM for a short hypothetical policy passage and searches with
that passage's embedding instead of the question's. It helps with plain-language
questions (e.g. "how long do I have to pay before a penalty?") against formally
worded policies. The passage is search-only: answers and citations still come
from the real retrieved chunks. It costs one extra LLM call per query, and on
LLM failure it falls back to standard retrieval. Confirm the active mode with
`curl http://localhost:8000/api/v1/config`. To compare both modes on your own
questions, see `docs/HYDE_EVALUATION.md`.

## 4. Start the API Server

```bash
python -m uvicorn src.api.main:app --reload --port 8000
```

Check it's up: `curl http://localhost:8000/api/v1/health`

## 5. Ingest Compliance Documents

Documents are plain `.txt` files with a `key: value` header (see
`ARCHITECTURE.md` for the exact format). Drop them in `data/raw/`, then:

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "file_path": "./data/raw/FEE-407.txt",
    "document_id": "FEE-407",
    "category": "BILLING",
    "effective_date": "2026-08-11",
    "version": "1.0"
  }'
```

Repeat for each document (`SOP-843`, `CIR-574`, `REG-768`, ...). Re-running
with the same `document_id` + `version` is a safe no-op (`"skipped": true`).

## 6. Query Examples

```bash
# Billing
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the late payment fee?"}'

# Operations
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the standard operating procedure for a refund request?"}'

# Regulatory
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What regulatory disclosures are required for fee changes?"}'

# Restrict to one document
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the billing period?", "doc_id": "FEE-407"}'
```

## 7. Interpreting Results

- **`response`** — the answer text, with inline `[Source: doc_id vX.Y]` citations.
- **`citations`** — each parsed citation with `valid: true/false`. `false`
  means the LLM cited a document that wasn't actually retrieved — treat the
  surrounding claim with suspicion.
- **`confidence`** — `HIGH` (2+ distinct documents backed the answer),
  `MEDIUM` (1), `LOW` (0, or nothing was found at all).
- **`hallucination_flags`** — sentences from the response that weren't
  semantically close to any retrieved chunk. An empty list doesn't guarantee
  correctness (embedding similarity is a heuristic, not a proof); a non-empty
  list is a strong signal to double-check that sentence against the source
  document yourself.
- If `response` is exactly `"Not found in provided documents."`, nothing
  cleared the similarity threshold (0.3) — either the document isn't
  ingested, or the query doesn't match its content well enough.

## 8. Langflow Flows

See `docs/LANGFLOW_SETUP.md` for building the five Langflow flows on top of
this API.
