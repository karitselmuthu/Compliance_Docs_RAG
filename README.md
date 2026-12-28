# Compliance_Docs_RAG
**Languages:** [![Python 100.0%](https://img.shields.io/badge/Python-100.0%25-3776AB?style=flat-square)](https://github.com/karitselmuthu/Compliance_Docs_RAG/languages)

**Stack:** [![TXT header parser](https://img.shields.io/badge/TXT-Header%20parser-4B5563?style=flat-square)](src/utils/doc_metadata.py) [![pdfplumber](https://img.shields.io/badge/PDF-pdfplumber-2C7FB8?style=flat-square)](https://github.com/jsvine/pdfplumber) [![OpenAI text-embedding-3-small](https://img.shields.io/badge/OpenAI-text--embedding--3--small-412991?style=flat-square)](https://platform.openai.com/docs/guides/embeddings) [![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-F06543?style=flat-square)](https://www.trychroma.com/) [![OpenAI gpt-6.3-astra](https://img.shields.io/badge/OpenAI-gpt--6.3--astra-412991?style=flat-square)](https://platform.openai.com/docs) [![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square)](https://fastapi.tiangolo.com/) [![Uvicorn](https://img.shields.io/badge/Server-Uvicorn-4051B5?style=flat-square)](https://www.uvicorn.org/) [![Langflow](https://img.shields.io/badge/Flows-Langflow-7C3AED?style=flat-square)](docs/LANGFLOW_SETUP.md) [![Pydantic v2](https://img.shields.io/badge/Validation-Pydantic%20v2-E92063?style=flat-square)](https://docs.pydantic.dev/2.0/) [![pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?style=flat-square)](https://docs.pytest.org/)

A Retrieval-Augmented Generation (RAG) system for compliance documentation —
billing policies, operational procedures, regulatory requirements — that
answers natural-language questions with source-cited, hallucination-checked
responses. Built on ChromaDB + OpenAI (embeddings and LLM), with optional
Langflow flows on top of the REST API. Implements **16 RAG types** in one pipeline, each opt-in
(see [RAG Types](#rag-types)).

![Architecture](docs/diagrams/architecture.png)

<sub>Source: [docs/diagrams/architecture.html](docs/diagrams/architecture.html)</sub>

---

## Project Structure

```
Compliance_Docs_RAG/
├── src/
│   ├── ingestion/
│   │   ├── pdf_loader.py          # load_pdf() for PDFs, load_txt() for compliance .txt files
│   │   ├── preprocessor.py        # Clean & normalize text
│   │   ├── chunker.py             # Default header-aware chunker + bridge to the 10 strategies
│   │   ├── chunking_strategies.py # 10 selectable chunking strategies (fixed, semantic, hybrid, ...)
│   │   └── validator.py           # Metadata + content validation before ingestion
│   ├── embedding/
│   │   ├── embedder.py            # OpenAI text-embedding-3-small
│   │   └── vector_store.py        # ChromaDB wrapper
│   ├── retrieval/
│   │   ├── retriever.py           # Cosine search + threshold; standard | hyde | adaptive router
│   │   ├── hyde.py                # HyDE: embed an LLM-written hypothetical passage (search only)
│   │   └── reranker.py            # Keyword-boost reranker
│   ├── generation/
│   │   ├── prompt_builder.py      # Compliance system prompt (cite sources, no hallucination)
│   │   ├── llm_client.py          # OpenAI Responses API (gpt-6.3-astra)
│   │   ├── compliance_engine.py   # Orchestrates retrieve→rerank→generate→guardrails
│   │   └── citation_formatter.py  # Parses/validates [Source: doc_id vX.Y] citations
│   ├── guardrails/
│   │   └── hallucination_check.py # Embedding-similarity check per response sentence
│   ├── api/
│   │   ├── main.py                # FastAPI app entry point
│   │   ├── routes.py              # /api/v1/{ingest,query,health,config}
│   │   └── models.py              # Request/response schemas
│   └── utils/
│       ├── config.py              # Env config (pydantic-settings)
│       ├── logger.py              # Loguru logging
│       └── doc_metadata.py        # DocMetadata/ChunkMetadata + header parsing
├── data/
│   ├── raw/                       # Compliance .txt documents (sample: FEE-407.txt)
│   ├── processed/
│   └── vector_db/                 # Persisted ChromaDB store
├── langflow_flows/                # Exported Langflow flow JSON (see its README)
├── tests/                         # pytest — validator, citation_formatter, compliance_engine, hyde, retrieval comparison
├── docs/
│   ├── ARCHITECTURE.md
│   ├── API_REFERENCE.md
│   ├── USAGE_GUIDE.md
│   ├── HYDE_EVALUATION.md
│   └── LANGFLOW_SETUP.md
├── requirements.txt
├── .env.example
└── README.md
```

---

## Data Flow

### Ingestion (`POST /api/v1/ingest`)

```
.txt file + metadata
    │
    ▼
[validator.py]        ← required fields, category, date format
    │
    ▼
[pdf_loader.load_txt] ← strip header, read body
    │
    ▼
[validator.py]        ← UTF-8, non-empty, size cap
    │
    ▼
[preprocessor.py]     ← normalize noise/dates/currency
    │
    ▼
[chunker.py]          ← header-aware chunks by default, or any of 10
    │                    strategies via chunking_strategy (see /api/v1/strategies)
    │
    ▼
[embedder.py] → [vector_store.py]   ← ChromaDB persisted to data/vector_db/
```

### Query (`POST /api/v1/query`)

```
question
    │
    ▼
[retriever.py]        ← embed → ChromaDB search → threshold filter
    │                    (RETRIEVAL_MODE=hyde: embed a hypothetical passage instead)
    │
    ▼
[reranker.py]          ← keyword-boost rerank, top 5
    │
    ▼
[prompt_builder.py] → [llm_client.py]   ← OpenAI LLM generates a cited answer
    │
    ▼
[hallucination_check.py]  ← flag unsupported sentences
    │
    ▼
[citation_formatter.py]   ← validate citations, score confidence
    │
    ▼
{response, citations[], confidence, hallucination_flags[], sources[]}
```

Full detail: `docs/ARCHITECTURE.md`.

---

## Tech Stack

| Layer        | Tool                                  |
|--------------|----------------------------------------|
| Ingestion    | `.txt` header parser + `pdfplumber` (PDF, optional) |
| Embeddings   | `text-embedding-3-small` (OpenAI)     |
| Vector DB    | `ChromaDB` (local persistence)        |
| LLM          | `gpt-6.3-astra` (OpenAI)              |
| API          | `FastAPI` + `uvicorn`                 |
| Flows        | `Langflow` (optional, see docs/LANGFLOW_SETUP.md) |
| Validation   | `Pydantic v2`                         |
| Testing      | `pytest`                              |

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt    # backend only — no Langflow yet
cp .env.example .env               # fill in OPENAI_API_KEY (LLM + embeddings)
python -m uvicorn src.api.main:app --reload --port 8000

# When you're ready to build Langflow flows (docs/LANGFLOW_SETUP.md):
uv pip install langflow==1.11.2    # not plain pip — see that doc for why
```

Full walkthrough (ingest → query → interpret results → Langflow): `docs/USAGE_GUIDE.md`.

---

## Quick Test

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

curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the late payment fee?"}'

curl http://localhost:8000/api/v1/health
curl http://localhost:8000/api/v1/config
```

Chat UI: `http://localhost:8000/` · Interactive API docs: `http://localhost:8000/docs`

## API Endpoints

| Method | Endpoint            | Description                              |
|--------|----------------------|-------------------------------------------|
| POST   | `/api/v1/ingest`    | Validate, chunk, embed, and store a document (optional `chunking_strategy`) |
| POST   | `/api/v1/query`     | Ask a natural-language question           |
| GET    | `/api/v1/health`    | Health check                              |
| GET    | `/api/v1/config`    | Active configuration (chunk size, models, thresholds, retrieval mode) |
| GET    | `/api/v1/strategies`| The 10 available chunking strategies, with descriptions and defaults |

Full request/response examples: `docs/API_REFERENCE.md`.

---

## RAG Types

All 16 RAG types run in this one pipeline. Each is opt-in via `.env` or a request field, and every answer still
passes the same guardrails (prompt rules, hallucination check, citations).

![RAG types](docs/diagrams/rag-types.png)

<sub>Source: [docs/diagrams/rag-types.html](docs/diagrams/rag-types.html)</sub>

| Layer | # | RAG type | Enable |
|---|---|---|---|
| Conversation | 10 | Contextual retrieval | `session_id` on `/query` |
| | 5 | Memory-augmented | `session_id` on `/query` |
| Routing | — | Adaptive router | `RETRIEVAL_MODE=adaptive` |
| | 2 | Agentic | `RETRIEVAL_MODE=agentic` |
| | 16 | Multi-step | `RETRIEVAL_MODE=multi_step` |
| Retrieval | 1 | Standard | default |
| | 15 | HyDE | `RETRIEVAL_MODE=hyde` |
| | 13 | Hybrid (BM25 rescue + RRF fusion) | rescue always on; `RETRIEVAL_MODE=hybrid` |
| | 11 | Knowledge-enhanced | `KNOWLEDGE_EXPANSION=true` |
| | 3 | Graph | `GRAPH_EXPANSION=true` |
| | 7 | Federated (role-based) | `RETRIEVAL_MODE=federated` + `role` |
| Sources | 12 | Domain-specific | compliance corpus (`data/raw`) |
| | 6 | Multimodal | `python -m src.ingestion.multimodal <pdf>` |
| | 8 | Streaming | `STREAMING_WATCH=true` |
| | 9 | Open-domain QA | `OPEN_DOMAIN=fallback` |
| Answer engine | 14 | Self-RAG | `SELF_RAG=true` |
| | 4 | Modular | injectable `ComplianceEngine` steps |

Modules, settings, design notes and benchmark commands: [docs/RAG_TYPES.md](docs/RAG_TYPES.md). Live benchmarks for
the types added after the adaptive router are pending.

## Retrieval Modes (HyDE)

![HyDE retrieval flow](docs/diagrams/hyde-flow.png)

<sub>Source: [docs/diagrams/hyde-flow.html](docs/diagrams/hyde-flow.html)</sub>

Set `RETRIEVAL_MODE` in `.env` (default `standard`):

| Mode | What gets embedded for search | Extra cost |
|---|---|---|
| `standard` | The user's question | none |
| `hyde` | A short policy-style passage the LLM writes for the question | One LLM call per query (~150 output tokens) |
| `adaptive` | Per query: the question if standard search is confident (top score ≥ `ADAPTIVE_CONFIDENCE`, 0.45) or names a policy ID, otherwise a HyDE passage | HyDE call only for escalated questions |

HyDE helps when users phrase questions in plain language but the policies use formal terms.
The hypothetical passage is used **only to search**. It is never returned, never sent to the
answer prompt, and never cited. Reranking and answering still use the original question and
the real retrieved chunks. If the HyDE call fails or returns nothing, retrieval falls back to `standard`.

```bash
RETRIEVAL_MODE=hyde python -m uvicorn src.api.main:app --reload --port 8000
curl http://localhost:8000/api/v1/config    # → "retrieval_mode": "hyde"
```

### Evaluation results (2026-12-28)

Live runs on the 10-policy synthetic set: 40 labeled questions (29 answerable, 11 the policies can't
answer), full pipeline, `top_k=10`. Standard mode filters at `0.3`. HyDE was run first at `0.3`, then
rerun at its own `HYDE_SIMILARITY_THRESHOLD=0.45`.

| Metric | standard (0.3) | hyde (0.3) | hyde (0.45) | hyde (0.45, `gpt-6-luna`) |
|---|---|---|---|---|
| Recall@1 / MRR (answerable) | 1.00 / 1.000 | 1.00 / 1.000 | 1.00 / 1.000 | 1.00 / 1.000 |
| Unanswerable correctly answered "Not found" | 11/11 | 11/11 | 11/11 | 11/11 |
| …stopped by the similarity threshold | 7/11 | **0/11** | **8/11** | 8/11 |
| Chunks sent to the LLM per answerable question (after top-5 rerank) | 3.6 | 5.0 | 1.7 | 1.5 |
| Citations valid | 131/131 | 134/134 | 124/124 | 147/147 |
| Retrieval latency p50 | 0.39 s | 5.43 s | 5.45 s | **1.94 s** |

The first three HyDE columns wrote passages with the answer model (`gpt-6.3-astra`). The last column uses a separate
HyDE model, `gpt-6-luna` with reasoning effort `none` (`HYDE_MODEL`), on 41 questions. Answers still use `gpt-6.3-astra`.

- **No retrieval gain here.** Standard mode already ranks the right policy first every time. With 10 short,
  distinct documents there is nothing left to improve.
- **At 0.3, HyDE removed the threshold safety net.** Hypothetical passages score higher against every document, so
  all 11 unanswerable questions got past `0.3`. Only the answer prompt's "Not found" rule caught them.
- **0.45 restores it.** The rerun kept 29/29 answerable questions and stopped 8/11 unanswerable ones, one more than
  standard mode at the time (standard now stops 4/11; see the short-question rescue in `docs/HYDE_EVALUATION.md`). The 3 that get through are near misses on adjacent policies, and the prompt still answered "Not found".
- **The margin is thin.** The weakest answerable question scored 0.47, only 0.02 above the cut-off. A larger corpus
  could push real answers below 0.45, and 0.45 was tuned on these same questions.
- **Fabrication is contained.** One hypothetical invented a "seven-year" retention rule. It steered the search,
  but the final answer still came from real chunks only ("Not found").
- **Cost:** one extra LLM call per query. With `gpt-6-luna` that adds about 1.6 s (p50 1.94 s vs 0.33 s standard); with
  the answer model it was about 5 s.

**Recommendation:** keep `RETRIEVAL_MODE=standard` for this corpus. If you turn HyDE on, keep its separate
`HYDE_SIMILARITY_THRESHOLD` (default `0.45`) and re-tune it on held-out questions as the corpus grows.

Rerun: `.venv/bin/python evaluation/hyde/run_eval.py --ingest`. Full results, threshold sweep and design:
`docs/HYDE_EVALUATION.md`.

---

## Compliance Rules Enforced

1. **Cite sources** — `[Source: doc_id vX.Y]` on every claim; validated against the chunks actually retrieved.
2. **No hallucination** — embedding-similarity check flags response sentences unsupported by any retrieved chunk.
3. **Exact terminology / show formulas / flag ambiguity** — enforced via the system prompt (`prompt_builder.py`); not independently code-checked.
4. **Confidence scoring** — HIGH (2+ distinct cited docs), MEDIUM (1), LOW (0 or nothing retrieved).

## Running Tests

```bash
source .venv/bin/activate
python -m pytest tests/ -q
```

Every non-trivial module also has a standalone self-check:
`python -m src.<module.path>` (e.g. `python -m src.ingestion.chunker`).
