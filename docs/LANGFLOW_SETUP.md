# Langflow Setup

Langflow is a visual flow builder — the flows themselves (nodes, wiring,
positions) live in Langflow's own UI and export as JSON, which isn't
something meaningfully hand-written outside that tool. This doc gives you the
exact Python snippets to paste into Langflow's "Python Code" components so
building each flow is copy/paste rather than guesswork. Export each finished
flow to `langflow_flows/` (see that folder's README) once you've built it.

## Prerequisites

```bash
source .venv/bin/activate

# plain `pip install langflow==1.11.2` reliably hits pip's resolver on this
# package — it hard-requires ~20 integration bundles (AWS, Oracle, Exa,
# Firecrawl, IBM watsonx, ...), and pip's dependency solver gives up with
# `error: resolution-too-deep` on a graph that size. `--no-deps` "fixes" the
# error but installs a non-functional shim (`langflow --version` then fails
# with `ModuleNotFoundError: langflow.langflow_launcher`), because those
# bundles aren't optional extras — they're base requirements.
#
# The actual fix: use uv instead of pip for this one package. uv's resolver
# handles graphs this size natively — same venv, same site-packages, just a
# different installer.
uv pip install langflow==1.11.2

# expect uv to bump a handful of already-installed packages to satisfy
# langflow's pins (tenacity, pandas, rich, packaging, protobuf, tokenizers,
# websockets, ...). Re-run `python -m pytest tests/` after, to confirm
# nothing in this repo broke — it didn't, in practice, but the pin bumps are
# real and worth a quick check if you touch requirements.txt again later.

# Terminal 1 — this repo's API
python -m uvicorn src.api.main:app --reload --port 8000

# Terminal 2 — Langflow
langflow run   # → http://localhost:7860
```

Ingest at least one document first (`docs/USAGE_GUIDE.md` §5) so Flow 2/3 have
something to retrieve.

---

## Flow 1 — Ingestion

`File Input` (.txt) + 4 `Text Input` widgets (`document_id`, `category`,
`effective_date`, `version`) → `Python Code` component → `Response Output`.

```python
import requests

def build(file_path, document_id, category, effective_date, version):
    resp = requests.post(
        "http://localhost:8000/api/v1/ingest",
        json={
            "file_path": file_path,
            "document_id": document_id,
            "category": category,
            "effective_date": effective_date,
            "version": version,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()
```

## Flow 2 — Retrieval (sub-flow)

There's no standalone `/retrieve` endpoint — retrieval only happens as part
of `/api/v1/query`. Two ways to build this sub-flow:

- **Simplest**: skip Flow 2 entirely and call `/api/v1/query` directly from
  Flow 3 (the endpoint already does retrieve → rerank → generate → guardrails
  server-side). This is what the code in this repo actually does.
- **If you want retrieval visible as its own Langflow step** (e.g. to inspect
  chunks before generation), add a thin `/api/v1/retrieve` endpoint to
  `routes.py` that calls `retriever.retrieve()` + `reranker.rerank()` and
  returns the chunks — not built here, since nothing in this repo currently
  needs retrieval separated from generation. A few lines in `routes.py` if
  you add it.

## Flow 3 — Generation

`Text Input` (query) → `Python Code` (calls `/api/v1/query`) → `Text Output`.

```python
import requests

def build(query, doc_id=None, top_k=None):
    resp = requests.post(
        "http://localhost:8000/api/v1/query",
        json={"query": query, "doc_id": doc_id, "top_k": top_k},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return (
        f"{data['response']}\n\n"
        f"Confidence: {data['confidence']}\n"
        f"Sources: {', '.join(data['sources']) or 'none'}\n"
        f"Hallucination flags: {data['hallucination_flags'] or 'none'}"
    )
```

The hallucination check, citation formatting, and confidence scoring all
happen server-side in `ComplianceEngine` — Langflow just displays the result.

## Flow 4 — API Wrapper

Already done: `src/api/main.py` + `src/api/routes.py` expose everything
Flow 1/3 need. If you want Langflow-native `HTTP Request` components instead
of `Python Code`, point them at:

```
POST http://localhost:8000/api/v1/ingest
POST http://localhost:8000/api/v1/query
GET  http://localhost:8000/api/v1/health
GET  http://localhost:8000/api/v1/config
```

## Flow 5 — Conversation Memory (optional)

Not implemented in this repo — `QueryRequest.session_id` is accepted but
unused. Skip this flow unless you actually need multi-turn conversations;
adding it means a `/api/v1/query-with-memory` endpoint backed by a SQLite
table of `{session_id, query, response, timestamp}`, with the last N turns
prepended to the prompt. That's a real feature with its own storage and
prompt-budget tradeoffs — build it when a specific multi-turn use case shows
up, not speculatively.

## Testing a Flow

Every flow ultimately calls the same two endpoints, so you can validate the
Python backend independently of Langflow with the curl commands in
`docs/USAGE_GUIDE.md` before debugging inside the Langflow UI.
