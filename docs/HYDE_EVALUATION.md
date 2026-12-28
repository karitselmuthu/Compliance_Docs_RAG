# HyDE Retrieval — Design & Evaluation

HyDE (Hypothetical Document Embeddings) is a **retrieval enhancement**, not a replacement for RAG.
The LLM writes a short policy-style passage for the question, and **that passage's embedding** is used
to search ChromaDB. The passage is then thrown away. It is never returned as a chunk, never sent to
the answer prompt, never cited, and never checked by the guardrails as evidence.

## Proposed retrieval flow

```mermaid
flowchart TD
    Q[User query] --> M{RETRIEVAL_MODE}
    M -- standard --> E1[Embed query]
    M -- hyde --> H[LLM: generate hypothetical<br/>policy passage]
    H -- on failure / empty --> E1
    H --> E2[Embed hypothetical passage]
    E1 --> V[(Existing ChromaDB)]
    E2 --> V
    V --> R[Existing reranker<br/><i>scored against ORIGINAL query</i>]
    R --> G[Existing LLM + guardrails<br/><i>answers ORIGINAL query from REAL chunks</i>]
    G --> A[Grounded answer + citations]
    H -. discarded after embedding .-x G
```

| Component | Change |
|---|---|
| `src/retrieval/hyde.py` | **New**: `generate_hypothetical_document()`, `hyde_search_text()` (falls back to the raw query on LLM error or empty output) |
| `src/retrieval/retriever.py` | **Extended**: `retrieve(..., mode=None)` picks which text gets embedded; everything after that is unchanged |
| `src/utils/config.py` | **Added**: `retrieval_mode: "standard" \| "hyde"` (env `RETRIEVAL_MODE`, default `standard`) |
| Embedding model, ChromaDB, ingestion, chunking, reranker, prompt, guardrails | **Unchanged** |

`ComplianceEngine` needs no changes. It already passes the original `query_text` to `rerank_fn` and
`answer_fn`, so HyDE only affects which chunks are found, not how they are scored, answered or cited.

## Enabling

```bash
RETRIEVAL_MODE=hyde uvicorn src.api.main:app
```

Cost: one extra LLM call per query (about 150 output tokens) before retrieval, which adds latency.

## Guarantees (enforced by tests)

| Guarantee | Test |
|---|---|
| Standard mode embeds the raw query (no behavior change) | `test_hyde.py::test_standard_mode_embeds_raw_query` |
| HyDE mode embeds the hypothetical passage | `test_hyde.py::test_hyde_mode_embeds_hypothetical_passage` |
| Hypothetical passage is never returned as a hit | `test_hyde.py::test_hypothetical_passage_never_returned_as_evidence` |
| Rerank and answer use the original query and only real chunks | `test_hyde.py::test_engine_reranks_and_answers_with_original_query` |
| LLM failure or empty output falls back to standard retrieval | `test_hyde.py::test_falls_back_to_query_*` |
| A factually wrong hypothetical ("five years") steers search but never becomes evidence | `test_retrieval_comparison.py::test_both_modes_return_only_corpus_chunks` |

## Offline comparison (CI)

`tests/test_retrieval_comparison.py` uses a deterministic bag-of-words store and canned hypotheticals
on lay-language questions whose answers use policy vocabulary. Current result:

| Mode | MRR | Recall@1 | Rank of expected doc per case |
|---|---|---|---|
| standard | 0.675 | 0.50 | 1, 2, 1, 5 |
| hyde | **1.000** | **1.00** | 1, 1, 1, 1 |

This checks the **mechanism** (HyDE closes the gap between how users phrase questions and how the
documents are worded). It does **not** measure real-world quality, so that needs the live evaluation below.

## Live evaluation procedure

1. **Build a labeled set**: 30–50 real user questions, each tagged with the `doc_id` (and ideally the
   section) that answers it. Include both lay phrasing and phrasing that matches the documents' terms,
   plus a few questions the corpus cannot answer.
2. **Run both modes** on the populated vector DB with the same `top_k` and threshold, logging the ranked `doc_id`s:
   ```python
   from src.retrieval.retriever import retrieve
   for q, expected in labeled:
       for mode in ("standard", "hyde"):
           ids = [h["metadata"]["doc_id"] for h in retrieve(q, top_k=10, mode=mode)]
   ```
3. **Report** Recall@1/@5, MRR, the number of empty results (all hits below the threshold), and p50/p95 latency for each mode.
4. **End-to-end check**: run `ComplianceEngine.query` in each mode and compare citation validity,
   `hallucination_flags` count and `confidence`. HyDE should not increase hallucination flags. If it
   does, something is leaking the hypothetical into generation.
5. **Unanswerable questions**: HyDE always produces a plausible passage, so it can pull in loosely
   related chunks. Check that these questions still end in "Not found in provided documents."

## Known limits / tuning knobs

- **Similarity threshold**: scores from a passage embedding are distributed differently from scores
  from a short-query embedding. Re-check `SIMILARITY_THRESHOLD` against the live set before turning HyDE on.
- **Specific identifiers** (e.g. "what does SOP-843 say"): the raw query already matches well, and
  HyDE can dilute an exact ID. Watch for this in the per-case results.
- **Not implemented**: averaging several hypotheticals, or merging standard and HyDE hits. Add them only
  if the live evaluation shows single-passage HyDE losing on some categories of question.
