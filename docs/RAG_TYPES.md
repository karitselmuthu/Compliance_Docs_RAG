# RAG types in this repo

All 16 RAG types live in this repository. Each is opt-in through `.env` and benchmarked with the common
benchmark (`evaluation/hyde/run_eval.py --modes ...`). "Benchmark: pending" means the code and offline tests are
merged, but the live benchmark hasn't been run yet.

| # | RAG type | Status | Where | Enable |
|---|---|---|---|---|
| 1 | Standard | Done, benchmarked | `retriever.retrieve(mode="standard")` | default |
| 4 | Modular | Done | `ComplianceEngine` takes injectable retrieve / rerank / answer / reflection steps | — |
| 12 | Domain-specific | Done | Compliance corpus, prompt rules (`prompt_builder.py`) | — |
| 15 | HyDE | Done, benchmarked | `retrieval/hyde.py` | `RETRIEVAL_MODE=hyde` |
| — | Adaptive router | Done, benchmarked | `retriever.route_and_retrieve()` | `RETRIEVAL_MODE=adaptive` |
| 13 | Hybrid | Partial: BM25 rescue | `retrieval/bm25.py` | always on for raw-question searches |
| 14 | Self-RAG (self-reflective loop) | Done, benchmark pending | `generation/self_rag.py` | `SELF_RAG=true` |
| 16 | Multi-step | Planned | | |
| 11 | Knowledge-enhanced | Planned | | |
| 3 | Graph | Planned | | |
| 10 | Contextual retrieval | Planned | | |
| 5 | Memory-augmented | Planned | | |
| 2 | Agentic | Planned | | |
| 7 | Federated | Planned | | |
| 8 | Streaming | Planned | | |
| 9 | Open-domain QA | Planned | | |
| 6 | Multimodal | Planned | | |

## 14 · Self-RAG (self-reflective loop)

Not full Self-RAG, which trains a model to emit reflection tokens. This is the prompted equivalent, run by
`ComplianceEngine` when `SELF_RAG=true`:

1. **Evidence assessment:** a fast judge (`REFLECTION_MODEL`, default `gpt-6-luna`, effort `none`) decides whether
   the retrieved chunks are enough to answer. No chunks counts as insufficient without a call.
2. **Query refinement, once:** if insufficient, the question is rewritten around what is missing and retrieved again.
   New chunks are merged and the evidence is reassessed. If it is still insufficient, the engine returns
   "Not found in provided documents." without calling the answer model.
3. **Answer verification:** the judge lists unsupported claims. If there are any, the answer is regenerated once with
   that feedback. Claims still unsupported after that are added to `hallucination_flags`.

Every step is recorded in `reflection` on the result and the `/query` response, e.g.
`["assess: insufficient", "refine: ...", "reassess: sufficient", "verify: 0 unsupported"]`.
The embedding-based hallucination check and the citation formatter still run as before. If the judge's JSON can't
be parsed, the loop fails open (evidence sufficient, claims supported), so the normal pipeline decides.

**Cost:** 2 fast-model calls on the common path (assess and verify), up to 4 plus one extra retrieval and one extra
answer call in the worst case.

**Benchmark: pending.** Run `evaluation/hyde/run_eval.py --modes standard,self_rag`. Watch whether the judge wrongly
rejects answerable questions ("answered" below 35/35) and the end-to-end latency it adds.
