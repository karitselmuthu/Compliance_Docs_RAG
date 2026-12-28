# RAG types in this repo

All 16 RAG types live in this repository. Each is opt-in through `.env` (or a request field) and has a ready-to-run
benchmark in `evaluation/hyde/run_eval.py`. "Benchmark: pending" means the code and offline tests are merged, but
the live benchmark hasn't been run yet.

**Running the pending benchmarks** (live API calls):

```bash
.venv/bin/python -m src.retrieval.federated --sync      # once, for federated
.venv/bin/python evaluation/hyde/run_eval.py             # all retrieval strategies (--modes a,b to pick)
.venv/bin/python evaluation/hyde/run_eval.py --conversations   # contextual + memory
.venv/bin/python evaluation/hyde/run_eval.py --freshness       # streaming
.venv/bin/python evaluation/hyde/run_eval.py --multimodal      # multimodal (self-cleaning)
```

| # | RAG type | Status | Where | Enable |
|---|---|---|---|---|
| 1 | Standard | Done, benchmarked | `retriever.retrieve(mode="standard")` | default |
| 4 | Modular | Done | `ComplianceEngine` takes injectable retrieve / rerank / answer / reflection steps | — |
| 12 | Domain-specific | Done | Compliance corpus, prompt rules (`prompt_builder.py`) | — |
| 15 | HyDE | Done, benchmarked | `retrieval/hyde.py` | `RETRIEVAL_MODE=hyde` |
| — | Adaptive router | Done, benchmarked | `retriever.route_and_retrieve()` | `RETRIEVAL_MODE=adaptive` |
| 13 | Hybrid | Done: BM25 rescue (benchmarked) + full fusion (benchmark pending) | `retrieval/bm25.py`, `retrieval/hybrid.py` | rescue always on; fusion `RETRIEVAL_MODE=hybrid` |
| 14 | Self-RAG (self-reflective loop) | Done, benchmark pending | `generation/self_rag.py` | `SELF_RAG=true` |
| 16 | Multi-step | Done, benchmark pending | `retrieval/multi_step.py` | `RETRIEVAL_MODE=multi_step` |
| 11 | Knowledge-enhanced | Done, benchmark pending | `retrieval/knowledge.py`, `knowledge/compliance_glossary.json` | `KNOWLEDGE_EXPANSION=true` |
| 3 | Graph | Done, benchmark pending | `retrieval/graph.py` | `GRAPH_EXPANSION=true` |
| 10 | Contextual retrieval | Done, benchmark pending | `generation/memory.py` (`contextualize`) | pass `session_id` to `/query` |
| 5 | Memory-augmented | Done, benchmark pending | `generation/memory.py` (`SessionMemory`) | pass `session_id` to `/query` |
| 2 | Agentic | Done, benchmark pending | `retrieval/agentic.py` | `RETRIEVAL_MODE=agentic` |
| 7 | Federated | Done, benchmark pending | `retrieval/federated.py`, `knowledge/federation.json` | `RETRIEVAL_MODE=federated` + `role` on `/query` |
| 8 | Streaming | Done, benchmark pending | `ingestion/watcher.py` | `STREAMING_WATCH=true` or `python -m src.ingestion.watcher` |
| 9 | Open-domain QA | Done, benchmark pending | `generation/open_domain.py` | `OPEN_DOMAIN=fallback` or `always` |
| 6 | Multimodal | Done, benchmark pending | `ingestion/multimodal.py`, `data/multimodal/` | `python -m src.ingestion.multimodal <pdf>` |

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

## 16 · Multi-step (query decomposition)

`RETRIEVAL_MODE=multi_step` (`retrieval/multi_step.py`):

1. **Gate:** only questions that look multi-part (`and`, `;`, or more than one `?`) are decomposed. Others are
   retrieved as is, with no extra call.
2. **Decompose:** the fast model splits the question into standalone sub-questions, at most
   `MULTI_STEP_MAX_SUBQUESTIONS` (3). A bad reply falls back to the original question.
3. **Bounded retrieval:** one retrieval per sub-question with `MULTI_STEP_BASE_MODE` (standard, hyde or adaptive;
   never multi_step, so there's no recursion).
4. **Merge:** round-robin across sub-questions, so each one's best chunk survives the top-k cut; duplicates dropped.

Reranking and answering still use the original question. Combine with `SELF_RAG=true` for a further assessed
retry.

**Known gap:** questions that span two policies without a conjunction ("Does a portal outage give us extra time
to acknowledge complaints?") aren't decomposed. Plain retrieval already ranks both policies in the top 3 on the
benchmark.

**Benchmark: pending.** Run `run_eval.py --modes standard,multi_step`. Watch the two-policy questions ("both docs in
top-3") and the extra latency on decomposed questions.

## 11 · Knowledge-enhanced (compliance glossary)

`KNOWLEDGE_EXPANSION=true` (`retrieval/knowledge.py`): `knowledge/compliance_glossary.json` maps everyday terms to
the vocabulary the policies use, e.g. "fraud alerts" → "transaction monitoring alert", "admin rights" → "temporary
privileged access", "leaked" → "suspected exposure of a Restricted document". When a question uses a glossary term
(case-insensitive, whole words), the matched policy terms are appended to the **search text**:
`The fraud alerts queue is down (policy terms: transaction monitoring alert; …)`.

- Search only: both dense search and BM25 see the expanded text; reranking and answering use the original question,
  and the glossary is never cited.
- Applied in the leaf retrieval modes (standard, hyde), so adaptive and multi_step inherit it without double
  expansion.
- Each entry also lists the `doc_ids` it points to, for the graph and agentic types to reuse later.

**Caveat:** this glossary was written from the 10 policies, and it necessarily covers words the benchmark's
everyday-wording questions use. Gains on those questions are partly circular. In real use the glossary should be
curated by policy owners and evaluated on held-out questions.

**Benchmark: pending.** Run `run_eval.py --modes standard,knowledge`. Watch lay questions (top scores, HyDE
escalations avoided under adaptive) and unanswerable questions that now match a glossary term.

## 13 · Hybrid (BM25 + dense)

Two levels:

- **BM25 rescue** (always on for raw-question searches, benchmarked): when nothing clears the similarity threshold,
  the best BM25 match is kept if its dense score clears `LEXICAL_RESCUE_FLOOR`. Dense ordering is kept.
- **Full fusion** (`RETRIEVAL_MODE=hybrid`, `retrieval/hybrid.py`): the candidate pool is the dense top-k plus the
  BM25 top-k. BM25-only candidates get a real dense distance from their stored embeddings
  (`vector_store.hits_for_ids`), so the similarity threshold still applies to every candidate. The pool is ordered
  by weighted reciprocal rank fusion (`HYBRID_DENSE_WEIGHT`, default 0.7; `HYBRID_RRF_K`, default 60).

Local Chroma has no built-in hybrid search (its Search API is Chroma Cloud only), so fusion happens in-process.

**Expectation from the earlier simulation:** on the 10-policy corpus, RRF fusion lowered Recall@1 to 28–29/30 at
every weighting, because one BM25 rank step outweighs small dense-score gaps. Fusion should start paying off on a
larger corpus where BM25 finds exact-term chunks the dense top-k misses.

**Benchmark: pending.** Run `run_eval.py --modes standard,hybrid`.

## 3 · Graph RAG (policy relationship graph)

`GRAPH_EXPANSION=true` (`retrieval/graph.py`). The graph is built from the corpus itself, with no graph database,
and cached until the next ingest or delete:

- **Nodes:** policy documents (`doc_id`).
- **Edges:** *references* (a policy mentions another's ID) and *shared named entities* (a Title Case phrase such as
  "Financial Crime Review", or a data class such as "Restricted"). Entities found in more than half the documents
  (header boilerplate like "Cedar Vale Financial") are dropped.

On the current corpus this yields 4 edges: **BCP-001 ↔ CMP-001** (BCP references CMP's acknowledgement deadline)
and **DAT-001 ↔ SEC-001 ↔ VEN-001** (all three govern "Restricted" material). These are the pairs the benchmark's
two-policy questions need.

**Retrieval:** after normal retrieval, the top policies' neighbours are traversed breadth-first up to `GRAPH_HOPS`
(1). Up to `GRAPH_MAX_NEIGHBORS` (2) of them are added, each as its best chunk, and only if that chunk's real dense
score clears `LEXICAL_RESCUE_FLOOR`. Added hits carry a `graph` field with the reason (e.g.
`"BCP-001 references CMP-001"`). Empty retrievals are never expanded, so unanswerable questions are unaffected.
Applied in leaf modes, so adaptive and multi_step inherit it without double expansion.

**Known gap:** lowercase role names ("duty manager", shared by AML-001 and BCP-001) aren't extracted as entities.

**Benchmark: pending.** Run `run_eval.py --modes standard,graph`. Watch "both docs in top-3" on two-policy
questions, and whether expansion adds chunks to unanswerable questions that already reach the LLM.

## 10 · Contextual retrieval and 5 · Memory-augmented

Both work through sessions: pass `session_id` (`[A-Za-z0-9_-]{1,64}`, validated) to `/query`.

- **Memory** (`SessionMemory`): each session keeps its last `MEMORY_MAX_TURNS` (5) turns: question, standalone form,
  answer, and the chunk ids used. "Not found" turns count too. Sessions are isolated by id, capped at
  `MEMORY_MAX_SESSIONS` (oldest evicted), held in-process (lost on restart, not shared across workers).
- **Contextual retrieval** (`contextualize`): when a session has history and the question looks like a follow-up
  (pronouns such as *it/that/they*, *and…/what about…*, or 4 words or fewer), the fast model rewrites it into a
  standalone question from the last 3 turns. Retrieval **and** answering use the rewritten question, and the
  response returns it as `standalone_query`.
- **Memory-augmented retrieval:** for a follow-up, the previous turn's chunks are re-scored against the standalone
  question and merged after the fresh hits if they clear `LEXICAL_RESCUE_FLOOR` (marked `memory: true`).

The answer model never sees raw conversation history, only the standalone question and real chunks, so citations
still point only at policies.

(The chunking strategy named `context` covers the other meaning of "contextual retrieval": chunks embedded with
document context.)

**Benchmark: pending.** Run `run_eval.py --conversations`: 5 two-turn conversations whose follow-ups only make sense
with the first turn ("And what if there's a legal hold on one?").

## 2 · Agentic (LLM retrieval planner)

`RETRIEVAL_MODE=agentic` (`retrieval/agentic.py`): the fast model (`REFLECTION_MODEL`) plans retrieval with three
function tools, using the Responses API's function calling:

| Tool | Does |
|---|---|
| `search_policies(query, strategy)` | retrieves with `standard`, `hyde` or `hybrid`; results go into the evidence pool |
| `related_policies(doc_id)` | neighbours in the policy graph (#3) |
| `glossary_lookup(term)` | policy vocabulary from the compliance glossary (#11) |

- **Gathers evidence only:** the agent replies `DONE` when finished and never writes the answer. Its evidence (deduplicated,
  best score per chunk, sorted, top-k) goes through the normal rerank → answer → guardrails → citations pipeline.
  Every search goes through `retrieve()`, so each strategy's similarity threshold still applies.
- **Bounded:** at most `AGENT_MAX_STEPS` (4) tool rounds. Unknown strategies fall back to standard, and malformed
  arguments become `{}`.
- **Safe fallback:** if the agent errors or gathers nothing, standard retrieval runs, so agentic mode can't return
  less than standard.
- **Stateless continuation:** compliance text isn't stored at OpenAI (`store=False`), so instead of
  `previous_response_id` each round resends the conversation with the agent's `function_call` items and the
  `function_call_output` results.

**Benchmark: pending.** Run `run_eval.py --modes standard,agentic`. Watch latency (one model round-trip per step)
and whether the agent's evidence keeps unanswerable questions out.

## 7 · Federated (per-department sources, role-based)

`RETRIEVAL_MODE=federated` (`retrieval/federated.py`). `knowledge/federation.json` defines:

- **Sources:** one ChromaDB collection per policy owner (`compliance_docs__<owner>`), 10 in all.
- **Roles:** which sources each role may search. `compliance_officer` sees all (`*`). `fincrime_analyst`,
  `customer_service`, `credit_analyst` and `security_analyst` each see their area. The config is validated: a role
  can't reference an unknown source.

**Populate the sources** from the main collection (copies chunks *with* embeddings, so no re-embedding; ingestion is
unchanged): `python -m src.retrieval.federated --sync`. Re-run after ingesting.

**Retrieval:** pass `role` on `/query` (validated `^[a-z_]{1,64}$`). Only the role's sources are queried, each
independently with one shared query embedding. Results are merged by distance, tagged with `source`, and filtered
by `SIMILARITY_THRESHOLD`.

**Security properties (tested):**
- Default deny: an unknown or missing role searches nothing ("Not found"), with no embedding call.
- Sources outside the role are never queried.
- Federated mode bypasses BM25 rescue, graph expansion and memory-chunk reuse, because those read the whole main
  collection and would leak other departments' chunks.
- The role is passed to every retrieval the engine makes, including Self-RAG's refined search.

**Benchmark: pending.** Run `--sync` once, then `run_eval.py --modes standard,federated`. The benchmark uses
`compliance_officer`, so results should match standard minus the BM25 rescue.

## 8 · Streaming (event-driven re-indexing, fresh-data retrieval)

Streaming the LLM's output alone isn't streaming RAG. This keeps the **index** current as documents change
(`ingestion/watcher.py`, standard library only):

| Event in `data/raw` | Action |
|---|---|
| file added | ingested through the normal `/ingest` pipeline (validation, chunking, dedup) |
| file changed (sha256) | the policy's old chunks are deleted, then the new content is ingested |
| file removed | the policy's chunks are deleted |

- Polls every `STREAMING_INTERVAL_SECONDS` (10). Run it in the API with `STREAMING_WATCH=true` (daemon thread,
  stopped on shutdown) or standalone with `python -m src.ingestion.watcher`.
- **Fresh data everywhere:** every write bumps `corpus_version`, so the BM25 index and the policy graph rebuild on
  next use. In federated mode the department sources are re-synced, and `sync_sources` now also **removes chunks of
  deleted or re-indexed policies**, so no source serves stale text.
- Chunks carry `ingested_at` (UTC) metadata.
- State (`data/processed/watch_state.json`) survives restarts, so unchanged files aren't re-ingested. A file that
  fails to index is logged and retried on the next scan.
- Metadata is read from the `Policy ID:` / `Version:` / `Effective date:` / `Category:` header lines, falling back to
  the `AML-001_v1.0_…` filename.

**Benchmark: pending.** `run_eval.py --freshness` drops a temporary policy (`TST-901`), scans and asks about it
(expects an answer), then removes it, scans and asks again (expects "Not found"). It cleans up after itself.

## 9 · Open-domain QA (web + internal, kept separate)

`OPEN_DOMAIN=fallback|always` (`generation/open_domain.py`) uses the Responses API's built-in `web_search` tool,
with the same `OPENAI_API_KEY`.

- `fallback`: the web is searched only when the policies give "Not found in provided documents."
- `always`: every answer also gets external context.
- **Never mixed in:** the policy answer, its citations and the "Not found" contract are unchanged. The web result is
  returned separately as `external_answer` and `external_sources` (`[{url, title}]`, from `url_citation`
  annotations), and its prompt says it is general information, not company policy. The policy answer model never
  sees web text.
- `OPEN_DOMAIN_ALLOWED_DOMAINS` (comma-separated, e.g. `fca.org.uk,fincen.gov`) becomes the tool's
  `filters.allowed_domains`. `OPEN_DOMAIN_MODEL` defaults to `LLM_MODEL`. Requests use `store=False`. A failed web
  call leaves the internal result alone.
- **Data boundary:** in this mode the question is sent to OpenAI's web search, outside the internal corpus.

**Benchmark: pending.** Run `run_eval.py --modes standard,open_domain`. Expect external answers on the unanswerable
questions (e.g. SAR thresholds, sanctions lists) and **none** on answerable ones.

## 6 · Multimodal (text, tables and images from PDFs)

`ingestion/multimodal.py` indexes three kinds of chunk per PDF, each with `modality` and `page_number` metadata:

| Modality | How |
|---|---|
| `text` | page text from the existing `load_pdf` (pdfplumber) |
| `table` | each table as `Header: value; Header: value` rows, so every cell is embedded with its column name |
| `image` | each image cropped from the page (pdfplumber + pypdfium2) and described by the vision model (`REFLECTION_MODEL` with `input_image`), which lists every label and value shown |

All three are text chunks, with the description standing in for the image, so every retrieval mode, the reranker,
the guardrails and the citations work unchanged. Re-ingesting a PDF replaces its chunks.
Run: `python -m src.ingestion.multimodal data/multimodal/*.pdf`.

**Synthetic corpus** (`evaluation/multimodal/make_corpus.py`, fictional, committed in `data/multimodal/`):
- `FEE-101` Customer Fee Schedule: the fees are in a ruled table. Its cells are also in the PDF text layer, but
  flattened; the table chunk keeps the structure.
- `OPS-102` Complaint Volume Monitoring: quarterly complaint counts exist **only** as pixels in a bar chart, so only
  the image description can answer "which quarter had the most complaints?".

PDFs are generated with a ~70-line standard-library PDF writer (`ingestion/pdf_writer.py`: text, ruled tables, RGB
images), so no new dependency is needed.

**Benchmark: pending.** `run_eval.py --multimodal` indexes both PDFs, asks 3 table and 3 chart questions, then
removes the PDFs so the main benchmark corpus is unchanged.
