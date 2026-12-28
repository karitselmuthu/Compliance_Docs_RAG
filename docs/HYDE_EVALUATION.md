# HyDE Retrieval — Design & Evaluation

HyDE (Hypothetical Document Embeddings) is a **retrieval enhancement**, not a replacement for RAG.
The LLM writes a short policy-style passage for the question, and **that passage's embedding** is used
to search ChromaDB. The passage is then thrown away. It is never returned as a chunk, never sent to
the answer prompt, never cited, and never checked by the guardrails as evidence.

## Proposed retrieval flow

![HyDE retrieval flow](diagrams/hyde-flow.png)

<sub>Source: [diagrams/hyde-flow.html](diagrams/hyde-flow.html)</sub>

<details><summary>Mermaid version</summary>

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

</details>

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

Cost: one extra LLM call per query (about 150 output tokens) before retrieval. It uses its own model
(`HYDE_MODEL`, default `gpt-6-luna` with reasoning effort `none`), which adds about 1.6 s at p50.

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

## Live results (2026-12-28)

**Setup:** the 10 policies in the Cedar Vale synthetic policy set (about 100 words each, 1 chunk each, 10 vectors),
`text-embedding-3-small`, `gpt-6.3-astra`, `top_k=10`, `similarity_threshold=0.3`. 40 labeled questions:
13 in policy terminology, 10 in everyday wording, 6 needing two policies, 11 the policies can't answer. Every answer
ran through the real reranker, LLM, hallucination check and citation formatter.

| Metric | standard | hyde |
|---|---|---|
| Recall@1 / Recall@3 / MRR, answerable (n=29) | 1.00 / 1.00 / 1.000 | 1.00 / 1.00 / 1.000 |
| Two-policy questions with both docs in top 3 | 6/6 | 6/6 |
| Unanswerable correctly answered "Not found" | 11/11 | 11/11 |
| …of which stopped by the similarity threshold (no LLM call) | 7/11 | **0/11** |
| Mean top score: answerable / unanswerable | 0.508 / 0.165 | 0.615 / **0.410** |
| Chunks above threshold per answerable question | 4.3 | 7.7 |
| Chunks sent to the LLM per answerable question (after top-5 rerank) | 3.6 | 5.0 |
| Hallucination flags (all 40) | 25 | 22 |
| Citations valid | 131/131 | 134/134 |
| Confidence HIGH / MEDIUM / LOW | 7 / 21 / 12 | 7 / 21 / 12 |
| Retrieval latency p50 / p95 | 0.39 s / 0.54 s | **5.43 s / 7.38 s** |

**Findings**

1. **No retrieval gain on this corpus.** Both modes rank the right policy first for every answerable question, including
   the everyday-wording ones. With 10 short, topically distinct documents, standard retrieval leaves no room to improve.
   This is a limit of the corpus, not evidence against HyDE in general.
2. **HyDE removes the similarity threshold as a safety net.** A hypothetical passage always sounds like a policy, so it
   scores higher against *every* document. That includes the unanswerable questions, whose mean top score rose from
   0.165 to 0.410. In standard mode, 7 of the 11 unanswerable questions stopped at the 0.3 threshold before reaching
   the LLM. In HyDE mode all 11 got past it, and only the "Not found" instruction in the answer prompt held. That one
   layer held 11/11 here, but it is the only layer left.
3. **Hypotheticals do fabricate, and the design contains it.** For "How long must loan records be retained?", the
   hypothetical passage invented "a minimum of seven (7) years". It steered the search, the final answer was still
   "Not found in provided documents.", and REC-001 explicitly excludes loan records. This is the case the
   "embed, never cite" design exists for.
4. **Cost:** one extra LLM call per query, about 5 s added to retrieval latency (roughly 14× slower), and about
   1.4× more chunks in the answer prompt (5.0 vs 3.6; 7.7 vs 4.3 clear the threshold before the top-5 rerank cap).
5. Hallucination flag counts (25 vs 22) and confidence levels are effectively the same. Both modes abstained on one
   answerable question ("The fraud alerts queue is down. Who do I tell?") even though AML-001 ranked first, so that
   is a generation issue, not a retrieval one.
   **Fixed (2026-12-28):** the word "fraud" was the trigger. AML-001 covers transaction-monitoring alerts and never
   says "fraud", and the prompt only allowed a full answer or "Not found". Prompt rule 7 (`prompt_builder.py`) now has
   the model answer when the question uses a different name for a covered subject and state the mapping ("Note: The
   documents don't use the term …"). It still returns "Not found" for uncovered or explicitly excluded subjects, and for
   specific facts that aren't stated. Rerun with an added "fraud" regression question (41 total): answerable 30/30 in
   both modes (was 28/29), unanswerable "Not found" still 11/11, recall unchanged. Hallucination flags 31 / 24
   (standard / hyde), up from 25 / 22. The changes are mixed in both directions and look like sampling noise, but the
   mapping note can pick up a flag of its own because the detector can't find it in the source text.

**Threshold re-tuning.** The same results, scored at different thresholds:

| Threshold | standard: answerable kept / unanswerable stopped | hyde: answerable kept / unanswerable stopped |
|---|---|---|
| 0.30 (current) | 29/29 · 7/11 | 29/29 · 0/11 |
| 0.40 | 27/29 · 8/11 | 29/29 · 6/11 |
| 0.45 | 19/29 · 8/11 | 29/29 · 8/11 |
| 0.50 | 18/29 · 10/11 | 27/29 · 8/11 |

In HyDE mode, a threshold of about 0.45 restores the safety net (8/11 stopped) without losing any answerable
question. This was tuned on the same 40 questions it is scored on, so check it on held-out questions before relying on it.

**Recommendation:** keep `RETRIEVAL_MODE=standard` for this corpus. Re-run this evaluation when the corpus grows
(more documents, overlapping topics, longer multi-chunk policies), which is where HyDE typically helps. If HyDE is
enabled, it needs its own higher threshold (about 0.45 here). It must not share the standard-mode 0.3.

**Applied:** hyde mode now filters with `HYDE_SIMILARITY_THRESHOLD` (default **0.45**). Standard mode keeps
`SIMILARITY_THRESHOLD` (0.3), and so does HyDE when it falls back to the raw query after a generation failure,
because that search is standard retrieval.

### Rerun with `HYDE_SIMILARITY_THRESHOLD=0.45` (2026-12-28)

Same corpus, questions and models. Standard mode is unchanged at 0.3.

| Metric | standard (0.3) | hyde (0.3, first run) | hyde (0.45) |
|---|---|---|---|
| Recall@1 / MRR, answerable (n=29) | 1.00 / 1.000 | 1.00 / 1.000 | 1.00 / 1.000 |
| Two-policy questions with both docs in top 3 | 6/6 | 6/6 | 6/6 |
| Answerable questions with at least one hit | 29/29 | 29/29 | 29/29 |
| Unanswerable correctly answered "Not found" | 11/11 | 11/11 | 11/11 |
| …of which stopped by the threshold (no LLM call) | 7/11 | 0/11 | **8/11** |
| Chunks above threshold per answerable question | 4.3 | 7.7 | **1.7** |
| Chunks sent to the LLM per answerable question (after top-5 rerank) | 3.6 | 5.0 | **1.7** |
| Lowest top score among answerable questions | 0.38 | 0.49 | 0.47 |
| Hallucination flags (all 40) | 25 | 22 | 22 |
| Citations valid | 132/132 | 134/134 | 124/124 |
| Retrieval latency p50 / p95 | 0.38 s / 0.89 s | 5.43 s / 7.38 s | 5.45 s / 7.02 s |

- The live run matches the re-scored prediction: 29/29 answerable questions kept, 8/11 unanswerable stopped at the
  threshold, which is one more than standard mode at the time (standard now stops 4/11, see "Short questions in
  standard mode" below).
- The 3 unanswerable questions that still get through are near misses on adjacent policies. Two are loan and payment
  record retention, which REC-001 explicitly excludes, and one is a SAR filing threshold, near AML-001. The answer
  prompt correctly returned "Not found" for all three.
- HyDE now sends 1.7 chunks to the LLM per question, vs 3.6 in standard mode and 5.0 (the rerank cap) for HyDE at 0.3,
  without losing any two-policy question.
- **The margin is thin.** The weakest answerable question scored 0.47, only 0.02 above the cut-off. A larger or
  noisier corpus could push real answers below 0.45, so re-tune with held-out questions before relying on HyDE.
- Run-to-run differences (citations 124 vs 134, confidence 6/22/12 vs 7/21/12) are LLM sampling noise.
- HyDE still adds about 5 s per query (at the time; about 1.6 s with `gpt-6-luna`, see "HyDE latency" below) and gives
  no ranking gain here, so the recommendation stands:
  **standard mode for this corpus.**

## Live evaluation procedure

To rerun the results above: `.venv/bin/python evaluation/hyde/run_eval.py --ingest`. The labeled questions
are in `evaluation/hyde/labeled_set.py`; extend them as the corpus grows. The script runs the steps below.

1. **Build a labeled set**: 30–50 real user questions, each tagged with the `doc_id` (and ideally the
   section) that answers it. Include both lay phrasing and phrasing that matches the documents' terms,
   plus a few questions the corpus cannot answer.
2. **Run both modes** on the populated vector DB with the same `top_k` and each mode's own threshold, logging the ranked `doc_id`s:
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

## Short questions in standard mode (lexical rescue)

Very short questions embed weakly. "When is the backup register used?" scored 0.298 against BCP-001 and
"Portal down, what now?" scored 0.231. Both ranked the right policy first but fell below the 0.3 threshold, so they
got "Not found" without reaching the LLM. Short answerable and unanswerable questions overlap in score ("Annual
leave?" scores 0.327), so no single threshold separates them.

**Rule (BM25 rescue):** for raw-question searches (standard mode, and HyDE after a generation failure), if nothing
clears the threshold, the best **BM25** keyword match (`src/retrieval/bm25.py`) is still kept when its dense score is
at least `LEXICAL_RESCUE_FLOOR` (default 0.2). BM25 weights rare words over common ones and folds plurals
("employees" matches "employee"). HyDE passages are excluded because they share words with almost everything.
Local Chroma has no sparse or hybrid search (its Search API is Chroma Cloud only), so BM25 runs in-process over a
cached copy of the corpus that rebuilds after every upsert or delete. This replaced an earlier exact-word rule that
required a shared 4+ letter word with the dense top hit.

| Rule (standard mode) | Short answerable reaching the LLM | Labeled-set answerable | Unanswerable stopped before the LLM |
|---|---|---|---|
| Threshold 0.3 only (before) | 2/4 | 30/30 | 7/11 |
| Best match kept if ≥ 0.20 | 4/4 | 30/30 | 1/11 |
| **Best match kept if ≥ 0.20 and shares a word (applied)** | **4/4** | **30/30** | **4/11** |

Full rerun with the rule applied (41 questions): answerable 30/30 and unanswerable "Not found" 11/11 in both modes,
recall unchanged, HyDE unaffected (still 8/11 stopped). The 3 unanswerable questions now rescued to the LLM overlap a
neighbouring policy on a shared word: overdraft limits ("accounts"), the interest rate on the "standard personal
loan", and card fees ("credit"). The answer prompt returned "Not found" for each, so for those questions it is now the
only safeguard.

**BM25 results (41-question rerun plus short probes):**

| Rule (standard mode) | Labeled: answerable reached / R@1 / unanswerable stopped | Short: answerable answered / unanswerable "Not found" / stopped before LLM |
|---|---|---|
| Exact-word rescue (previous) | 30/30 · 30/30 · 4/11 | 4/4 · — · 4/9 |
| BM25 + RRF rank fusion, 0.7/0.3 to 0.9/0.1 (simulated, not adopted) | 30/30 · **29/30** · 3/11 | 5/5 · — · 5/9 |
| **BM25 rescue, dense order kept (applied)** | **30/30 · 30/30 · 3/11** | **5/5 · 9/9 · 5/9** |

Fusing BM25 into the ranking with RRF cost Recall@1 at every weighting tried. With 10 documents, one BM25 rank step
moves the fused score more than the dense scores differ, so keyword rank overrode the better dense ordering on
everyday-wording questions (e.g. "confidential file got leaked" ranked DAT-001 above SEC-001). BM25 is therefore used
only to pick the rescue candidate. The live rerun answered 30/30 and returned "Not found" on 11/11 in both modes, with
recall unchanged. BM25 rescued 4 questions; 3 of them were unanswerable (stopped before the LLM 3/11, was 4/11) and the
LLM returned "Not found" for each. With a larger, overlapping corpus, RRF fusion may become worth re-testing.

## HyDE latency

The extra HyDE call was slow because the answer model (`gpt-6.3-astra`) is slow to write ~120 words: the
reasoning-token count was 0 in every configuration. Timed on 6 real questions:

| HyDE generation | p50 | max |
|---|---|---|
| `gpt-6.3-astra`, default effort, 4096-token cap (before) | 6.03 s | 7.02 s |
| `gpt-6.3-astra`, effort `low`, 400-token cap | 5.73 s | 7.08 s |
| **`gpt-6-luna`, effort `none`, 300-token cap (applied)** | **1.64 s** | 3.58 s |

In the full rerun, HyDE retrieval latency dropped from 5.45 s to **1.94 s** p50 (p95 7.02 s to 2.67 s), with recall,
"Not found" 11/11 and the 8/11 threshold stops unchanged. The luna passages read the same, and still invent details
(e.g. "seven years" for loan records), which stay contained because the passage is only embedded. **The margin got
thinner:** the weakest answerable HyDE score fell from 0.47 to 0.46, only 0.01 above the 0.45 cut-off. Re-tune
`HYDE_SIMILARITY_THRESHOLD` if `HYDE_MODEL` changes, because the passage style moves the scores.

## Adaptive router (`RETRIEVAL_MODE=adaptive`)

`route_and_retrieve()` in `retriever.py` picks a strategy per question:

1. The question names a policy ID (e.g. `AML-001`) → **standard**, since HyDE would dilute the exact identifier.
2. Standard search runs. If its top score is at least `ADAPTIVE_CONFIDENCE` (0.45) → **standard** result.
3. Otherwise → **HyDE**, and HyDE's result is final, including when its stricter threshold leaves it empty.

Common benchmark (50 questions: 35 answerable incl. 5 very short, 15 unanswerable; full pipeline):

| | standard | hyde | adaptive |
|---|---|---|---|
| Answerable: Recall@1 / answered | 1.00 · 35/35 | 1.00 · 35/35 | 0.97 · 34/35 |
| Unanswerable correctly answered "Not found" | 15/15 | 15/15 | 15/15 |
| …stopped before the LLM | 5/15 | **12/15** | 11/15 |
| Chunks sent to the LLM per answerable question | 3.3 | 1.6 | 3.0 |
| Retrieval p50, all / answerable only | **0.32 s** / — | 1.91 s / — | 1.98 s / **0.35 s** |
| Hallucination flags · valid citations | 38 · 187/187 | 38 · 173/173 | 34 · 175/175 |

**Routes:** escalated to HyDE for 0/13 policy-wording questions, 1/6 two-policy, 9/11 everyday-wording, 5/5 short and
12/15 unanswerable. Real questions mostly stay on the fast path (answerable p50 0.35 s, the same as standard), while
adaptive keeps almost all of HyDE's safety: 11/15 unanswerable stopped before the LLM, versus 5/15 for standard.

**The one miss** ("Legal hold rules?") is HyDE variance, not routing. Its passage scored just under 0.45, while pure
HyDE mode cleared it by only 0.0003 with a different passage. A fallback to standard when the dense and BM25 top
chunks agree would have recovered it, but it also sent 4 unanswerable questions to the LLM, so it was rejected.
Follow-up: re-tune `HYDE_SIMILARITY_THRESHOLD` from the score distribution over repeated HyDE runs, not a single run.

**Recommendation:** `adaptive` is the better default once that re-tuning is done: standard speed on real questions,
close to HyDE's filtering on unanswerable ones. Until then `standard` remains the default.

## Known limits / tuning knobs

- **Similarity threshold**: scores from a passage embedding are distributed differently from scores
  from a short-query embedding, hence the separate `HYDE_SIMILARITY_THRESHOLD`. Re-tune both when the
  corpus or embedding model changes. 0.45 was tuned on the same 40 questions it was scored on.
- **Specific identifiers** (e.g. "what does SOP-843 say"): the raw query already matches well, and
  HyDE can dilute an exact ID. Watch for this in the per-case results.
- **Not implemented**: averaging several hypotheticals, or merging standard and HyDE hits. Add them only
  if the live evaluation shows single-passage HyDE losing on some categories of question.
