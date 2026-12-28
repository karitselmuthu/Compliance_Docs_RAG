"""Common retrieval benchmark against the real vector DB (docs/HYDE_EVALUATION.md).

Usage:  .venv/bin/python evaluation/hyde/run_eval.py [--ingest] [--modes standard,hyde,adaptive] [--conversations] [--freshness] [--multimodal]

Every mode answers the same labeled questions through the full pipeline (rerank, LLM, guardrails).
For adaptive mode the route the router chose is recorded per question.

--ingest indexes data/raw/*.txt through the real /ingest route first (already-ingested
versions are skipped). Makes ~3 OpenAI calls per question per mode; needs OPENAI_API_KEY.
Prints a summary and writes full results, including every HyDE passage, to
data/processed/hyde_eval_results.json.
"""
import asyncio
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)  # settings read .env and data paths relative to the project root
sys.path.insert(0, str(ROOT))
from labeled_set import LABELED  # noqa: E402

from src.api.models import IngestRequest  # noqa: E402
from src.api.routes import ingest_document  # noqa: E402
from src.embedding.vector_store import _get_collection  # noqa: E402
from src.generation.compliance_engine import ComplianceEngine  # noqa: E402
from src.retrieval import retriever  # noqa: E402
from src.retrieval.hyde import hyde_search_text  # noqa: E402

MODES = ["standard", "hyde", "adaptive", "self_rag", "multi_step", "knowledge", "hybrid", "graph", "agentic", "federated", "open_domain"]  # overridden by --modes
OUT = ROOT / "data/processed/hyde_eval_results.json"
CATEGORY = {"AML": "REGULATORY", "KYC": "REGULATORY", "REC": "REGULATORY", "CMP": "PROCEDURE", "CRD": "PROCEDURE"}


def ingest():
    for f in sorted(Path("data/raw").glob("*.txt")):
        doc_id = f.name.split("_")[0]
        req = IngestRequest(
            file_path=str(f), document_id=doc_id, category=CATEGORY.get(doc_id[:3], "OPERATIONS"),
            effective_date="2026-04-01", version="1.0",
        )
        r = asyncio.run(ingest_document(req))
        print(f"  {doc_id}: chunks={r.chunks_created} skipped={r.skipped}")
    print(f"  collection now has {_get_collection().count()} vectors")


passages = {}


def _recording_hyde(q):
    passages[q] = hyde_search_text(q)
    return passages[q]


retriever.hyde_search_text = _recording_hyde


def run_case(case, mode):
    q, expected, cat = case
    t0 = time.perf_counter()
    if mode == "adaptive":
        hits, route = retriever.route_and_retrieve(q, top_k=10)
    elif mode == "knowledge":  # standard retrieval on the glossary-expanded question; answers use the original
        from src.retrieval.knowledge import expand_query
        hits, route = retriever.retrieve(expand_query(q), top_k=10, mode="standard"), mode
    elif mode == "federated":  # all sources via the wildcard role; needs `python -m src.retrieval.federated --sync`
        hits, route = retriever.retrieve(q, top_k=10, mode="federated", role="compliance_officer"), mode
    elif mode == "graph":  # standard retrieval, then graph neighbours (explicit call: no global setting flip)
        from src.retrieval.graph import expand_with_graph
        hits, route = expand_with_graph(retriever.retrieve(q, top_k=10, mode="standard"), q), mode
    elif mode == "open_domain":  # standard retrieval; web search only when the policies give "Not found"
        hits, route = retriever.retrieve(q, top_k=10, mode="standard"), mode
    elif mode == "self_rag":  # standard retrieval + the self-reflective loop in the engine
        hits, route = retriever.retrieve(q, top_k=10, mode="standard"), mode
    else:
        hits, route = retriever.retrieve(q, top_k=10, mode=mode), mode
    latency = time.perf_counter() - t0
    docs = list(dict.fromkeys(h["metadata"]["doc_id"] for h in hits))
    ranks = [docs.index(d) + 1 for d in expected if d in docs]

    if mode == "self_rag":
        # first retrieval is the cached standard hits; a refined query retrieves for real
        def retrieve_fn(query, top_k=None, doc_id=None):
            return hits if query == q else retriever.retrieve(query, top_k=top_k, doc_id=doc_id, mode="standard")
        engine = ComplianceEngine(retrieve_fn=retrieve_fn, self_rag=True)
    else:
        engine = ComplianceEngine(retrieve_fn=lambda *a, **k: hits, self_rag=False,  # real rerank/LLM/guardrails
                                  open_domain="fallback" if mode == "open_domain" else "off")
    t1 = time.perf_counter()
    res = engine.query(q)
    e2e = latency + time.perf_counter() - t1
    return {
        "q": q, "cat": cat, "mode": mode, "route": route, "expected": expected, "docs": docs,
        "top_score": hits[0]["score"] if hits else None, "first_rank": min(ranks) if ranks else None,
        "all_in_top3": bool(expected) and all(d in docs[:3] for d in expected),
        "latency": latency, "e2e": e2e, "reflection": res.reflection,
        "external": bool(res.external_answer), "external_sources": len(res.external_sources),
        "response": res.response, "confidence": res.confidence,
        "halluc_flags": len(res.hallucination_flags),
        "citations": len(res.citations), "valid_citations": sum(c["valid"] for c in res.citations),
        "abstained": "not found in provided documents" in res.response.lower(),
    }


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def summarize(rows):
    for mode in MODES:
        r = [x for x in rows if x["mode"] == mode]
        ans = [x for x in r if x["expected"]]
        una = [x for x in r if not x["expected"]]
        print(f"\n=== {mode} ===")
        for label, sub in [("all answerable", ans)] + [(c, [x for x in ans if x["cat"] == c]) for c in ("policy", "lay", "multi", "short")]:
            n = len(sub)
            if not n:
                continue
            r1 = sum(x["first_rank"] == 1 for x in sub) / n
            r3 = sum(x["first_rank"] is not None and x["first_rank"] <= 3 for x in sub) / n
            mrr = sum(1 / x["first_rank"] for x in sub if x["first_rank"]) / n
            print(f"  {label:15s} n={n:2d}  R@1={r1:.2f}  R@3={r3:.2f}  MRR={mrr:.3f}")
        multi = [x for x in ans if x["cat"] == "multi"]
        print(f"  multi: both docs in top-3 = {sum(x['all_in_top3'] for x in multi)}/{len(multi)}")
        print(f"  empty retrievals (answerable) = {sum(not x['docs'] for x in ans)}/{len(ans)}")
        print(f"  answered (not abstained), answerable = {sum(not x['abstained'] for x in ans)}/{len(ans)}")
        print(f"  abstained correctly, unanswerable = {sum(x['abstained'] for x in una)}/{len(una)}")
        print(f"  unanswerable stopped before the LLM = {sum(not x['docs'] for x in una)}/{len(una)}")
        print(f"  chunks sent to the LLM per answerable (top-5 rerank) = {sum(min(len(x['docs']), 5) for x in ans) / len(ans):.1f}")
        if mode == "adaptive":
            from collections import Counter
            routes = Counter(x["route"] for x in r)
            print("  routes: " + ", ".join(f"{k}={v}" for k, v in sorted(routes.items())))
        print(f"  mean top score: answerable={statistics.mean(x['top_score'] or 0 for x in ans):.3f}"
              f"  unanswerable={statistics.mean(x['top_score'] or 0 for x in una):.3f}")
        print(f"  hallucination flags total = {sum(x['halluc_flags'] for x in r)}  "
              f"citations valid = {sum(x['valid_citations'] for x in r)}/{sum(x['citations'] for x in r)}")
        print(f"  confidence: " + ", ".join(f"{c}={sum(x['confidence'] == c for x in r)}" for c in ("HIGH", "MEDIUM", "LOW")))
        lat = [x["latency"] for x in r]
        print(f"  retrieval latency p50={pct(lat, .5):.2f}s p95={pct(lat, .95):.2f}s")
        e2e = [x["e2e"] for x in r]
        print(f"  end-to-end latency p50={pct(e2e, .5):.2f}s p95={pct(e2e, .95):.2f}s")
        if mode == "open_domain":
            print(f"  web answers: unanswerable {sum(x['external'] for x in una)}/{len(una)} "
                  f"(with sources {sum(x['external_sources'] > 0 for x in una)}), "
                  f"answerable that went to the web {sum(x['external'] for x in ans)}/{len(ans)}")
        if mode == "self_rag":
            steps = [s for x in r for s in x["reflection"]]
            print(f"  self-RAG: refined {sum(s.startswith('refine:') for s in steps)}, "
                  f"judge gave up {sum(s == 'reassess: insufficient' for s in steps)}, "
                  f"regenerated {sum(s.startswith('regenerate') for s in steps)}")


def run_conversations():
    """Contextual retrieval + memory: does the follow-up, asked in a session, cite the right policy?"""
    from labeled_set import CONVERSATIONS

    engine = ComplianceEngine()
    ok = 0
    print("\n=== conversations (session memory + contextual rewrite) ===")
    for i, (first, follow_up, expected) in enumerate(CONVERSATIONS):
        sid = f"bench-{i}"
        engine.query(first, session_id=sid)
        r = engine.query(follow_up, session_id=sid)
        hit = bool(set(expected) & set(r.sources)) and "not found in provided documents" not in r.response.lower()
        ok += hit
        print(f"  [{'ok' if hit else 'XX'}] {follow_up}\n       rewritten: {r.standalone_query}  sources: {r.sources}")
    print(f"  follow-ups answered from the right policy: {ok}/{len(CONVERSATIONS)}")


def run_freshness():
    """Streaming RAG: a policy dropped into data/raw is answerable after one scan, and gone after removal."""
    from src.ingestion.watcher import FolderWatcher

    path = ROOT / "data/raw/TST-901_v1.0_parking_permits.txt"
    path.write_text("TST-901 - Staff Parking Permits\n\nPolicy ID: TST-901\nVersion: 1.0\nEffective date: 2026-12-01\n\n"
                    "1. Requirements\n\nStaff parking permits are issued by Facilities and expire after twelve months.\n")
    q = "How long is a staff parking permit valid?"
    w = FolderWatcher()
    try:
        print("\n=== freshness (streaming re-index) ===")
        print(f"  scan after add: {w.scan()}")
        r = ComplianceEngine().query(q)
        print(f"  answered after add: {'TST-901' in r.sources}  ({r.response[:80]!r})")
    finally:
        path.unlink(missing_ok=True)
        print(f"  scan after remove: {w.scan()}")
    r = ComplianceEngine().query(q)
    print(f"  'Not found' after remove: {'not found in provided documents' in r.response.lower()}")


def run_multimodal():
    """Index the synthetic multimodal PDFs, ask table/chart questions, then remove them again."""
    from labeled_set import MULTIMODAL

    from src.embedding.vector_store import delete_document
    from src.ingestion.multimodal import ingest_pdf

    pdfs = sorted((ROOT / "data/multimodal").glob("*.pdf"))
    print("\n=== multimodal (text + table + image chunks) ===")
    try:
        for pdf in pdfs:
            print(f"  indexed {pdf.name}: {[c.metadata['modality'] for c in ingest_pdf(pdf)]}")
        engine, ok = ComplianceEngine(), 0
        for q, doc, must, modality in MULTIMODAL:
            r = engine.query(q)
            hit = doc in r.sources and must.lower() in r.response.lower()
            ok += hit
            print(f"  [{'ok' if hit else 'XX'}] ({modality}) {q}  ->  {r.response[:90]!r}")
        print(f"  answered from the right table/figure: {ok}/{len(MULTIMODAL)}")
    finally:
        for doc in {d for _, d, _, _ in MULTIMODAL}:
            delete_document(doc)  # keep the benchmark corpus unchanged


if __name__ == "__main__":
    if "--multimodal" in sys.argv:
        run_multimodal()
        sys.exit(0)
    if "--freshness" in sys.argv:
        run_freshness()
        sys.exit(0)
    if "--conversations" in sys.argv:
        run_conversations()
        sys.exit(0)
    if "--modes" in sys.argv:
        MODES[:] = sys.argv[sys.argv.index("--modes") + 1].split(",")
    if "--ingest" in sys.argv:
        print("Ingesting:")
        ingest()
    jobs = [(c, m) for c in LABELED for m in MODES]
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(lambda j: run_case(*j), jobs))
    OUT.write_text(json.dumps({"rows": rows, "hyde_passages": passages}, indent=2))
    summarize(rows)
    print(f"\nfull results: {OUT}")
