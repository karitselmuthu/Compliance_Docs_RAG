import pytest
from pydantic import ValidationError

from src.api.models import QueryRequest
from src.generation.compliance_engine import ComplianceEngine
from src.retrieval import federated, retriever

CFG = {
    "sources": {"fincrime": ["AML-001"], "customer": ["CMP-001"], "security": ["SEC-001"]},
    "roles": {"officer": ["*"], "analyst": ["fincrime"], "agent": ["customer", "security"]},
}


def _src_hits(source, distance):
    return [{"id": f"{source}-c0", "text": source, "metadata": {"doc_id": source.upper()}, "distance": distance}]


def test_allowed_sources_wildcard_and_default_deny():
    assert federated.allowed_sources("officer", CFG) == ["fincrime", "customer", "security"]
    assert federated.allowed_sources("analyst", CFG) == ["fincrime"]
    assert federated.allowed_sources("intruder", CFG) == []
    assert federated.allowed_sources(None, CFG) == []


def test_only_allowed_sources_are_queried_and_merged_by_distance():
    queried = []

    def query_fn(source, qe, k, where):
        queried.append(source)
        return _src_hits(source, {"customer": 0.4, "security": 0.2}[source])

    hits = federated.federated_retrieve("q", 10, "agent", query_fn=query_fn, embed_fn=lambda q: [1.0], cfg=CFG)
    assert queried == ["customer", "security"]  # fincrime is never touched
    assert [h["source"] for h in hits] == ["security", "customer"]


def test_denied_role_queries_nothing_and_embeds_nothing():
    boom = lambda *a, **k: 1 / 0
    assert federated.federated_retrieve("q", 10, "intruder", query_fn=boom, embed_fn=boom, cfg=CFG) == []


def test_config_rejects_roles_pointing_at_unknown_sources(tmp_path):
    p = tmp_path / "f.json"
    p.write_text('{"sources": {"a": ["X-001"]}, "roles": {"r": ["a", "ghost"]}}')
    federated.load_config.cache_clear()
    with pytest.raises(ValueError, match="ghost"):
        federated.load_config(str(p))
    federated.load_config.cache_clear()


def test_shipped_config_is_valid_and_covers_every_policy():
    federated.load_config.cache_clear()
    cfg = federated.load_config()
    assert sorted(d for ds in cfg["sources"].values() for d in ds) == sorted(
        ["AML-001", "BCP-001", "CMP-001", "CRD-001", "DAT-001", "IAM-001", "KYC-002", "REC-001", "SEC-001", "VEN-001"])


def test_federated_mode_never_uses_whole_corpus_fallbacks(monkeypatch):
    """BM25 rescue and graph expansion read the main collection, so they would leak other sources."""
    monkeypatch.setattr(retriever, "federated_retrieve", lambda q, k, role, doc_id: _src_hits("customer", 0.85))  # score 0.15
    monkeypatch.setattr(retriever, "_bm25_rescue", lambda *a: 1 / 0)
    monkeypatch.setattr(retriever, "expand_with_graph", lambda *a: 1 / 0)
    monkeypatch.setattr(retriever.settings, "graph_expansion", True)
    assert retriever.retrieve("q?", mode="federated", role="agent") == []  # below threshold: empty, no rescue


def test_engine_passes_role_to_every_retrieval_including_self_rag_refinement():
    seen = []
    verdicts = iter([{"sufficient": False, "missing": "x"}, {"sufficient": True, "missing": ""}])
    eng = ComplianceEngine(
        retrieve_fn=lambda q, top_k=None, doc_id=None, role=None: seen.append((q, role)) or
        [{"id": f"c{len(seen)}", "text": "t", "metadata": {"doc_id": "CMP-001", "version": "1.0"}, "score": 0.6}],
        rerank_fn=lambda h, q, top_n=None: h,
        answer_fn=lambda q, c: {"answer": "A [Source: CMP-001 v1.0].", "raw": ""},
        hallucination_detector=type("D", (), {"detect_hallucinations": lambda s, r, c: type("R", (), {"unsupported": [], "has_hallucinations": False})()})(),
        self_rag=True, assess_fn=lambda q, c: next(verdicts), refine_fn=lambda q, m: "refined", verify_fn=lambda a, c: [],
    )
    eng.query("q?", role="agent")
    assert seen == [("q?", "agent"), ("refined", "agent")]


def test_memory_chunks_not_reused_when_a_role_is_set():
    calls = []
    eng = ComplianceEngine(
        retrieve_fn=lambda q, top_k=None, doc_id=None, role=None:
        [{"id": "c1", "text": "t", "metadata": {"doc_id": "CMP-001", "version": "1.0"}, "score": 0.6}],
        rerank_fn=lambda h, q, top_n=None: h,
        answer_fn=lambda q, c: {"answer": "A [Source: CMP-001 v1.0].", "raw": ""},
        hallucination_detector=type("D", (), {"detect_hallucinations": lambda s, r, c: type("R", (), {"unsupported": [], "has_hallucinations": False})()})(),
        self_rag=False, contextualize_fn=lambda q, h: "rewritten" if h else q,
        memory_hits_fn=lambda q, ids, where: calls.append(ids) or [],
    )
    eng.query("first?", session_id="s", role="agent")
    eng.query("and it?", session_id="s", role="agent")
    assert calls == []


def test_sync_copies_chunks_with_embeddings_into_owner_collections(monkeypatch):
    class Main:
        def get(self, include):
            return {"ids": ["a1", "c1"], "documents": ["aml", "cmp"],
                    "metadatas": [{"doc_id": "AML-001"}, {"doc_id": "CMP-001"}], "embeddings": [[0.1], [0.2]]}

    written, deleted = {}, {}
    existing = {federated.collection_name("security"): ["old-sec"], federated.collection_name("fincrime"): ["a1"]}

    class Col:
        def __init__(self, name):
            self.name = name

        def get(self, include):
            return {"ids": existing.get(self.name, [])}

        def delete(self, ids):
            deleted[self.name] = ids

        def upsert(self, ids, embeddings, documents, metadatas):
            written[self.name] = (ids, embeddings, [m["source"] for m in metadatas])

    monkeypatch.setattr(federated.vector_store, "_get_collection", lambda: Main())
    monkeypatch.setattr(federated.vector_store, "get_named_collection", lambda name: Col(name))
    counts = federated.sync_sources(CFG)
    assert counts == {"fincrime": 1, "customer": 1, "security": 0}
    assert written[federated.collection_name("fincrime")] == (["a1"], [[0.1]], ["fincrime"])
    # a chunk whose policy left the main collection is removed from its source; current ones are kept
    assert deleted == {federated.collection_name("security"): ["old-sec"]}


@pytest.mark.parametrize("bad", ["Admin", "x y", "../root", "a" * 65])
def test_api_rejects_malformed_roles(bad):
    with pytest.raises(ValidationError):
        QueryRequest(query="q", role=bad)
