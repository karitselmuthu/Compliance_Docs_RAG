import pytest

from src.embedding import vector_store
from src.retrieval import hybrid, retriever


def _hit(i, distance, doc=None):
    return {"id": i, "text": f"text {i}", "metadata": {"doc_id": doc or i.upper()}, "distance": distance}


def test_rrf_dense_heavy_weight_keeps_dense_order_on_conflict():
    dense = [_hit("a", 0.2), _hit("b", 0.3)]  # a is dense #1, b is BM25 #1
    keyword = {"b": 5.0, "a": 1.0}
    assert [h["id"] for h in hybrid.rrf_order(dense, keyword, k=60, dense_weight=0.7)] == ["a", "b"]
    assert [h["id"] for h in hybrid.rrf_order(dense, keyword, k=60, dense_weight=0.3)] == ["b", "a"]


def test_rrf_without_keyword_matches_is_dense_order():
    dense = [_hit("b", 0.5), _hit("a", 0.1)]
    assert [h["id"] for h in hybrid.rrf_order(dense, {}, k=60, dense_weight=0.7)] == ["a", "b"]


def test_bm25_only_candidates_join_the_pool_with_a_dense_score():
    fetched = {}

    def extra(q, ids, where):
        fetched.update(ids=ids, where=where)
        return [_hit(i, 0.4) for i in ids]

    hits = hybrid.hybrid_candidates(
        "backup register", k=3, where={"doc_id": "X"},
        dense_fn=lambda q, n_results, where: [_hit("a", 0.2), _hit("b", 0.3)],
        extra_fn=extra, keyword_fn=lambda q: {"c": 9.0, "a": 1.0},
    )
    assert fetched == {"ids": ["c"], "where": {"doc_id": "X"}}  # only ids dense didn't return
    assert {h["id"] for h in hits} == {"a", "b", "c"} and all("distance" in h for h in hits)


def test_hybrid_mode_still_applies_the_similarity_threshold(monkeypatch):
    monkeypatch.setattr(retriever.settings, "similarity_threshold", 0.3)
    monkeypatch.setattr(retriever.settings, "knowledge_expansion", False)
    monkeypatch.setattr(retriever, "hybrid_candidates", lambda q, k, where: [_hit("good", 0.4), _hit("kw_only", 0.9)])
    hits = retriever.retrieve("q?", mode="hybrid")
    assert [h["id"] for h in hits] == ["good"]  # the BM25-only hit at dense 0.1 is filtered


def test_hits_for_ids_computes_cosine_distance(monkeypatch):
    class Col:
        def get(self, ids, where, include):
            return {"ids": ["x"], "documents": ["d"], "metadatas": [{"doc_id": "X"}], "embeddings": [[0.0, 1.0]]}

    monkeypatch.setattr(vector_store, "_get_collection", lambda: Col())
    monkeypatch.setattr(vector_store, "embed_query", lambda q: [1.0, 1.0])
    (hit,) = vector_store.hits_for_ids("q", ["x"])
    assert hit["distance"] == pytest.approx(1 - 2 ** -0.5)
    assert vector_store.hits_for_ids("q", []) == []
