"""Hybrid retrieval (RETRIEVAL_MODE=hybrid): dense + BM25 candidates fused with weighted RRF.

Local Chroma has no built-in hybrid search (its Search API is Chroma Cloud only), so fusion happens here.
BM25-only candidates get a real dense distance (hits_for_ids), so the similarity threshold still applies
to every candidate. On the 10-policy benchmark, fusion cost Recall@1 versus dense ordering (see
docs/HYDE_EVALUATION.md), which is why it is opt-in rather than the default.
"""
from __future__ import annotations

from typing import Callable

from src.embedding.vector_store import hits_for_ids, query_similar
from src.retrieval import bm25
from src.utils.config import settings


def rrf_order(dense: list[dict], keyword: dict[str, float], k: int | None = None, dense_weight: float | None = None) -> list[dict]:
    """Sort hits by weighted reciprocal rank fusion of their dense rank and BM25 rank."""
    k = k or settings.hybrid_rrf_k
    w = settings.hybrid_dense_weight if dense_weight is None else dense_weight
    by_dense = sorted(dense, key=lambda h: h["distance"])
    dense_rank = {h["id"]: r for r, h in enumerate(by_dense)}
    bm_rank = {cid: r for r, cid in enumerate(sorted(keyword, key=keyword.get, reverse=True))}

    def fused(h):
        s = w / (k + dense_rank[h["id"]])
        if h["id"] in bm_rank:
            s += (1 - w) / (k + bm_rank[h["id"]])
        return s

    return sorted(by_dense, key=fused, reverse=True)


def hybrid_candidates(query: str, k: int, where: dict | None = None,
                      dense_fn: Callable = query_similar, extra_fn: Callable = hits_for_ids,
                      keyword_fn: Callable[[str], dict[str, float]] = bm25.scores) -> list[dict]:
    dense = dense_fn(query, n_results=k, where=where)
    keyword = keyword_fn(query)
    top_keyword = sorted(keyword, key=keyword.get, reverse=True)[:k]
    have = {h["id"] for h in dense}
    pool = dense + extra_fn(query, [cid for cid in top_keyword if cid not in have], where)
    return rrf_order(pool, keyword)[:k]
