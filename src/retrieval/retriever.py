from __future__ import annotations

from src.embedding.vector_store import query_similar
from src.retrieval import bm25
from src.retrieval.hyde import hyde_search_text
from src.utils.config import settings
from src.utils.logger import logger


def _bm25_rescue(hits: list[dict], query: str) -> list[dict]:
    """Nothing cleared the threshold: keep the best BM25 keyword match if its dense score clears the floor.

    Dense ordering is kept: on the evaluation set, fusing BM25 into the ranking (RRF, any weighting)
    cost Recall@1, while BM25 as a rescue signal matched it (see docs/HYDE_EVALUATION.md).
    """
    keyword = bm25.scores(query)
    if not keyword:
        return []
    best_id = max(keyword, key=keyword.get)
    # ponytail: the BM25 winner must also be in the dense top-k to have a dense score; outside it, no rescue.
    hit = next((h for h in hits if h["id"] == best_id), None)
    if hit is None or hit["score"] < settings.lexical_rescue_floor:
        return []
    logger.info(f"BM25 rescue: kept {best_id} (dense {hit['score']}, bm25 {keyword[best_id]:.2f})")
    return [hit]


def retrieve(
    query: str,
    top_k: int | None = None,
    doc_id: str | None = None,
    mode: str | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant chunks for a natural-language query.

    Args:
        query:   The user's question.
        top_k:   Number of chunks to return (defaults to settings.top_k_results).
        doc_id:  Optional — restrict search to a single document.
        mode:    "standard" | "hyde" (defaults to settings.retrieval_mode).
                 HyDE only changes the text that is embedded for search; the
                 hypothetical passage is never returned. Callers must still
                 rerank and answer with the original query.

    Returns:
        List of dicts: { id, text, metadata, distance, score }
        where score = 1 - distance (cosine similarity, higher is better).
    """
    k = top_k or settings.top_k_results
    where = {"doc_id": doc_id} if doc_id else None

    mode = mode or settings.retrieval_mode
    if mode not in ("standard", "hyde"):
        raise ValueError(f"Unknown retrieval mode: {mode!r}")
    search_text = hyde_search_text(query) if mode == "hyde" else query

    # On HyDE fallback search_text is the raw query, so the standard threshold applies.
    threshold = (
        settings.hyde_similarity_threshold if search_text != query else settings.similarity_threshold
    )

    hits = query_similar(search_text, n_results=k, where=where)

    # Convert cosine distance → similarity score (0-1)
    for hit in hits:
        hit["score"] = round(1.0 - hit["distance"], 4)

    if hits:
        logger.info(
            f"Retrieval [{mode}] scores — top: {hits[0]['score']}, "
            f"bottom: {hits[-1]['score']}, threshold: {threshold}"
        )

    # Filter by minimum similarity threshold
    kept = [h for h in hits if h["score"] >= threshold]
    if not kept and search_text == query:
        kept = _bm25_rescue(hits, query)
    hits = kept

    logger.debug(
        f"Retrieval: query='{query[:60]}...' → {len(hits)} hits above threshold"
    )
    return hits
