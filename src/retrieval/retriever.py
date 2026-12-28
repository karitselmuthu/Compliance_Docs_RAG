from __future__ import annotations

import re

from src.embedding.vector_store import query_similar
from src.retrieval.hyde import hyde_search_text
from src.utils.config import settings
from src.utils.logger import logger


# Question words too common to count as evidence that a chunk matches.
_STOPWORDS = frozenset(
    "what when where which whom whose does have must should would could will shall with from "
    "that this there their they them into about after before under over your were been being "
    "also only just than then some many much more most such each very".split()
)


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in _STOPWORDS}


def _lexical_rescue(hits: list[dict], query: str) -> list[dict]:
    """Keep the best hit below the threshold if it is above the floor and shares a word with the query."""
    # ponytail: exact-token overlap, no stemming ("employees" != "employee"); swap for BM25 hybrid if it misses.
    if not hits or hits[0]["score"] < settings.lexical_rescue_floor:
        return []
    shared = _content_words(query) & _content_words(hits[0]["text"])
    if not shared:
        return []
    logger.info(f"Lexical rescue: kept top hit at {hits[0]['score']} (shared: {sorted(shared)})")
    return hits[:1]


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
        kept = _lexical_rescue(hits, query)
    hits = kept

    logger.debug(
        f"Retrieval: query='{query[:60]}...' → {len(hits)} hits above threshold"
    )
    return hits
