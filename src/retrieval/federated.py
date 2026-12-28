"""Federated retrieval (RETRIEVAL_MODE=federated): independent per-department sources, searched by role.

knowledge/federation.json maps each policy to its owner's source (one ChromaDB collection per owner) and each
role to the sources it may search. Authorization is default-deny: an unknown or missing role searches nothing.
Collections a role may not see are never queried.

Sources are populated from the main collection, embeddings included (no re-embedding, ingestion unchanged):
    .venv/bin/python -m src.retrieval.federated --sync
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

from src.embedding import vector_store
from src.embedding.embedder import embed_query
from src.utils.config import settings
from src.utils.logger import logger


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    cfg = json.loads(Path(path or settings.federation_config_path).read_text(encoding="utf-8"))
    unknown = {s for allowed in cfg["roles"].values() for s in allowed if s != "*"} - set(cfg["sources"])
    if unknown:
        raise ValueError(f"federation config: roles reference unknown sources {sorted(unknown)}")
    return cfg


def collection_name(source: str) -> str:
    return f"{settings.chroma_collection_name}__{source}"


def allowed_sources(role: str | None, cfg: dict | None = None) -> list[str]:
    """Sources the role may search. Default deny for a missing or unknown role."""
    cfg = cfg or load_config()
    allowed = cfg["roles"].get(role or "", [])
    return list(cfg["sources"]) if "*" in allowed else [s for s in allowed if s in cfg["sources"]]


def sync_sources(cfg: dict | None = None) -> dict[str, int]:
    """Mirror each policy's chunks (with embeddings) from the main collection into its source collection.

    Chunks no longer in the main collection (deleted or re-indexed policies) are removed from the source, so a
    source never serves stale policy text."""
    cfg = cfg or load_config()
    data = vector_store._get_collection().get(include=["documents", "metadatas", "embeddings"])
    counts = {}
    for source, doc_ids in cfg["sources"].items():
        idx = [i for i, m in enumerate(data["metadatas"]) if m.get("doc_id") in doc_ids]
        col = vector_store.get_named_collection(collection_name(source))
        keep = {data["ids"][i] for i in idx}
        stale = [cid for cid in col.get(include=[])["ids"] if cid not in keep]
        if stale:
            col.delete(ids=stale)
        if idx:
            col.upsert(
                ids=[data["ids"][i] for i in idx],
                embeddings=[data["embeddings"][i] for i in idx],
                documents=[data["documents"][i] for i in idx],
                metadatas=[{**data["metadatas"][i], "source": source} for i in idx],
            )
        counts[source] = len(idx)
    logger.info(f"Federated sources synced: {counts}")
    return counts


def federated_retrieve(query: str, k: int, role: str | None, doc_id: str | None = None,
                       query_fn=None, embed_fn=embed_query, cfg: dict | None = None) -> list[dict]:
    """Query each allowed source independently with one query embedding; merge by distance; top-k."""
    sources = allowed_sources(role, cfg)
    if not sources:
        logger.info(f"Federated: role {role!r} may search no sources (default deny)")
        return []
    query_fn = query_fn or _query_source
    qe = embed_fn(query)
    where = {"doc_id": doc_id} if doc_id else None
    hits = []
    for source in sources:
        for h in query_fn(source, qe, k, where):
            hits.append({**h, "source": source})
    logger.info(f"Federated: role {role!r} searched {sources}")
    return sorted(hits, key=lambda h: h["distance"])[:k]


def _query_source(source: str, query_embedding: list[float], k: int, where: dict | None) -> list[dict]:
    col = vector_store.get_named_collection(collection_name(source))
    n = col.count()
    if not n:
        return []
    r = col.query(query_embeddings=[query_embedding], n_results=min(k, n), where=where,
                  include=["documents", "metadatas", "distances"])
    return [{"id": cid, "text": r["documents"][0][i], "metadata": r["metadatas"][0][i], "distance": r["distances"][0][i]}
            for i, cid in enumerate(r["ids"][0])]


if __name__ == "__main__":
    if "--sync" in sys.argv:
        print(sync_sources())
    else:
        print(__doc__)
