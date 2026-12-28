"""Graph RAG (GRAPH_EXPANSION=true): a policy relationship graph built from the corpus, traversed after retrieval.

Nodes are policy documents (doc_id). Edges come from the text, with no extra database:
  - references: a policy mentions another policy's ID (BCP-001 -> CMP-001)
  - shared entities: both use the same named entity, a Title Case phrase ("Financial Crime Review") or a
    capitalised class word from the glossary ("Restricted"). Entities found in most documents (header
    boilerplate like "Cedar Vale Financial") are dropped as noise.
The graph is cached and rebuilt whenever the corpus changes (vector_store.corpus_version()).
"""
from __future__ import annotations

import re
import threading
from collections import defaultdict
from typing import Callable

from src.embedding import vector_store
from src.utils.config import settings
from src.utils.logger import logger

_DOC_ID = re.compile(r"\b[A-Z]{2,5}-\d{3}\b")
_TITLE_PHRASE = re.compile(r"\b(?:[A-Z][a-z]+ ){1,3}[A-Z][a-z]+\b")  # 2-4 capitalised words
_CLASS_WORDS = ("Restricted", "Internal", "Public")  # data classes from DAT-001, used across policies
_lock = threading.Lock()
_graph: dict | None = None  # {"version", "edges": {doc: {nbr: [reasons]}}, "chunks": {doc: [chunk_id]}}


def _entities(text: str) -> set[str]:
    ents = set(_TITLE_PHRASE.findall(text))
    ents |= {w for w in _CLASS_WORDS if re.search(rf"\b{w}\b", text)}
    return ents


def build_graph(records: list[tuple[str, str, dict]], max_entity_share: float = 0.5) -> dict:
    """records: (chunk_id, text, metadata). Returns {"edges": {doc: {nbr: [reason, ...]}}, "chunks": {doc: [ids]}}."""
    doc_text: dict[str, list[str]] = defaultdict(list)
    chunks: dict[str, list[str]] = defaultdict(list)
    for chunk_id, text, meta in records:
        doc = meta.get("doc_id", chunk_id)
        doc_text[doc].append(text)
        chunks[doc].append(chunk_id)
    docs = list(doc_text)
    text_of = {d: "\n".join(t) for d, t in doc_text.items()}
    edges: dict[str, dict[str, list[str]]] = {d: defaultdict(list) for d in docs}

    for d in docs:
        for ref in set(_DOC_ID.findall(text_of[d])) - {d}:
            if ref in edges:
                edges[d][ref].append(f"references {ref}")
                edges[ref][d].append(f"referenced by {d}")

    ents = {d: _entities(text_of[d]) for d in docs}
    holders: dict[str, list[str]] = defaultdict(list)
    for d, es in ents.items():
        for e in es:
            holders[e].append(d)
    limit = max(2, int(max_entity_share * len(docs)))
    for e, ds in holders.items():
        if 2 <= len(ds) <= limit:  # shared, but not boilerplate found everywhere
            for a in ds:
                for b in ds:
                    if a != b:
                        edges[a][b].append(f"shares '{e}'")
    return {"edges": {d: dict(n) for d, n in edges.items()}, "chunks": dict(chunks)}


def _current_graph() -> dict:
    global _graph
    version = vector_store.corpus_version()
    with _lock:
        if _graph is None or _graph["version"] != version:
            _graph = {"version": version, **build_graph(vector_store.get_corpus_records())}
        return _graph


def neighbors(doc_ids: list[str], hops: int, graph: dict) -> list[tuple[str, str]]:
    """Breadth-first neighbours of the given docs, nearest first, as (doc, reason). Excludes the start docs."""
    seen, frontier, out = set(doc_ids), list(doc_ids), []
    for _ in range(hops):
        nxt = []
        for d in frontier:
            for nbr, reasons in graph["edges"].get(d, {}).items():
                if nbr not in seen:
                    seen.add(nbr)
                    nxt.append(nbr)
                    out.append((nbr, f"{d} {reasons[0]}"))
        frontier = nxt
    return out


def expand_with_graph(hits: list[dict], query: str, where: dict | None = None,
                      graph_fn: Callable[[], dict] = _current_graph,
                      score_fn: Callable = vector_store.hits_for_ids) -> list[dict]:
    """Append up to GRAPH_MAX_NEIGHBORS neighbour chunks (best per neighbour doc) that clear the rescue floor."""
    if not hits:
        return hits  # never expand an empty retrieval: unanswerable questions stay unanswered
    graph = graph_fn()
    start = list(dict.fromkeys(h["metadata"].get("doc_id") for h in hits))
    have = {h["id"] for h in hits}
    added = []
    for doc, reason in neighbors(start, settings.graph_hops, graph):
        if len(added) >= settings.graph_max_neighbors:
            break
        candidates = [c for c in graph["chunks"].get(doc, []) if c not in have]
        scored = score_fn(query, candidates, where)
        for h in scored:
            h["score"] = round(1.0 - h["distance"], 4)
        best = max(scored, key=lambda h: h["score"], default=None)
        if best and best["score"] >= settings.lexical_rescue_floor:
            best["graph"] = reason
            added.append(best)
    if added:
        logger.info(f"Graph expansion: added {[(h['metadata'].get('doc_id'), h['graph']) for h in added]}")
    return hits + added
