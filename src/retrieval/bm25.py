"""BM25 keyword scoring over the stored chunks, used to rescue short questions in retriever.py.

Local Chroma has no sparse/hybrid search (the Search API is Chroma Cloud only), so this scores
in-process over a cached copy of the corpus that vector_store invalidates on upsert/delete.
"""
from __future__ import annotations

import math
import re
import threading
from collections import Counter

from src.embedding import vector_store

_STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
    have has had i we you he she it they them their our your my me us this that these those there here what when
    where which who whom whose why how can could should would will shall may might must not no so than then too
    very just about into over under after before again any all each some such only own same also more most other
    up down out off now new get got""".split()
)

_lock = threading.Lock()
_index: dict | None = None  # {"version", "ids", "tfs", "lens", "df", "avgdl"}


def tokenize(text: str) -> list[str]:
    """Lowercase words of 3+ letters, minus stopwords, with a plural "s" stripped ("employees" -> "employee")."""
    # ponytail: plural-s only, no real stemmer; add one (e.g. Snowball) if inflections start missing.
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) < 3 or w in _STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def _build(version: int) -> dict:
    ids, texts = vector_store.get_corpus()
    docs = [tokenize(t) for t in texts]
    return {
        "version": version,
        "ids": ids,
        "tfs": [Counter(d) for d in docs],
        "lens": [len(d) for d in docs],
        "df": Counter(w for d in docs for w in set(d)),
        "avgdl": (sum(len(d) for d in docs) / len(docs)) if docs else 0.0,
    }


def _current_index() -> dict:
    global _index
    version = vector_store.corpus_version()
    with _lock:
        if _index is None or _index["version"] != version:
            _index = _build(version)
        return _index


def scores(query: str, k1: float = 1.2, b: float = 0.75) -> dict[str, float]:
    """BM25 score per chunk id, only for chunks sharing at least one query term."""
    idx = _current_index()
    n = len(idx["ids"])
    terms = set(tokenize(query))
    out: dict[str, float] = {}
    for chunk_id, tf, dl in zip(idx["ids"], idx["tfs"], idx["lens"]):
        s = 0.0
        for w in terms & tf.keys():
            df = idx["df"][w]
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / idx["avgdl"]))
        if s > 0:
            out[chunk_id] = s
    return out
