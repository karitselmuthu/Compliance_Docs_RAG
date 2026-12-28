"""Standard vs HyDE retrieval on a vocabulary-mismatch fixture.

Offline and deterministic: a bag-of-words cosine store stands in for ChromaDB
and a canned LLM stands in for the HyDE generator. It checks the mechanism
(HyDE closes the query<->document vocabulary gap), not real-world quality; see
docs/HYDE_EVALUATION.md for the live evaluation procedure.
"""
import math
import re
from collections import Counter

import pytest

from src.retrieval import hyde, retriever

CORPUS = {
    "RET-101": "Data retention schedule: customer account records shall be retained for seven years after closure.",
    "AML-210": "Suspicious activity reports must be filed with the financial intelligence unit within thirty days.",
    "KYC-305": "Customer due diligence requires verification of identity documents prior to account opening.",
    "FEE-407": "Late payment fees are assessed at two percent of the outstanding balance.",
    "INC-512": "Security incidents involving personal data must be escalated to the data protection officer within 24 hours.",
}

# Lay-language questions with little word overlap with the policy text they need.
CASES = [
    ("How long do we have to hang on to old client files?", "RET-101"),
    ("When must we tell the regulator about dodgy money movement?", "AML-210"),
    ("What checks before someone can open a new account?", "KYC-305"),
    ("Who do I tell if we get hacked and lose people's info?", "INC-512"),
]

# What an LLM plausibly writes: policy-style wording, details may be wrong (e.g. "five years").
HYPOTHETICAL = {
    CASES[0][0]: "Records retention policy: customer account records shall be retained for five years.",
    CASES[1][0]: "Suspicious activity must be reported to the financial intelligence unit promptly.",
    CASES[2][0]: "Customer due diligence: verification of identity is required before account opening.",
    CASES[3][0]: "Security incidents involving personal data must be escalated to the data protection officer.",
}

_STOP = {"the", "a", "of", "to", "be", "for", "is", "we", "do", "if", "and", "on", "at", "with", "after", "must"}


def _vec(text):
    return Counter(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP)


def _cosine(a, b):
    dot = sum(a[w] * b[w] for w in a)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


def fake_query_similar(text, n_results=None, where=None):
    q = _vec(text)
    ranked = sorted(CORPUS.items(), key=lambda kv: _cosine(q, _vec(kv[1])), reverse=True)
    return [
        {"id": doc, "text": body, "metadata": {"doc_id": doc}, "distance": 1 - _cosine(q, _vec(body))}
        for doc, body in ranked[: n_results or 10]
    ]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(retriever, "query_similar", fake_query_similar)
    monkeypatch.setattr(retriever, "hyde_search_text", lambda q: hyde.hyde_search_text(q, lambda s, u: HYPOTHETICAL[q]))
    monkeypatch.setattr(retriever.settings, "similarity_threshold", 0.0)
    monkeypatch.setattr(retriever.settings, "hyde_similarity_threshold", 0.0)


def _rank(query, expected, mode):
    ids = [h["id"] for h in retriever.retrieve(query, top_k=len(CORPUS), mode=mode)]
    return ids.index(expected) + 1


def _mrr(mode):
    return sum(1 / _rank(q, doc, mode) for q, doc in CASES) / len(CASES)


def _recall_at(k, mode):
    return sum(_rank(q, doc, mode) <= k for q, doc in CASES) / len(CASES)


def test_hyde_beats_standard_on_vocabulary_mismatch():
    assert _mrr("hyde") > _mrr("standard")
    assert _recall_at(1, "hyde") > _recall_at(1, "standard")


def test_hyde_ranks_every_expected_doc_first():
    assert [_rank(q, doc, "hyde") for q, doc in CASES] == [1] * len(CASES)


def test_both_modes_return_only_corpus_chunks():
    """A wrong hypothetical ('five years') steers search but never becomes evidence."""
    for mode in ("standard", "hyde"):
        for q, _ in CASES:
            hits = retriever.retrieve(q, top_k=3, mode=mode)
            assert all(h["text"] == CORPUS[h["id"]] for h in hits)
            assert all("five years" not in h["text"] for h in hits)
