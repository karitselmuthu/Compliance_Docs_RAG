import pytest

from src.retrieval import bm25

DOCS = {
    "iam": "The employee's manager and the application owner must both approve privileged access.",
    "bcp": "The duty manager activates the approved backup complaint register after an outage.",
    "cmp": "Log the complaint on receipt and send an acknowledgement within two business days.",
}


@pytest.fixture(autouse=True)
def corpus(monkeypatch):
    state = {"docs": dict(DOCS), "version": 0}
    monkeypatch.setattr(bm25.vector_store, "get_corpus", lambda: (list(state["docs"]), list(state["docs"].values())))
    monkeypatch.setattr(bm25.vector_store, "corpus_version", lambda: state["version"])
    monkeypatch.setattr(bm25, "_index", None)
    return state


def test_tokenize_drops_stopwords_and_plural_s():
    assert bm25.tokenize("What do the employees approve?") == ["employee", "approve"]
    assert bm25.tokenize("access process") == ["access", "process"]  # -ss kept


def test_plural_matches_singular():
    assert "iam" in bm25.scores("Which employees approve privileged access?")


def test_rare_term_outranks_common_term():
    # "complaint" is in two docs, "backup" in one: the rare term decides
    s = bm25.scores("backup complaint")
    assert max(s, key=s.get) == "bcp"


def test_no_shared_terms_scores_nothing():
    assert bm25.scores("dress code for branch staff") == {}


def test_index_rebuilds_when_corpus_changes(corpus):
    assert "new" not in bm25.scores("parking permits")
    corpus["docs"]["new"] = "Staff parking permits are issued by Facilities."
    assert "new" not in bm25.scores("parking permits")  # same version: cached index
    corpus["version"] += 1
    assert "new" in bm25.scores("parking permits")
