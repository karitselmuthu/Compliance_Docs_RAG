import pytest

from src.retrieval import bm25, retriever

BCP = "After a confirmed outage, the duty manager activates the approved backup complaint register."
CMP = "Log the complaint on receipt and send an acknowledgement within two business days."


@pytest.fixture
def store(monkeypatch):
    """Two hits below the 0.3 threshold: BCP at `top`, CMP at 0.15."""
    monkeypatch.setattr(retriever.settings, "similarity_threshold", 0.3)
    monkeypatch.setattr(retriever.settings, "hyde_similarity_threshold", 0.45)
    monkeypatch.setattr(retriever.settings, "lexical_rescue_floor", 0.2)
    state = {"top": 0.25}

    def fake_query_similar(text, n_results=None, where=None):
        return [
            {"id": "b", "text": BCP, "metadata": {"doc_id": "BCP-001"}, "distance": 1 - state["top"]},
            {"id": "c", "text": CMP, "metadata": {"doc_id": "CMP-001"}, "distance": 0.85},
        ]

    monkeypatch.setattr(retriever, "query_similar", fake_query_similar)
    # BM25 indexes the same two chunks
    monkeypatch.setattr(bm25.vector_store, "get_corpus", lambda: (["b", "c"], [BCP, CMP]))
    monkeypatch.setattr(bm25, "_index", None)
    return state


def test_short_question_with_shared_word_keeps_top_hit_only(store):
    hits = retriever.retrieve("When is the backup register used?", mode="standard")
    assert [h["metadata"]["doc_id"] for h in hits] == ["BCP-001"]


def test_no_shared_word_stays_empty(store):
    assert retriever.retrieve("What is the dress code?", mode="standard") == []


def test_stopword_only_overlap_stays_empty(store):
    assert retriever.retrieve("What happens after that?", mode="standard") == []  # "after" is a stopword


def test_bm25_picks_keyword_match_not_dense_top(store, monkeypatch):
    """The rescued chunk is the best keyword match, which need not be the dense top hit."""
    store["top"] = 0.22
    hits = retriever.retrieve("acknowledgement within two business days?", mode="standard")
    assert hits == []  # CMP is the keyword match but its dense score (0.15) is below the 0.2 floor
    monkeypatch.setattr(retriever.settings, "lexical_rescue_floor", 0.1)
    hits = retriever.retrieve("acknowledgement within two business days?", mode="standard")
    assert [h["metadata"]["doc_id"] for h in hits] == ["CMP-001"]


def test_below_floor_stays_empty(store):
    store["top"] = 0.15
    assert retriever.retrieve("When is the backup register used?", mode="standard") == []


def test_hits_above_threshold_are_unchanged(store):
    store["top"] = 0.6
    hits = retriever.retrieve("anything at all", mode="standard")
    assert [h["metadata"]["doc_id"] for h in hits] == ["BCP-001"]  # CMP at 0.15 still filtered


def test_no_rescue_for_hyde_passages(store, monkeypatch):
    """HyDE passages share words with almost everything, so they rely on their own threshold."""
    monkeypatch.setattr(retriever, "hyde_search_text", lambda q: "The backup complaint register is activated after an outage.")
    assert retriever.retrieve("When is the backup register used?", mode="hyde") == []


def test_rescue_applies_on_hyde_fallback(store, monkeypatch):
    """HyDE that fell back to the raw query is standard retrieval, rescue included."""
    monkeypatch.setattr(retriever, "hyde_search_text", lambda q: q)
    hits = retriever.retrieve("When is the backup register used?", mode="hyde")
    assert [h["metadata"]["doc_id"] for h in hits] == ["BCP-001"]


# --- adaptive router -------------------------------------------------------

@pytest.fixture
def routed(monkeypatch):
    """Record which modes the router ran; standard returns a hit at `std_top`, hyde returns `hyde_hits`."""
    calls, state = [], {"std_top": 0.6, "hyde_hits": []}

    def fake_retrieve(query, top_k=None, doc_id=None, mode=None):
        calls.append(mode)
        if mode == "standard":
            return [{"id": "s", "score": state["std_top"], "metadata": {"doc_id": "STD"}}] if state["std_top"] else []
        return state["hyde_hits"]

    monkeypatch.setattr(retriever.settings, "adaptive_confidence", 0.45)
    real_retrieve = retriever.retrieve
    monkeypatch.setattr(retriever, "retrieve", fake_retrieve)
    return calls, state, real_retrieve


def test_router_keeps_confident_standard_and_skips_hyde(routed):
    calls, state, _ = routed
    hits, route = retriever.route_and_retrieve("Who approves privileged access?")
    assert route == "standard" and calls == ["standard"]
    assert hits[0]["metadata"]["doc_id"] == "STD"


def test_router_escalates_weak_standard_to_hyde(routed):
    calls, state, _ = routed
    state["std_top"] = 0.38
    state["hyde_hits"] = [{"id": "h", "score": 0.6, "metadata": {"doc_id": "HYDE"}}]
    hits, route = retriever.route_and_retrieve("Someone needs admin rights. Who signs off?")
    assert route == "hyde" and calls == ["standard", "hyde"]
    assert hits[0]["metadata"]["doc_id"] == "HYDE"


def test_router_trusts_empty_hyde_result(routed):
    """Escalated queries take HyDE's verdict, so its stricter threshold can stop unanswerable ones."""
    calls, state, _ = routed
    state["std_top"] = 0.35  # weak standard hit
    hits, route = retriever.route_and_retrieve("What is the dress code?")
    assert route == "hyde" and hits == []


def test_router_sends_policy_ids_to_standard(routed):
    calls, state, _ = routed
    state["std_top"] = 0.2  # even when weak, no HyDE for exact IDs
    _, route = retriever.route_and_retrieve("What does AML-001 say about escalation?")
    assert route == "standard:doc-id" and calls == ["standard"]


def test_adaptive_mode_goes_through_router(routed):
    calls, state, real_retrieve = routed
    hits = real_retrieve("Who approves privileged access?", mode="adaptive")
    assert calls == ["standard"] and hits[0]["metadata"]["doc_id"] == "STD"
