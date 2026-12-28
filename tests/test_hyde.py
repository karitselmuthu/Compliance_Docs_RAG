import pytest

from src.generation.compliance_engine import ComplianceEngine
from src.retrieval import hyde, retriever

PASSAGE = "Section 4.2 Data Retention: customer records shall be retained for seven years."
CHUNK = {
    "id": "c1",
    "text": "Customer records are retained for 7 years per RET-101.",
    "metadata": {"doc_id": "RET-101", "section_name": "Retention", "version": "1.0"},
    "distance": 0.2,
}


@pytest.fixture
def spy_store(monkeypatch):
    """Replace the vector store search; record which text was embedded."""
    calls = []

    def fake_query_similar(text, n_results=None, where=None):
        calls.append(text)
        return [dict(CHUNK)]

    monkeypatch.setattr(retriever, "query_similar", fake_query_similar)
    monkeypatch.setattr(retriever, "hyde_search_text", lambda q: PASSAGE)
    return calls


def test_generate_sends_query_to_llm():
    seen = {}

    def llm(system, user):
        seen["system"], seen["user"] = system, user
        return f"  {PASSAGE}\n"

    assert hyde.generate_hypothetical_document("How long do we keep records?", llm) == PASSAGE
    assert "How long do we keep records?" in seen["user"]
    assert "only for search" in seen["system"]


def test_falls_back_to_query_when_llm_fails():
    def boom(system, user):
        raise RuntimeError("API down")

    assert hyde.hyde_search_text("q?", boom) == "q?"


def test_falls_back_to_query_when_llm_returns_empty():
    assert hyde.hyde_search_text("q?", lambda s, u: "   ") == "q?"


def test_standard_mode_embeds_raw_query(spy_store):
    retriever.retrieve("How long do we keep records?", mode="standard")
    assert spy_store == ["How long do we keep records?"]


def test_hyde_mode_embeds_hypothetical_passage(spy_store):
    retriever.retrieve("How long do we keep records?", mode="hyde")
    assert spy_store == [PASSAGE]


def test_hypothetical_passage_never_returned_as_evidence(spy_store):
    hits = retriever.retrieve("How long do we keep records?", mode="hyde")
    assert hits and all(h["text"] != PASSAGE for h in hits)
    assert [h["id"] for h in hits] == ["c1"]


def test_mode_defaults_to_settings(spy_store, monkeypatch):
    monkeypatch.setattr(retriever.settings, "retrieval_mode", "hyde")
    retriever.retrieve("q?")
    assert spy_store == [PASSAGE]


def test_unknown_mode_rejected(spy_store):
    with pytest.raises(ValueError):
        retriever.retrieve("q?", mode="bogus")


def test_engine_reranks_and_answers_with_original_query(spy_store, monkeypatch):
    """Downstream of retrieval, HyDE is invisible: original query, real chunks only."""
    monkeypatch.setattr(retriever.settings, "retrieval_mode", "hyde")
    seen = {}

    def rerank(hits, q, top_n=None):
        seen["rerank_q"] = q
        return hits

    def answer(q, chunks):
        seen["answer_q"], seen["chunks"] = q, chunks
        return {"answer": "Records are kept 7 years [Source: RET-101 v1.0].", "raw": ""}

    class _NoHallucinations:
        def detect_hallucinations(self, response, chunks):
            return type("R", (), {"unsupported": [], "has_hallucinations": False})()

    engine = ComplianceEngine(rerank_fn=rerank, answer_fn=answer, hallucination_detector=_NoHallucinations())
    result = engine.query("How long do we keep records?")

    assert spy_store == [PASSAGE]
    assert seen["rerank_q"] == seen["answer_q"] == "How long do we keep records?"
    assert all(PASSAGE not in c["text"] for c in seen["chunks"])
    assert result.sources == ["RET-101"]


@pytest.fixture
def borderline_store(monkeypatch):
    """One hit scoring 0.40: above the standard 0.3, below the HyDE 0.45."""
    monkeypatch.setattr(retriever.settings, "similarity_threshold", 0.3)
    monkeypatch.setattr(retriever.settings, "hyde_similarity_threshold", 0.45)
    monkeypatch.setattr(retriever, "query_similar", lambda text, n_results=None, where=None: [dict(CHUNK, distance=0.6)])


def test_standard_mode_uses_standard_threshold(borderline_store):
    assert len(retriever.retrieve("q?", mode="standard")) == 1


def test_hyde_mode_uses_stricter_threshold(borderline_store, monkeypatch):
    monkeypatch.setattr(retriever, "hyde_search_text", lambda q: PASSAGE)
    assert retriever.retrieve("q?", mode="hyde") == []


def test_hyde_fallback_uses_standard_threshold(borderline_store, monkeypatch):
    """If HyDE fell back to the raw query, it is standard retrieval and keeps the standard cut-off."""
    monkeypatch.setattr(retriever, "hyde_search_text", lambda q: q)
    assert len(retriever.retrieve("q?", mode="hyde")) == 1


def test_hyde_uses_fast_model_settings(monkeypatch):
    """HyDE calls the small model with no reasoning; answers keep the main model."""
    from unittest.mock import MagicMock

    from src.generation import llm_client

    fake = MagicMock()
    fake.responses.create.return_value.output_text = PASSAGE
    monkeypatch.setattr(llm_client, "_client", fake)
    monkeypatch.setattr(llm_client.settings, "llm_temperature", None)

    assert hyde.generate_hypothetical_document("q?") == PASSAGE
    kw = fake.responses.create.call_args.kwargs
    assert kw["model"] == llm_client.settings.hyde_model
    assert kw["reasoning"] == {"effort": llm_client.settings.hyde_reasoning_effort}
    assert kw["max_output_tokens"] == llm_client.settings.hyde_max_tokens

    llm_client.answer_query("q?", [])
    kw = fake.responses.create.call_args.kwargs
    assert kw["model"] == llm_client.settings.llm_model and "reasoning" not in kw
