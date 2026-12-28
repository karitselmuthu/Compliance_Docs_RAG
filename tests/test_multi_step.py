import pytest

from src.retrieval import multi_step, retriever


def _hit(i, doc):
    return {"id": i, "score": 0.5, "metadata": {"doc_id": doc}}


def test_gate_only_for_multi_part_questions():
    assert multi_step.looks_multi_part("What classification applies and what review is needed?")
    assert multi_step.looks_multi_part("How fast must we report it? What makes a document Restricted?")
    assert not multi_step.looks_multi_part("Who approves privileged access?")
    assert not multi_step.looks_multi_part("Brandon's standard procedure?")  # "and" inside a word


def test_single_part_question_makes_no_llm_call():
    assert multi_step.decompose("Who approves privileged access?", llm_fn=lambda s, u: 1 / 0) == ["Who approves privileged access?"]


def test_decompose_parses_and_caps(monkeypatch):
    monkeypatch.setattr(multi_step.settings, "multi_step_max_subquestions", 2)
    reply = 'Here: {"sub_questions": ["a?", " b? ", "", "c?"]}'
    assert multi_step.decompose("x and y and z?", llm_fn=lambda s, u: reply) == ["a?", "b?"]


@pytest.mark.parametrize("reply", ["no json", '{"sub_questions": "a?"}', '{"other": []}', '{"sub_questions": []}'])
def test_decompose_falls_back_to_question(reply):
    assert multi_step.decompose("x and y?", llm_fn=lambda s, u: reply) == ["x and y?"]


def test_interleave_keeps_each_subquestions_best_and_dedupes():
    a = [_hit("v1", "VEN"), _hit("v2", "VEN"), _hit("d1", "DAT")]
    b = [_hit("d1", "DAT"), _hit("d2", "DAT")]
    assert [h["id"] for h in multi_step.interleave([a, b], k=3)] == ["v1", "d1", "v2"]


def test_multi_step_retrieves_each_subquestion_with_base_mode(monkeypatch):
    monkeypatch.setattr(multi_step.settings, "multi_step_base_mode", "standard")
    calls = []

    def fake_retrieve(q, k, doc_id=None, mode=None):
        calls.append((q, mode))
        return [_hit(q, q.upper())]

    hits = multi_step.multi_step_retrieve("q", fake_retrieve, 10, decompose_fn=lambda q: ["vendor review?", "classification?"])
    assert calls == [("vendor review?", "standard"), ("classification?", "standard")]
    assert [h["metadata"]["doc_id"] for h in hits] == ["VENDOR REVIEW?", "CLASSIFICATION?"]


def test_retrieve_dispatches_multi_step_mode(monkeypatch):
    seen = {}
    monkeypatch.setattr(retriever, "multi_step_retrieve", lambda q, fn, k, doc_id: seen.update(q=q, k=k) or ["hit"])
    assert retriever.retrieve("a and b?", top_k=4, mode="multi_step") == ["hit"] and seen == {"q": "a and b?", "k": 4}
