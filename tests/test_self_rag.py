from src.generation import self_rag
from src.generation.compliance_engine import ComplianceEngine

CHUNK = {"id": "c1", "text": "Refunds are processed within 30 days.", "metadata": {"doc_id": "SOP-843", "version": "1.2"}, "score": 0.9}
EXTRA = {"id": "c2", "text": "Late fees are 2% of the balance.", "metadata": {"doc_id": "FEE-407", "version": "2.0"}, "score": 0.5}


class _NoFlags:
    def detect_hallucinations(self, response, chunks):
        return type("R", (), {"unsupported": [], "has_hallucinations": False})()


def _engine(retrieve, assess, verify, answers, **kw):
    calls = {"retrieve": [], "answer": []}

    def retrieve_fn(q, top_k=None, doc_id=None):
        calls["retrieve"].append(q)
        return retrieve(q)

    def answer_fn(q, chunks):
        calls["answer"].append(q)
        return {"answer": answers.pop(0), "raw": ""}

    eng = ComplianceEngine(
        retrieve_fn=retrieve_fn, rerank_fn=lambda h, q, top_n=None: h, answer_fn=answer_fn,
        hallucination_detector=_NoFlags(), self_rag=True,
        assess_fn=assess, refine_fn=lambda q, missing: "refined " + q, verify_fn=verify, **kw,
    )
    return eng, calls


# --- the three reflection functions ---

def test_assess_parses_verdict_and_fails_open():
    assert self_rag.assess_evidence("q", [CHUNK], lambda s, u: '{"sufficient": false, "missing": "x"}') == {"sufficient": False, "missing": "x"}
    assert self_rag.assess_evidence("q", [CHUNK], lambda s, u: "not json")["sufficient"] is True
    assert self_rag.assess_evidence("q", [], lambda s, u: 1 / 0)["sufficient"] is False  # no chunks: no LLM call


def test_verify_skips_abstentions_and_fails_open():
    assert self_rag.verify_answer("Not found in provided documents.", [CHUNK], lambda s, u: 1 / 0) == []
    assert self_rag.verify_answer("a", [CHUNK], lambda s, u: 'Sure: {"unsupported": ["x"]}') == ["x"]
    assert self_rag.verify_answer("a", [CHUNK], lambda s, u: "garbage") == []


# --- the loop in the engine ---

def test_sufficient_evidence_answers_without_extra_retrieval():
    eng, calls = _engine(lambda q: [CHUNK], lambda q, c: {"sufficient": True, "missing": ""}, lambda a, c: [], ["Refunds take 30 days [Source: SOP-843 v1.2]."])
    r = eng.query("refund time?")
    assert calls["retrieve"] == ["refund time?"] and len(calls["answer"]) == 1
    assert r.reflection == ["assess: sufficient", "verify: 0 unsupported"]


def test_insufficient_evidence_refines_once_and_merges_chunks():
    verdicts = iter([{"sufficient": False, "missing": "fees"}, {"sufficient": True, "missing": ""}])
    seen = {}

    def answer_capture(q):
        return "Late fees are 2% [Source: FEE-407 v2.0]."

    eng, calls = _engine(lambda q: [EXTRA] if q.startswith("refined") else [CHUNK],
                         lambda q, c: (seen.setdefault("chunks", c), next(verdicts))[1], lambda a, c: [], [answer_capture(None)])
    r = eng.query("late fee?")
    assert calls["retrieve"] == ["late fee?", "refined late fee?"]
    assert {c["id"] for c in seen["chunks"]} == {"c1"}  # first assessment saw only the original hit
    assert r.reflection[:3] == ["assess: insufficient", "refine: refined late fee?", "reassess: sufficient"]
    assert "FEE-407" in r.sources and "SOP-843" in r.sources


def test_still_insufficient_after_refinement_returns_not_found_without_answering():
    eng, calls = _engine(lambda q: [CHUNK], lambda q, c: {"sufficient": False, "missing": "?"}, lambda a, c: [], [])
    r = eng.query("dress code?")
    assert r.response == "Not found in provided documents." and calls["answer"] == []
    assert r.reflection[-1] == "reassess: insufficient"


def test_empty_retrieval_gets_one_refined_retry():
    eng, calls = _engine(lambda q: [CHUNK] if q.startswith("refined") else [],
                         lambda q, c: {"sufficient": bool(c), "missing": q}, lambda a, c: [], ["Refunds take 30 days [Source: SOP-843 v1.2]."])
    r = eng.query("refunds?")
    assert calls["retrieve"] == ["refunds?", "refined refunds?"] and r.sources == ["SOP-843"]


def test_unsupported_claims_trigger_one_regeneration_and_remaining_are_flagged():
    verifies = iter([["claim A"], ["claim B"]])
    eng, calls = _engine(lambda q: [CHUNK], lambda q, c: {"sufficient": True, "missing": ""}, lambda a, c: next(verifies),
                         ["draft with claim A", "second draft with claim B"])
    r = eng.query("refund time?")
    assert len(calls["answer"]) == 2 and "claim A" in calls["answer"][1]  # feedback reaches the regeneration
    assert r.hallucination_flags == ["claim B"]
    assert r.reflection[-1] == "regenerate, reverify: 1 unsupported"


def test_self_rag_off_is_the_plain_pipeline():
    eng, calls = _engine(lambda q: [CHUNK], lambda q, c: 1 / 0, lambda a, c: 1 / 0, ["Refunds take 30 days [Source: SOP-843 v1.2]."])
    eng.self_rag = False
    r = eng.query("refund time?")
    assert r.reflection == [] and len(calls["answer"]) == 1
