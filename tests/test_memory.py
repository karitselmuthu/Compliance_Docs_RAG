import pytest
from pydantic import ValidationError

from src.api.models import QueryRequest
from src.generation import memory
from src.generation.compliance_engine import ComplianceEngine
from src.generation.memory import SessionMemory, Turn

REC = {"id": "REC-001_c0", "text": "Keep complaint records three years.", "metadata": {"doc_id": "REC-001", "version": "1.0"}, "score": 0.6}
CMP = {"id": "CMP-001_c0", "text": "Acknowledge within two business days.", "metadata": {"doc_id": "CMP-001", "version": "1.0"}, "score": 0.6}


class _NoFlags:
    def detect_hallucinations(self, response, chunks):
        return type("R", (), {"unsupported": [], "has_hallucinations": False})()


# --- SessionMemory -----------------------------------------------------------

def test_sessions_are_isolated():
    m = SessionMemory(max_turns=5, max_sessions=10)
    m.append("alice", Turn("q1", "q1", "a1"))
    assert [t.question for t in m.history("alice")] == ["q1"]
    assert m.history("bob") == []


def test_turn_and_session_limits():
    m = SessionMemory(max_turns=2, max_sessions=2)
    for i in range(3):
        m.append("s1", Turn(f"q{i}", f"q{i}", "a"))
    assert [t.question for t in m.history("s1")] == ["q1", "q2"]
    m.append("s2", Turn("x", "x", "a"))
    m.append("s3", Turn("y", "y", "a"))  # evicts the least recently used session (s1)
    assert m.history("s1") == [] and m.history("s3")


@pytest.mark.parametrize("bad", ["", "a b", "x" * 65, "../etc", "id;drop"])
def test_invalid_session_ids_rejected(bad):
    with pytest.raises(ValueError):
        SessionMemory().append(bad, Turn("q", "q", "a"))
    with pytest.raises(ValidationError):
        QueryRequest(query="q", session_id=bad)


# --- contextualize -------------------------------------------------------------

def test_follow_up_gate():
    assert memory.looks_follow_up("What about the deadline for it?")
    assert memory.looks_follow_up("And for loans?")
    assert memory.looks_follow_up("Retention period?")  # very short
    assert not memory.looks_follow_up("How long are closed complaint case records retained?")


def test_contextualize_needs_history_and_a_follow_up():
    hist = [Turn("How long are complaint records kept?", "How long are complaint records kept?", "Three years.")]
    boom = lambda s, u: 1 / 0
    assert memory.contextualize("what about it?", [], llm_fn=boom) == "what about it?"
    assert memory.contextualize("Who approves privileged access to applications?", hist, llm_fn=boom).startswith("Who")
    seen = {}
    out = memory.contextualize("And when is it acknowledged?", hist,
                               llm_fn=lambda s, u: seen.setdefault("u", u) and "When is a complaint acknowledged?")
    assert out == "When is a complaint acknowledged?" and "complaint records kept" in seen["u"]


# --- engine ----------------------------------------------------------------------

def _engine(retrieved, rewrite="When is a complaint acknowledged?", memory_hits=()):
    calls = {"retrieve": [], "answer": [], "memory_ids": []}

    def memory_hits_fn(q, ids, where):
        calls["memory_ids"].append(ids)
        return [dict(h) for h in memory_hits]

    eng = ComplianceEngine(
        retrieve_fn=lambda q, top_k=None, doc_id=None: calls["retrieve"].append(q) or [dict(c) for c in retrieved.pop(0)],
        rerank_fn=lambda h, q, top_n=None: h,
        answer_fn=lambda q, c: calls["answer"].append(q) or {"answer": "Answer [Source: REC-001 v1.0].", "raw": ""},
        hallucination_detector=_NoFlags(), self_rag=False,
        contextualize_fn=lambda q, h: rewrite if h else q,
        memory_hits_fn=memory_hits_fn,
    )
    return eng, calls


def test_follow_up_is_rewritten_for_retrieval_and_answer_and_reuses_memory_chunks():
    eng, calls = _engine([[REC], [CMP]], memory_hits=[dict(REC, distance=0.5)])
    eng.query("How long are complaint records kept?", session_id="s1")
    r = eng.query("And when is it acknowledged?", session_id="s1")
    assert calls["retrieve"][1] == calls["answer"][1] == "When is a complaint acknowledged?"
    assert r.standalone_query == "When is a complaint acknowledged?"
    assert calls["memory_ids"] == [["REC-001_c0"]]  # previous turn's chunks offered again
    assert r.chunk_ids == ["CMP-001_c0", "REC-001_c0"]


def test_low_scoring_memory_chunks_are_dropped(monkeypatch):
    monkeypatch.setattr("src.generation.compliance_engine.settings.lexical_rescue_floor", 0.2)
    eng, calls = _engine([[REC], [CMP]], memory_hits=[dict(REC, distance=0.95)])  # score 0.05
    eng.query("How long are complaint records kept?", session_id="s1")
    assert eng.query("And when is it acknowledged?", session_id="s1").chunk_ids == ["CMP-001_c0"]


def test_not_found_turns_are_remembered_and_sessions_stay_separate():
    eng, calls = _engine([[], [CMP]])
    eng.query("Dress code?", session_id="a")
    assert [t.answer for t in eng.memory.history("a")] == ["Not found in provided documents."]
    r = eng.query("Dress code?", session_id="b")  # new session: no history, no rewrite
    assert r.standalone_query is None and calls["retrieve"] == ["Dress code?", "Dress code?"]


def test_no_session_means_no_memory():
    eng, calls = _engine([[REC], [REC]])
    eng.query("q1?")
    r = eng.query("and it?")
    assert r.standalone_query is None and calls["memory_ids"] == []
