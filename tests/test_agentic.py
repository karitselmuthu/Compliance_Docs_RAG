import json
from types import SimpleNamespace as NS

from src.retrieval import agentic, retriever


def _call(cid, name, **args):
    return NS(type="function_call", call_id=cid, name=name, arguments=json.dumps(args))


def _done():
    return NS(output=[NS(type="message")])


def _hit(i, doc, score):
    return {"id": i, "text": f"passage {i}", "metadata": {"doc_id": doc}, "score": score}


def _run(script, store=None, **kw):
    """script: list of response outputs; returns (evidence, trace, retrieve calls, inputs sent)."""
    store = store or {}
    calls, sent = [], []
    responses = iter(script)

    def respond(items):
        sent.append([dict(i) if isinstance(i, dict) else i for i in items])
        return next(responses)

    def retrieve_fn(q, k, doc_id=None, mode=None):
        calls.append((q, mode))
        return [dict(h) for h in store.get(q, [])]

    ev, trace = agentic.agentic_retrieve("q?", retrieve_fn, 10, respond_fn=respond,
                                         related_fn=kw.get("related", lambda d: [("CMP-001", "BCP-001 references CMP-001")]),
                                         glossary_fn=kw.get("glossary", lambda t: ["temporary privileged access"]))
    return ev, trace, calls, sent


def test_agent_tool_calls_build_evidence_and_feed_results_back():
    script = [NS(output=[_call("c1", "glossary_lookup", term="admin rights")]),
              NS(output=[_call("c2", "search_policies", query="temporary privileged access", strategy="hybrid")]),
              _done()]
    ev, trace, calls, sent = _run(script, {"temporary privileged access": [_hit("i1", "IAM-001", 0.6)]})
    assert calls == [("temporary privileged access", "hybrid")]
    assert [h["metadata"]["doc_id"] for h in ev] == ["IAM-001"]
    assert trace[0].startswith("glossary_lookup")
    last = sent[-1]  # stateless continuation: call + output pairs resent, outputs carry the call_id
    outputs = [i for i in last if isinstance(i, dict) and i.get("type") == "function_call_output"]
    assert [o["call_id"] for o in outputs] == ["c1", "c2"]
    assert json.loads(outputs[1]["output"])[0]["doc_id"] == "IAM-001"


def test_evidence_merges_searches_dedupes_and_keeps_best_score():
    script = [NS(output=[_call("a", "search_policies", query="x", strategy="standard"),
                         _call("b", "search_policies", query="y", strategy="hyde")]), _done()]
    store = {"x": [_hit("c1", "BCP-001", 0.4)], "y": [_hit("c1", "BCP-001", 0.7), _hit("c2", "CMP-001", 0.5)]}
    ev, *_ = _run(script, store)
    assert [(h["id"], h["score"]) for h in ev] == [("c1", 0.7), ("c2", 0.5)]


def test_step_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(agentic.settings, "agent_max_steps", 2)
    script = [NS(output=[_call(str(i), "related_policies", doc_id="BCP-001")]) for i in range(5)]
    _, trace, _, sent = _run(script)
    assert len(sent) == 2 and "stopped at AGENT_MAX_STEPS=2" in trace
    assert trace[-1] == "fallback: standard"  # gathered nothing, so standard retrieval runs


def test_falls_back_to_standard_when_agent_gathers_nothing():
    ev, trace, calls, _ = _run([_done()], {"q?": [_hit("s", "AML-001", 0.5)]})
    assert calls == [("q?", "standard")] and trace[-1] == "fallback: standard" and ev[0]["id"] == "s"


def test_agent_error_falls_back_to_standard():
    def boom(items):
        raise RuntimeError("API down")
    calls = []
    ev, trace = agentic.agentic_retrieve("q?", lambda q, k, d=None, mode=None: calls.append(mode) or [], 10, respond_fn=boom)
    assert calls == ["standard"] and "error: RuntimeError" in trace


def test_bad_arguments_and_unknown_strategy_are_safe():
    script = [NS(output=[NS(type="function_call", call_id="z", name="search_policies", arguments="{not json")]),
              NS(output=[_call("y", "search_policies", query="q2", strategy="drop table")]), _done()]
    _, _, calls, _ = _run(script)
    assert ("q2", "standard") in calls  # unknown strategy -> standard


def test_retrieve_dispatches_agentic(monkeypatch):
    monkeypatch.setattr(retriever, "agentic_retrieve", lambda q, fn, k, doc_id: (["hit"], ["trace"]))
    assert retriever.retrieve("q?", mode="agentic") == ["hit"]
