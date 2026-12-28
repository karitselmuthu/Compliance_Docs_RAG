from types import SimpleNamespace as NS

from src.generation import open_domain
from src.generation.compliance_engine import ComplianceEngine


def _web_response(text, *urls):
    anns = [NS(type="url_citation", url=u, title=f"title {u}") for u in urls]
    return NS(output=[NS(type="web_search_call"),
                      NS(type="message", content=[NS(type="output_text", text=text, annotations=anns)])])


def test_parses_text_and_dedupes_url_citations():
    r = open_domain.parse_web_response(_web_response("SAR thresholds vary.", "https://a.gov/x", "https://a.gov/x", "https://b.org"))
    assert r == {"answer": "SAR thresholds vary.",
                 "sources": [{"url": "https://a.gov/x", "title": "title https://a.gov/x"}, {"url": "https://b.org", "title": "title https://b.org"}]}


def test_web_failure_returns_none():
    def boom(q):
        raise RuntimeError("no web")
    assert open_domain.web_answer("q", respond_fn=boom) is None
    assert open_domain.web_answer("q", respond_fn=lambda q: _web_response("  ")) is None


def test_allowed_domains_become_a_filter(monkeypatch):
    monkeypatch.setattr(open_domain.settings, "open_domain_allowed_domains", "fca.org.uk, fincen.gov")
    assert open_domain._web_tool() == {"type": "web_search", "filters": {"allowed_domains": ["fca.org.uk", "fincen.gov"]}}
    monkeypatch.setattr(open_domain.settings, "open_domain_allowed_domains", "")
    assert open_domain._web_tool() == {"type": "web_search"}


class _NoFlags:
    def detect_hallucinations(self, response, chunks):
        return type("R", (), {"unsupported": [], "has_hallucinations": False})()


CHUNK = {"id": "c1", "text": "t", "metadata": {"doc_id": "AML-001", "version": "1.0"}, "score": 0.6}


def _engine(mode, retrieved, web_calls):
    return ComplianceEngine(
        retrieve_fn=lambda q, top_k=None, doc_id=None: retrieved,
        rerank_fn=lambda h, q, top_n=None: h,
        answer_fn=lambda q, c: {"answer": "Escalate within one business day [Source: AML-001 v1.0].", "raw": ""},
        hallucination_detector=_NoFlags(), self_rag=False, open_domain=mode,
        web_fn=lambda q: web_calls.append(q) or {"answer": "Regulators set SAR rules.", "sources": [{"url": "https://x.gov", "title": "X"}]},
    )


def test_fallback_searches_web_only_when_internal_answer_is_not_found():
    calls = []
    r = _engine("fallback", [], calls).query("What is the SAR threshold amount?")
    assert r.response == "Not found in provided documents."  # abstention contract unchanged
    assert r.external_answer == "Regulators set SAR rules." and r.external_sources[0]["url"] == "https://x.gov"
    assert r.citations == []  # web never becomes a policy citation

    calls.clear()
    r = _engine("fallback", [CHUNK], calls).query("When must alerts be escalated?")
    assert calls == [] and r.external_answer is None


def test_always_adds_web_without_touching_the_policy_answer():
    calls = []
    r = _engine("always", [CHUNK], calls).query("When must alerts be escalated?")
    assert calls == ["When must alerts be escalated?"]
    assert "AML-001" in r.response and r.sources == ["AML-001"] and r.external_answer


def test_off_never_calls_the_web():
    calls = []
    _engine("off", [], calls).query("anything")
    assert calls == []
