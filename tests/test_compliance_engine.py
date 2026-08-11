from src.generation.compliance_engine import ComplianceEngine

FAKE_CHUNKS = [
    {
        "id": "c1",
        "text": "Refunds are processed within 30 days of the request.",
        "metadata": {"doc_id": "SOP-843", "section_name": "Refunds", "version": "1.2"},
        "score": 0.9,
    },
    {
        "id": "c2",
        "text": "Late fees are 2% of the outstanding balance.",
        "metadata": {"doc_id": "FEE-407", "section_name": "Fees", "version": "2.0"},
        "score": 0.8,
    },
]


class _NoHallucinations:
    def detect_hallucinations(self, response, chunks):
        return type("R", (), {"unsupported": [], "has_hallucinations": False})()


class _AllHallucinations:
    def detect_hallucinations(self, response, chunks):
        return type("R", (), {"unsupported": ["fabricated claim"], "has_hallucinations": True})()


def _engine(**overrides):
    defaults = dict(
        retrieve_fn=lambda q, top_k=None, doc_id=None: FAKE_CHUNKS,
        rerank_fn=lambda hits, q, top_n=None: hits,
        answer_fn=lambda q, chunks: {
            "answer": "Refunds take 30 days [Source: SOP-843 v1.2].",
            "raw": "",
        },
        hallucination_detector=_NoHallucinations(),
    )
    defaults.update(overrides)
    return ComplianceEngine(**defaults)


def test_query_returns_response_with_citations():
    result = _engine().query("How long do refunds take?")
    assert "Refunds take 30 days" in result.response
    assert result.citations and result.citations[0]["valid"]
    assert result.confidence in {"MEDIUM", "HIGH"}


def test_no_hits_returns_not_found():
    engine = _engine(retrieve_fn=lambda q, top_k=None, doc_id=None: [])
    result = engine.query("Unanswerable question")
    assert result.response == "Not found in provided documents."
    assert result.citations == []


def test_hallucinations_are_surfaced():
    engine = _engine(hallucination_detector=_AllHallucinations())
    result = engine.query("How long do refunds take?")
    assert result.hallucination_flags == ["fabricated claim"]


def test_top_k_is_forwarded_to_retriever():
    seen = {}

    def spy_retrieve(query, top_k=None, doc_id=None):
        seen["top_k"] = top_k
        return FAKE_CHUNKS

    engine = _engine(retrieve_fn=spy_retrieve)
    engine.query("q", top_k=3)
    assert seen["top_k"] == 3


def test_citations_match_retrieved_chunks():
    engine = _engine(
        answer_fn=lambda q, chunks: {
            "answer": "See fees [Source: FEE-407 v2.0].",
            "raw": "",
        }
    )
    result = engine.query("What are late fees?")
    assert result.citations[0]["chunk_id"] == "c2"
    assert result.sources == ["FEE-407", "SOP-843"]
