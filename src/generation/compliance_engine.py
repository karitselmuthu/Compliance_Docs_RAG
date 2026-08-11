from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from src.generation.citation_formatter import CitationFormatter
from src.generation.llm_client import answer_query
from src.guardrails.hallucination_check import HallucinationDetector
from src.retrieval.reranker import rerank
from src.retrieval.retriever import retrieve
from src.utils.config import settings
from src.utils.logger import logger


@dataclass
class QueryResult:
    response: str
    citations: list[dict] = field(default_factory=list)
    confidence: str = "LOW"
    hallucination_flags: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


class ComplianceEngine:
    """Orchestrates retrieve → rerank → generate → hallucination-check → cite.

    retrieve_fn/rerank_fn/answer_fn default to the real pipeline but are
    injectable so tests/demos can run without a populated vector DB or API keys.
    """

    def __init__(
        self,
        top_k: int | None = None,
        rerank_top_n: int = 5,
        retrieve_fn: Callable = retrieve,
        rerank_fn: Callable = rerank,
        answer_fn: Callable = answer_query,
        hallucination_detector: HallucinationDetector | None = None,
        citation_formatter: CitationFormatter | None = None,
    ):
        self.top_k = top_k or settings.top_k_results
        self.rerank_top_n = rerank_top_n
        self.retrieve_fn = retrieve_fn
        self.rerank_fn = rerank_fn
        self.answer_fn = answer_fn
        self.hallucination_detector = hallucination_detector or HallucinationDetector()
        self.citation_formatter = citation_formatter or CitationFormatter()

    def query(self, query_text: str, doc_id: str | None = None, top_k: int | None = None) -> QueryResult:
        chunks = self.retrieve_fn(query_text, top_k=top_k or self.top_k, doc_id=doc_id)
        if not chunks:
            return QueryResult(response="Not found in provided documents.")

        chunks = self.rerank_fn(chunks, query_text, top_n=self.rerank_top_n)

        result = self.answer_fn(query_text, chunks)
        raw_answer = result["answer"]

        hallucination_report = self.hallucination_detector.detect_hallucinations(raw_answer, chunks)
        if hallucination_report.has_hallucinations:
            logger.warning(
                f"Query '{query_text[:60]}' produced {len(hallucination_report.unsupported)} "
                "unsupported sentence(s)"
            )

        formatted = self.citation_formatter.format_citations(raw_answer, chunks)

        sources = sorted({c["metadata"].get("doc_id", "unknown") for c in chunks})

        return QueryResult(
            response=formatted.response,
            citations=formatted.citations,
            confidence=formatted.confidence,
            hallucination_flags=hallucination_report.unsupported,
            sources=sources,
        )


def demo() -> None:
    """Wires the engine with fakes so it runs without API keys or a populated vector DB."""

    class _StubHallucinationDetector:
        def detect_hallucinations(self, response, chunks):
            return type("R", (), {"unsupported": [], "has_hallucinations": False})()

    fake_chunks = [
        {
            "id": "c1",
            "text": "Refunds are processed within 30 days of the request.",
            "metadata": {"doc_id": "SOP-843", "section_name": "Refunds", "version": "1.2"},
            "score": 0.9,
        }
    ]

    engine = ComplianceEngine(
        retrieve_fn=lambda q, top_k=None, doc_id=None: fake_chunks,
        rerank_fn=lambda hits, q, top_n=None: hits,
        answer_fn=lambda q, chunks: {"answer": "Refunds take 30 days [Source: SOP-843 v1.2].", "raw": ""},
        hallucination_detector=_StubHallucinationDetector(),
    )

    result = engine.query("How long do refunds take?")
    assert "Refunds take 30 days" in result.response
    assert result.citations and result.citations[0]["valid"]
    assert result.sources == ["SOP-843"]

    empty_engine = ComplianceEngine(retrieve_fn=lambda q, top_k=None, doc_id=None: [])
    empty = empty_engine.query("Unanswerable question")
    assert empty.response == "Not found in provided documents."

    print("compliance_engine self-check passed")


if __name__ == "__main__":
    demo()
