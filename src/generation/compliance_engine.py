from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from src.generation.citation_formatter import CitationFormatter
from src.embedding.vector_store import hits_for_ids
from src.generation import self_rag as reflection
from src.generation.memory import SessionMemory, Turn, contextualize
from src.generation.open_domain import web_answer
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
    chunk_ids: list[str] = field(default_factory=list)  # chunks the answer was built from
    reflection: list[str] = field(default_factory=list)  # self-RAG steps taken, if enabled
    standalone_query: str | None = None  # follow-up rewritten with session context, if it was
    external_answer: str | None = None  # open-domain web answer: NOT company policy, never in citations
    external_sources: list[dict] = field(default_factory=list)  # [{"url", "title"}]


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
        self_rag: bool | None = None,
        assess_fn: Callable = reflection.assess_evidence,
        refine_fn: Callable = reflection.refine_query,
        verify_fn: Callable = reflection.verify_answer,
        memory: SessionMemory | None = None,
        contextualize_fn: Callable = contextualize,
        memory_hits_fn: Callable = hits_for_ids,
        web_fn: Callable = web_answer,
        open_domain: str | None = None,
    ):
        self.top_k = top_k or settings.top_k_results
        self.rerank_top_n = rerank_top_n
        self.retrieve_fn = retrieve_fn
        self.rerank_fn = rerank_fn
        self.answer_fn = answer_fn
        self.hallucination_detector = hallucination_detector or HallucinationDetector()
        self.citation_formatter = citation_formatter or CitationFormatter()
        self.self_rag = settings.self_rag if self_rag is None else self_rag
        self.assess_fn, self.refine_fn, self.verify_fn = assess_fn, refine_fn, verify_fn
        self.memory = memory or SessionMemory()
        self.contextualize_fn, self.memory_hits_fn = contextualize_fn, memory_hits_fn
        self.web_fn = web_fn
        self.open_domain = settings.open_domain if open_domain is None else open_domain

    def _reflect_retrieval(self, query_text: str, chunks: list[dict], k: int, doc_id: str | None, steps: list[str],
                           role: str | None = None):
        """Assess evidence; if insufficient, refine the query once and retrieve again. None = give up."""
        verdict = self.assess_fn(query_text, chunks)
        steps.append(f"assess: {'sufficient' if verdict['sufficient'] else 'insufficient'}")
        if verdict["sufficient"]:
            return chunks
        refined = self.refine_fn(query_text, verdict["missing"])
        steps.append(f"refine: {refined}")
        seen = {c["id"] for c in chunks}
        chunks = chunks + [c for c in self._retrieve(refined, k, doc_id, role) if c["id"] not in seen]
        verdict = self.assess_fn(query_text, chunks)
        steps.append(f"reassess: {'sufficient' if verdict['sufficient'] else 'insufficient'}")
        return chunks if verdict["sufficient"] else None

    def query(self, query_text: str, doc_id: str | None = None, top_k: int | None = None,
              session_id: str | None = None, role: str | None = None) -> QueryResult:
        """Answer a question. With a session_id, follow-ups are rewritten from the session's history
        (contextual retrieval) and the previous turn's chunks are offered again (memory-augmented)."""
        history = self.memory.history(session_id) if session_id else []
        standalone = self.contextualize_fn(query_text, history) if history else query_text
        follow_up = standalone != query_text
        # ponytail: with a role (federated), previous-turn chunks aren't reused: the role could have changed.
        memory_ids = history[-1].chunk_ids if follow_up and not role else []
        result = self._query(standalone, doc_id, top_k, memory_ids, role)
        if follow_up:
            result.standalone_query = standalone
        abstained = "not found in provided documents" in result.response.lower()
        if self.open_domain == "always" or (self.open_domain == "fallback" and abstained):
            external = self.web_fn(standalone)
            if external:
                result.external_answer, result.external_sources = external["answer"], external["sources"]
        if session_id:
            self.memory.append(session_id, Turn(query_text, standalone, result.response, result.chunk_ids))
        return result

    def _memory_chunks(self, query_text: str, ids: list[str], have: set[str], doc_id: str | None) -> list[dict]:
        """Previous turn's chunks re-scored against the standalone question; kept if they clear the rescue floor."""
        where = {"doc_id": doc_id} if doc_id else None
        hits = self.memory_hits_fn(query_text, [i for i in ids if i not in have], where)
        for h in hits:
            h["score"] = round(1.0 - h["distance"], 4)
            h["memory"] = True
        return [h for h in hits if h["score"] >= settings.lexical_rescue_floor]

    def _retrieve(self, query_text: str, k: int, doc_id: str | None, role: str | None) -> list[dict]:
        extra = {"role": role} if role else {}  # injected test retrievers needn't know about roles
        return self.retrieve_fn(query_text, top_k=k, doc_id=doc_id, **extra)

    def _query(self, query_text: str, doc_id: str | None, top_k: int | None, memory_ids: list[str],
               role: str | None = None) -> QueryResult:
        k = top_k or self.top_k
        steps: list[str] = []
        chunks = self._retrieve(query_text, k, doc_id, role)
        if memory_ids:
            chunks = chunks + self._memory_chunks(query_text, memory_ids, {c["id"] for c in chunks}, doc_id)
        if self.self_rag:
            chunks = self._reflect_retrieval(query_text, chunks, k, doc_id, steps, role)
        if not chunks:
            return QueryResult(response="Not found in provided documents.", reflection=steps)

        chunks = self.rerank_fn(chunks, query_text, top_n=self.rerank_top_n)

        result = self.answer_fn(query_text, chunks)
        raw_answer = result["answer"]

        verified_unsupported: list[str] = []
        if self.self_rag:
            unsupported = self.verify_fn(raw_answer, chunks)
            steps.append(f"verify: {len(unsupported)} unsupported")
            if unsupported:
                revision = (
                    f"{query_text}\n\n(Revision: a previous draft made claims the documents do not support: "
                    f"{'; '.join(unsupported)}. Answer again using only what the documents state.)"
                )
                raw_answer = self.answer_fn(revision, chunks)["answer"]
                verified_unsupported = self.verify_fn(raw_answer, chunks)
                steps.append(f"regenerate, reverify: {len(verified_unsupported)} unsupported")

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
            hallucination_flags=hallucination_report.unsupported + verified_unsupported,
            sources=sources,
            chunk_ids=[c["id"] for c in chunks],
            reflection=steps,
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
