from __future__ import annotations

import re
from dataclasses import dataclass, field

_CITATION_RE = re.compile(r"\[Source:\s*([^\]]+?)\s*v([0-9][\w.]*)\]", re.IGNORECASE)


@dataclass
class FormattedResponse:
    response: str
    citations: list[dict] = field(default_factory=list)
    confidence: str = "LOW"


class CitationFormatter:
    """Validates [Source: doc_section vX.Y] citations against the chunks actually retrieved."""

    def format_citations(self, response: str, chunks: list[dict]) -> FormattedResponse:
        by_doc_id: dict[str, dict] = {}
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            doc_id = meta.get("doc_id", "")
            if doc_id:
                by_doc_id.setdefault(doc_id, chunk)

        citations = []
        for match in _CITATION_RE.finditer(response):
            doc_section, version = match.group(1), match.group(2)
            doc_id = doc_section.split("_")[0].strip()
            chunk = by_doc_id.get(doc_id)
            citations.append(
                {
                    "text": match.group(0),
                    "doc_id": doc_id,
                    "version": version,
                    "valid": chunk is not None,
                    "chunk_id": chunk.get("id") if chunk else None,
                }
            )

        confidence = self._confidence(citations, chunks)
        return FormattedResponse(response=response, citations=citations, confidence=confidence)

    @staticmethod
    def _confidence(citations: list[dict], chunks: list[dict]) -> str:
        valid = [c for c in citations if c["valid"]]
        if not valid:
            return "LOW"
        distinct_docs = {c["doc_id"] for c in valid}
        return "HIGH" if len(distinct_docs) > 1 else "MEDIUM"


def demo() -> None:
    formatter = CitationFormatter()
    chunks = [{"id": "c1", "metadata": {"doc_id": "SOP-843"}}]

    response = "Refunds take 30 days [Source: SOP-843 v1.2]."
    result = formatter.format_citations(response, chunks)
    assert len(result.citations) == 1
    assert result.citations[0]["valid"]
    assert result.confidence == "MEDIUM"

    fabricated = "Refunds take 30 days [Source: FAKE-999 v1.0]."
    result2 = formatter.format_citations(fabricated, chunks)
    assert not result2.citations[0]["valid"]
    assert result2.confidence == "LOW"

    no_citation = formatter.format_citations("No citations here.", chunks)
    assert no_citation.citations == []
    assert no_citation.confidence == "LOW"

    print("citation_formatter self-check passed")


if __name__ == "__main__":
    demo()
