from src.generation.citation_formatter import CitationFormatter

CHUNKS = [
    {"id": "c1", "metadata": {"doc_id": "SOP-843"}},
    {"id": "c2", "metadata": {"doc_id": "FEE-407"}},
]


def test_citations_parsed_correctly():
    response = "Refunds take 30 days [Source: SOP-843 v1.2]."
    result = CitationFormatter().format_citations(response, CHUNKS)
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation["doc_id"] == "SOP-843"
    assert citation["version"] == "1.2"
    assert citation["valid"]
    assert citation["chunk_id"] == "c1"


def test_invalid_citations_rejected():
    response = "Refunds take 30 days [Source: FAKE-999 v1.0]."
    result = CitationFormatter().format_citations(response, CHUNKS)
    assert len(result.citations) == 1
    assert result.citations[0]["valid"] is False
    assert result.citations[0]["chunk_id"] is None


def test_format_matches_source_pattern():
    response = "See policy [Source: FEE-407 v2.1] for details."
    result = CitationFormatter().format_citations(response, CHUNKS)
    assert result.citations[0]["text"] == "[Source: FEE-407 v2.1]"


def test_confidence_scales_with_distinct_sources():
    single = CitationFormatter().format_citations("[Source: SOP-843 v1.0]", CHUNKS)
    assert single.confidence == "MEDIUM"

    multi = CitationFormatter().format_citations(
        "[Source: SOP-843 v1.0] and [Source: FEE-407 v2.1]", CHUNKS
    )
    assert multi.confidence == "HIGH"

    none = CitationFormatter().format_citations("No citation here.", CHUNKS)
    assert none.confidence == "LOW"
