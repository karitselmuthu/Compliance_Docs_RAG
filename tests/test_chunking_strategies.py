import pytest

from src.ingestion.chunker import chunk_document_with_strategy
from src.ingestion.chunking_strategies import STRATEGIES
from src.ingestion.pdf_loader import PageContent, PDFDocument

# semantic/late need sentence-transformers; agentic works keyless via its fallback
NO_DEP_STRATEGIES = [s for s in STRATEGIES if s not in {"semantic", "late"}]

DOC = PDFDocument(
    file_path="x.txt",
    doc_id="FEE-407",
    total_pages=1,
    pages=[
        PageContent(
            page_number=1,
            text=(
                "## Overview\n"
                "This document defines the late payment fee schedule.\n\n"
                "## Fee Calculation\n"
                "A late payment fee of 2% of the outstanding balance applies to any "
                "invoice not paid within 30 days. The fee is calculated as: "
                "fee = outstanding_balance * 0.02.\n\n"
                "## Waivers\n"
                "Late fees may be waived once per 12-month period for accounts in "
                "good standing."
            ),
            tables=[],
        )
    ],
    metadata={"filename": "FEE-407.txt"},
)


@pytest.mark.parametrize("strategy", NO_DEP_STRATEGIES)
def test_strategy_produces_valid_chunks(strategy):
    chunks = chunk_document_with_strategy(DOC, strategy)
    assert chunks, f"{strategy} produced no chunks"
    assert all(c.doc_id == "FEE-407" for c in chunks)
    assert all(c.metadata["chunking_strategy"] == strategy for c in chunks)
    assert all(c.text.strip() for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # unique ids


def test_structural_strategies_capture_section_headings():
    for strategy in ("document", "hybrid", "context"):
        chunks = chunk_document_with_strategy(DOC, strategy)
        sections = {c.metadata.get("section") for c in chunks}
        assert "Fee Calculation" in sections


def test_hierarchical_flattens_parent_and_child_chunks():
    chunks = chunk_document_with_strategy(DOC, "hierarchical", chunk_size=100, chunk_overlap=20)
    levels = {c.metadata.get("level") for c in chunks}
    assert "parent" in levels
    # children don't get a "level" key (only parents do) — their presence shows up as extra chunks
    assert len(chunks) > sum(1 for c in chunks if c.metadata.get("level") == "parent")


def test_chunk_size_override_changes_output():
    coarse = chunk_document_with_strategy(DOC, "fixed", chunk_size=1000, chunk_overlap=100)
    fine = chunk_document_with_strategy(DOC, "fixed", chunk_size=100, chunk_overlap=20)
    assert len(fine) > len(coarse)


def test_agentic_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    chunks = chunk_document_with_strategy(DOC, "agentic")
    assert chunks
    assert "rule-based" in chunks[0].metadata["note"]
