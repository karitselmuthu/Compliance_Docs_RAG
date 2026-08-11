from __future__ import annotations

from dataclasses import dataclass

from src.ingestion import chunking_strategies
from src.ingestion.pdf_loader import PDFDocument
from src.utils.logger import logger

DEFAULT_CHUNK_SIZE = 2000     # characters — compliance sections run longer than statement pages
DEFAULT_CHUNK_OVERLAP = 300   # characters — preserve cross-references between sections
_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", " "]


@dataclass
class Chunk:
    chunk_id: str           # "{doc_id}_p{page}_c{index}"
    doc_id: str
    page_number: int
    text: str
    metadata: dict


def _split_text(text: str, chunk_size: int, overlap: int) -> list[tuple[int, str]]:
    """Slide a window over text, preferring to split at section headers, then line/word boundaries.

    Returns (start_offset, chunk_text) pairs.
    """
    if len(text) <= chunk_size:
        return [(0, text)]

    chunks: list[tuple[int, str]] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            for sep in _SEPARATORS:
                split_at = text.rfind(sep, start, end)
                # Require the split to leave more than `overlap` chars of progress,
                # otherwise the next window's start won't advance past this one
                # (e.g. a lone header keeps getting re-selected → infinite loop).
                if split_at > start + overlap:
                    end = split_at
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append((start, piece))
        start = end - overlap
    return chunks


def _section_name(text: str, chunk_start: int) -> str:
    """Nearest preceding markdown heading, if any."""
    preceding = text[:chunk_start]
    last_heading = None
    for line in preceding.splitlines():
        if line.startswith("#"):
            last_heading = line.lstrip("#").strip()
    return last_heading or ""


def chunk_document(
    doc: PDFDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Split every page in the document into overlapping text chunks.
    Each chunk carries metadata for source attribution.
    """
    logger.info(
        f"Chunking document {doc.doc_id} "
        f"(chunk_size={chunk_size}, overlap={overlap})"
    )
    chunks: list[Chunk] = []

    for page in doc.pages:
        if not page.text.strip():
            continue
        page_chunks = _split_text(page.text, chunk_size, overlap)
        for idx, (offset, text) in enumerate(page_chunks):
            chunk_id = f"{doc.doc_id}_p{page.page_number}_c{idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    page_number=page.page_number,
                    text=text,
                    metadata={
                        "doc_id": doc.doc_id,
                        "filename": doc.metadata.get("filename", ""),
                        "page_number": page.page_number,
                        "chunk_index": idx,
                        "section_name": _section_name(page.text, offset),
                        "char_offset": offset,
                    },
                )
            )

    logger.info(f"  → {len(chunks)} chunks produced")
    return chunks


def _flatten_leaves(strategy_chunks: list[dict]) -> list[dict]:
    """Same flattening chunking_strategies._finalize does for stats, exposed here
    because ingestion needs the actual leaf chunks, not just their count."""
    leaves: list[dict] = []
    for c in strategy_chunks:
        leaves.append(c)
        if c.get("children"):
            leaves.extend(c["children"])
    return leaves


def chunk_document_with_strategy(
    doc: PDFDocument,
    strategy: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Chunk every page using one of the ten strategies in chunking_strategies.py,
    converting its generic ChunkingResult into this project's Chunk dataclass so
    downstream ingestion (vector_store.upsert_chunks) doesn't need to know which
    strategy produced the text.
    """
    source_name = doc.metadata.get("filename", doc.doc_id)
    logger.info(f"Chunking document {doc.doc_id} with strategy='{strategy}'")
    chunks: list[Chunk] = []

    for page in doc.pages:
        if not page.text.strip():
            continue
        result = chunking_strategies.chunk(strategy, page.text, chunk_size, chunk_overlap, source_name)
        for idx, leaf in enumerate(_flatten_leaves(result["chunks"])):
            chunk_id = f"{doc.doc_id}_p{page.page_number}_c{idx}"
            metadata = {
                "doc_id": doc.doc_id,
                "filename": source_name,
                "page_number": page.page_number,
                "chunk_index": idx,
                "chunking_strategy": strategy,
                **leaf["metadata"],
            }
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    page_number=page.page_number,
                    text=leaf["text"],
                    metadata=metadata,
                )
            )

    logger.info(f"  → {len(chunks)} chunks produced ({strategy})")
    return chunks


def demo() -> None:
    from src.ingestion.pdf_loader import PageContent

    body = ("## Section One\n" + ("alpha " * 400)) + ("\n## Section Two\n" + ("beta " * 400))
    doc = PDFDocument(
        file_path="x.txt",
        doc_id="TEST-1",
        total_pages=1,
        pages=[PageContent(page_number=1, text=body, tables=[])],
        metadata={"filename": "x.txt"},
    )

    chunks = chunk_document(doc, chunk_size=2000, overlap=300)
    assert len(chunks) >= 2
    assert all(c.metadata["doc_id"] == "TEST-1" for c in chunks)
    assert chunks[0].metadata["section_name"] == ""  # chunk 0 starts at the heading itself
    assert any(c.metadata["section_name"] == "Section Two" for c in chunks)

    short_doc = PDFDocument(
        file_path="y.txt", doc_id="TEST-2", total_pages=1,
        pages=[PageContent(page_number=1, text="short body", tables=[])],
        metadata={"filename": "y.txt"},
    )
    assert len(chunk_document(short_doc)) == 1

    # Strategies that need no external ML deps or API keys (semantic/late need
    # sentence-transformers; agentic works keyless via its rule-based fallback).
    no_dep_strategies = [
        "fixed", "recursive", "document", "agentic",
        "context", "sliding", "hierarchical", "hybrid",
    ]
    for strategy in no_dep_strategies:
        strategy_chunks = chunk_document_with_strategy(doc, strategy)
        assert strategy_chunks, f"{strategy} produced no chunks"
        assert all(c.metadata["chunking_strategy"] == strategy for c in strategy_chunks)
        assert all(c.metadata["doc_id"] == "TEST-1" for c in strategy_chunks)
        # chunk_ids must be unique within the document
        assert len({c.chunk_id for c in strategy_chunks}) == len(strategy_chunks)

    hierarchical_chunks = chunk_document_with_strategy(doc, "hierarchical", chunk_size=400, chunk_overlap=50)
    assert len(hierarchical_chunks) > 1  # parents + flattened children both present

    print("chunker self-check passed")


if __name__ == "__main__":
    demo()
