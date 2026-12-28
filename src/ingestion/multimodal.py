"""Multimodal RAG: index a PDF's text, tables and images so all three can be retrieved.

  text   -> the page text, as extracted by load_pdf (pdfplumber)
  tables -> each table rendered as "header: value" rows, so cell values are searchable in context
  images -> each image cropped from the page and described by the vision model (REFLECTION_MODEL)

Every part becomes a text chunk (the description stands in for the image), so all retrieval modes work on it.
Chunks carry metadata modality = text | table | image and the page number, and cite as the policy's doc_id.

Run:  .venv/bin/python -m src.ingestion.multimodal data/multimodal/*.pdf
"""
from __future__ import annotations

import base64
import io
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pdfplumber

from src.ingestion.chunker import Chunk
from src.ingestion.pdf_loader import load_pdf
from src.utils.config import settings
from src.utils.logger import logger

VISION_PROMPT = (
    "This image is from a compliance policy document. Describe it for search: say what kind of figure it is, "
    "its title and axes, and list every label and value shown exactly. Do not interpret beyond what is shown."
)
_HEADER = re.compile(r"^(Policy ID|Version|Effective date):\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def table_to_text(table: list[list[str]]) -> str:
    """Rows as 'Header: value; Header: value' so each value is embedded with its column name."""
    rows = [[(c or "").strip() for c in r] for r in table if any((c or "").strip() for c in r)]
    if len(rows) < 2:
        return " | ".join(rows[0]) if rows else ""
    header, body = rows[0], rows[1:]
    return "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in body)


def page_images(pdf_path: Path) -> list[tuple[int, bytes]]:
    """(page_number, PNG bytes) for every image, cropped from the rendered page."""
    out = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for im in page.images:
                bbox = (max(im["x0"], 0), max(im["top"], 0), min(im["x1"], page.width), min(im["bottom"], page.height))
                buf = io.BytesIO()
                page.crop(bbox).to_image(resolution=150).original.save(buf, format="PNG")
                out.append((page.page_number, buf.getvalue()))
    return out


def describe_image(png: bytes) -> str:
    from src.generation.llm_client import _get_client

    extra = {"reasoning": {"effort": settings.reflection_reasoning_effort}} if settings.reflection_reasoning_effort else {}
    response = _get_client().responses.create(
        model=settings.reflection_model, store=False, max_output_tokens=settings.reflection_max_tokens,
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": VISION_PROMPT},
            {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode(), "detail": "auto"},
        ]}],
        **extra,
    )
    return response.output_text.strip()


def build_chunks(pdf_path: str | Path, describe_fn: Callable[[bytes], str] = describe_image) -> list[Chunk]:
    path = Path(pdf_path)
    doc = load_pdf(path)
    full_text = "\n".join(p.text for p in doc.pages)
    fields = {m.group(1).lower(): m.group(2) for m in _HEADER.finditer(full_text)}
    doc_id = fields.get("policy id", doc.doc_id)
    base = {
        "doc_id": doc_id, "version": fields.get("version", "1.0"), "effective_date": fields.get("effective date", ""),
        "filename": path.name, "category": "OPERATIONS",
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    chunks: list[Chunk] = []

    def add(page: int, kind: str, text: str) -> None:
        if text.strip():
            idx = len(chunks)
            chunks.append(Chunk(chunk_id=f"{doc_id}_p{page}_{kind}{idx}", doc_id=doc_id, page_number=page,
                                text=text.strip(), metadata={**base, "modality": kind, "page_number": page, "chunk_index": idx}))

    for p in doc.pages:
        add(p.page_number, "text", p.text)
        for t in p.tables:
            add(p.page_number, "table", f"Table from {doc_id} (page {p.page_number}):\n{table_to_text(t)}")
    for page_no, png in page_images(path):
        add(page_no, "image", f"Figure from {doc_id} (page {page_no}): {describe_fn(png)}")
    logger.info(f"Multimodal {path.name}: {[c.metadata['modality'] for c in chunks]}")
    return chunks


def ingest_pdf(pdf_path: str | Path, describe_fn: Callable[[bytes], str] = describe_image) -> list[Chunk]:
    """Replace the policy's chunks with fresh text, table and image chunks."""
    from src.embedding.vector_store import delete_document, upsert_chunks

    chunks = build_chunks(pdf_path, describe_fn)
    if chunks:
        delete_document(chunks[0].doc_id)
        upsert_chunks(chunks)
    return chunks


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(arg, [c.metadata["modality"] for c in ingest_pdf(arg)])
