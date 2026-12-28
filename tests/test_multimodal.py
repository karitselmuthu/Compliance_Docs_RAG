import base64
from types import SimpleNamespace as NS

import pdfplumber
import pytest
from PIL import Image, ImageDraw

from src.ingestion import multimodal
from src.ingestion.pdf_writer import PDFPage, write_pdf


@pytest.fixture
def pdf(tmp_path):
    img = Image.new("RGB", (120, 80), "white")
    ImageDraw.Draw(img).rectangle([10, 30, 30, 75], fill="navy")
    p = PDFPage()
    p.text(50, 800, "Policy ID: TST-777", 12)
    p.text(50, 785, "Version: 2.0", 10)
    y = p.table(50, 760, [150, 100], [["Fee", "Amount"], ["Late payment", "GBP 25"], ["Card", "GBP 10"]])
    p.image(50, y - 140, 180, 120, 120, 80, img.tobytes())
    path = tmp_path / "TST-777.pdf"
    write_pdf(path, [p])
    return path


def test_pdf_writer_round_trips_text_table_and_image(pdf):
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[0]
        assert "Policy ID: TST-777" in page.extract_text()
        assert page.extract_tables() == [[["Fee", "Amount"], ["Late payment", "GBP 25"], ["Card", "GBP 10"]]]
        assert len(page.images) == 1


def test_table_rows_keep_their_column_names():
    assert multimodal.table_to_text([["Fee", "Amount"], ["Late payment", "GBP 25"], ["", None]]) == "Fee: Late payment; Amount: GBP 25"


def test_build_chunks_has_text_table_and_described_image(pdf):
    seen = []
    chunks = multimodal.build_chunks(pdf, describe_fn=lambda png: seen.append(png) or "Bar chart: Q3 highest (410)")
    assert [c.metadata["modality"] for c in chunks] == ["text", "table", "image"]
    assert {c.doc_id for c in chunks} == {"TST-777"} and chunks[0].metadata["version"] == "2.0"
    assert "Amount: GBP 25" in chunks[1].text
    assert chunks[2].text.endswith("Bar chart: Q3 highest (410)")
    assert len(seen) == 1 and seen[0].startswith(b"\x89PNG")  # a real cropped PNG reaches the vision step
    assert len({c.chunk_id for c in chunks}) == 3


def test_ingest_replaces_the_policys_chunks(pdf, monkeypatch):
    calls = []
    monkeypatch.setattr("src.embedding.vector_store.delete_document", lambda d: calls.append(("delete", d)))
    monkeypatch.setattr("src.embedding.vector_store.upsert_chunks", lambda cs: calls.append(("upsert", len(cs))))
    multimodal.ingest_pdf(pdf, describe_fn=lambda png: "chart")
    assert calls == [("delete", "TST-777"), ("upsert", 3)]


def test_vision_request_sends_the_image_as_a_data_url(monkeypatch):
    sent = {}
    fake = NS(responses=NS(create=lambda **kw: sent.update(kw) or NS(output_text=" A bar chart. ")))
    monkeypatch.setattr("src.generation.llm_client._get_client", lambda: fake)
    assert multimodal.describe_image(b"\x89PNGdata") == "A bar chart."
    content = sent["input"][0]["content"]
    assert content[0]["type"] == "input_text" and content[1]["type"] == "input_image"
    assert content[1]["image_url"] == "data:image/png;base64," + base64.b64encode(b"\x89PNGdata").decode()
    assert sent["store"] is False


def test_shipped_multimodal_corpus_is_readable():
    fee = multimodal.build_chunks("data/multimodal/FEE-101_v1.0_customer_fee_schedule.pdf", describe_fn=lambda p: "x")
    ops = multimodal.build_chunks("data/multimodal/OPS-102_v1.0_complaint_volume_monitoring.pdf", describe_fn=lambda p: "x")
    assert [c.metadata["modality"] for c in fee] == ["text", "table"]
    assert [c.metadata["modality"] for c in ops] == ["text", "image"]
    assert "410" not in ops[0].text  # chart values only exist in the image
