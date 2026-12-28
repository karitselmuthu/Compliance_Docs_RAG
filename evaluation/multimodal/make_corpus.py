"""Generate the synthetic multimodal Cedar Vale policies (fictional) into data/multimodal/.

FEE-101: fee amounts are in a ruled table. Its cells are also in the PDF text layer, but flattened; the table
chunk keeps the column structure ("Fee: Late payment fee; Amount: GBP 25").
OPS-102: the quarterly complaint counts exist only as pixels in a bar chart, so only the image description
can answer questions about them.

Run:  .venv/bin/python evaluation/multimodal/make_corpus.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from src.ingestion.pdf_writer import PDFPage, write_pdf  # noqa: E402

OUT = ROOT / "data/multimodal"
HEADER = ["Organisation: Cedar Vale Financial (fictional)", "Version: 1.0", "Status: Active",
          "Effective date: 2026-04-01", "Dataset: Synthetic training policy"]

FEES = [["Fee", "Amount", "Waiver"],
        ["Late payment fee", "GBP 25", "Once per 12 months"],
        ["Returned payment fee", "GBP 15", "None"],
        ["Card replacement fee", "GBP 10", "First replacement free"],
        ["Paper statement fee", "GBP 2 per month", "Customers over 70"]]
QUARTERS = [("Q1", 280), ("Q2", 315), ("Q3", 410), ("Q4", 260)]


def _header(p: PDFPage, title: str, policy_id: str, owner: str) -> float:
    p.text(50, 790, title, 16)
    y = 760
    for line in [f"Policy ID: {policy_id}", *HEADER, f"Owner: {owner}"]:
        p.text(50, y, line, 10)
        y -= 15
    return y - 10


def fee_schedule() -> list[PDFPage]:
    p = PDFPage()
    y = _header(p, "FEE-101 - Customer Fee Schedule", "FEE-101", "Pricing Committee")
    for line in ["1. Scope", "This policy sets the fees charged on personal current accounts.",
                 "2. Requirements", "Charge only the fees in the schedule below, at the amounts shown, and apply",
                 "the waivers listed. Staff may not invent or vary fees."]:
        p.text(50, y, line, 11)
        y -= 16
    p.table(50, y - 10, [190, 130, 170], FEES)
    return [p]


def chart_rgb(w: int = 480, h: int = 300) -> bytes:
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((140, 10), "Complaints received per quarter (2026)", fill="black")
    d.line([(50, 260), (460, 260)], fill="black", width=2)
    d.line([(50, 40), (50, 260)], fill="black", width=2)
    for i, (q, n) in enumerate(QUARTERS):
        x = 80 + i * 95
        top = 260 - int(n / 450 * 200)
        d.rectangle([x, top, x + 55, 258], fill=(40, 70, 140))
        d.text((x + 12, top - 16), str(n), fill="black")
        d.text((x + 18, 268), q, fill="black")
    return img.tobytes()


def complaint_volumes() -> list[PDFPage]:
    p = PDFPage()
    y = _header(p, "OPS-102 - Complaint Volume Monitoring", "OPS-102", "Customer Experience")
    for line in ["1. Scope", "This policy covers quarterly monitoring of complaint volumes.",
                 "2. Requirements", "Customer Experience reviews the quarterly volumes shown in the chart below.",
                 "A quarter above 400 complaints triggers a root-cause review by the Independent Review queue."]:
        p.text(50, y, line, 11)
        y -= 16
    p.image(50, y - 270, 480, 240, 480, 300, chart_rgb())
    return [p]


def main() -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / "FEE-101_v1.0_customer_fee_schedule.pdf", OUT / "OPS-102_v1.0_complaint_volume_monitoring.pdf"]
    write_pdf(paths[0], fee_schedule())
    write_pdf(paths[1], complaint_volumes())
    return paths


if __name__ == "__main__":
    for path in main():
        print(path)
