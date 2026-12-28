"""Minimal PDF writer (stdlib + zlib): text lines, ruled tables and RGB images.

Enough to generate synthetic multimodal policy PDFs that pdfplumber can read back (text layer, ruled tables it
detects, image XObjects). Not a general PDF library.
"""
from __future__ import annotations

import zlib
from pathlib import Path


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PDFPage:
    """Coordinates in points, origin bottom-left (A4 = 595 x 842)."""

    def __init__(self, width: float = 595, height: float = 842):
        self.width, self.height = width, height
        self.ops: list[str] = []
        self.images: list[tuple[int, int, bytes]] = []  # (w, h, raw RGB)

    def text(self, x: float, y: float, s: str, size: float = 11) -> None:
        self.ops.append(f"BT /F1 {size} Tf {x} {y} Td ({_esc(s)}) Tj ET")

    def table(self, x: float, y_top: float, col_widths: list[float], rows: list[list[str]],
              row_height: float = 20, size: float = 10) -> float:
        """Draw a ruled table; returns the y below it."""
        for r, row in enumerate(rows):
            y = y_top - (r + 1) * row_height
            cx = x
            for w, cell in zip(col_widths, row):
                self.ops.append(f"{cx} {y} {w} {row_height} re S")
                self.text(cx + 4, y + 6, cell, size)
                cx += w
        return y_top - len(rows) * row_height

    def image(self, x: float, y: float, w: float, h: float, px_w: int, px_h: int, rgb: bytes) -> None:
        self.images.append((px_w, px_h, rgb))
        self.ops.append(f"q {w} 0 0 {h} {x} {y} cm /Im{len(self.images)} Do Q")


def write_pdf(path: str | Path, pages: list[PDFPage]) -> None:
    objs: list[bytes] = []

    def add(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    # object number the /Pages node will get, after every page's image, content and page objects
    pages_id = len(objs) + 1 + sum(2 + len(p.images) for p in pages)
    kids = []
    for p in pages:
        img_refs = []
        for i, (pw, ph, rgb) in enumerate(p.images, 1):
            data = zlib.compress(rgb)
            img = add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
                      b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n" % (pw, ph, len(data))
                      + data + b"\nendstream")
            img_refs.append(f"/Im{i} {img} 0 R")
        content = "\n".join(p.ops).encode("latin-1")
        stream = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        res = f"<< /Font << /F1 {font} 0 R >> /XObject << {' '.join(img_refs)} >> >>"
        kids.append(add(f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {p.width} {p.height}] "
                        f"/Resources {res} /Contents {stream} 0 R >>".encode()))
    got = add(f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode())
    if got != pages_id:
        raise RuntimeError("pdf_writer: object numbering mismatch")
    catalog = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, catalog, xref)
    Path(path).write_bytes(bytes(out))
