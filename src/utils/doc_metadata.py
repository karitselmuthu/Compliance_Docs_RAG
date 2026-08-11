from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

CATEGORIES = ["BILLING", "OPERATIONS", "REGULATORY", "PROCEDURE"]

# Header format expected at the top of a compliance .txt file:
#   document_id: SOP-843
#   title: Refund Processing Procedure
#   category: PROCEDURE
#   effective_date: 2026-01-15
#   version: 1.2
#   author: Compliance Team
_HEADER_LINE = re.compile(r"^\s*([a-zA-Z_]+)\s*:\s*(.+?)\s*$")


@dataclass
class DocMetadata:
    document_id: str
    title: str
    category: str  # BILLING, OPERATIONS, REGULATORY, PROCEDURE
    effective_date: str  # YYYY-MM-DD
    version: str
    author: Optional[str] = None
    checksum: Optional[str] = None


@dataclass
class ChunkMetadata:
    chunk_id: str
    document_id: str
    section_name: str
    page_num: Optional[int] = None
    char_offset: Optional[int] = None


def extract_from_txt(file_path: str) -> DocMetadata:
    """Parse `key: value` header lines at the top of a compliance .txt file."""
    path = Path(file_path)
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if fields:
                break
            continue
        match = _HEADER_LINE.match(line)
        if not match:
            break
        fields[match.group(1).lower()] = match.group(2)

    return DocMetadata(
        document_id=fields.get("document_id", path.stem),
        title=fields.get("title", path.stem),
        category=fields.get("category", ""),
        effective_date=fields.get("effective_date", ""),
        version=fields.get("version", ""),
        author=fields.get("author"),
    )


def save_to_json(metadata: DocMetadata, path: str) -> None:
    Path(path).write_text(json.dumps(asdict(metadata), indent=2))


def load_from_json(path: str) -> DocMetadata:
    data = json.loads(Path(path).read_text())
    return DocMetadata(**data)


def demo() -> None:
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(
            "document_id: SOP-843\n"
            "title: Refund Processing\n"
            "category: PROCEDURE\n"
            "effective_date: 2026-01-15\n"
            "version: 1.2\n\n"
            "Body text follows here.\n"
        )
        path = f.name

    meta = extract_from_txt(path)
    assert meta.document_id == "SOP-843"
    assert meta.category == "PROCEDURE"
    assert meta.version == "1.2"

    out = path + ".json"
    save_to_json(meta, out)
    reloaded = load_from_json(out)
    assert reloaded == meta

    print("doc_metadata self-check passed")


if __name__ == "__main__":
    demo()
