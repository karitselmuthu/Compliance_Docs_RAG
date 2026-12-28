"""Streaming RAG: watch the document folder and keep the index fresh (event-driven re-indexing).

Not "streaming the LLM's output": documents added, changed or removed in data/raw are re-indexed within one
polling interval, so retrieval always sees current policies. Standard library only (polling + sha256).

  added    -> ingest through the normal /ingest pipeline (validation, chunking, dedup)
  changed  -> delete the document's old chunks, then ingest the new content
  removed  -> delete the document's chunks

Every write bumps vector_store.corpus_version(), so BM25 and the policy graph rebuild on next use; federated
sources are re-synced after any change. State persists in data/processed/watch_state.json, so a restart does
not re-ingest unchanged files.

Run:  .venv/bin/python -m src.ingestion.watcher        (or STREAMING_WATCH=true inside the API)
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Callable

from src.utils.config import settings
from src.utils.logger import logger

_HEADER = re.compile(r"^(Policy ID|Version|Effective date|Category):\s*(.+?)\s*$", re.IGNORECASE)
_FILENAME = re.compile(r"^([A-Z]{2,5}-\d{3})_v(\d+(?:\.\d+)*)")


def parse_policy_file(path: Path) -> dict:
    """doc_id, version, effective_date, category from the header lines, falling back to the filename."""
    fields = {}
    for line in path.read_text(encoding="utf-8").splitlines()[:30]:
        m = _HEADER.match(line.strip())
        if m:
            fields[m.group(1).lower()] = m.group(2)
    fm = _FILENAME.match(path.name)
    return {
        "doc_id": fields.get("policy id") or (fm.group(1) if fm else path.stem),
        "version": fields.get("version") or (fm.group(2) if fm else "1.0"),
        "effective_date": fields.get("effective date", "1970-01-01"),
        "category": (fields.get("category") or settings.streaming_default_category).upper(),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _default_ingest(path: Path, meta: dict) -> None:
    import asyncio

    from src.api.models import IngestRequest
    from src.api.routes import ingest_document

    asyncio.run(ingest_document(IngestRequest(
        file_path=str(path), document_id=meta["doc_id"], category=meta["category"],
        effective_date=meta["effective_date"], version=meta["version"],
    )))


def _default_delete(doc_id: str) -> None:
    from src.embedding.vector_store import delete_document
    delete_document(doc_id)


def _default_on_change() -> None:
    if settings.retrieval_mode == "federated":
        from src.retrieval.federated import sync_sources
        sync_sources()


class FolderWatcher:
    def __init__(self, folder: str | None = None, state_path: str | None = None,
                 ingest_fn: Callable[[Path, dict], None] = _default_ingest,
                 delete_fn: Callable[[str], None] = _default_delete,
                 on_change: Callable[[], None] = _default_on_change):
        self.folder = Path(folder or settings.raw_pdf_dir)
        self.state_path = Path(state_path or Path(settings.processed_dir) / "watch_state.json")
        self.ingest_fn, self.delete_fn, self.on_change = ingest_fn, delete_fn, on_change
        self.state: dict[str, dict] = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}

    def scan(self) -> list[tuple[str, str]]:
        """One pass: apply added / changed / removed files. Returns [(event, doc_id), ...]."""
        events: list[tuple[str, str]] = []
        current = {str(p): p for p in sorted(self.folder.glob("*.txt"))}
        for key, path in current.items():
            digest = _sha256(path)
            known = self.state.get(key)
            if known and known["sha256"] == digest:
                continue
            meta = parse_policy_file(path)
            try:
                if known:
                    self.delete_fn(known["doc_id"])
                self.ingest_fn(path, meta)
            except Exception as exc:  # one bad file must not stop the stream; retried next scan
                logger.error(f"Streaming: failed to index {path.name}: {exc}")
                continue
            self.state[key] = {"sha256": digest, "doc_id": meta["doc_id"]}
            events.append(("changed" if known else "added", meta["doc_id"]))
        for key in [k for k in self.state if k not in current]:
            doc_id = self.state.pop(key)["doc_id"]
            self.delete_fn(doc_id)
            events.append(("removed", doc_id))
        if events:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.state, indent=2))
            self.on_change()
            logger.info(f"Streaming: {events}")
        return events

    def run(self, stop: threading.Event, interval: float | None = None) -> None:
        interval = interval or settings.streaming_interval_seconds
        while not stop.is_set():
            try:
                self.scan()
            except Exception as exc:
                logger.error(f"Streaming scan failed: {exc}")
            stop.wait(interval)


def start_background(interval: float | None = None) -> tuple[threading.Thread, threading.Event]:
    """Start the watcher on a daemon thread; set the returned event to stop it."""
    stop = threading.Event()
    thread = threading.Thread(target=FolderWatcher().run, args=(stop, interval), name="doc-watcher", daemon=True)
    thread.start()
    return thread, stop


if __name__ == "__main__":
    try:
        FolderWatcher().run(threading.Event())
    except KeyboardInterrupt:
        pass
