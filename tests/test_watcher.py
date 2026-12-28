import json
import threading

from src.ingestion import watcher

POLICY = """AML-001 - Suspicious Transaction Escalation

Policy ID: AML-001
Version: {v}
Effective date: 2026-04-01

Body text {v}.
"""


def _watcher(tmp_path, log):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    w = watcher.FolderWatcher(
        folder=str(raw), state_path=str(tmp_path / "state.json"),
        ingest_fn=lambda path, meta: log.append(("ingest", meta["doc_id"], meta["version"])),
        delete_fn=lambda doc_id: log.append(("delete", doc_id)),
        on_change=lambda: log.append(("on_change",)),
    )
    return w, raw


def test_parse_header_then_filename_fallback(tmp_path):
    p = tmp_path / "AML-001_v1.0_x.txt"
    p.write_text(POLICY.format(v="2.1"))
    assert watcher.parse_policy_file(p) == {"doc_id": "AML-001", "version": "2.1", "effective_date": "2026-04-01", "category": "OPERATIONS"}
    q = tmp_path / "KYC-002_v3.0_y.txt"
    q.write_text("no headers here")
    m = watcher.parse_policy_file(q)
    assert (m["doc_id"], m["version"]) == ("KYC-002", "3.0")


def test_added_changed_removed_lifecycle(tmp_path):
    log = []
    w, raw = _watcher(tmp_path, log)
    f = raw / "AML-001_v1.0_x.txt"

    f.write_text(POLICY.format(v="1.0"))
    assert w.scan() == [("added", "AML-001")]
    assert w.scan() == []  # unchanged: no-op
    f.write_text(POLICY.format(v="1.1"))
    assert w.scan() == [("changed", "AML-001")]
    f.unlink()
    assert w.scan() == [("removed", "AML-001")]
    assert log == [("ingest", "AML-001", "1.0"), ("on_change",),
                   ("delete", "AML-001"), ("ingest", "AML-001", "1.1"), ("on_change",),
                   ("delete", "AML-001"), ("on_change",)]


def test_state_survives_restart(tmp_path):
    log = []
    w, raw = _watcher(tmp_path, log)
    (raw / "AML-001_v1.0_x.txt").write_text(POLICY.format(v="1.0"))
    w.scan()
    w2, _ = _watcher(tmp_path, log)  # new process, same state file
    assert w2.scan() == []
    assert json.loads((tmp_path / "state.json").read_text())


def test_failed_ingest_is_retried_next_scan(tmp_path):
    log, fail = [], {"on": True}
    w, raw = _watcher(tmp_path, log)

    def flaky(path, meta):
        if fail["on"]:
            raise RuntimeError("embedding API down")
        log.append(("ingest", meta["doc_id"]))

    w.ingest_fn = flaky
    (raw / "AML-001_v1.0_x.txt").write_text(POLICY.format(v="1.0"))
    assert w.scan() == []  # error logged, not recorded as indexed
    fail["on"] = False
    assert w.scan() == [("added", "AML-001")]


def test_run_loop_stops_on_event(tmp_path):
    w, _ = _watcher(tmp_path, [])
    stop = threading.Event()
    t = threading.Thread(target=w.run, args=(stop, 0.01))
    t.start()
    stop.set()
    t.join(timeout=2)
    assert not t.is_alive()


def test_api_does_not_start_watcher_by_default():
    from src.utils.config import settings
    assert settings.streaming_watch is False
