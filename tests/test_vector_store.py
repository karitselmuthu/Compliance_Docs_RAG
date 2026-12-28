import threading
import time
from concurrent.futures import ThreadPoolExecutor

from src.embedding import vector_store


def test_concurrent_first_calls_create_one_client(monkeypatch):
    """Parallel first calls used to each build a PersistentClient, which crashes ChromaDB."""
    created = []

    class SlowClient:
        def __init__(self, **kwargs):
            created.append(self)
            time.sleep(0.05)  # widen the race window

        def get_or_create_collection(self, **kwargs):
            return type("Collection", (), {"count": lambda self: 0})()

    monkeypatch.setattr(vector_store.chromadb, "PersistentClient", SlowClient)
    monkeypatch.setattr(vector_store, "_client", None)
    monkeypatch.setattr(vector_store, "_collection", None)

    start = threading.Barrier(8)

    def first_call(_):
        start.wait()
        return vector_store._get_collection()

    with ThreadPoolExecutor(8) as ex:
        collections = list(ex.map(first_call, range(8)))

    assert len(created) == 1
    assert all(c is collections[0] for c in collections)
