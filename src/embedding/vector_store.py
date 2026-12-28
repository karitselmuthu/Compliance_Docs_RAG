from __future__ import annotations

import threading

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.ingestion.chunker import Chunk
from src.embedding.embedder import embed_texts, embed_query
from src.utils.config import settings
from src.utils.logger import logger

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None
_init_lock = threading.Lock()
_named: dict[str, chromadb.Collection] = {}
_corpus_version = 0  # bumped on every write so cached derived indexes (BM25) know to rebuild


def _get_collection() -> chromadb.Collection:
    global _client, _collection
    if _collection is not None:
        return _collection
    # Concurrent first calls each creating a PersistentClient crash ChromaDB
    # ("Could not connect to tenant default_tenant"), so only one thread initialises.
    with _init_lock:
        if _collection is not None:
            return _collection
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB collection '{settings.chroma_collection_name}' "
            f"loaded ({_collection.count()} existing vectors)"
        )
    return _collection


def upsert_chunks(chunks: list[Chunk]) -> None:
    """Embed and store chunks in ChromaDB. Existing IDs are updated."""
    if not chunks:
        return

    collection = _get_collection()
    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[c.metadata for c in chunks],
    )
    _bump_corpus_version()
    logger.info(f"Upserted {len(chunks)} chunks into vector store")


def query_similar(
    query: str,
    n_results: int | None = None,
    where: dict | None = None,
) -> list[dict]:
    """
    Return the top-N most similar chunks to the query.

    Each result dict contains:
        id, text, metadata, distance
    """
    k = n_results or settings.top_k_results
    collection = _get_collection()
    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count() or 1),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for i, doc_id in enumerate(results["ids"][0]):
        hits.append(
            {
                "id": doc_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )
    return hits


def delete_document(doc_id: str) -> None:
    """Remove all chunks belonging to a document."""
    collection = _get_collection()
    collection.delete(where={"doc_id": doc_id})
    _bump_corpus_version()
    logger.info(f"Deleted all chunks for doc_id={doc_id}")


def _bump_corpus_version() -> None:
    global _corpus_version
    _corpus_version += 1


def corpus_version() -> int:
    """Changes whenever this process writes to the collection."""
    # ponytail: per-process counter; writes from another process (separate ingest worker) aren't seen
    # until restart. Use collection.count() or a shared version key if ingestion moves out of process.
    return _corpus_version


def get_corpus() -> tuple[list[str], list[str]]:
    """All chunk ids and texts, for in-process keyword indexes."""
    data = _get_collection().get(include=["documents"])
    return data["ids"], data["documents"]


def get_named_collection(name: str) -> chromadb.Collection:
    """Another collection on the same client (federated per-department sources)."""
    _get_collection()  # ensures the client exists (thread-safe init)
    with _init_lock:
        if name not in _named:
            _named[name] = _client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        return _named[name]


def get_corpus_records() -> list[tuple[str, str, dict]]:
    """All chunks as (id, text, metadata), for in-process indexes that need doc_ids (graph)."""
    data = _get_collection().get(include=["documents", "metadatas"])
    return list(zip(data["ids"], data["documents"], data["metadatas"]))


def hits_for_ids(query: str, ids: list[str], where: dict | None = None) -> list[dict]:
    """Hits for specific chunk ids (e.g. BM25-only candidates) with a real cosine distance to the query."""
    if not ids:
        return []
    data = _get_collection().get(ids=ids, where=where, include=["documents", "metadatas", "embeddings"])
    if not data["ids"]:
        return []
    q = embed_query(query)
    q_norm = sum(x * x for x in q) ** 0.5
    hits = []
    for i, chunk_id in enumerate(data["ids"]):
        e = data["embeddings"][i]
        cos = sum(a * b for a, b in zip(q, e)) / (q_norm * sum(x * x for x in e) ** 0.5)
        hits.append({"id": chunk_id, "text": data["documents"][i], "metadata": data["metadatas"][i], "distance": 1 - cos})
    return hits
