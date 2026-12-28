from __future__ import annotations

from openai import OpenAI

from src.utils.config import settings
from src.utils.logger import logger

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        # Per-attempt timeout; the SDK retries timeouts, connection errors, 429 and 5xx twice
        # (max_retries=2), so a stuck call fails after ~3 x openai_timeout, not the 10-min default.
        _client = OpenAI(api_key=settings.openai_api_key, timeout=settings.openai_timeout, max_retries=2)
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of texts via OpenAI.
    Batches are handled automatically by the SDK.
    Returns a list of float vectors in the same order as input.
    """
    if not texts:
        return []

    logger.debug(f"Embedding {len(texts)} texts with {settings.embedding_model}")
    response = _get_client().embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    logger.debug(f"  → {len(embeddings)} embeddings (dim={len(embeddings[0])})")
    return embeddings


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([query])[0]
