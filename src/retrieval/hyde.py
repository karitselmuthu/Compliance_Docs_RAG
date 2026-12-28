"""HyDE (Hypothetical Document Embeddings) — a retrieval enhancement, not a replacement for RAG.

The LLM writes a short passage that *looks like* a policy excerpt answering the
query. Only its embedding is used, to search the vector store. The passage itself
is never returned as a chunk, passed to the answer prompt, or cited: it may be
wrong, and the final answer must stay grounded in the real retrieved chunks.
"""
from __future__ import annotations

from typing import Callable

from src.generation.llm_client import _call_llm
from src.utils.config import settings
from src.utils.logger import logger

HYDE_SYSTEM = (
    "You write short hypothetical excerpts from internal compliance and policy "
    "documents. Given a question, write ONE passage of 80-150 words in the style "
    "of a formal policy/SOP section that would answer it. Use the terminology such "
    "a document would use. Do not mention that the text is hypothetical, do not "
    "add preamble, and do not cite sources. The passage is used only for search."
)


def _hyde_llm(system: str, user: str) -> str:
    """The HyDE call: a small, fast model is enough because the passage is only embedded."""
    return _call_llm(
        system, user,
        model=settings.hyde_model,
        max_tokens=settings.hyde_max_tokens,
        reasoning_effort=settings.hyde_reasoning_effort,
    )


def generate_hypothetical_document(query: str, llm_fn: Callable[[str, str], str] = _hyde_llm) -> str:
    """Return a hypothetical policy passage for `query`. Used for embedding only."""
    passage = llm_fn(HYDE_SYSTEM, f"Question: {query}").strip()
    logger.debug(f"HyDE passage ({len(passage)} chars) for query='{query[:60]}'")
    return passage


def hyde_search_text(query: str, llm_fn: Callable[[str, str], str] = _hyde_llm) -> str:
    """Text to embed for retrieval. Falls back to the raw query if generation fails or is empty."""
    try:
        passage = generate_hypothetical_document(query, llm_fn)
    except Exception as exc:  # LLM outage must not break retrieval
        logger.warning(f"HyDE generation failed, falling back to standard retrieval: {exc}")
        return query
    return passage or query
