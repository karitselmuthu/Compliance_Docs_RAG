"""Multi-step retrieval (RETRIEVAL_MODE=multi_step): decompose multi-part questions, retrieve each part.

Bounded: at most MULTI_STEP_MAX_SUBQUESTIONS sub-questions, one retrieval each, no open-ended loop.
Single-part questions skip the decomposition call entirely (cheap lexical gate).
"""
from __future__ import annotations

import json
import re
from typing import Callable

from src.generation.llm_client import _call_llm
from src.utils.config import settings
from src.utils.logger import logger

DECOMPOSE_SYSTEM = (
    "Split a question about compliance policies into the separate sub-questions it asks. "
    "Each sub-question must stand alone (repeat the subject instead of using pronouns). "
    "If it asks only one thing, return it unchanged as the only item. "
    'Reply with JSON only: {"sub_questions": ["...", "..."]}'
)

# ponytail: lexical gate; a question like "Does an outage extend the deadline?" spans two policies without
# a conjunction and is left to plain retrieval (which already ranks both). Use an LLM gate if that misses.
_MULTI_PART = re.compile(r"\band\b|;|\?.+\?", re.IGNORECASE)


def looks_multi_part(query: str) -> bool:
    return bool(_MULTI_PART.search(query))


def _fast_llm(system: str, user: str) -> str:
    return _call_llm(
        system, user,
        model=settings.reflection_model,
        max_tokens=settings.reflection_max_tokens,
        reasoning_effort=settings.reflection_reasoning_effort,
    )


def decompose(query: str, llm_fn: Callable[[str, str], str] = _fast_llm) -> list[str]:
    """Sub-questions (at most MULTI_STEP_MAX_SUBQUESTIONS). Falls back to [query] on any bad reply."""
    if not looks_multi_part(query):
        return [query]
    match = re.search(r"\{.*\}", llm_fn(DECOMPOSE_SYSTEM, f"Question: {query}"), re.DOTALL)
    try:
        subs = json.loads(match.group(0))["sub_questions"] if match else None
    except (json.JSONDecodeError, KeyError, TypeError):
        subs = None
    subs = [s.strip() for s in subs if isinstance(s, str) and s.strip()] if isinstance(subs, list) else []
    if not subs:
        logger.warning("Multi-step: unparseable decomposition, using the question as is")
        return [query]
    return subs[: settings.multi_step_max_subquestions]


def interleave(result_lists: list[list[dict]], k: int) -> list[dict]:
    """Round-robin merge so every sub-question's best hit survives the top-k cut; drops duplicate chunks."""
    merged, seen = [], set()
    for rank in range(max((len(r) for r in result_lists), default=0)):
        for hits in result_lists:
            if rank < len(hits) and hits[rank]["id"] not in seen:
                seen.add(hits[rank]["id"])
                merged.append(hits[rank])
    return merged[:k]


def multi_step_retrieve(query: str, retrieve_fn: Callable, k: int, doc_id: str | None = None,
                        decompose_fn: Callable[[str], list[str]] = decompose) -> list[dict]:
    subs = decompose_fn(query)
    if len(subs) == 1:
        return retrieve_fn(subs[0], k, doc_id, mode=settings.multi_step_base_mode)
    logger.info(f"Multi-step: {len(subs)} sub-questions for query='{query[:60]}': {subs}")
    return interleave([retrieve_fn(s, k, doc_id, mode=settings.multi_step_base_mode) for s in subs], k)
