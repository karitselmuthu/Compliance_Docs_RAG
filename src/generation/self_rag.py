"""Self-reflective corrective loop around the answer pipeline (SELF_RAG=true).

Not full Self-RAG (which trains a model to emit reflection tokens). This is the prompted version:
  1. assess_evidence  - are the retrieved chunks enough to answer?
  2. refine_query     - if not, rewrite the question around what is missing (one retry only)
  3. verify_answer    - which claims in the answer are not supported by the chunks?

All three use the small fast model. On an unparseable reply they fail open (sufficient /
no unsupported claims), so the normal pipeline and its guardrails still decide.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from src.generation.llm_client import _call_llm
from src.utils.config import settings
from src.utils.logger import logger

LLMFn = Callable[[str, str], str]

ASSESS_SYSTEM = (
    "You check whether retrieved compliance documents contain enough information to answer a question. "
    "Judge only from the documents. A different wording for the same subject still counts as covered. "
    'Reply with JSON only: {"sufficient": true|false, "missing": "<what information is missing, or empty>"}'
)
REFINE_SYSTEM = (
    "You rewrite a question so a search over internal compliance policies finds the missing information. "
    "Use the formal terms a policy document would use. Reply with the rewritten question only."
)
VERIFY_SYSTEM = (
    "You verify an answer against compliance documents. List every factual claim in the answer that the "
    "documents do not support. Notes about terminology mapping and the exact phrase "
    '"Not found in provided documents." are not claims. Reply with JSON only: {"unsupported": ["<claim>", ...]}'
)


def _fast_llm(system: str, user: str) -> str:
    return _call_llm(
        system, user,
        model=settings.reflection_model,
        max_tokens=settings.reflection_max_tokens,
        reasoning_effort=settings.reflection_reasoning_effort,
    )


def _context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['metadata'].get('doc_id', '?')}] {c['text'].strip()}" for c in chunks) or "(none)"


def _json(reply: str) -> dict | None:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None


def assess_evidence(query: str, chunks: list[dict], llm_fn: LLMFn = _fast_llm) -> dict:
    """{"sufficient": bool, "missing": str}. No chunks is insufficient without an LLM call."""
    if not chunks:
        return {"sufficient": False, "missing": query}
    data = _json(llm_fn(ASSESS_SYSTEM, f"Documents:\n{_context(chunks)}\n\nQuestion: {query}"))
    if data is None or not isinstance(data.get("sufficient"), bool):
        logger.warning("Self-RAG assess: unparseable reply, treating evidence as sufficient")
        return {"sufficient": True, "missing": ""}
    return {"sufficient": data["sufficient"], "missing": str(data.get("missing") or "")}


def refine_query(query: str, missing: str, llm_fn: LLMFn = _fast_llm) -> str:
    rewritten = llm_fn(REFINE_SYSTEM, f"Question: {query}\nMissing information: {missing or 'unknown'}").strip()
    return rewritten or query


def verify_answer(answer: str, chunks: list[dict], llm_fn: LLMFn = _fast_llm) -> list[str]:
    """Unsupported claims in the answer. An abstention has nothing to verify."""
    if "not found in provided documents" in answer.lower():
        return []
    data = _json(llm_fn(VERIFY_SYSTEM, f"Documents:\n{_context(chunks)}\n\nAnswer:\n{answer}"))
    if data is None or not isinstance(data.get("unsupported"), list):
        logger.warning("Self-RAG verify: unparseable reply, treating answer as supported")
        return []
    return [str(c) for c in data["unsupported"] if str(c).strip()]
