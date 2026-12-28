from __future__ import annotations

from openai import OpenAI

from src.generation.prompt_builder import build_prompt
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


def _call_llm(
    system: str,
    user: str,
    model: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> str:
    # Some models only accept the default temperature, so send it only when set.
    extra = {} if settings.llm_temperature is None else {"temperature": settings.llm_temperature}
    if reasoning_effort:
        extra["reasoning"] = {"effort": reasoning_effort}
    response = _get_client().responses.create(
        model=model or settings.llm_model,
        instructions=system,
        input=user,
        max_output_tokens=max_tokens or settings.llm_max_tokens,  # includes reasoning tokens
        store=False,  # don't retain compliance text on OpenAI's side
        **extra,
    )
    return response.output_text


def answer_query(query: str, chunks: list[dict]) -> dict:
    """
    Send a query + retrieved chunks to the LLM and return the raw compliance answer.

    Returns:
        {"answer": str, "raw": str}  — both the same text; kept as two keys so
        downstream guardrails (hallucination check, citation formatter) can
        transform "answer" while "raw" stays the untouched LLM output.
    """
    system, user = build_prompt(query, chunks)
    logger.info(f"LLM query: '{query[:80]}'")

    raw = _call_llm(system, user)
    logger.debug(f"LLM raw response length: {len(raw)} chars")

    return {"answer": raw, "raw": raw}
