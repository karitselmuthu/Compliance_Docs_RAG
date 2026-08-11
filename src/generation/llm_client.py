from __future__ import annotations

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from src.generation.prompt_builder import build_prompt
from src.utils.config import settings
from src.utils.logger import logger

_client: Anthropic | None = None


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=settings.anthropic_api_key)
    return _client


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _call_llm(system: str, user: str) -> str:
    response = _get_client().messages.create(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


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
