"""Open-domain QA (OPEN_DOMAIN=fallback|always): web search next to the internal policies, kept separate.

Uses the Responses API's built-in web_search tool (same OPENAI_API_KEY). The web answer is never mixed into the
policy answer, its citations or the "Not found" contract: it is returned separately as external_answer and
external_sources (from url_citation annotations), labelled as not company policy.

Data boundary: in this mode the question is sent to OpenAI's web search, outside the internal corpus.
"""
from __future__ import annotations

from typing import Callable

from src.generation.llm_client import _get_client
from src.utils.config import settings
from src.utils.logger import logger

WEB_SYSTEM = (
    "Answer the question from web search results. Prefer official sources such as regulators and standards "
    "bodies, cite every claim, and say when results are inconclusive. This answer is general external "
    "information, not the organisation's internal policy; do not present it as policy."
)


def _web_tool() -> dict:
    tool: dict = {"type": "web_search"}
    domains = [d.strip() for d in settings.open_domain_allowed_domains.split(",") if d.strip()]
    if domains:
        tool["filters"] = {"allowed_domains": domains}
    return tool


def _respond(question: str):
    extra = {"reasoning": {"effort": settings.open_domain_reasoning_effort}} if settings.open_domain_reasoning_effort else {}
    return _get_client().responses.create(
        model=settings.open_domain_model or settings.llm_model, instructions=WEB_SYSTEM, input=question,
        tools=[_web_tool()], tool_choice="auto", max_output_tokens=settings.llm_max_tokens, store=False, **extra,
    )


def parse_web_response(response) -> dict:
    """{"answer": text, "sources": [{"url", "title"}]} from message output_text parts and their url_citations."""
    texts, sources, seen = [], [], set()
    for item in getattr(response, "output", []):
        if getattr(item, "type", None) != "message":
            continue
        for part in getattr(item, "content", []):
            if getattr(part, "type", None) != "output_text":
                continue
            texts.append(part.text)
            for a in getattr(part, "annotations", None) or []:
                if getattr(a, "type", None) == "url_citation" and a.url not in seen:
                    seen.add(a.url)
                    sources.append({"url": a.url, "title": getattr(a, "title", "") or ""})
    return {"answer": "".join(texts).strip(), "sources": sources}


def web_answer(question: str, respond_fn: Callable = _respond) -> dict | None:
    """External answer, or None if the web call fails (the internal result then stands alone)."""
    try:
        result = parse_web_response(respond_fn(question))
    except Exception as exc:
        logger.warning(f"Open-domain web search failed: {exc}")
        return None
    return result if result["answer"] else None
