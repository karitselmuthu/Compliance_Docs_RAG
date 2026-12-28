"""Agentic retrieval (RETRIEVAL_MODE=agentic): an LLM planner chooses retrieval tools per question.

The agent only gathers evidence. It never writes the answer: the chunks it collects go through the normal
rerank -> answer -> guardrails -> citations pipeline. Bounded by AGENT_MAX_STEPS tool rounds; falls back to
standard retrieval if the agent fails or gathers nothing.

Responses API function calling, stateless (store=False, so no previous_response_id): each round resends the
conversation so far, the agent's function_call items and our function_call_output items.
"""
from __future__ import annotations

import json
from typing import Callable

from src.generation.llm_client import _get_client
from src.utils.config import settings
from src.utils.logger import logger

AGENT_SYSTEM = (
    "You plan retrieval for questions about internal compliance policies. Use the tools to collect the policy "
    "passages needed to answer, then reply with the single word DONE. Search with the policies' formal terms. "
    "Use glossary_lookup for informal wording, related_policies when an answer may span policies, and a "
    "different strategy if a search finds nothing relevant. Never answer the question yourself."
)

TOOLS = [
    {
        "type": "function", "name": "search_policies",
        "description": "Search the policy corpus. Returns matching passages with doc_id and similarity score.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for, in policy wording"},
                "strategy": {"type": "string", "enum": ["standard", "hyde", "hybrid"],
                             "description": "standard: embed the query; hyde: embed a hypothetical passage; "
                                            "hybrid: dense + keyword fusion"},
            },
            "required": ["query", "strategy"], "additionalProperties": False,
        },
    },
    {
        "type": "function", "name": "related_policies",
        "description": "Policies linked to a policy in the relationship graph (ID references, shared named entities).",
        "parameters": {
            "type": "object", "properties": {"doc_id": {"type": "string", "description": "e.g. BCP-001"}},
            "required": ["doc_id"], "additionalProperties": False,
        },
    },
    {
        "type": "function", "name": "glossary_lookup",
        "description": "Policy vocabulary for an informal term, e.g. 'admin rights' -> 'temporary privileged access'.",
        "parameters": {
            "type": "object", "properties": {"term": {"type": "string"}},
            "required": ["term"], "additionalProperties": False,
        },
    },
]


def _respond(input_items: list) -> object:
    extra = {"reasoning": {"effort": settings.reflection_reasoning_effort}} if settings.reflection_reasoning_effort else {}
    return _get_client().responses.create(
        model=settings.reflection_model, instructions=AGENT_SYSTEM, input=input_items, tools=TOOLS,
        max_output_tokens=settings.reflection_max_tokens, store=False, **extra,
    )


class _Toolbox:
    """Executes the agent's tool calls and accumulates evidence."""

    def __init__(self, retrieve_fn: Callable, k: int, doc_id: str | None,
                 related_fn: Callable[[str], list[tuple[str, str]]], glossary_fn: Callable[[str], list[str]]):
        self.retrieve_fn, self.k, self.doc_id = retrieve_fn, k, doc_id
        self.related_fn, self.glossary_fn = related_fn, glossary_fn
        self.evidence: dict[str, dict] = {}

    def run(self, name: str, args: dict) -> object:
        if name == "search_policies":
            strategy = args.get("strategy") if args.get("strategy") in ("standard", "hyde", "hybrid") else "standard"
            hits = self.retrieve_fn(str(args.get("query", "")), self.k, self.doc_id, mode=strategy)
            for h in hits:
                if h["id"] not in self.evidence or h["score"] > self.evidence[h["id"]]["score"]:
                    self.evidence[h["id"]] = h
            return [{"doc_id": h["metadata"].get("doc_id"), "score": h["score"], "excerpt": h["text"][:300]} for h in hits[:5]]
        if name == "related_policies":
            return [{"doc_id": d, "relation": r} for d, r in self.related_fn(str(args.get("doc_id", "")))]
        if name == "glossary_lookup":
            return self.glossary_fn(str(args.get("term", "")))
        return {"error": f"unknown tool {name}"}


def _default_related(doc_id: str) -> list[tuple[str, str]]:
    from src.retrieval.graph import _current_graph, neighbors
    return neighbors([doc_id], 1, _current_graph())


def _default_glossary(term: str) -> list[str]:
    from src.retrieval.knowledge import expansion_terms
    return expansion_terms(term)


def agentic_retrieve(query: str, retrieve_fn: Callable, k: int, doc_id: str | None = None,
                     respond_fn: Callable[[list], object] = _respond,
                     related_fn: Callable = _default_related, glossary_fn: Callable = _default_glossary) -> tuple[list[dict], list[str]]:
    """Returns (evidence hits sorted by score, trace of tool calls)."""
    tools = _Toolbox(retrieve_fn, k, doc_id, related_fn, glossary_fn)
    items: list = [{"role": "user", "content": f"Question: {query}"}]
    trace: list[str] = []
    try:
        for _ in range(settings.agent_max_steps):
            response = respond_fn(items)
            calls = [o for o in response.output if getattr(o, "type", None) == "function_call"]
            if not calls:
                break
            for c in calls:
                try:
                    args = json.loads(c.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = tools.run(c.name, args)
                trace.append(f"{c.name}({json.dumps(args, sort_keys=True)})")
                items.append({"type": "function_call", "call_id": c.call_id, "name": c.name, "arguments": c.arguments})
                items.append({"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(result)})
        else:
            trace.append(f"stopped at AGENT_MAX_STEPS={settings.agent_max_steps}")
    except Exception as exc:  # the agent is an optimisation; never let it break retrieval
        logger.warning(f"Agentic retrieval failed, falling back to standard: {exc}")
        trace.append(f"error: {type(exc).__name__}")

    evidence = sorted(tools.evidence.values(), key=lambda h: h["score"], reverse=True)[:k]
    if not evidence:
        trace.append("fallback: standard")
        evidence = retrieve_fn(query, k, doc_id, mode="standard")
    logger.info(f"Agentic retrieval: {trace}")
    return evidence, trace
