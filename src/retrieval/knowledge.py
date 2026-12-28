"""Knowledge-enhanced retrieval (KNOWLEDGE_EXPANSION=true): expand queries with curated policy vocabulary.

knowledge/compliance_glossary.json maps everyday terms ("fraud alerts", "admin rights") to the terms the policies
use ("transaction monitoring alert", "temporary privileged access"). Matched policy terms are appended to the
search text only; the glossary is never shown to the answer model or cited.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from src.utils.config import settings


@lru_cache(maxsize=4)
def _load(path: str) -> list[tuple[re.Pattern, list[str]]]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    compiled = []
    for e in entries:
        alternation = "|".join(re.escape(t) for t in sorted(e["terms"], key=len, reverse=True))
        compiled.append((re.compile(rf"\b(?:{alternation})\b", re.IGNORECASE), e["policy_terms"]))
    return compiled


def expansion_terms(query: str, path: str | None = None) -> list[str]:
    """Policy terms for every glossary entry the query mentions, in glossary order, without duplicates."""
    terms: list[str] = []
    for pattern, policy_terms in _load(path or settings.knowledge_glossary_path):
        if pattern.search(query):
            terms += [t for t in policy_terms if t not in terms]
    return terms


def expand_query(query: str, path: str | None = None) -> str:
    terms = expansion_terms(query, path)
    return f"{query} (policy terms: {'; '.join(terms)})" if terms else query
