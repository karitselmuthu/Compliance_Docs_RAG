"""Conversation memory (memory-augmented RAG) and follow-up rewriting (contextual retrieval).

Sessions are keyed by the client's session_id and isolated from each other. Each keeps its last
MEMORY_MAX_TURNS turns: the question, its standalone form, the answer and the chunk ids it used.
"""
from __future__ import annotations

import re
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable

from src.generation.llm_client import _call_llm
from src.utils.config import settings

SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

REWRITE_SYSTEM = (
    "Rewrite the user's latest question about compliance policies as a standalone question, using the "
    "conversation only to resolve references like 'it', 'that' or 'what about'. Do not answer it and do not add "
    "facts. If it is already standalone, return it unchanged. Reply with the question only."
)

# ponytail: lexical follow-up gate; misses implicit follow-ups without pronouns. Use an LLM gate if needed.
_FOLLOW_UP = re.compile(
    r"\b(it|its|that|this|those|these|they|them|their|there|same|above|previous|then)\b|^\s*(and|also|what about|how about)\b",
    re.IGNORECASE,
)


@dataclass
class Turn:
    question: str
    standalone: str
    answer: str
    chunk_ids: list[str] = field(default_factory=list)


class SessionMemory:
    """In-process, per-session turn history with an LRU cap on the number of sessions."""

    # ponytail: in-process only; lost on restart and not shared between API workers. Move to Redis if scaled out.
    def __init__(self, max_turns: int | None = None, max_sessions: int | None = None):
        self.max_turns = max_turns or settings.memory_max_turns
        self.max_sessions = max_sessions or settings.memory_max_sessions
        self._sessions: OrderedDict[str, deque[Turn]] = OrderedDict()
        self._lock = threading.Lock()

    def history(self, session_id: str) -> list[Turn]:
        with self._lock:
            turns = self._sessions.get(session_id)
            return list(turns) if turns else []

    def append(self, session_id: str, turn: Turn) -> None:
        if not SESSION_ID.match(session_id):
            raise ValueError("invalid session_id")
        with self._lock:
            turns = self._sessions.setdefault(session_id, deque(maxlen=self.max_turns))
            turns.append(turn)
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


def looks_follow_up(question: str) -> bool:
    return bool(_FOLLOW_UP.search(question)) or len(question.split()) <= 4


def _fast_llm(system: str, user: str) -> str:
    return _call_llm(
        system, user,
        model=settings.reflection_model,
        max_tokens=settings.reflection_max_tokens,
        reasoning_effort=settings.reflection_reasoning_effort,
    )


def contextualize(question: str, history: list[Turn], llm_fn: Callable[[str, str], str] = _fast_llm) -> str:
    """Standalone form of a follow-up question; unchanged when there is no history or it isn't a follow-up."""
    if not history or not looks_follow_up(question):
        return question
    convo = "\n".join(f"User: {t.standalone}\nAssistant: {t.answer[:300]}" for t in history[-3:])
    rewritten = llm_fn(REWRITE_SYSTEM, f"Conversation:\n{convo}\n\nLatest question: {question}").strip()
    return rewritten or question
