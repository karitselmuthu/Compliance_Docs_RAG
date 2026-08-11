from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import sqrt
from typing import Callable

from src.embedding.embedder import embed_texts
from src.utils.logger import logger

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_BOILERPLATE = re.compile(
    r"^\[source|not found in provided documents|^\[confidence", re.IGNORECASE
)


@dataclass
class HallucinationReport:
    unsupported: list[str] = field(default_factory=list)
    cleaned_response: str = ""

    @property
    def has_hallucinations(self) -> bool:
        return bool(self.unsupported)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


class HallucinationDetector:
    """Flags response sentences that aren't semantically supported by any retrieved chunk."""

    def __init__(self, embed_fn: Callable[[list[str]], list[list[float]]] | None = None, threshold: float = 0.5):
        self.embed_fn = embed_fn or embed_texts
        self.threshold = threshold

    def _split_sentences(self, text: str) -> list[str]:
        return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]

    def detect_hallucinations(self, response: str, context_chunks: list[dict]) -> HallucinationReport:
        """Detect unsupported claims in response. context_chunks: list of {"text": ...}."""
        sentences = [s for s in self._split_sentences(response) if not _BOILERPLATE.match(s)]
        if not sentences:
            return HallucinationReport(cleaned_response=response)

        context_texts = [c["text"] for c in context_chunks if c.get("text")]
        if not context_texts:
            return HallucinationReport(unsupported=sentences, cleaned_response=response)

        vectors = self.embed_fn(sentences + context_texts)
        sent_vecs = vectors[: len(sentences)]
        ctx_vecs = vectors[len(sentences):]

        unsupported = [
            sentence
            for sentence, vec in zip(sentences, sent_vecs)
            if max((_cosine(vec, cv) for cv in ctx_vecs), default=0.0) < self.threshold
        ]

        if unsupported:
            logger.info(f"Hallucination check flagged {len(unsupported)}/{len(sentences)} sentences")

        return HallucinationReport(unsupported=unsupported, cleaned_response=response)


def demo() -> None:
    def fake_embed(texts: list[str]) -> list[list[float]]:
        # Deterministic bag-of-words vector so cosine similarity reflects word overlap.
        vocab = sorted({w for t in texts for w in t.lower().split()})
        return [[float(w in t.lower().split()) for w in vocab] for t in texts]

    detector = HallucinationDetector(embed_fn=fake_embed, threshold=0.3)

    response = "Refunds are processed within 30 days. The moon is made of cheese."
    context = [{"text": "Refunds are processed within 30 days of the request."}]

    report = detector.detect_hallucinations(response, context)
    assert "The moon is made of cheese." in report.unsupported
    assert "Refunds are processed within 30 days." not in report.unsupported

    no_context = detector.detect_hallucinations(response, [])
    assert no_context.has_hallucinations

    print("hallucination_check self-check passed")


if __name__ == "__main__":
    demo()
