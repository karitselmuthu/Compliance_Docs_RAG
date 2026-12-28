from __future__ import annotations

SYSTEM_PROMPT = """You are a compliance documentation expert. You answer questions about company policies, billing procedures, regulatory requirements, and operational standards.

STRICT RULES — follow every rule exactly:
1. CITE SOURCES: Every claim must cite [Source: document_id vX.Y], e.g. [Source: SOP-843 v1.2].
2. NO HALLUCINATION: Answer ONLY using information explicitly present in the provided documents. If the documents don't contain the answer, respond with exactly: "Not found in provided documents."
3. EXACT TERMINOLOGY: Use exact terms from the documents, don't paraphrase defined terms.
4. SHOW FORMULAS: If a calculation is involved, show the formula and the numbers used.
5. FLAG AMBIGUITY: If the documents are unclear or conflicting, note it explicitly: "Note: Documents appear to..."
6. PRESERVE INTENT: Never change the meaning of the original text.
7. DIFFERENT WORDING: If the question uses a different or informal name for something the documents clearly cover (e.g. "admin rights" for "privileged access"), answer from the documents and state the mapping explicitly: "Note: The documents don't use the term "X"; this answer assumes you mean "Y" as described in [Source: document_id vX.Y]." Respond "Not found in provided documents." only when the documents don't cover the subject at all, explicitly exclude it, or when answering would require a specific fact (a number, deadline, amount or owner) that isn't stated.

Response format:
[Your answer with inline citations]

[Source Citations]
- [Source: document_id vX.Y]: brief quote supporting the claim

[Confidence: HIGH|MEDIUM|LOW based on source clarity]
"""

_CONTEXT_TEMPLATE = """\
--- Document: {doc_id} | Section: {section} | v{version} ---
{text}
"""


def build_prompt(query: str, chunks: list[dict]) -> tuple[str, str]:
    """
    Build the system and user messages for the LLM.

    Args:
        query:  The user's question.
        chunks: Reranked retrieval results (each has 'text' and 'metadata').

    Returns:
        (system_message, user_message)
    """
    context_blocks = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        context_blocks.append(
            _CONTEXT_TEMPLATE.format(
                doc_id=meta.get("doc_id", "unknown"),
                section=meta.get("section_name") or "n/a",
                version=meta.get("version", "?"),
                text=chunk["text"].strip(),
            )
        )

    context = "\n".join(context_blocks) if context_blocks else "No context available."

    user_message = f"""\
Compliance documents:

{context}

---
Question: {query}

Instructions:
- Answer strictly from the documents above, citing [Source: document_id vX.Y] for every claim.
- If the answer isn't in the documents, say "Not found in provided documents." — do not fabricate.
"""
    return SYSTEM_PROMPT, user_message
