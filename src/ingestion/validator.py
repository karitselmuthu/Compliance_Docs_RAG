from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.utils.doc_metadata import CATEGORIES, DocMetadata

MAX_CONTENT_TOKENS = 8000
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)


class ComplianceValidator:
    REQUIRED_FIELDS = ["document_id", "effective_date", "version", "category"]
    ALLOWED_CATEGORIES = CATEGORIES

    def validate_metadata(self, doc_metadata: DocMetadata | dict) -> ValidationResult:
        """Validate document metadata before ingestion."""
        data = doc_metadata.__dict__ if isinstance(doc_metadata, DocMetadata) else doc_metadata
        errors = []

        for field_name in self.REQUIRED_FIELDS:
            if not data.get(field_name):
                errors.append(f"Missing required field: {field_name}")

        category = data.get("category")
        if category and category not in self.ALLOWED_CATEGORIES:
            errors.append(
                f"Invalid category '{category}'. Must be one of {self.ALLOWED_CATEGORIES}"
            )

        effective_date = data.get("effective_date")
        if effective_date and not _DATE_RE.match(effective_date):
            errors.append(f"Invalid effective_date '{effective_date}'. Expected YYYY-MM-DD")

        return ValidationResult(is_valid=not errors, errors=errors)

    def validate_content(self, content: str) -> ValidationResult:
        """Validate document content (encoding, size, format)."""
        errors = []

        if not isinstance(content, str) or not content.strip():
            errors.append("Content is empty")
        else:
            try:
                content.encode("utf-8")
            except UnicodeEncodeError:
                errors.append("Content is not valid UTF-8")

            # ~4 chars/token heuristic — avoid a tokenizer dependency for a length guard
            approx_tokens = len(content) // 4
            if approx_tokens > MAX_CONTENT_TOKENS:
                errors.append(
                    f"Content too large: ~{approx_tokens} tokens exceeds max {MAX_CONTENT_TOKENS}"
                )

        return ValidationResult(is_valid=not errors, errors=errors)


def demo() -> None:
    v = ComplianceValidator()

    ok = v.validate_metadata(
        {"document_id": "SOP-843", "effective_date": "2026-01-15", "version": "1.2", "category": "PROCEDURE"}
    )
    assert ok.is_valid, ok.errors

    missing = v.validate_metadata({"document_id": "SOP-843"})
    assert not missing.is_valid
    assert "effective_date" in " ".join(missing.errors)

    bad_category = v.validate_metadata(
        {"document_id": "X", "effective_date": "2026-01-15", "version": "1", "category": "FINANCE"}
    )
    assert not bad_category.is_valid

    bad_date = v.validate_metadata(
        {"document_id": "X", "effective_date": "01/15/2026", "version": "1", "category": "BILLING"}
    )
    assert not bad_date.is_valid

    assert v.validate_content("some real content").is_valid
    assert not v.validate_content("   ").is_valid
    assert not v.validate_content("x" * (MAX_CONTENT_TOKENS * 4 + 100)).is_valid

    print("validator self-check passed")


if __name__ == "__main__":
    demo()
