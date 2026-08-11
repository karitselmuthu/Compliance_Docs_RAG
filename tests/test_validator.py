from src.ingestion.validator import MAX_CONTENT_TOKENS, ComplianceValidator

VALID_METADATA = {
    "document_id": "SOP-843",
    "effective_date": "2026-01-15",
    "version": "1.2",
    "category": "PROCEDURE",
}


def test_valid_metadata_passes():
    result = ComplianceValidator().validate_metadata(VALID_METADATA)
    assert result.is_valid
    assert result.errors == []


def test_missing_required_fields_fails():
    result = ComplianceValidator().validate_metadata({"document_id": "SOP-843"})
    assert not result.is_valid
    assert any("effective_date" in e for e in result.errors)
    assert any("version" in e for e in result.errors)
    assert any("category" in e for e in result.errors)


def test_invalid_category_fails():
    result = ComplianceValidator().validate_metadata({**VALID_METADATA, "category": "FINANCE"})
    assert not result.is_valid
    assert any("category" in e.lower() for e in result.errors)


def test_invalid_date_format_fails():
    result = ComplianceValidator().validate_metadata({**VALID_METADATA, "effective_date": "01/15/2026"})
    assert not result.is_valid
    assert any("effective_date" in e for e in result.errors)


def test_large_content_blocked():
    validator = ComplianceValidator()
    huge = "x" * (MAX_CONTENT_TOKENS * 4 + 100)
    result = validator.validate_content(huge)
    assert not result.is_valid
    assert any("too large" in e for e in result.errors)


def test_empty_content_blocked():
    result = ComplianceValidator().validate_content("   ")
    assert not result.is_valid


def test_reasonable_content_passes():
    result = ComplianceValidator().validate_content("Refunds are processed within 30 days.")
    assert result.is_valid
