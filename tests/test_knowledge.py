import json

import pytest

from src.retrieval import knowledge, retriever


@pytest.fixture
def glossary(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps([
        {"terms": ["fraud alert", "fraud alerts"], "policy_terms": ["transaction monitoring alert"], "doc_ids": ["AML-001"]},
        {"terms": ["admin rights"], "policy_terms": ["temporary privileged access", "application owner approval"], "doc_ids": ["IAM-001"]},
        {"terms": ["bin"], "policy_terms": ["record disposal"], "doc_ids": ["REC-001"]},
    ]))
    knowledge._load.cache_clear()
    return str(p)


def test_expands_matched_terms_case_insensitively(glossary):
    assert knowledge.expand_query("The FRAUD ALERTS queue is down", glossary) == \
        "The FRAUD ALERTS queue is down (policy terms: transaction monitoring alert)"


def test_multiple_entries_and_no_duplicates(glossary):
    assert knowledge.expansion_terms("fraud alert about admin rights, fraud alerts again", glossary) == \
        ["transaction monitoring alert", "temporary privileged access", "application owner approval"]


def test_word_boundaries(glossary):
    assert knowledge.expand_query("Who reviews the cabinet?", glossary) == "Who reviews the cabinet?"  # "bin" inside a word
    assert "record disposal" in knowledge.expand_query("Can we bin old files?", glossary)


def test_no_match_leaves_query_unchanged(glossary):
    assert knowledge.expand_query("Who approves privileged access?", glossary) == "Who approves privileged access?"


def test_shipped_glossary_is_valid():
    knowledge._load.cache_clear()
    entries = json.load(open("knowledge/compliance_glossary.json"))
    assert entries and all(e["terms"] and e["policy_terms"] and e["doc_ids"] for e in entries)
    assert "transaction monitoring alert" in knowledge.expand_query("The fraud alerts queue is down")


@pytest.mark.parametrize("enabled", [True, False])
def test_retrieve_searches_with_expanded_text_only_when_enabled(enabled, glossary, monkeypatch):
    searched = []
    monkeypatch.setattr(retriever.settings, "knowledge_expansion", enabled)
    monkeypatch.setattr(retriever.settings, "knowledge_glossary_path", glossary)
    monkeypatch.setattr(retriever, "query_similar", lambda text, n_results=None, where=None: searched.append(text) or
                        [{"id": "a", "text": "t", "metadata": {"doc_id": "AML-001"}, "distance": 0.2}])
    hits = retriever.retrieve("fraud alerts down?", mode="standard")
    assert ("policy terms: transaction monitoring alert" in searched[0]) is enabled
    assert hits[0]["metadata"]["doc_id"] == "AML-001"
