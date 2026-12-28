import pytest

from src.embedding import embedder
from src.generation import llm_client


@pytest.mark.parametrize("module", [embedder, llm_client])
def test_client_has_timeout_and_sdk_retries(module, monkeypatch):
    """Without a timeout the SDK waits 10 min on a dead connection; one stalled eval run hung >10 min."""
    made = {}
    monkeypatch.setattr(module, "OpenAI", lambda **kw: made.update(kw) or object())
    monkeypatch.setattr(module, "_client", None)
    monkeypatch.setattr(module.settings, "openai_timeout", 60.0)

    module._get_client()

    assert made["timeout"] == 60.0
    assert made["max_retries"] == 2  # the only retry layer (tenacity removed)
