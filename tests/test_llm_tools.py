import pytest

from App.Tools.llm_tools import LLMConfigError, make_llm


def test_ollama_unreachable_server_fails_early(monkeypatch):
    # Port 9 has no server: the error must come at construction, not after the retries
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(LLMConfigError, match="ollama serve"):
        make_llm("ollama")


def test_ollama_missing_model_fails_early(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "modele-inexistant:0b")
    with pytest.raises(LLMConfigError, match="ollama pull modele-inexistant:0b"):
        make_llm("ollama")


def test_unknown_provider():
    with pytest.raises(LLMConfigError, match="ollama"):
        make_llm("unknown")
