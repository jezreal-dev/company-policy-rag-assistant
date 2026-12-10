"""Unit tests for environment configuration and credential separation."""

from __future__ import annotations

import pytest

from app.config import ConfigurationError, Settings


def test_default_provider_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "EMBEDDING_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)
    assert settings.embedding_provider == "gemini"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.llm_provider == "groq"
    assert settings.llm_model == "openai/gpt-oss-120b"
    assert settings.llm_base_url == "https://api.groq.com/openai/v1"


def test_openai_key_is_never_used_as_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unused-openai-value")
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    settings = Settings(_env_file=None)
    with pytest.raises(ConfigurationError, match="EMBEDDING_API_KEY"):
        settings.require_embedding_api_key()
    with pytest.raises(ConfigurationError, match="LLM_API_KEY"):
        settings.require_llm_api_key()


def test_placeholder_keys_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_API_KEY", "your-gemini-free-tier-api-key-here")
    monkeypatch.setenv("LLM_API_KEY", "your-groq-free-tier-api-key-here")

    settings = Settings(_env_file=None)
    with pytest.raises(ConfigurationError, match="placeholder"):
        settings.require_embedding_api_key()
    with pytest.raises(ConfigurationError, match="placeholder"):
        settings.require_llm_api_key()


def test_embedding_and_llm_keys_stay_strictly_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_API_KEY", "gemini-only-test-key")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    settings = Settings(_env_file=None)
    assert settings.require_embedding_api_key() == "gemini-only-test-key"
    with pytest.raises(ConfigurationError, match="LLM_API_KEY"):
        settings.require_llm_api_key()
