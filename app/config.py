"""Environment-backed configuration with separate embedding and generation settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_PREFIXES = ("your-", "replace-", "changeme", "placeholder")


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration is missing or invalid."""


class Settings(BaseSettings):
    """Application settings loaded from environment variables and local .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server & logging
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    # Corpus & persistent local vector store
    policies_dir: Path = Field(default=Path("data/policies"))
    chroma_dir: Path = Field(default=Path("chroma_db"))
    chroma_collection: str = Field(default="company_policies")
    retrieval_top_k: int = Field(default=6, ge=1, le=50)
    max_section_chars: int = Field(default=1500, ge=200, le=20000)

    # Hosted embeddings configuration (Google Gemini Developer API Free Tier)
    embedding_provider: str = Field(default="gemini")
    embedding_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta"
    )
    embedding_api_key: SecretStr | None = Field(default=None)
    embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0.0, le=60.0)
    embedding_batch_size: int = Field(default=50, ge=1, le=100)
    embedding_max_requests_per_session: int = Field(default=200, ge=1)

    # Hosted generation configuration (Groq Free Tier - used in Phase 2)
    llm_provider: str = Field(default="groq")
    llm_base_url: str = Field(default="https://api.groq.com/openai/v1")
    llm_api_key: SecretStr | None = Field(default=None)
    llm_model: str = Field(default="openai/gpt-oss-120b")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=60.0)
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_reasoning_effort: str | None = Field(default="low")
    llm_max_requests_per_session: int = Field(default=50, ge=1)
    llm_max_estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    llm_input_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)
    llm_output_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)

    def require_embedding_api_key(self) -> str:
        """Return the configured embedding API key or fail fast without fallback."""
        return self._extract_valid_secret(
            secret=self.embedding_api_key,
            env_var_name="EMBEDDING_API_KEY",
        )

    def require_llm_api_key(self) -> str:
        """Return the configured generation API key or fail fast without fallback."""
        return self._extract_valid_secret(
            secret=self.llm_api_key,
            env_var_name="LLM_API_KEY",
        )

    @staticmethod
    def _extract_valid_secret(secret: SecretStr | None, env_var_name: str) -> str:
        if secret is None:
            raise ConfigurationError(
                f"{env_var_name} is not configured. Set it in your local .env or environment."
            )
        value = secret.get_secret_value().strip()
        if not value or value.lower().startswith(_PLACEHOLDER_PREFIXES):
            raise ConfigurationError(
                f"{env_var_name} is empty or still set to a placeholder value."
            )
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
