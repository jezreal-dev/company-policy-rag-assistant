"""Hosted Gemini embedding adapter (httpx-based) and deterministic test fake."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

from app.config import Settings


class EmbeddingError(RuntimeError):
    """Base error for embedding provider failures."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when embedding configuration is invalid or unsupported."""


class EmbeddingQuotaError(EmbeddingError):
    """Raised on HTTP 429/402/403 or when local session request ceiling is hit."""


@runtime_checkable
class EmbeddingClient(Protocol):
    """Minimal provider interface for document and query embeddings."""

    provider_name: str
    model_name: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed one or more document chunks for indexing."""

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed one or more user questions in a batch, preserving input order."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user question for retrieval."""


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of a vector (required for truncated Gemini MRL dims)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [float(v) for v in vector]
    return [float(v) / norm for v in vector]


class GeminiEmbeddingClient:
    """Hosted Google Gemini Developer API embedding adapter using pure httpx.

    Uses `batchEmbedContents` (`RETRIEVAL_DOCUMENT`) for indexing and `embedContent`
    (`RETRIEVAL_QUERY`) for queries. Performs zero retries and zero paid fallbacks.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        dimensions: int = 768,
        timeout_seconds: float = 30.0,
        batch_size: int = 50,
        max_requests_per_session: int = 200,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise EmbeddingConfigError("Gemini embedding API key must be non-empty.")
        if batch_size < 1 or batch_size > 100:
            raise EmbeddingConfigError("Gemini batch_size must be between 1 and 100.")

        self.provider_name = "gemini"
        self.model_name = model_name.removeprefix("models/")
        self.base_url = base_url.rstrip("/")
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_requests_per_session = max_requests_per_session
        self.requests_made = 0
        self._api_key = api_key.strip()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)

    def __repr__(self) -> str:
        # Never include _api_key in repr or logs.
        return (
            f"GeminiEmbeddingClient(model_name={self.model_name!r}, "
            f"dimensions={self.dimensions}, requests_made={self.requests_made})"
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _consume_request_budget(self) -> None:
        if self.requests_made >= self.max_requests_per_session:
            raise EmbeddingQuotaError(
                f"Embedding session request ceiling reached ({self.max_requests_per_session})."
            )
        self.requests_made += 1

    def _post(self, endpoint_path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._consume_request_budget()
        url = f"{self.base_url}/{endpoint_path.lstrip('/')}"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        try:
            response = self._client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise EmbeddingError("Embedding request timed out.") from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Embedding network error: {type(exc).__name__}") from exc

        if response.status_code in (402, 403, 429):
            raise EmbeddingQuotaError(
                f"Gemini embedding request blocked (HTTP {response.status_code}). "
                "Stopping cleanly without retry or paid fallback."
            )
        if response.status_code >= 400:
            raise EmbeddingError(
                f"Gemini embedding API returned HTTP {response.status_code}."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise EmbeddingError("Gemini embedding API returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise EmbeddingError("Unexpected non-object JSON from Gemini embedding API.")
        return data

    def _finalize_vector(self, raw_values: Any) -> list[float]:
        if not isinstance(raw_values, list) or len(raw_values) != self.dimensions:
            actual = len(raw_values) if isinstance(raw_values, list) else type(raw_values).__name__
            raise EmbeddingError(
                f"Expected embedding vector of length {self.dimensions}, got {actual}."
            )
        vector = [float(v) for v in raw_values]
        # Google recommends L2-normalizing truncated Matryoshka vectors (< 3072 dims).
        if self.dimensions < 3072:
            return l2_normalize(vector)
        return vector

    def _embed_batch(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        model_resource = f"models/{self.model_name}"

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            requests_payload = [
                {
                    "model": model_resource,
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": self.dimensions,
                }
                for text in batch
            ]
            data = self._post(
                endpoint_path=f"{model_resource}:batchEmbedContents",
                payload={"requests": requests_payload},
            )
            embeddings_list = data.get("embeddings")
            if not isinstance(embeddings_list, list) or len(embeddings_list) != len(batch):
                raise EmbeddingError(
                    "Gemini batchEmbedContents response count did not match input batch size."
                )
            for item in embeddings_list:
                values = item.get("values") if isinstance(item, dict) else None
                all_vectors.append(self._finalize_vector(values))

        return all_vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_batch(texts=texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        for idx, text in enumerate(texts):
            if not text.strip():
                raise EmbeddingError(f"Cannot embed an empty query at index {idx}.")
        return self._embed_batch(texts=texts, task_type="RETRIEVAL_QUERY")

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")

        model_resource = f"models/{self.model_name}"
        payload = {
            "model": model_resource,
            "content": {"parts": [{"text": text}]},
            "taskType": "RETRIEVAL_QUERY",
            "outputDimensionality": self.dimensions,
        }
        data = self._post(endpoint_path=f"{model_resource}:embedContent", payload=payload)
        embedding_obj = data.get("embedding")
        values = embedding_obj.get("values") if isinstance(embedding_obj, dict) else None
        return self._finalize_vector(values)


def build_embedding_client(settings: Settings) -> EmbeddingClient:
    """Instantiate the approved hosted embedding adapter without any local downloads."""
    provider = settings.embedding_provider.strip().lower()
    if provider != "gemini":
        raise EmbeddingConfigError(
            f"Unsupported EMBEDDING_PROVIDER={settings.embedding_provider!r}. "
            "Only hosted 'gemini' embeddings are approved for this project."
        )

    api_key = settings.require_embedding_api_key()
    return GeminiEmbeddingClient(
        api_key=api_key,
        model_name=settings.embedding_model,
        base_url=settings.embedding_base_url,
        dimensions=settings.embedding_dimensions,
        timeout_seconds=settings.embedding_timeout_seconds,
        batch_size=settings.embedding_batch_size,
        max_requests_per_session=settings.embedding_max_requests_per_session,
    )


class DeterministicFakeEmbeddingClient:
    """Deterministic lexical-hash embedder strictly for offline unit/integration tests.

    Produces repeatable, L2-normalized vectors with basic token-overlap similarity so
    offline ChromaDB persistence and retrieval tests can verify ranking without network
    calls or local ML model downloads. Never use for official evaluation.
    """

    _TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(self, dimensions: int = 64, model_name: str = "fake-deterministic-embed") -> None:
        self.provider_name = "fake"
        self.model_name = model_name
        self.dimensions = dimensions
        self.document_calls = 0
        self.query_batch_calls = 0
        self.query_calls = 0

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = self._TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        return l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._embed_single(t) for t in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.query_batch_calls += 1
        return [self._embed_single(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed_single(text)
