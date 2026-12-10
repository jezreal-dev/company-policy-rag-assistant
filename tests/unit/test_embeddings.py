"""Offline unit tests for the Gemini httpx embedding adapter (using MockTransport)."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from app.config import Settings
from app.embeddings import (
    DeterministicFakeEmbeddingClient,
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingQuotaError,
    GeminiEmbeddingClient,
    build_embedding_client,
)


def test_gemini_batch_embed_documents_payload_and_l2_normalization() -> None:
    captured_requests: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), dict(request.headers), body))
        n = len(body["requests"])
        return httpx.Response(
            status_code=200,
            json={"embeddings": [{"values": [3.0, 4.0, 0.0, 0.0]} for _ in range(n)]},
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = GeminiEmbeddingClient(
        api_key="test-secret-key-do-not-leak",
        model_name="gemini-embedding-001",
        dimensions=4,
        batch_size=2,
        http_client=mock_client,
    )

    vectors = embedder.embed_documents(["doc one", "doc two", "doc three"])

    assert len(vectors) == 3
    assert len(captured_requests) == 2  # 3 docs with batch_size=2 -> 2 HTTP calls
    assert embedder.requests_made == 2

    url0, headers0, body0 = captured_requests[0]
    assert url0.endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert "test-secret-key" not in url0
    assert headers0["x-goog-api-key"] == "test-secret-key-do-not-leak"
    assert body0["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert body0["requests"][0]["outputDimensionality"] == 4

    # [3, 4, 0, 0] L2-normalized -> [0.6, 0.8, 0.0, 0.0]
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)
    assert "test-secret-key" not in repr(embedder)


def test_gemini_embed_query_uses_retrieval_query_task_type() -> None:
    captured_body: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(request.content.decode("utf-8"))
        assert str(request.url).endswith("/models/gemini-embedding-001:embedContent")
        return httpx.Response(status_code=200, json={"embedding": {"values": [0.0, 5.0, 0.0, 0.0]}})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = GeminiEmbeddingClient(
        api_key="test-key",
        dimensions=4,
        http_client=mock_client,
    )

    vec = embedder.embed_query("How much paternity leave do I get?")
    assert captured_body["taskType"] == "RETRIEVAL_QUERY"
    assert captured_body["outputDimensionality"] == 4
    assert vec == [0.0, 1.0, 0.0, 0.0]


@pytest.mark.parametrize("status_code", [402, 403, 429])
def test_gemini_quota_and_billing_errors_stop_cleanly_without_retry(status_code: int) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(status_code=status_code, json={"error": {"message": "quota"}})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = GeminiEmbeddingClient(
        api_key="secret-token-xyz",
        dimensions=4,
        http_client=mock_client,
    )

    with pytest.raises(EmbeddingQuotaError) as exc_info:
        embedder.embed_query("test question")

    assert call_count == 1  # Strictly zero retries
    assert "secret-token-xyz" not in str(exc_info.value)


def test_gemini_session_request_ceiling_is_enforced() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, json={"embedding": {"values": [1.0, 0.0, 0.0, 0.0]}})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = GeminiEmbeddingClient(
        api_key="test-key",
        dimensions=4,
        max_requests_per_session=1,
        http_client=mock_client,
    )

    embedder.embed_query("first call allowed")
    with pytest.raises(EmbeddingQuotaError, match="ceiling reached"):
        embedder.embed_query("second call blocked")


def test_gemini_timeout_raises_clean_embedding_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = GeminiEmbeddingClient(api_key="test-key", dimensions=4, http_client=mock_client)

    with pytest.raises(EmbeddingError, match="timed out"):
        embedder.embed_query("test")


def test_build_embedding_client_rejects_unapproved_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_API_KEY", "some-key")
    settings = Settings(_env_file=None)

    with pytest.raises(EmbeddingConfigError, match="Only hosted 'gemini'"):
        build_embedding_client(settings)


def test_deterministic_fake_embedder_produces_normalized_vectors() -> None:
    fake = DeterministicFakeEmbeddingClient(dimensions=64)
    v1 = fake.embed_query("annual leave probation")
    v2 = fake.embed_query("annual leave probation")
    assert len(v1) == 64
    assert v1 == v2
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)


def test_gemini_batch_embed_queries_single_request_payload_and_order_preservation() -> None:
    captured_requests: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), dict(request.headers), body))
        # Return distinct basis vectors keyed by input order so ordering is provable.
        reqs = body["requests"]
        embeddings = []
        for idx, item in enumerate(reqs):
            q_text = item["content"]["parts"][0]["text"]
            q_num = int(q_text.split(":")[0].removeprefix("Q"))
            vec = [0.0, 0.0, 0.0, 0.0]
            vec[q_num % 4] = float(q_num)
            vec[(q_num + 1) % 4] = float(idx + 1)
            embeddings.append({"values": vec})
        return httpx.Response(status_code=200, json={"embeddings": embeddings})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = GeminiEmbeddingClient(
        api_key="batch-secret-key",
        model_name="gemini-embedding-001",
        dimensions=4,
        batch_size=50,
        http_client=mock_client,
    )

    questions = [f"Q{i}: Official test question {i}" for i in range(1, 16)]
    vectors = embedder.embed_queries(questions)

    # All 15 questions must be sent in ONE single batchEmbedContents call.
    assert len(captured_requests) == 1
    assert embedder.requests_made == 1
    assert len(vectors) == 15

    url, headers, body = captured_requests[0]
    assert url.endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert "batch-secret-key" not in url
    assert headers["x-goog-api-key"] == "batch-secret-key"
    assert len(body["requests"]) == 15
    assert all(r["taskType"] == "RETRIEVAL_QUERY" for r in body["requests"])
    assert all(r["outputDimensionality"] == 4 for r in body["requests"])
    assert [r["content"]["parts"][0]["text"] for r in body["requests"]] == questions

    # Verify exact order preservation and L2 normalization on every returned vector.
    for idx, vec in enumerate(vectors):
        q_num = idx + 1
        assert len(vec) == 4
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-6)
        raw = [0.0, 0.0, 0.0, 0.0]
        raw[q_num % 4] = float(q_num)
        raw[(q_num + 1) % 4] = float(idx + 1)
        norm = math.sqrt(sum(v * v for v in raw))
        expected = [v / norm for v in raw]
        assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(vec, expected, strict=True))


def test_gemini_batch_embed_queries_rejects_empty_query_before_network_call() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(status_code=200, json={"embeddings": []})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = GeminiEmbeddingClient(api_key="test-key", dimensions=4, http_client=mock_client)

    with pytest.raises(EmbeddingError, match="index 1"):
        embedder.embed_queries(["Valid question", "   "])
    assert call_count == 0
    assert embedder.requests_made == 0


def test_gemini_batch_embed_queries_validates_count_and_dimensions() -> None:
    def wrong_count_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"embeddings": [{"values": [1.0, 0.0, 0.0, 0.0]}]},
        )

    embedder_count = GeminiEmbeddingClient(
        api_key="test-key",
        dimensions=4,
        http_client=httpx.Client(transport=httpx.MockTransport(wrong_count_handler)),
    )
    with pytest.raises(EmbeddingError, match="did not match input batch size"):
        embedder_count.embed_queries(["q1", "q2"])

    def wrong_dim_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, json={"embeddings": [{"values": [1.0, 0.0]}]})

    embedder_dim = GeminiEmbeddingClient(
        api_key="test-key",
        dimensions=4,
        http_client=httpx.Client(transport=httpx.MockTransport(wrong_dim_handler)),
    )
    with pytest.raises(EmbeddingError, match="Expected embedding vector of length 4"):
        embedder_dim.embed_queries(["q1"])


@pytest.mark.parametrize("status_code", [402, 403, 429])
def test_gemini_batch_embed_queries_stops_without_retry_on_quota_errors(status_code: int) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(status_code=status_code, json={"error": {"message": "exhausted"}})

    embedder = GeminiEmbeddingClient(
        api_key="secret-batch-token",
        dimensions=4,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(EmbeddingQuotaError) as exc_info:
        embedder.embed_queries(["q1", "q2"])

    assert call_count == 1
    assert "secret-batch-token" not in str(exc_info.value)

