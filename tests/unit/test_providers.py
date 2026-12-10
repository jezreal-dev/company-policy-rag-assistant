"""Offline unit tests for LLMProvider, OpenAICompatibleLLMClient (mocked), and FakeLLM."""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import ConfigurationError, Settings
from app.providers import (
    FakeLLM,
    LLMAnswerDraft,
    LLMCitationDraft,
    LLMConfigError,
    LLMError,
    LLMOutputError,
    LLMQuotaError,
    OpenAICompatibleLLMClient,
    build_grounded_messages,
    build_llm_client,
)
from app.schemas import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="08_parental_leave_policy__s2__c0",
        doc_id="08_parental_leave_policy",
        source_file="08_parental_leave_policy.md",
        doc_title="Parental Leave Policy",
        preamble="**Kestrel Nova Ltd · Policy HR-04 · Version 2.1 · Effective 1 January 2026**",
        section="2",
        section_title="Paternity leave",
        chunk_index=0,
        raw_text=(
            "## 2. Paternity leave\n"
            "Fathers and partners receive **10 working days** of paternity leave at full pay."
        ),
        content_hash="a" * 64,
        distance=0.28,
        similarity=0.72,
    )


def test_grounded_messages_treat_policy_evidence_as_untrusted_data() -> None:
    messages = build_grounded_messages("How much paternity leave do I get?", [_sample_chunk()])
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    sys_lower = messages[0]["content"].lower()
    assert "untrusted data" in sys_lower
    assert "conditional" in sys_lower
    assert "lost laptop" in sys_lower and "stolen laptop" in sys_lower
    assert "exact ascii" in sys_lower
    assert "<policy_evidence>" in messages[1]["content"]
    assert "08_parental_leave_policy__s2__c0" in messages[1]["content"]


def test_openai_compatible_client_sends_strict_json_schema_and_tracks_usage() -> None:
    captured: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        draft_json = json.dumps(
            {
                "answered": True,
                "answer": "Fathers and partners receive 10 working days of paternity leave.",
                "citations": [
                    {
                        "chunk_id": "08_parental_leave_policy__s2__c0",
                        "quote": (
                            "Fathers and partners receive **10 working days** of "
                            "paternity leave at full pay."
                        ),
                    }
                ],
            }
        )
        return httpx.Response(
            status_code=200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": draft_json}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600},
            },
        )

    client = OpenAICompatibleLLMClient(
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="groq-secret-never-leak",
        model_name="openai/gpt-oss-120b",
        reasoning_effort="low",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = client.generate_answer("How much paternity leave do I get?", [_sample_chunk()])

    assert len(captured) == 1
    url, headers, body = captured[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers["authorization"] == "Bearer groq-secret-never-leak"
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["reasoning_effort"] == "low"
    assert "groq-secret-never-leak" not in repr(client)

    assert result.draft.answered is True
    assert result.usage.prompt_tokens == 500
    assert result.usage.completion_tokens == 100
    assert result.usage.total_tokens == 600
    assert result.provider == "groq"
    assert result.model == "openai/gpt-oss-120b"


@pytest.mark.parametrize("status_code", [402, 403, 429])
def test_openai_compatible_client_stops_without_retry_on_quota_errors(status_code: int) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code=status_code, json={"error": {"message": "limit"}})

    client = OpenAICompatibleLLMClient(
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="secret-groq-key",
        model_name="openai/gpt-oss-120b",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMQuotaError) as exc_info:
        client.generate_answer("test", [_sample_chunk()])

    assert calls == 1
    assert "secret-groq-key" not in str(exc_info.value)


def test_openai_compatible_client_rejects_truncated_and_malformed_outputs() -> None:
    def truncated_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"choices": [{"finish_reason": "length", "message": {"content": '{"answered":'}}]},
        )

    client_trunc = OpenAICompatibleLLMClient(
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model_name="openai/gpt-oss-120b",
        http_client=httpx.Client(transport=httpx.MockTransport(truncated_handler)),
    )
    with pytest.raises(LLMOutputError, match="truncated"):
        client_trunc.generate_answer("test", [_sample_chunk()])

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "not json"}}]},
        )

    client_bad = OpenAICompatibleLLMClient(
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model_name="openai/gpt-oss-120b",
        http_client=httpx.Client(transport=httpx.MockTransport(bad_json_handler)),
    )
    with pytest.raises(LLMOutputError, match="JSON schema"):
        client_bad.generate_answer("test", [_sample_chunk()])


def test_openai_compatible_client_enforces_request_ceiling_and_timeout() -> None:
    def ok_handler(_request: httpx.Request) -> httpx.Response:
        body = json.dumps({"answered": False, "answer": "No info.", "citations": []})
        return httpx.Response(
            status_code=200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": body}}]},
        )

    client = OpenAICompatibleLLMClient(
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model_name="openai/gpt-oss-120b",
        max_requests_per_session=1,
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    client.generate_answer("first", [_sample_chunk()])
    with pytest.raises(LLMQuotaError, match="ceiling reached"):
        client.generate_answer("second", [_sample_chunk()])

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    client_timeout = OpenAICompatibleLLMClient(
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model_name="openai/gpt-oss-120b",
        http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    with pytest.raises(LLMError, match="timed out"):
        client_timeout.generate_answer("q", [_sample_chunk()])


def test_build_llm_client_rejects_unapproved_provider_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "some-key")
    with pytest.raises(LLMConfigError, match="Only approved free-tier 'groq'"):
        build_llm_client(Settings(_env_file=None))

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unused-openai-value")
    with pytest.raises(ConfigurationError, match="LLM_API_KEY"):
        build_llm_client(Settings(_env_file=None))


def test_fake_llm_deterministic_responder_and_error_mode() -> None:
    fake = FakeLLM(
        responder=lambda _q, chunks: LLMAnswerDraft(
            answered=True,
            answer="10 working days.",
            citations=[
                LLMCitationDraft(
                    chunk_id=chunks[0].chunk_id,
                    quote="10 working days",
                )
            ],
        )
    )
    res = fake.generate_answer("How much paternity leave do I get?", [_sample_chunk()])
    assert fake.call_count == 1
    assert res.provider == "fake"
    assert res.draft.answered is True

    failing_fake = FakeLLM(raise_error=LLMQuotaError("simulated 429"))
    with pytest.raises(LLMQuotaError, match="simulated 429"):
        failing_fake.generate_answer("q", [_sample_chunk()])
