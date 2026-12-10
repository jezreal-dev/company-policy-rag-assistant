"""Unit tests for PolicyQAService orchestration, Q4/Q6/Q11/Q12/Q13-15, and error separation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.embeddings import EmbeddingQuotaError
from app.ingestion import load_policy_corpus
from app.providers import FakeLLM, LLMAnswerDraft, LLMCitationDraft, LLMOutputError, LLMQuotaError
from app.schemas import PolicyChunk, RetrievedChunk
from app.service import InvalidAnswerError, PolicyQAService, ServiceDependencyError
from app.store import VectorStoreError

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_POLICIES_DIR = REPO_ROOT / "data" / "policies"


def _to_retrieved(chunk: PolicyChunk, distance: float = 0.25) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        source_file=chunk.source_file,
        doc_title=chunk.doc_title,
        preamble=chunk.preamble,
        section=chunk.section,
        section_title=chunk.section_title,
        chunk_index=chunk.chunk_index,
        raw_text=chunk.raw_text,
        content_hash=chunk.content_hash,
        distance=distance,
        similarity=1.0 - distance,
    )


class _StubRetriever:
    """Deterministic retriever returning exact official policy chunks for unit testing."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None, error: Exception | None = None):
        self._chunks = chunks or []
        self._error = error

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if self._error is not None:
            raise self._error
        return self._chunks[: top_k or len(self._chunks)]


def _corpus_map() -> dict[tuple[str, str], PolicyChunk]:
    chunks, _ = load_policy_corpus(OFFICIAL_POLICIES_DIR)
    return {(c.doc_id, c.section): c for c in chunks}


def test_q4_distinguishes_hybrid_anchor_days_from_working_week() -> None:
    corpus = _corpus_map()
    # Provide closely related distracting sections just like live Phase 1 retrieval for Q4.
    retrieved = [
        _to_retrieved(corpus[("03_remote_and_hybrid_work_policy", "1")], 0.31),
        _to_retrieved(corpus[("10_working_hours_and_overtime_policy", "2")], 0.33),
        _to_retrieved(corpus[("10_working_hours_and_overtime_policy", "1")], 0.35),
    ]
    service = PolicyQAService(retriever=_StubRetriever(retrieved), llm=FakeLLM())  # type: ignore[arg-type]

    q4 = "Which days am I expected to be in the office?"
    response = service.ask(q4)

    assert response.question == q4
    assert response.answered is True
    assert "Tuesday" in response.answer and "Thursday" in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].doc_id == "03_remote_and_hybrid_work_policy"
    assert response.citations[0].section == "1"


def test_q6_distinguishes_submission_deadline_from_payroll_cutoff() -> None:
    corpus = _corpus_map()
    # Provide both Section 2 (30 days) and closely related Section 4 (before 20th payroll cutoff).
    retrieved = [
        _to_retrieved(corpus[("05_expense_reimbursement_policy", "2")], 0.28),
        _to_retrieved(corpus[("05_expense_reimbursement_policy", "4")], 0.29),
    ]
    service = PolicyQAService(retriever=_StubRetriever(retrieved), llm=FakeLLM())  # type: ignore[arg-type]

    q6 = "What is the deadline for submitting an expense claim?"
    response = service.ask(q6)

    assert response.question == q6
    assert response.answered is True
    assert "30 days" in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].doc_id == "05_expense_reimbursement_policy"
    assert response.citations[0].section == "2"


def test_q11_and_q12_combine_multi_policy_evidence() -> None:
    corpus = _corpus_map()

    # Q11: Travel policy #4 + Expense policy #3
    q11_chunks = [
        _to_retrieved(corpus[("04_business_travel_policy", "4")], 0.26),
        _to_retrieved(corpus[("05_expense_reimbursement_policy", "3")], 0.29),
    ]
    svc_q11 = PolicyQAService(retriever=_StubRetriever(q11_chunks), llm=FakeLLM())  # type: ignore[arg-type]
    q11 = (
        "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
        "Is that within the limit, and who needs to approve my claim?"
    )
    res11 = svc_q11.ask(q11)
    assert res11.answered is True
    assert {(c.doc_id, c.section) for c in res11.citations} == {
        ("04_business_travel_policy", "4"),
        ("05_expense_reimbursement_policy", "3"),
    }

    # Q12: L&D policy #4 + Annual leave policy #6
    q12_chunks = [
        _to_retrieved(corpus[("07_learning_and_development_policy", "4")], 0.27),
        _to_retrieved(corpus[("01_annual_leave_policy", "6")], 0.32),
    ]
    svc_q12 = PolicyQAService(retriever=_StubRetriever(q12_chunks), llm=FakeLLM())  # type: ignore[arg-type]
    q12 = (
        "The company paid NGN 300,000 for my certification. If I resign 8 months "
        "after finishing it, what do I owe, and what happens to my unused annual leave?"
    )
    res12 = svc_q12.ask(q12)
    assert res12.answered is True
    assert "NGN 150,000" in res12.answer
    assert {(c.doc_id, c.section) for c in res12.citations} == {
        ("07_learning_and_development_policy", "4"),
        ("01_annual_leave_policy", "6"),
    }


@pytest.mark.parametrize(
    "question",
    [
        "What percentage of my salary does the company contribute to my pension?",
        "Can I bring my dog to the office?",
        "What is the vesting schedule for employee stock options?",
    ],
)
def test_q13_q14_q15_return_clean_refusals_with_empty_citations(question: str) -> None:
    corpus = _corpus_map()
    unrelated_chunks = [
        _to_retrieved(corpus[("03_remote_and_hybrid_work_policy", "1")], 0.37),
        _to_retrieved(corpus[("01_annual_leave_policy", "3")], 0.40),
    ]
    service = PolicyQAService(retriever=_StubRetriever(unrelated_chunks), llm=FakeLLM())  # type: ignore[arg-type]

    response = service.ask(question)
    assert response.question == question
    assert response.answered is False
    assert response.citations == []
    assert "do not contain" in response.answer.lower()


def test_empty_retrieval_returns_legitimate_refusal_without_calling_llm() -> None:
    fake_llm = FakeLLM()
    service = PolicyQAService(retriever=_StubRetriever([]), llm=fake_llm)  # type: ignore[arg-type]

    response = service.ask("Can I bring my dog to the office?")
    assert response.answered is False
    assert response.citations == []
    assert fake_llm.call_count == 0


@pytest.mark.parametrize(
    "error",
    [
        EmbeddingQuotaError("Gemini 429"),
        VectorStoreError("ChromaDB unavailable"),
    ],
)
def test_retrieval_failures_raise_dependency_error_not_refusal(error: Exception) -> None:
    service = PolicyQAService(retriever=_StubRetriever(error=error), llm=FakeLLM())  # type: ignore[arg-type]
    with pytest.raises(ServiceDependencyError):
        service.ask("How much paternity leave do I get?")


def test_llm_failures_and_invalid_citations_are_not_disguised_as_refusals() -> None:
    corpus = _corpus_map()
    chunks = [_to_retrieved(corpus[("08_parental_leave_policy", "2")], 0.28)]

    svc_quota = PolicyQAService(
        retriever=_StubRetriever(chunks),  # type: ignore[arg-type]
        llm=FakeLLM(raise_error=LLMQuotaError("Groq 429")),
    )
    with pytest.raises(ServiceDependencyError):
        svc_quota.ask("How much paternity leave do I get?")

    svc_bad_output = PolicyQAService(
        retriever=_StubRetriever(chunks),  # type: ignore[arg-type]
        llm=FakeLLM(raise_error=LLMOutputError("Truncated JSON")),
    )
    with pytest.raises(InvalidAnswerError):
        svc_bad_output.ask("How much paternity leave do I get?")

    svc_bad_cite = PolicyQAService(
        retriever=_StubRetriever(chunks),  # type: ignore[arg-type]
        llm=FakeLLM(
            responder=lambda _q, _c: LLMAnswerDraft(
                answered=True,
                answer="Fathers get 10 working days.",
                citations=[
                    LLMCitationDraft(chunk_id="fabricated__s1__c0", quote="10 working days")
                ],
            )
        ),
    )
    with pytest.raises(InvalidAnswerError):
        svc_bad_cite.ask("How much paternity leave do I get?")


def test_q7_distinguishes_lost_laptop_from_stolen_laptop_conditionally() -> None:
    corpus = _corpus_map()
    chunks = [_to_retrieved(corpus[("06_it_equipment_and_security_policy", "2")], 0.27)]
    service = PolicyQAService(retriever=_StubRetriever(chunks), llm=FakeLLM())  # type: ignore[arg-type]

    lost_resp = service.ask("I lost my work laptop. What should I do?")
    assert lost_resp.answered is True
    assert "24 hours" in lost_resp.answer
    assert "it-support@kestrelnova.example" in lost_resp.answer
    assert "if the laptop was stolen" in lost_resp.answer.lower()
    assert lost_resp.citations[0].doc_id == "06_it_equipment_and_security_policy"
    assert lost_resp.citations[0].section == "2"

    stolen_resp = service.ask("My work laptop was stolen. What should I do?")
    assert stolen_resp.answered is True
    assert "because it was stolen" in stolen_resp.answer.lower()
    assert "police" in stolen_resp.answer.lower()


def test_usage_and_rate_limit_headers_preserved_when_citation_validation_fails() -> None:
    from app.providers import LLMGenerationResult, LLMUsage

    corpus = _corpus_map()
    chunks = [_to_retrieved(corpus[("01_annual_leave_policy", "3")], 0.28)]

    class _BadQuoteLLMWithTelemetry:
        provider_name = "groq"
        model_name = "openai/gpt-oss-120b"

        def generate_answer(self, question: str, chunks) -> LLMGenerationResult:
            return LLMGenerationResult(
                draft=LLMAnswerDraft(
                    answered=True,
                    answer="Full-time employees receive 20 working days.",
                    citations=[
                        LLMCitationDraft(
                            chunk_id=chunks[0].chunk_id,
                            quote="Paraphrased quote not in source policy.",
                        )
                    ],
                ),
                usage=LLMUsage(prompt_tokens=1050, completion_tokens=160, total_tokens=1210),
                provider="groq",
                model="openai/gpt-oss-120b",
                finish_reason="stop",
                rate_limit_headers={
                    "x-ratelimit-limit-tokens": "8000",
                    "x-ratelimit-remaining-tokens": "6790",
                },
            )

    service = PolicyQAService(
        retriever=_StubRetriever(chunks),  # type: ignore[arg-type]
        llm=_BadQuoteLLMWithTelemetry(),  # type: ignore[arg-type]
    )
    with pytest.raises(InvalidAnswerError) as exc_info:
        service.ask("How many days of annual leave do I get after my probation ends?")

    assert exc_info.value.category == "invalid_quote"
    assert exc_info.value.usage.prompt_tokens == 1050
    assert exc_info.value.usage.completion_tokens == 160
    assert exc_info.value.usage.total_tokens == 1210
    assert exc_info.value.rate_limit_headers["x-ratelimit-limit-tokens"] == "8000"

