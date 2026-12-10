"""Offline FastAPI integration tests verifying project_briefs/API_CONTRACT.md exactly."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.embeddings import DeterministicFakeEmbeddingClient
from app.ingestion import load_policy_corpus
from app.main import create_app
from app.providers import FakeLLM, LLMAnswerDraft, LLMCitationDraft, LLMQuotaError
from app.retrieval import PolicyRetriever
from app.schemas import RetrievedChunk
from app.service import PolicyQAService
from app.store import ChromaPolicyStore, VectorStoreError

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_POLICIES_DIR = REPO_ROOT / "data" / "policies"


def _build_offline_store(
    tmp_path: Path,
) -> tuple[ChromaPolicyStore, DeterministicFakeEmbeddingClient]:
    chunks, report = load_policy_corpus(OFFICIAL_POLICIES_DIR)
    assert report.chunks_created == 48
    embedder = DeterministicFakeEmbeddingClient(dimensions=64)
    vectors = embedder.embed_documents([c.embedding_text for c in chunks])
    store = ChromaPolicyStore(persist_dir=tmp_path / "chroma_api_test", collection_name="policies")
    store.rebuild_index(
        chunks=chunks,
        embeddings=vectors,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dimensions=embedder.dimensions,
    )
    # Reload fresh client to confirm persistence and zero rebuilds during /ask.
    reader_store = ChromaPolicyStore(
        persist_dir=tmp_path / "chroma_api_test",
        collection_name="policies",
    )
    reader_store.load_existing(
        expected_model=embedder.model_name,
        expected_dimensions=embedder.dimensions,
    )
    return reader_store, embedder


class _ControlledMultiPolicyRetriever:
    """Provides exact official chunks for deterministic multi-policy API contract tests."""

    def __init__(self, chunks_by_key: dict[tuple[str, str], RetrievedChunk]) -> None:
        self._chunks = chunks_by_key

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        q = question.lower()
        if "hotel" in q:
            return [
                self._chunks[("04_business_travel_policy", "4")],
                self._chunks[("05_expense_reimbursement_policy", "3")],
            ]
        if "certification" in q:
            return [
                self._chunks[("07_learning_and_development_policy", "4")],
                self._chunks[("01_annual_leave_policy", "6")],
            ]
        if "which days" in q and "office" in q:
            return [
                self._chunks[("03_remote_and_hybrid_work_policy", "1")],
                self._chunks[("10_working_hours_and_overtime_policy", "1")],
            ]
        if "deadline" in q and "expense claim" in q:
            return [
                self._chunks[("05_expense_reimbursement_policy", "2")],
                self._chunks[("05_expense_reimbursement_policy", "4")],
            ]
        return [
            self._chunks[("01_annual_leave_policy", "3")],
            self._chunks[("08_parental_leave_policy", "2")],
        ]


def _official_retrieved_map() -> dict[tuple[str, str], RetrievedChunk]:
    chunks, _ = load_policy_corpus(OFFICIAL_POLICIES_DIR)
    return {
        (c.doc_id, c.section): RetrievedChunk(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            source_file=c.source_file,
            doc_title=c.doc_title,
            preamble=c.preamble,
            section=c.section,
            section_title=c.section_title,
            chunk_index=c.chunk_index,
            raw_text=c.raw_text,
            content_hash=c.content_hash,
            distance=0.25,
            similarity=0.75,
        )
        for c in chunks
    }


def test_health_endpoint_exact_contract(tmp_path: Path) -> None:
    store, embedder = _build_offline_store(tmp_path)
    retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=6)
    app = create_app(service=PolicyQAService(retriever=retriever, llm=FakeLLM()))

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        body = resp.json()
        assert body == {"status": "ok"}
        assert set(body.keys()) == {"status"}


def test_ask_answered_single_policy_schema_and_no_index_rebuild(tmp_path: Path) -> None:
    store, embedder = _build_offline_store(tmp_path)
    initial_doc_calls = embedder.document_calls
    retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=6)
    app = create_app(service=PolicyQAService(retriever=retriever, llm=FakeLLM()))

    with TestClient(app) as client:
        question = "How much paternity leave do I get?"
        resp = client.post("/ask", json={"question": question})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")

        data = resp.json()
        assert set(data.keys()) == {"question", "answered", "answer", "citations"}
        assert data["question"] == question
        assert data["answered"] is True
        assert "10 working days" in data["answer"]
        assert len(data["citations"]) >= 1
        for cite in data["citations"]:
            assert set(cite.keys()) == {"doc_id", "section", "quote"}
        assert data["citations"][0]["doc_id"] == "08_parental_leave_policy"
        assert data["citations"][0]["section"] == "2"

        # Verify index was never rebuilt during /ask.
        assert embedder.document_calls == initial_doc_calls


def test_ask_multi_policy_q11_q12_and_close_section_q4_q6() -> None:
    retriever = _ControlledMultiPolicyRetriever(_official_retrieved_map())
    app = create_app(service=PolicyQAService(retriever=retriever, llm=FakeLLM()))  # type: ignore[arg-type]

    with TestClient(app) as client:
        # Q11
        q11 = (
            "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
            "Is that within the limit, and who needs to approve my claim?"
        )
        r11 = client.post("/ask", json={"question": q11})
        assert r11.status_code == 200
        b11 = r11.json()
        assert set(b11.keys()) == {"question", "answered", "answer", "citations"}
        assert b11["question"] == q11
        assert b11["answered"] is True
        assert {(c["doc_id"], c["section"]) for c in b11["citations"]} == {
            ("04_business_travel_policy", "4"),
            ("05_expense_reimbursement_policy", "3"),
        }

        # Q12
        q12 = (
            "The company paid NGN 300,000 for my certification. If I resign 8 months "
            "after finishing it, what do I owe, and what happens to my unused annual leave?"
        )
        r12 = client.post("/ask", json={"question": q12})
        assert r12.status_code == 200
        b12 = r12.json()
        assert b12["answered"] is True
        assert "NGN 150,000" in b12["answer"]
        assert {(c["doc_id"], c["section"]) for c in b12["citations"]} == {
            ("07_learning_and_development_policy", "4"),
            ("01_annual_leave_policy", "6"),
        }

        # Q4 & Q6
        r4 = client.post("/ask", json={"question": "Which days am I expected to be in the office?"})
        assert r4.status_code == 200
        assert r4.json()["citations"][0]["doc_id"] == "03_remote_and_hybrid_work_policy"
        assert r4.json()["citations"][0]["section"] == "1"

        r6 = client.post(
            "/ask",
            json={"question": "What is the deadline for submitting an expense claim?"},
        )
        assert r6.status_code == 200
        assert r6.json()["citations"][0]["doc_id"] == "05_expense_reimbursement_policy"
        assert r6.json()["citations"][0]["section"] == "2"


@pytest.mark.parametrize(
    "question",
    [
        "What percentage of my salary does the company contribute to my pension?",
        "Can I bring my dog to the office?",
        "What is the vesting schedule for employee stock options?",
    ],
)
def test_ask_unsupported_questions_q13_q14_q15_return_refusal_contract(
    tmp_path: Path,
    question: str,
) -> None:
    store, embedder = _build_offline_store(tmp_path)
    retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=6)
    app = create_app(service=PolicyQAService(retriever=retriever, llm=FakeLLM()))

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": question})
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"question", "answered", "answer", "citations"}
        assert data["question"] == question
        assert data["answered"] is False
        assert data["citations"] == []
        assert len(data["answer"].strip()) > 0


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "    "},
        {"question": "x" * 1001},
        {"question": "Valid?", "extra_field": "not allowed"},
    ],
)
def test_ask_validation_errors_return_exact_422_error_shape(payload: dict) -> None:
    retriever = _ControlledMultiPolicyRetriever(_official_retrieved_map())
    app = create_app(service=PolicyQAService(retriever=retriever, llm=FakeLLM()))  # type: ignore[arg-type]

    with TestClient(app) as client:
        resp = client.post("/ask", json=payload)
        assert resp.status_code == 422
        data = resp.json()
        assert set(data.keys()) == {"error"}
        assert isinstance(data["error"], str) and len(data["error"]) > 0
        assert "detail" not in data


def test_ask_malformed_json_returns_422_error_shape() -> None:
    retriever = _ControlledMultiPolicyRetriever(_official_retrieved_map())
    app = create_app(service=PolicyQAService(retriever=retriever, llm=FakeLLM()))  # type: ignore[arg-type]

    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            content="{not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422
        assert set(resp.json().keys()) == {"error"}


def test_internal_provider_store_and_citation_failures_return_500_never_refusal() -> None:
    retriever = _ControlledMultiPolicyRetriever(_official_retrieved_map())

    # 1. LLM provider quota/outage -> HTTP 500 {"error": "..."}
    app_llm_err = create_app(
        service=PolicyQAService(
            retriever=retriever,  # type: ignore[arg-type]
            llm=FakeLLM(raise_error=LLMQuotaError("Groq 429")),
        )
    )
    with TestClient(app_llm_err) as client:
        resp = client.post("/ask", json={"question": "How much paternity leave do I get?"})
        assert resp.status_code == 500
        assert set(resp.json().keys()) == {"error"}
        assert "answered" not in resp.json()

    # 2. Vector store failure -> HTTP 500 {"error": "..."}
    class _BrokenRetriever:
        def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
            raise VectorStoreError("disk error")

    app_store_err = create_app(
        service=PolicyQAService(retriever=_BrokenRetriever(), llm=FakeLLM())  # type: ignore[arg-type]
    )
    with TestClient(app_store_err) as client:
        resp = client.post("/ask", json={"question": "How much paternity leave do I get?"})
        assert resp.status_code == 500
        assert set(resp.json().keys()) == {"error"}

    # 3. Fabricated citation / unsupported claim / refusal-with-citation -> HTTP 500
    paternity_quote = (
        "Fathers and partners receive **10 working days** of paternity leave at full pay."
    )
    bad_drafts = [
        LLMAnswerDraft(
            answered=True,
            answer="You get 10 working days.",
            citations=[LLMCitationDraft(chunk_id="fake__s1__c0", quote="10 working days")],
        ),
        LLMAnswerDraft(
            answered=True,
            answer="You get 10 working days and NGN 999,000 bonus.",
            citations=[
                LLMCitationDraft(
                    chunk_id="08_parental_leave_policy__s2__c0",
                    quote=paternity_quote,
                )
            ],
        ),
        LLMAnswerDraft(
            answered=False,
            answer="No info.",
            citations=[
                LLMCitationDraft(
                    chunk_id="08_parental_leave_policy__s2__c0",
                    quote=paternity_quote,
                )
            ],
        ),
    ]
    for bad_draft in bad_drafts:
        app_bad = create_app(
            service=PolicyQAService(
                retriever=retriever,  # type: ignore[arg-type]
                llm=FakeLLM(responder=lambda _q, _c, d=bad_draft: d),
            )
        )
        with TestClient(app_bad) as client:
            resp = client.post("/ask", json={"question": "How much paternity leave do I get?"})
            assert resp.status_code == 500
            assert set(resp.json().keys()) == {"error"}
            assert "Traceback" not in resp.json()["error"]
