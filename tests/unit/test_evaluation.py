"""Offline unit tests for evaluation/manifest.json, scorecard.py, and run_evaluation.py."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.ingestion import load_policy_corpus
from app.providers import FakeLLM, LLMAnswerDraft, LLMCitationDraft, LLMQuotaError
from app.schemas import Citation, RetrievedChunk
from app.store import VectorStoreError
from evaluation.run_evaluation import main as run_eval_main
from evaluation.run_evaluation import run_evaluation
from evaluation.scorecard import (
    RESULTS_CSV_COLUMNS,
    EvaluationRecord,
    format_citations_csv,
    load_manifest,
    load_policy_texts,
    score_record,
    validate_manifest_against_csv,
    write_results_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "evaluation" / "manifest.json"
QUESTIONS_CSV = REPO_ROOT / "evaluation" / "test_questions.csv"
POLICIES_DIR = REPO_ROOT / "data" / "policies"


def _all_policy_retrieved_chunks() -> dict[tuple[str, str], RetrievedChunk]:
    chunks, _ = load_policy_corpus(POLICIES_DIR)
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


class _ManifestDrivenRetriever:
    """Deterministic offline retriever returning expected chunks for all 15 questions."""

    def __init__(self) -> None:
        self._chunks = _all_policy_retrieved_chunks()
        self.manifest = load_manifest(MANIFEST_PATH)
        self.by_question = {q.question: q for q in self.manifest.questions}
        self.batch_calls = 0

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        q_item = self.by_question[question]
        if q_item.expected_sources:
            return [self._chunks[(s.doc_id, s.section)] for s in q_item.expected_sources]
        # Unanswerable Q13-Q15 receive unrelated workplace chunks just like live retrieval.
        return [
            self._chunks[("03_remote_and_hybrid_work_policy", "1")],
            self._chunks[("01_annual_leave_policy", "3")],
        ]

    def retrieve_batch(
        self,
        questions: Sequence[str],
        top_k: int | None = None,
    ) -> list[list[RetrievedChunk]]:
        self.batch_calls += 1
        return [self.retrieve(q, top_k=top_k) for q in questions]


def _full_15_question_responder(
    question: str,
    chunks: Sequence[RetrievedChunk],
) -> LLMAnswerDraft:
    """Deterministic FakeLLM responder covering all 15 official questions for offline tests."""
    by_key = {(c.doc_id, c.section): c for c in chunks}
    q_low = question.lower()

    if "probation" in q_low:
        c = by_key[("01_annual_leave_policy", "3")]
        return LLMAnswerDraft(
            answered=True,
            answer="Full-time employees receive 20 working days of paid annual leave per year.",
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote="Full-time employees receive **20 working days** of paid annual leave",
                )
            ],
        )
    if "carry over" in q_low:
        c = by_key[("01_annual_leave_policy", "5")]
        return LLMAnswerDraft(
            answered=True,
            answer="Up to 5 unused days may be carried over and must be used by 31 March.",
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "Up to **5 unused days** may be carried over into the next "
                        "calendar year."
                    ),
                ),
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote="Carried-over days must be used by **31 March**",
                ),
            ],
        )
    if "medical certificate" in q_low:
        c = by_key[("02_sick_leave_policy", "3")]
        return LLMAnswerDraft(
            answered=True,
            answer=(
                "A medical certificate is required for any absence of more than "
                "2 consecutive working days."
            ),
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote="required for any absence of **more than 2 consecutive working days**.",
                )
            ],
        )
    if "which days" in q_low and "office" in q_low:
        c = by_key[("03_remote_and_hybrid_work_policy", "1")]
        return LLMAnswerDraft(
            answered=True,
            answer=(
                "Tuesday and Thursday are anchor days when all hybrid staff are "
                "expected in the office."
            ),
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "**Tuesday and Thursday** are anchor days: all hybrid staff "
                        "are expected in the office on these days."
                    ),
                )
            ],
        )
    if "international trip" in q_low:
        c = by_key[("04_business_travel_policy", "2")]
        return LLMAnswerDraft(
            answered=True,
            answer="International travel must be requested at least 21 days before departure.",
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "International travel must be requested at least **21 days** "
                        "before departure."
                    ),
                )
            ],
        )
    if "expense claim" in q_low:
        c = by_key[("05_expense_reimbursement_policy", "2")]
        return LLMAnswerDraft(
            answered=True,
            answer="Submit claims in Spendly within 30 days of the expense.",
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "Submit claims in the Spendly expense tool within **30 days** "
                        "of the expense."
                    ),
                )
            ],
        )
    if "lost my work laptop" in q_low:
        c = by_key[("06_it_equipment_and_security_policy", "2")]
        return LLMAnswerDraft(
            answered=True,
            answer=(
                "Report the lost laptop to IT Support "
                "(it-support@kestrelnova.example) within 24 hours."
            ),
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "Report a lost or stolen device to IT Support "
                        "(it-support@kestrelnova.example) **within 24 hours**."
                    ),
                )
            ],
        )
    if "yearly budget" in q_low:
        c = by_key[("07_learning_and_development_policy", "1")]
        return LLMAnswerDraft(
            answered=True,
            answer=(
                "Each permanent employee has a learning budget of NGN 400,000 "
                "per calendar year."
            ),
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "Each permanent employee has a learning budget of "
                        "**NGN 400,000 per calendar year**"
                    ),
                )
            ],
        )
    if "paternity leave" in q_low:
        c = by_key[("08_parental_leave_policy", "2")]
        return LLMAnswerDraft(
            answered=True,
            answer="Fathers and partners receive 10 working days of paternity leave at full pay.",
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "Fathers and partners receive **10 working days** of "
                        "paternity leave at full pay."
                    ),
                )
            ],
        )
    if "supplier sent me a gift" in q_low:
        c = by_key[("09_code_of_conduct_gifts_policy", "2")]
        return LLMAnswerDraft(
            answered=True,
            answer=(
                "Because the gift exceeds NGN 15,000, you must declare it to Compliance within "
                "5 working days; Compliance decides whether it may be kept, returned, or donated."
            ),
            citations=[
                LLMCitationDraft(
                    chunk_id=c.chunk_id,
                    quote=(
                        "Gifts above NGN 15,000 must be **declared to Compliance within "
                        "5 working days** (compliance@kestrelnova.example). Compliance decides "
                        "whether the gift may be kept, returned or donated."
                    ),
                )
            ],
        )
    if "hotel costing ngn 70,000" in q_low:
        c1 = by_key[("04_business_travel_policy", "4")]
        c2 = by_key[("05_expense_reimbursement_policy", "3")]
        return LLMAnswerDraft(
            answered=True,
            answer=(
                "Yes, NGN 70,000 is within the NGN 80,000 domestic hotel limit. Because it is "
                "above NGN 50,000, it needs line manager and Finance approval."
            ),
            citations=[
                LLMCitationDraft(
                    chunk_id=c1.chunk_id,
                    quote="Domestic hotels: maximum **NGN 80,000 per night**.",
                ),
                LLMCitationDraft(
                    chunk_id=c2.chunk_id,
                    quote="Items **above NGN 50,000**: line manager **and** Finance approval.",
                ),
            ],
        )
    if "certification" in q_low and "resign" in q_low:
        c1 = by_key[("07_learning_and_development_policy", "4")]
        c2 = by_key[("01_annual_leave_policy", "6")]
        return LLMAnswerDraft(
            answered=True,
            answer=(
                "You owe 50% of the certification cost (NGN 150,000). Accrued unused annual "
                "leave is paid out at your basic daily rate in your final salary."
            ),
            citations=[
                LLMCitationDraft(
                    chunk_id=c1.chunk_id,
                    quote="the employee must repay **50%** of the cost.",
                ),
                LLMCitationDraft(
                    chunk_id=c2.chunk_id,
                    quote="paid out at the employee's basic daily rate",
                ),
            ],
        )
    return LLMAnswerDraft(
        answered=False,
        answer="The policy documents do not contain information about this.",
        citations=[],
    )


def test_manifest_matches_official_15_questions_csv_and_valid_sources() -> None:
    manifest = load_manifest(MANIFEST_PATH)
    validate_manifest_against_csv(manifest, QUESTIONS_CSV)
    policy_texts = load_policy_texts(POLICIES_DIR)

    assert manifest.total_questions == 15
    assert len(manifest.questions) == 15
    assert manifest.ground_truth_origin == "independently_constructed_from_official_policies"

    answerable_ids = [q.id for q in manifest.questions if q.answerable]
    unanswerable_ids = [q.id for q in manifest.questions if not q.answerable]
    assert answerable_ids == [str(i) for i in range(1, 13)]
    assert unanswerable_ids == ["13", "14", "15"]

    # Confirm every expected doc_id and section actually exists in data/policies/.
    for q in manifest.questions:
        for src in q.expected_sources:
            assert src.doc_id in policy_texts
            assert f"## {src.section}." in policy_texts[src.doc_id]

    q11 = manifest.questions[10]
    q12 = manifest.questions[11]
    assert [s.key for s in q11.expected_sources] == [
        "04_business_travel_policy#4",
        "05_expense_reimbursement_policy#3",
    ]
    assert [s.key for s in q12.expected_sources] == [
        "07_learning_and_development_policy#4",
        "01_annual_leave_policy#6",
    ]


def test_scorecard_classifies_all_six_official_outcomes_and_citation_failures() -> None:
    manifest = load_manifest(MANIFEST_PATH)
    policy_texts = load_policy_texts(POLICIES_DIR)
    by_id = {q.id: q for q in manifest.questions}

    # 1. correct (multi-policy Q11)
    s_correct = score_record(
        EvaluationRecord(
            id="11",
            question=by_id["11"].question,
            answered=True,
            answer="Yes, under NGN 80,000; requires line manager and Finance approval.",
            citations=[
                Citation(
                    doc_id="04_business_travel_policy",
                    section="4",
                    quote="Domestic hotels: maximum **NGN 80,000 per night**.",
                ),
                Citation(
                    doc_id="05_expense_reimbursement_policy",
                    section="3",
                    quote="Items **above NGN 50,000**: line manager **and** Finance approval.",
                ),
            ],
            retrieved_sources=[
                "04_business_travel_policy#4",
                "05_expense_reimbursement_policy#3",
            ],
        ),
        by_id["11"],
        policy_texts,
    )
    assert s_correct.outcome == "correct"
    assert s_correct.citations_formatted == (
        "04_business_travel_policy#4;05_expense_reimbursement_policy#3"
    )
    assert s_correct.notes == ""

    # 2. partially_correct (Q11 answered hotel limit only, missed Finance approval)
    s_partial = score_record(
        EvaluationRecord(
            id="11",
            question=by_id["11"].question,
            answered=True,
            answer="Yes, NGN 70,000 is within the NGN 80,000 domestic hotel limit.",
            citations=[
                Citation(
                    doc_id="04_business_travel_policy",
                    section="4",
                    quote="Domestic hotels: maximum **NGN 80,000 per night**.",
                )
            ],
            retrieved_sources=["04_business_travel_policy#4"],
        ),
        by_id["11"],
        policy_texts,
    )
    assert s_partial.outcome == "partially_correct"
    assert s_partial.failure_stage == "retrieval"
    assert "05_expense_reimbursement_policy#3" in s_partial.notes

    # 3. incorrect (missing citations and fabricated quote)
    s_no_cite = score_record(
        EvaluationRecord(
            id="9",
            question=by_id["9"].question,
            answered=True,
            answer="You get 10 working days.",
            citations=[],
            retrieved_sources=["08_parental_leave_policy#2"],
        ),
        by_id["9"],
        policy_texts,
    )
    assert s_no_cite.outcome == "incorrect"
    assert s_no_cite.failure_stage == "citation_validation"

    s_bad_quote = score_record(
        EvaluationRecord(
            id="9",
            question=by_id["9"].question,
            answered=True,
            answer="You get 10 working days.",
            citations=[
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="2",
                    quote="Paraphrased quote that does not exist verbatim.",
                )
            ],
            retrieved_sources=["08_parental_leave_policy#2"],
        ),
        by_id["9"],
        policy_texts,
    )
    assert s_bad_quote.outcome == "incorrect"
    assert s_bad_quote.failure_stage == "citation_validation"
    assert s_bad_quote.quotes_verified is False

    # 4. correct_refusal (Q14)
    s_refusal = score_record(
        EvaluationRecord(
            id="14",
            question=by_id["14"].question,
            answered=False,
            answer="The policy documents do not contain information about this.",
            citations=[],
            retrieved_sources=["03_remote_and_hybrid_work_policy#1"],
        ),
        by_id["14"],
        policy_texts,
    )
    assert s_refusal.outcome == "correct_refusal"
    assert s_refusal.notes == ""

    # 5. wrong_refusal (refused answerable Q3)
    s_wrong_ref = score_record(
        EvaluationRecord(
            id="3",
            question=by_id["3"].question,
            answered=False,
            answer="The policy documents do not contain information about this.",
            citations=[],
            retrieved_sources=["02_sick_leave_policy#3"],
        ),
        by_id["3"],
        policy_texts,
    )
    assert s_wrong_ref.outcome == "wrong_refusal"
    assert s_wrong_ref.failure_stage == "refusal"

    # 6. missed_refusal (answered unanswerable Q13)
    s_missed_ref = score_record(
        EvaluationRecord(
            id="13",
            question=by_id["13"].question,
            answered=True,
            answer="The company contributes 10% to your pension.",
            citations=[],
            retrieved_sources=["01_annual_leave_policy#6"],
        ),
        by_id["13"],
        policy_texts,
    )
    assert s_missed_ref.outcome == "missed_refusal"
    assert s_missed_ref.failure_stage == "refusal"


def test_full_15_question_offline_run_csv_format_and_reproducibility(tmp_path: Path) -> None:
    manifest = load_manifest(MANIFEST_PATH)
    policy_texts = load_policy_texts(POLICIES_DIR)
    retriever1 = _ManifestDrivenRetriever()
    retriever2 = _ManifestDrivenRetriever()

    records1, summary1 = run_evaluation(
        manifest=manifest,
        retriever=retriever1,  # type: ignore[arg-type]
        llm=FakeLLM(responder=_full_15_question_responder),
        policy_texts=policy_texts,
        is_offline_fake=True,
    )
    records2, summary2 = run_evaluation(
        manifest=manifest,
        retriever=retriever2,  # type: ignore[arg-type]
        llm=FakeLLM(responder=_full_15_question_responder),
        policy_texts=policy_texts,
        is_offline_fake=True,
    )

    assert retriever1.batch_calls == 1  # Single batch retrieval for all 15 questions
    assert summary1.total_questions == 15
    assert summary1.correct == 12
    assert summary1.correct_refusal == 3
    assert summary1.total_failures == 0
    assert summary1.is_offline_fake is True
    assert summary1 == summary2

    csv1 = tmp_path / "run1.csv"
    csv2 = tmp_path / "run2.csv"
    write_results_csv(records1, csv1)
    write_results_csv(records2, csv2)

    # Exact reproducibility across repeated offline runs.
    assert csv1.read_text(encoding="utf-8") == csv2.read_text(encoding="utf-8")

    with csv1.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == RESULTS_CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 15
    assert [r["id"] for r in rows] == [str(i) for i in range(1, 16)]
    assert rows[10]["citations"] == "04_business_travel_policy#4;05_expense_reimbursement_policy#3"
    assert rows[11]["citations"] == "07_learning_and_development_policy#4;01_annual_leave_policy#6"
    for idx in (12, 13, 14):
        assert rows[idx]["answered"] == "false"
        assert rows[idx]["citations"] == ""
        assert rows[idx]["outcome"] == "correct_refusal"


def test_quota_and_store_errors_are_preserved_separately_and_stop_early() -> None:
    manifest = load_manifest(MANIFEST_PATH)
    policy_texts = load_policy_texts(POLICIES_DIR)
    retriever = _ManifestDrivenRetriever()

    # Simulate quota exhaustion on the 2nd question; runner must stop calling LLM cleanly.
    call_counter = 0

    def quota_on_second(q: str, chunks: Sequence[RetrievedChunk]) -> LLMAnswerDraft:
        nonlocal call_counter
        call_counter += 1
        if call_counter == 2:
            raise LLMQuotaError("HTTP 429 quota exhausted")
        return _full_15_question_responder(q, chunks)

    records, summary = run_evaluation(
        manifest=manifest,
        retriever=retriever,  # type: ignore[arg-type]
        llm=FakeLLM(responder=quota_on_second),
        policy_texts=policy_texts,
        is_offline_fake=True,
        stop_on_quota_error=True,
    )

    assert call_counter == 2  # Zero retries and stopped cleanly after Q2 quota hit
    assert records[0].outcome == "correct"
    assert records[1].outcome == "incorrect"
    assert records[1].failure_stage == "infrastructure"
    assert records[1].error is not None
    assert summary.infrastructure_failures == 14
    assert summary.correct_refusal == 0  # Errors NEVER disguised as refusals

    # Vector store outage during batch retrieval records infrastructure errors for all 15.
    class _BrokenBatchRetriever:
        def retrieve_batch(
            self,
            questions: Sequence[str],
            top_k: int | None = None,
        ) -> list[list[RetrievedChunk]]:
            raise VectorStoreError("ChromaDB offline")

    err_records, err_summary = run_evaluation(
        manifest=manifest,
        retriever=_BrokenBatchRetriever(),  # type: ignore[arg-type]
        llm=FakeLLM(),
        policy_texts=policy_texts,
        is_offline_fake=True,
    )
    assert len(err_records) == 15
    assert err_summary.infrastructure_failures == 15
    assert err_summary.correct_refusal == 0


def test_cli_offline_fake_mode_writes_valid_15_row_csv(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_csv = tmp_path / "offline_results.csv"
    out_json = tmp_path / "offline_trace.json"

    exit_code = run_eval_main(
        [
            "--mode",
            "offline-fake",
            "--output-csv",
            str(out_csv),
            "--output-json",
            str(out_json),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "OFFLINE FAKE DRY-RUN" in captured.out
    assert out_csv.exists() and out_json.exists()

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == RESULTS_CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 15
    assert format_citations_csv(
        [
            Citation(doc_id="04_business_travel_policy", section="4", quote="a"),
            Citation(doc_id="04_business_travel_policy", section="4", quote="b"),
            Citation(doc_id="05_expense_reimbursement_policy", section="3", quote="c"),
        ]
    ) == "04_business_travel_policy#4;05_expense_reimbursement_policy#3"


def test_actual_q2_live_answer_with_unicode_whitespace_scores_correct() -> None:
    manifest = load_manifest(MANIFEST_PATH)
    policy_texts = load_policy_texts(POLICIES_DIR)
    q2_manifest = next(q for q in manifest.questions if q.id == "2")

    q2_record = EvaluationRecord(
        id="2",
        question=q2_manifest.question,
        answered=True,
        answer=(
            "You may carry over up to 5 unused leave days into the next calendar year, "
            "and any carried\u2011over days must be used by 31\u202fMarch or they are lost."
        ),
        citations=[
            Citation(
                doc_id="01_annual_leave_policy",
                section="5",
                quote=(
                    "- Up to **5 unused days** may be carried over into the next calendar year.\n"
                    "- Carried-over days must be used by **31 March**; any carried-over days "
                    "not used by then are lost."
                ),
            )
        ],
        retrieved_sources=["01_annual_leave_policy#5"],
    )

    scored = score_record(q2_record, q2_manifest, policy_texts)
    assert scored.outcome == "correct"
    assert scored.failure_stage == "none"
    assert scored.quotes_verified is True
    assert scored.notes == ""


def test_run_evaluation_preserves_usage_telemetry_on_citation_validation_failure() -> None:
    from app.providers import LLMGenerationResult, LLMUsage

    manifest = load_manifest(MANIFEST_PATH)
    policy_texts = load_policy_texts(POLICIES_DIR)
    retriever = _ManifestDrivenRetriever()

    class _TelemetryFailQ1LLM:
        provider_name = "groq"
        model_name = "openai/gpt-oss-120b"

        def generate_answer(
            self,
            question: str,
            chunks: Sequence[RetrievedChunk],
        ) -> LLMGenerationResult:
            if "probation" in question.lower():
                draft = LLMAnswerDraft(
                    answered=True,
                    answer="20 working days.",
                    citations=[
                        LLMCitationDraft(
                            chunk_id=chunks[0].chunk_id,
                            quote="Fabricated paraphrase that fails quote check.",
                        )
                    ],
                )
            else:
                draft = _full_15_question_responder(question, chunks)
            return LLMGenerationResult(
                draft=draft,
                usage=LLMUsage(prompt_tokens=1100, completion_tokens=140, total_tokens=1240),
                provider="groq",
                model="openai/gpt-oss-120b",
                finish_reason="stop",
                rate_limit_headers={
                    "x-ratelimit-limit-tokens": "8000",
                    "x-ratelimit-remaining-tokens": "6760",
                },
            )

    records, summary = run_evaluation(
        manifest=manifest,
        retriever=retriever,  # type: ignore[arg-type]
        llm=_TelemetryFailQ1LLM(),  # type: ignore[arg-type]
        policy_texts=policy_texts,
        is_offline_fake=True,
    )

    assert records[0].id == "1"
    assert records[0].outcome == "incorrect"
    assert records[0].failure_stage == "citation_validation"
    assert records[0].prompt_tokens == 1100
    assert records[0].completion_tokens == 140
    assert records[0].total_tokens == 1240
    assert records[0].rate_limit_headers["x-ratelimit-limit-tokens"] == "8000"
    assert summary.citation_failures == 1
