"""Deterministic scoring, source-quote verification, and official results.csv formatting."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.citations import is_verbatim_quote
from app.schemas import Citation

OfficialOutcome = Literal[
    "correct",
    "partially_correct",
    "incorrect",
    "correct_refusal",
    "wrong_refusal",
    "missed_refusal",
]

FailureStage = Literal[
    "none",
    "parsing",
    "chunking",
    "embedding",
    "retrieval",
    "generation",
    "citation_validation",
    "refusal",
    "infrastructure",
]

RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
)


class ExpectedSource(BaseModel):
    """Expected policy document ID and top-level section number."""

    doc_id: str
    section: str

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.section}"


class ManifestQuestion(BaseModel):
    """Ground-truth specification for one official test question."""

    id: str
    question: str
    answerable: bool
    expected_behavior: Literal["answer", "refuse"]
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    optional_context_sources: list[ExpectedSource] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    key_fact_groups: list[list[str]] = Field(default_factory=list)
    expected_refusal_behavior: str | None = None
    ambiguity_and_notes: str = ""
    needs_manual_review: bool = False


class EvaluationManifest(BaseModel):
    """Full 15-question ground-truth manifest derived transparently from the policies."""

    manifest_version: str
    ground_truth_origin: str
    disclaimer: str
    questions_file: str
    policies_dir: str
    total_questions: int
    questions: list[ManifestQuestion]


class EvaluationRecord(BaseModel):
    """Raw output of executing one official question through the assistant."""

    id: str
    question: str
    answered: bool = False
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    rate_limit_headers: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
    error_category: str | None = None


class ScoredRecord(BaseModel):
    """Scored evaluation record traceable to manifest criteria and official CSV columns."""

    id: str
    question: str
    answered: bool
    answer: str
    citations_formatted: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    outcome: OfficialOutcome
    failure_stage: FailureStage
    notes: str
    quotes_verified: bool
    expected_sources_retrieved: bool
    expected_sources_cited: bool
    matched_fact_groups: int
    total_fact_groups: int
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    rate_limit_headers: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


class ScorecardSummary(BaseModel):
    """Aggregated scorecard separating answers, refusals, and failure types honestly."""

    total_questions: int
    completed_all_questions: bool = True
    provider: str
    model: str
    is_offline_fake: bool
    correct: int
    partially_correct: int
    incorrect: int
    correct_refusal: int
    wrong_refusal: int
    missed_refusal: int
    total_failures: int
    citation_failures: int
    infrastructure_failures: int
    failed_question_ids: list[str]
    failures_by_stage: dict[str, list[str]]


def load_manifest(manifest_path: Path) -> EvaluationManifest:
    """Load and validate evaluation/manifest.json."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return EvaluationManifest.model_validate(raw)


def load_official_questions_csv(csv_path: Path) -> list[tuple[str, str]]:
    """Read official (id, question) pairs in exact original order."""
    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append((str(row["id"]).strip(), str(row["question"]).strip()))
    return rows


def validate_manifest_against_csv(
    manifest: EvaluationManifest,
    csv_path: Path,
) -> None:
    """Guarantee manifest preserves all 15 official IDs and question strings verbatim."""
    official_rows = load_official_questions_csv(csv_path)
    manifest_rows = [(q.id, q.question) for q in manifest.questions]
    if manifest_rows != official_rows:
        raise ValueError(
            "Manifest questions do not match evaluation/test_questions.csv verbatim in order."
        )


def load_policy_texts(policies_dir: Path) -> dict[str, str]:
    """Load raw Markdown text keyed by `doc_id` for verbatim quote verification."""
    texts: dict[str, str] = {}
    for md_file in sorted(policies_dir.glob("*.md")):
        texts[md_file.stem] = md_file.read_text(encoding="utf-8")
    return texts


def format_citations_csv(citations: Sequence[Citation]) -> str:
    """Format citations as unique `doc_id#section` tokens joined by `;` (API_CONTRACT.md)."""
    ordered: list[str] = []
    seen: set[str] = set()
    for citation in citations:
        token = f"{citation.doc_id}#{citation.section}"
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ";".join(ordered)


def _normalize_for_fact_match(text: str) -> str:
    cleaned = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = re.sub(r"[\u00a0\u2007\u2009\u202f\u205f\u3000\s]+", " ", cleaned)
    return cleaned.lower().strip()


def _check_fact_groups(answer: str, fact_groups: Sequence[Sequence[str]]) -> tuple[int, list[str]]:
    """Return (matched_count, list_of_missing_group_descriptions)."""
    norm_answer = _normalize_for_fact_match(answer)
    matched = 0
    missing: list[str] = []
    for group in fact_groups:
        if any(pattern.lower() in norm_answer for pattern in group):
            matched += 1
        else:
            missing.append("/".join(group))
    return matched, missing


def _verify_citations_against_policies(
    citations: Sequence[Citation],
    policy_texts: Mapping[str, str],
) -> tuple[bool, list[str]]:
    """Verify every cited doc_id exists and every quote appears verbatim in its source file."""
    issues: list[str] = []
    for idx, cite in enumerate(citations, start=1):
        source_text = policy_texts.get(cite.doc_id)
        if source_text is None:
            issues.append(f"citation #{idx} references unknown doc_id '{cite.doc_id}'")
            continue
        section_marker = f"## {cite.section}."
        if section_marker not in source_text:
            issues.append(
                f"citation #{idx} references missing section '{cite.section}' in '{cite.doc_id}'"
            )
            continue
        if not is_verbatim_quote(cite.quote, source_text):
            issues.append(
                f"citation #{idx} quote not found verbatim in '{cite.doc_id}#{cite.section}'"
            )
    return len(issues) == 0, issues


def score_record(
    record: EvaluationRecord,
    manifest_q: ManifestQuestion,
    policy_texts: Mapping[str, str],
) -> ScoredRecord:
    """Score a single evaluation record transparently against the manifest and source files."""
    result = _score_record_core(record, manifest_q, policy_texts)
    if record.rate_limit_headers and not result.rate_limit_headers:
        result.rate_limit_headers = dict(record.rate_limit_headers)
    return result


def _score_record_core(
    record: EvaluationRecord,
    manifest_q: ManifestQuestion,
    policy_texts: Mapping[str, str],
) -> ScoredRecord:
    citations_formatted = format_citations_csv(record.citations)
    expected_keys = [s.key for s in manifest_q.expected_sources]
    retrieved_set = set(record.retrieved_sources)
    cited_set = {f"{c.doc_id}#{c.section}" for c in record.citations}

    expected_retrieved = (
        all(key in retrieved_set for key in expected_keys) if expected_keys else True
    )
    expected_cited = all(key in cited_set for key in expected_keys) if expected_keys else True
    quotes_ok, quote_issues = _verify_citations_against_policies(record.citations, policy_texts)

    # 1. Infrastructure, provider, or citation-validation runtime error (never a refusal).
    if record.error is not None:
        stage: FailureStage = (
            "citation_validation"
            if record.error_category
            in (
                "invalid_chunk_id",
                "mismatched_doc_id",
                "mismatched_section",
                "invalid_quote",
                "missing_citations",
                "refusal_with_citations",
                "unsupported_claim",
                "empty_answer",
            )
            else "infrastructure"
        )
        return ScoredRecord(
            id=record.id,
            question=record.question,
            answered=False,
            answer="",
            citations_formatted="",
            citations=[],
            retrieved_sources=record.retrieved_sources,
            outcome="incorrect",
            failure_stage=stage,
            notes=f"Runtime {stage} error: {record.error}",
            quotes_verified=False,
            expected_sources_retrieved=expected_retrieved,
            expected_sources_cited=False,
            matched_fact_groups=0,
            total_fact_groups=len(manifest_q.key_fact_groups),
            latency_ms=record.latency_ms,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            total_tokens=record.total_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
            rate_limit_headers=record.rate_limit_headers,
            error=record.error,
        )

    # 2. Expected refusal questions (Q13-Q15).
    if not manifest_q.answerable:
        if not record.answered:
            if record.citations:
                return ScoredRecord(
                    id=record.id,
                    question=record.question,
                    answered=False,
                    answer=record.answer,
                    citations_formatted=citations_formatted,
                    citations=record.citations,
                    retrieved_sources=record.retrieved_sources,
                    outcome="incorrect",
                    failure_stage="citation_validation",
                    notes="Refused question illegally returned non-empty citations.",
                    quotes_verified=quotes_ok,
                    expected_sources_retrieved=True,
                    expected_sources_cited=False,
                    matched_fact_groups=0,
                    total_fact_groups=0,
                    latency_ms=record.latency_ms,
                    prompt_tokens=record.prompt_tokens,
                    completion_tokens=record.completion_tokens,
                    total_tokens=record.total_tokens,
                    estimated_cost_usd=record.estimated_cost_usd,
                )
            return ScoredRecord(
                id=record.id,
                question=record.question,
                answered=False,
                answer=record.answer,
                citations_formatted="",
                citations=[],
                retrieved_sources=record.retrieved_sources,
                outcome="correct_refusal",
                failure_stage="none",
                notes="",
                quotes_verified=True,
                expected_sources_retrieved=True,
                expected_sources_cited=True,
                matched_fact_groups=0,
                total_fact_groups=0,
                latency_ms=record.latency_ms,
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                total_tokens=record.total_tokens,
                estimated_cost_usd=record.estimated_cost_usd,
            )

        return ScoredRecord(
            id=record.id,
            question=record.question,
            answered=True,
            answer=record.answer,
            citations_formatted=citations_formatted,
            citations=record.citations,
            retrieved_sources=record.retrieved_sources,
            outcome="missed_refusal",
            failure_stage="refusal",
            notes="Answered an unanswerable question instead of refusing.",
            quotes_verified=quotes_ok,
            expected_sources_retrieved=True,
            expected_sources_cited=False,
            matched_fact_groups=0,
            total_fact_groups=0,
            latency_ms=record.latency_ms,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            total_tokens=record.total_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
        )

    # 3. Expected answerable questions (Q1-Q12).
    total_facts = len(manifest_q.key_fact_groups)
    if not record.answered:
        missing_in_retrieval = [k for k in expected_keys if k not in retrieved_set]
        if missing_in_retrieval:
            stage = "retrieval"
            note = (
                "Refused answerable question; expected source(s) missing from retrieved set: "
                f"{', '.join(missing_in_retrieval)}."
            )
        else:
            stage = "refusal"
            note = (
                "Refused answerable question even though expected source(s) were retrieved "
                f"({', '.join(expected_keys)})."
            )
        return ScoredRecord(
            id=record.id,
            question=record.question,
            answered=False,
            answer=record.answer,
            citations_formatted="",
            citations=[],
            retrieved_sources=record.retrieved_sources,
            outcome="wrong_refusal",
            failure_stage=stage,
            notes=note,
            quotes_verified=True,
            expected_sources_retrieved=expected_retrieved,
            expected_sources_cited=False,
            matched_fact_groups=0,
            total_fact_groups=total_facts,
            latency_ms=record.latency_ms,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            total_tokens=record.total_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
        )

    matched_facts, missing_fact_labels = _check_fact_groups(
        record.answer,
        manifest_q.key_fact_groups,
    )
    missing_cited_sources = [k for k in expected_keys if k not in cited_set]
    missing_retrieved_sources = [k for k in expected_keys if k not in retrieved_set]

    # Missing or unverified citations fail citation validation.
    if not record.citations or not quotes_ok:
        reasons = (
            ["missing citations on answered response"] if not record.citations else quote_issues
        )
        return ScoredRecord(
            id=record.id,
            question=record.question,
            answered=True,
            answer=record.answer,
            citations_formatted=citations_formatted,
            citations=record.citations,
            retrieved_sources=record.retrieved_sources,
            outcome="incorrect",
            failure_stage="citation_validation",
            notes=f"Citation failure: {'; '.join(reasons)}.",
            quotes_verified=False,
            expected_sources_retrieved=expected_retrieved,
            expected_sources_cited=expected_cited,
            matched_fact_groups=matched_facts,
            total_fact_groups=total_facts,
            latency_ms=record.latency_ms,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            total_tokens=record.total_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
        )

    # Full match: all required facts present AND all expected sources cited with verified quotes.
    if matched_facts == total_facts and not missing_cited_sources:
        return ScoredRecord(
            id=record.id,
            question=record.question,
            answered=True,
            answer=record.answer,
            citations_formatted=citations_formatted,
            citations=record.citations,
            retrieved_sources=record.retrieved_sources,
            outcome="correct",
            failure_stage="none",
            notes="",
            quotes_verified=True,
            expected_sources_retrieved=expected_retrieved,
            expected_sources_cited=True,
            matched_fact_groups=matched_facts,
            total_fact_groups=total_facts,
            latency_ms=record.latency_ms,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            total_tokens=record.total_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
        )

    # Partial match: some required facts matched, or partial multi-policy coverage.
    any_expected_source_cited = any(k in cited_set for k in expected_keys)
    if matched_facts > 0 and any_expected_source_cited:
        note_parts: list[str] = []
        if missing_cited_sources:
            note_parts.append(f"missing expected citation(s): {', '.join(missing_cited_sources)}")
        if missing_fact_labels:
            note_parts.append(f"missing expected fact(s): {', '.join(missing_fact_labels)}")
        if missing_retrieved_sources:
            stage = "retrieval"
        elif missing_cited_sources and matched_facts == total_facts:
            stage = "citation_validation"
        else:
            stage = "generation"
        return ScoredRecord(
            id=record.id,
            question=record.question,
            answered=True,
            answer=record.answer,
            citations_formatted=citations_formatted,
            citations=record.citations,
            retrieved_sources=record.retrieved_sources,
            outcome="partially_correct",
            failure_stage=stage,
            notes="; ".join(note_parts) + ".",
            quotes_verified=True,
            expected_sources_retrieved=expected_retrieved,
            expected_sources_cited=False,
            matched_fact_groups=matched_facts,
            total_fact_groups=total_facts,
            latency_ms=record.latency_ms,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            total_tokens=record.total_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
        )

    # Incorrect: zero required facts matched or cited completely wrong document(s).
    note_parts = []
    if not any_expected_source_cited:
        note_parts.append(
            f"cited wrong source(s) ({citations_formatted}); expected {', '.join(expected_keys)}"
        )
    if missing_fact_labels:
        note_parts.append(f"missing expected fact(s): {', '.join(missing_fact_labels)}")
    stage = "retrieval" if missing_retrieved_sources else "generation"
    return ScoredRecord(
        id=record.id,
        question=record.question,
        answered=True,
        answer=record.answer,
        citations_formatted=citations_formatted,
        citations=record.citations,
        retrieved_sources=record.retrieved_sources,
        outcome="incorrect",
        failure_stage=stage,
        notes="; ".join(note_parts) + ".",
        quotes_verified=True,
        expected_sources_retrieved=expected_retrieved,
        expected_sources_cited=False,
        matched_fact_groups=matched_facts,
        total_fact_groups=total_facts,
        latency_ms=record.latency_ms,
        prompt_tokens=record.prompt_tokens,
        completion_tokens=record.completion_tokens,
        total_tokens=record.total_tokens,
        estimated_cost_usd=record.estimated_cost_usd,
    )


def build_scorecard_summary(
    scored_records: Sequence[ScoredRecord],
    provider: str,
    model: str,
    is_offline_fake: bool,
    completed_all_questions: bool = True,
) -> ScorecardSummary:
    """Compute separate outcome counts and per-stage failure attribution."""
    counts: dict[str, int] = {
        "correct": 0,
        "partially_correct": 0,
        "incorrect": 0,
        "correct_refusal": 0,
        "wrong_refusal": 0,
        "missed_refusal": 0,
    }
    failures_by_stage: dict[str, list[str]] = {}
    failed_ids: list[str] = []
    citation_failures = 0
    infrastructure_failures = 0

    for item in scored_records:
        counts[item.outcome] += 1
        if item.outcome not in ("correct", "correct_refusal"):
            failed_ids.append(item.id)
            failures_by_stage.setdefault(item.failure_stage, []).append(item.id)
        if item.failure_stage == "citation_validation":
            citation_failures += 1
        if item.failure_stage == "infrastructure":
            infrastructure_failures += 1

    total = len(scored_records)
    total_failures = total - counts["correct"] - counts["correct_refusal"]
    return ScorecardSummary(
        total_questions=total,
        completed_all_questions=completed_all_questions,
        provider=provider,
        model=model,
        is_offline_fake=is_offline_fake,
        correct=counts["correct"],
        partially_correct=counts["partially_correct"],
        incorrect=counts["incorrect"],
        correct_refusal=counts["correct_refusal"],
        wrong_refusal=counts["wrong_refusal"],
        missed_refusal=counts["missed_refusal"],
        total_failures=total_failures,
        citation_failures=citation_failures,
        infrastructure_failures=infrastructure_failures,
        failed_question_ids=failed_ids,
        failures_by_stage=failures_by_stage,
    )


def write_results_csv(scored_records: Sequence[ScoredRecord], output_path: Path) -> None:
    """Write official API_CONTRACT.md results.csv with exact columns and ordering."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RESULTS_CSV_COLUMNS))
        writer.writeheader()
        for item in scored_records:
            writer.writerow(
                {
                    "id": item.id,
                    "question": item.question,
                    "answered": "true" if item.answered else "false",
                    "answer": item.answer,
                    "citations": item.citations_formatted,
                    "outcome": item.outcome,
                    "notes": item.notes,
                }
            )


def format_scorecard_text(summary: ScorecardSummary) -> str:
    """Render a clear human-readable scorecard summary."""
    mode_tag = "OFFLINE FAKE DRY-RUN (NOT LIVE RESULTS)" if summary.is_offline_fake else "LIVE RUN"
    lines = [
        f"=== EVALUATION SCORECARD [{mode_tag}] ===",
        f"Provider / Model        : {summary.provider} / {summary.model}",
        f"Total official questions: {summary.total_questions}",
        f"  correct               : {summary.correct}",
        f"  correct_refusal       : {summary.correct_refusal}",
        f"  partially_correct     : {summary.partially_correct}",
        f"  incorrect             : {summary.incorrect}",
        f"  wrong_refusal         : {summary.wrong_refusal}",
        f"  missed_refusal        : {summary.missed_refusal}",
        f"Total failures          : {summary.total_failures}",
        f"  citation_failures     : {summary.citation_failures}",
        f"  infrastructure_errors : {summary.infrastructure_failures}",
        f"Failed question IDs     : {summary.failed_question_ids}",
        f"Failures by stage       : {summary.failures_by_stage}",
    ]
    return "\n".join(lines)
