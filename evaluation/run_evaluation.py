"""Evaluation runner for all 15 official questions (offline FakeLLM and live modes)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import ConfigurationError, get_settings  # noqa: E402
from app.embeddings import (  # noqa: E402
    DeterministicFakeEmbeddingClient,
    EmbeddingError,
    build_embedding_client,
)
from app.ingestion import load_policy_corpus  # noqa: E402
from app.providers import (  # noqa: E402
    FakeLLM,
    LLMConfigError,
    LLMProvider,
    LLMQuotaError,
    build_llm_client,
)
from app.retrieval import PolicyRetriever  # noqa: E402
from app.service import (  # noqa: E402
    InvalidAnswerError,
    PolicyQAService,
    ServiceDependencyError,
)
from app.store import ChromaPolicyStore, VectorStoreError  # noqa: E402
from evaluation.scorecard import (  # noqa: E402
    EvaluationManifest,
    EvaluationRecord,
    ScorecardSummary,
    ScoredRecord,
    build_scorecard_summary,
    format_scorecard_text,
    load_manifest,
    load_policy_texts,
    score_record,
    validate_manifest_against_csv,
    write_results_csv,
)


def run_evaluation(
    manifest: EvaluationManifest,
    retriever: PolicyRetriever,
    llm: LLMProvider,
    policy_texts: dict[str, str],
    top_k: int = 6,
    delay_seconds: float = 0.0,
    is_offline_fake: bool = False,
    stop_on_quota_error: bool = True,
    verbose: bool = False,
) -> tuple[list[ScoredRecord], ScorecardSummary]:
    """Run all manifest questions in original order, preserving errors separately from refusals.

    Uses `retriever.retrieve_batch(...)` so all 15 questions consume at most 1 batch
    embedding request in live mode, then executes generation + citation validation
    sequentially with start-to-start pacing (`delay_seconds`) and zero retries.
    """
    service = PolicyQAService(retriever=retriever, llm=llm, top_k=top_k)
    questions_text = [q.question for q in manifest.questions]

    # Single batch retrieval for all 15 questions (preserves exact input order).
    retrieval_error: str | None = None
    chunk_batches = []
    try:
        chunk_batches = retriever.retrieve_batch(questions=questions_text, top_k=top_k)
    except (EmbeddingError, VectorStoreError) as exc:
        retrieval_error = str(exc)

    scored_records: list[ScoredRecord] = []
    quota_exhausted_reason: str | None = None
    last_request_start: float | None = None
    completed_all = retrieval_error is None

    for idx, manifest_q in enumerate(manifest.questions):
        if retrieval_error is not None:
            record = EvaluationRecord(
                id=manifest_q.id,
                question=manifest_q.question,
                error=f"Retrieval failed: {retrieval_error}",
                error_category="infrastructure",
            )
            scored_records.append(score_record(record, manifest_q, policy_texts))
            continue

        retrieved_chunks = chunk_batches[idx]
        retrieved_source_keys = [f"{c.doc_id}#{c.section}" for c in retrieved_chunks]

        if quota_exhausted_reason is not None:
            completed_all = False
            record = EvaluationRecord(
                id=manifest_q.id,
                question=manifest_q.question,
                retrieved_sources=retrieved_source_keys,
                error=f"Stopped early after earlier quota/auth error: {quota_exhausted_reason}",
                error_category="infrastructure",
            )
            scored_records.append(score_record(record, manifest_q, policy_texts))
            continue

        # Maintain at least `delay_seconds` between consecutive LLM request STARTS.
        if delay_seconds > 0.0 and last_request_start is not None:
            elapsed_since_last = time.monotonic() - last_request_start
            wait_time = delay_seconds - elapsed_since_last
            if wait_time > 0.0:
                time.sleep(wait_time)

        last_request_start = time.monotonic()
        started = time.perf_counter()
        try:
            trace = service.answer_from_chunks(
                question=manifest_q.question,
                chunks=retrieved_chunks,
                started=started,
            )
            record = EvaluationRecord(
                id=manifest_q.id,
                question=manifest_q.question,
                answered=trace.response.answered,
                answer=trace.response.answer,
                citations=trace.response.citations,
                retrieved_sources=retrieved_source_keys,
                latency_ms=trace.latency_ms,
                prompt_tokens=trace.usage.prompt_tokens,
                completion_tokens=trace.usage.completion_tokens,
                total_tokens=trace.usage.total_tokens,
                estimated_cost_usd=trace.usage.estimated_cost_usd,
                rate_limit_headers=trace.rate_limit_headers,
            )
        except InvalidAnswerError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            record = EvaluationRecord(
                id=manifest_q.id,
                question=manifest_q.question,
                retrieved_sources=retrieved_source_keys,
                latency_ms=elapsed,
                prompt_tokens=exc.usage.prompt_tokens,
                completion_tokens=exc.usage.completion_tokens,
                total_tokens=exc.usage.total_tokens,
                estimated_cost_usd=exc.usage.estimated_cost_usd,
                rate_limit_headers=dict(exc.rate_limit_headers),
                error=str(exc),
                error_category=exc.category,
            )
        except ServiceDependencyError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            cause = exc.__cause__
            err_msg = str(cause) if cause else str(exc)
            err_headers = getattr(cause, "rate_limit_headers", {}) if cause else {}
            record = EvaluationRecord(
                id=manifest_q.id,
                question=manifest_q.question,
                retrieved_sources=retrieved_source_keys,
                latency_ms=elapsed,
                rate_limit_headers=dict(err_headers) if isinstance(err_headers, dict) else {},
                error=err_msg,
                error_category="infrastructure",
            )
            if stop_on_quota_error and isinstance(cause, LLMQuotaError):
                quota_exhausted_reason = err_msg
                completed_all = False

        scored = score_record(record, manifest_q, policy_texts)
        scored_records.append(scored)
        if verbose:
            rem_tok = scored.rate_limit_headers.get("x-ratelimit-remaining-tokens", "n/a")
            lim_tok = scored.rate_limit_headers.get("x-ratelimit-limit-tokens", "n/a")
            rem_req = scored.rate_limit_headers.get("x-ratelimit-remaining-requests", "n/a")
            lim_req = scored.rate_limit_headers.get("x-ratelimit-limit-requests", "n/a")
            print(
                f"[Q{scored.id}/{len(manifest.questions)}] outcome={scored.outcome} "
                f"answered={scored.answered} tokens={scored.total_tokens} "
                f"tpm={rem_tok}/{lim_tok} rpd={rem_req}/{lim_req} "
                f"latency_ms={scored.latency_ms:.0f}",
                flush=True,
            )
        # Guard: if actual provider TPM limit on Q1 is lower than expected 8,000, stop cleanly.
        if not is_offline_fake and idx == 0 and quota_exhausted_reason is None:
            raw_tpm_limit = scored.rate_limit_headers.get("x-ratelimit-limit-tokens")
            if raw_tpm_limit and raw_tpm_limit.isdigit() and int(raw_tpm_limit) < 8000:
                quota_exhausted_reason = (
                    f"Actual project TPM limit ({raw_tpm_limit}) is lower than expected 8000; "
                    "stopping so pacing can be adjusted."
                )
                completed_all = False

    summary = build_scorecard_summary(
        scored_records=scored_records,
        provider=llm.provider_name,
        model=llm.model_name,
        is_offline_fake=is_offline_fake,
        completed_all_questions=completed_all,
    )
    return scored_records, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 15-question official evaluation suite (offline FakeLLM or live)."
    )
    parser.add_argument(
        "--mode",
        choices=("offline-fake", "live"),
        default="offline-fake",
        help="Execution mode: 'offline-fake' (zero API calls) or 'live' (configured providers).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("evaluation/manifest.json"),
        help="Path to ground-truth evaluation manifest JSON.",
    )
    parser.add_argument(
        "--questions-csv",
        type=Path,
        default=Path("evaluation/test_questions.csv"),
        help="Path to official 15-question CSV for verbatim integrity validation.",
    )
    parser.add_argument(
        "--policies-dir",
        type=Path,
        default=Path("data/policies"),
        help="Path to original policy Markdown files for verbatim quote checks.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help=(
            "Output CSV path (defaults to evaluation/results/offline_fake_results.csv in "
            "offline-fake mode and results.csv in live mode)."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional detailed JSON trace output path.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve per question (defaults to RETRIEVAL_TOP_K).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Optional delay between live generation calls to respect free-tier TPM/RPM.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    validate_manifest_against_csv(manifest, args.questions_csv)
    policy_texts = load_policy_texts(args.policies_dir)

    is_offline = args.mode == "offline-fake"
    output_csv = args.output_csv or (
        Path("evaluation/results/offline_fake_results.csv") if is_offline else Path("results.csv")
    )
    output_json = args.output_json or (
        Path("evaluation/results/offline_fake_trace.json")
        if is_offline
        else Path("evaluation/results/live_trace.json")
    )

    temp_dir: Path | None = None
    embedder = None
    llm = None
    try:
        if is_offline:
            top_k = args.top_k or 6
            chunks, _ = load_policy_corpus(args.policies_dir)
            embedder = DeterministicFakeEmbeddingClient(dimensions=64)
            vectors = embedder.embed_documents([c.embedding_text for c in chunks])
            temp_dir = Path(tempfile.mkdtemp(prefix="policy_rag_eval_fake_"))
            store = ChromaPolicyStore(persist_dir=temp_dir, collection_name="eval_fake")
            store.rebuild_index(
                chunks=chunks,
                embeddings=vectors,
                embedding_provider=embedder.provider_name,
                embedding_model=embedder.model_name,
                embedding_dimensions=embedder.dimensions,
            )
            retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=top_k)
            llm = FakeLLM()
        else:
            settings = get_settings()
            top_k = args.top_k or settings.retrieval_top_k
            embedder = build_embedding_client(settings)
            llm = build_llm_client(settings)
            store = ChromaPolicyStore(
                persist_dir=settings.chroma_dir,
                collection_name=settings.chroma_collection,
            )
            store.load_existing(
                expected_model=embedder.model_name,
                expected_dimensions=embedder.dimensions,
            )
            retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=top_k)

        scored_records, summary = run_evaluation(
            manifest=manifest,
            retriever=retriever,
            llm=llm,
            policy_texts=policy_texts,
            top_k=top_k,
            delay_seconds=args.delay_seconds if not is_offline else 0.0,
            is_offline_fake=is_offline,
            verbose=not is_offline,
        )
    except (
        ConfigurationError,
        EmbeddingError,
        LLMConfigError,
        VectorStoreError,
        ValueError,
    ) as exc:
        print(f"Evaluation failed before completion: {exc}", file=sys.stderr)
        return 1
    finally:
        for resource in (embedder, llm):
            close_fn = getattr(resource, "close", None)
            if callable(close_fn):
                close_fn()
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    if not is_offline and not summary.completed_all_questions:
        incomplete_path = output_json.with_name("live_trace_incomplete.json")
        incomplete_path.write_text(
            json.dumps(
                {
                    "summary": summary.model_dump(),
                    "records": [r.model_dump() for r in scored_records],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(format_scorecard_text(summary), file=sys.stderr)
        print(
            f"\nIncomplete live run: final CSV '{output_csv}' was NOT written. "
            f"Partial trace saved to '{incomplete_path}'.",
            file=sys.stderr,
        )
        return 1

    write_results_csv(scored_records, output_csv)
    output_json.write_text(
        json.dumps(
            {
                "summary": summary.model_dump(),
                "records": [r.model_dump() for r in scored_records],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(format_scorecard_text(summary))
    print(f"\nWrote CSV  : {output_csv}")
    print(f"Wrote JSON : {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
