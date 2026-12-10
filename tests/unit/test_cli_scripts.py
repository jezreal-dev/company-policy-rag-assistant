"""Offline tests for ingestion and retrieval CLI scripts (no live API calls)."""

from __future__ import annotations

import json

import pytest

from app.config import Settings, get_settings
from scripts import ingest, inspect_retrieval


def test_ingest_dry_run_reports_48_chunks_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setattr(ingest, "get_settings", lambda: Settings(_env_file=None))
    get_settings.cache_clear()

    exit_code = ingest.main(["--dry-run", "--show-samples", "1"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "INGESTION DRY-RUN REPORT" in captured.out
    # Extract JSON block from stdout to verify exact counts.
    json_start = captured.out.index("{")
    json_end = captured.out.index("\n\n=== SAMPLE CHUNKS")
    report = json.loads(captured.out[json_start:json_end])
    assert report["files_discovered"] == 10
    assert report["files_processed"] == 10
    assert report["sections_extracted"] == 48
    assert report["chunks_created"] == 48
    assert report["skipped_files"] == []
    assert report["errors"] == []


def test_ingest_live_mode_fails_fast_when_embedding_key_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unused-openai-value")
    monkeypatch.setattr(ingest, "get_settings", lambda: Settings(_env_file=None))
    get_settings.cache_clear()

    exit_code = ingest.main([])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "EMBEDDING_API_KEY" in captured.err
    assert "dummy-unused-openai-value" not in captured.err


def test_inspect_retrieval_fails_fast_when_embedding_key_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setattr(inspect_retrieval, "get_settings", lambda: Settings(_env_file=None))
    get_settings.cache_clear()

    exit_code = inspect_retrieval.main(["--question", "How much paternity leave do I get?"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "EMBEDDING_API_KEY" in captured.err


def test_inspect_retrieval_all_official_uses_single_batch_call_and_preserves_ids(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.embeddings import DeterministicFakeEmbeddingClient
    from app.ingestion import load_policy_corpus
    from app.store import ChromaPolicyStore

    chunks, _ = load_policy_corpus(inspect_retrieval.REPO_ROOT / "data" / "policies")
    fake_embedder = DeterministicFakeEmbeddingClient(dimensions=64)
    vectors = fake_embedder.embed_documents([c.embedding_text for c in chunks])

    chroma_dir = tmp_path / "chroma_official_test"
    store = ChromaPolicyStore(persist_dir=chroma_dir, collection_name="company_policies")
    store.rebuild_index(
        chunks=chunks,
        embeddings=vectors,
        embedding_provider=fake_embedder.provider_name,
        embedding_model=fake_embedder.model_name,
        embedding_dimensions=fake_embedder.dimensions,
    )

    monkeypatch.setattr(inspect_retrieval, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(
        inspect_retrieval, "build_embedding_client", lambda _settings: fake_embedder
    )
    get_settings.cache_clear()

    exit_code = inspect_retrieval.main(
        ["--all-official", "--chroma-dir", str(chroma_dir), "--top-k", "6", "--json"]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert fake_embedder.query_batch_calls == 1
    assert fake_embedder.query_calls == 0

    records = json.loads(captured.out)
    assert len(records) == 15
    assert [r["id"] for r in records] == [str(i) for i in range(1, 16)]
    assert all(len(r["results"]) == 6 for r in records)

