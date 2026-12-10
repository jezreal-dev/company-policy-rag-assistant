"""Unit tests for structure-aware Markdown policy parsing and chunking."""

from __future__ import annotations

from pathlib import Path

from app.ingestion import load_policy_corpus, parse_policy_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_POLICIES_DIR = REPO_ROOT / "data" / "policies"


def test_official_policy_corpus_parses_all_10_files_and_48_sections() -> None:
    chunks, report = load_policy_corpus(OFFICIAL_POLICIES_DIR, max_section_chars=1500)

    assert report.files_discovered == 10
    assert report.files_processed == 10
    assert report.files_skipped == 0
    assert report.sections_extracted == 48
    assert report.chunks_created == 48
    assert report.skipped_files == []
    assert report.errors == []
    assert report.min_chunk_chars > 0
    assert report.max_chunk_chars <= 1500

    # Every chunk retains required provenance, preamble, stable ID, and hash.
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    travel_s4 = next(
        c for c in chunks if c.doc_id == "04_business_travel_policy" and c.section == "4"
    )
    assert travel_s4.chunk_id == "04_business_travel_policy__s4__c0"
    assert travel_s4.source_file == "04_business_travel_policy.md"
    assert travel_s4.doc_title == "Business Travel Policy"
    assert travel_s4.section_title == "Accommodation"
    assert "Policy FIN-03" in travel_s4.preamble
    assert "Effective 1 January 2026" in travel_s4.preamble
    assert "NGN 80,000 per night" in travel_s4.raw_text
    assert "Policy FIN-03" in travel_s4.embedding_text
    assert len(travel_s4.content_hash) == 64


def test_chunk_ids_and_hashes_are_deterministic_across_runs() -> None:
    chunks_first, _ = load_policy_corpus(OFFICIAL_POLICIES_DIR)
    chunks_second, _ = load_policy_corpus(OFFICIAL_POLICIES_DIR)

    assert [(c.chunk_id, c.content_hash) for c in chunks_first] == [
        (c.chunk_id, c.content_hash) for c in chunks_second
    ]


def test_empty_and_unstructured_and_empty_section_files_are_reported(tmp_path: Path) -> None:
    # Synthetic test fixtures (clearly not official company policies).
    (tmp_path / "empty.md").write_text("   \n\n  ", encoding="utf-8")
    (tmp_path / "no_sections.md").write_text("# Random Note\nJust plain text.\n", encoding="utf-8")
    (tmp_path / "with_empty_section.md").write_text(
        "# Synthetic Policy\n"
        "**Effective 1 Jan 2026**\n\n"
        "## 1. Empty Section\n\n"
        "## 2. Valid Section\n"
        "Valid synthetic policy rule.\n",
        encoding="utf-8",
    )

    chunks, report = load_policy_corpus(tmp_path)

    assert report.files_discovered == 3
    assert report.files_processed == 1
    assert report.files_skipped == 2
    assert report.sections_extracted == 1
    assert report.chunks_created == 1
    assert len(report.skipped_files) == 3  # empty file, no_sections file, and empty section 1
    assert chunks[0].doc_id == "with_empty_section"
    assert chunks[0].section == "2"
    assert "Effective 1 Jan 2026" in chunks[0].preamble


def test_unreadable_file_is_reported_as_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.md"
    bad_file.write_bytes(b"\xff\xfe\x00\x80invalid-utf8")

    chunks, sections, skipped, errors = parse_policy_markdown(bad_file)

    assert chunks == []
    assert sections == 0
    assert skipped == []
    assert len(errors) == 1
    assert errors[0].source_file == "corrupt.md"
    assert "Unreadable file" in errors[0].reason


def test_long_section_fallback_splitter_preserves_metadata(tmp_path: Path) -> None:
    # Synthetic long policy fixture to verify documented fallback splitting.
    long_body = "\n\n".join(
        [f"Paragraph {i}: " + ("policy rule text " * 20).strip() for i in range(1, 6)]
    )
    policy_file = tmp_path / "99_synthetic_long_policy.md"
    policy_file.write_text(
        "# Synthetic Long Policy\n"
        "**Policy SYN-99 · Version 1.0 · Effective 1 January 2026**\n\n"
        f"## 3. Detailed Rules\n{long_body}\n",
        encoding="utf-8",
    )

    chunks, sections, skipped, errors = parse_policy_markdown(policy_file, max_section_chars=500)

    assert sections == 1
    assert skipped == []
    assert errors == []
    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk.doc_id == "99_synthetic_long_policy"
        assert chunk.section == "3"
        assert chunk.section_title == "Detailed Rules"
        assert chunk.chunk_index == idx
        assert chunk.chunk_id == f"99_synthetic_long_policy__s3__c{idx}"
        assert chunk.raw_text.startswith("## 3. Detailed Rules")
        assert "Policy SYN-99" in chunk.preamble
        assert len(chunk.raw_text) <= 500
