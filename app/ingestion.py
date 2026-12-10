"""Structure-aware Markdown parser and section-based chunker for policy files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.schemas import IngestionFileIssue, IngestionReport, PolicyChunk

_H1_PATTERN = re.compile(r"^#\s+(.+?)\s*$")
_NUMBERED_H2_PATTERN = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")


def compute_content_hash(doc_id: str, section: str, chunk_index: int, raw_text: str) -> str:
    """Compute a deterministic SHA-256 fingerprint for a policy chunk."""
    payload = f"{doc_id}|{section}|{chunk_index}|{raw_text}".encode()
    return hashlib.sha256(payload).hexdigest()


def make_chunk_id(doc_id: str, section: str, chunk_index: int) -> str:
    """Construct a stable, human-readable deterministic chunk identifier."""
    return f"{doc_id}__s{section}__c{chunk_index}"


def _build_embedding_text(
    doc_id: str,
    doc_title: str,
    preamble: str,
    raw_text: str,
) -> str:
    """Build retrieval-ready text keeping document title and preamble metadata attached."""
    parts = [f"Document: {doc_title} ({doc_id})"]
    if preamble:
        parts.append(f"Metadata:\n{preamble}")
    parts.append(raw_text)
    return "\n\n".join(parts)


def _split_long_section(section_heading_line: str, body_text: str, max_chars: int) -> list[str]:
    """Fallback splitter for exceptionally long sections, preserving the heading line.

    Splits on paragraph boundaries first, then line boundaries, then word boundaries
    only if a single paragraph exceeds `max_chars`. Each sub-chunk retains the parent
    section heading so provenance and context are never lost.
    """
    full_text = f"{section_heading_line}\n{body_text}".strip()
    if len(full_text) <= max_chars:
        return [full_text]

    heading_prefix = f"{section_heading_line}\n"
    body_budget = max(max_chars - len(heading_prefix), 100)

    # First split into paragraphs; if any single paragraph exceeds body_budget, split by lines.
    raw_units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body_text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= body_budget:
            raw_units.append(paragraph)
        else:
            for line in paragraph.splitlines():
                line = line.strip()
                if not line:
                    continue
                if len(line) <= body_budget:
                    raw_units.append(line)
                else:
                    # Last resort: split long single line on whitespace boundaries.
                    words = line.split()
                    current = ""
                    for word in words:
                        candidate = f"{current} {word}".strip() if current else word
                        if len(candidate) <= body_budget:
                            current = candidate
                        else:
                            if current:
                                raw_units.append(current)
                            current = word
                    if current:
                        raw_units.append(current)

    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in raw_units:
        separator_len = 2 if current_units else 0
        if current_units and current_len + separator_len + len(unit) > body_budget:
            chunks.append(f"{heading_prefix}{'\n\n'.join(current_units)}".strip())
            current_units = [unit]
            current_len = len(unit)
        else:
            current_units.append(unit)
            current_len += separator_len + len(unit)

    if current_units:
        chunks.append(f"{heading_prefix}{'\n\n'.join(current_units)}".strip())

    return chunks


def parse_policy_markdown(
    file_path: Path,
    max_section_chars: int = 1500,
) -> tuple[list[PolicyChunk], int, list[IngestionFileIssue], list[IngestionFileIssue]]:
    """Parse a single Markdown policy file into section-aware PolicyChunk objects.

    Returns:
        (chunks, sections_extracted, skipped_issues, error_issues)
    """
    source_file = file_path.name
    doc_id = file_path.stem
    skipped: list[IngestionFileIssue] = []
    errors: list[IngestionFileIssue] = []

    try:
        raw_content = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(
            IngestionFileIssue(source_file=source_file, reason=f"Unreadable file: {exc}")
        )
        return [], 0, skipped, errors

    if not raw_content.strip():
        skipped.append(IngestionFileIssue(source_file=source_file, reason="Empty file"))
        return [], 0, skipped, errors

    lines = raw_content.splitlines()

    # Locate numbered top-level sections: `## 1. Title`, `## 2. Title`, ...
    section_matches: list[tuple[int, str, str, str]] = []
    for idx, line in enumerate(lines):
        match = _NUMBERED_H2_PATTERN.match(line.strip())
        if match:
            section_num, section_title = match.group(1), match.group(2).strip()
            section_matches.append((idx, section_num, section_title, line.strip()))

    if not section_matches:
        skipped.append(
            IngestionFileIssue(
                source_file=source_file,
                reason="No numbered top-level '## N. Heading' sections found",
            )
        )
        return [], 0, skipped, errors

    first_section_line = section_matches[0][0]

    # Extract document H1 title and all non-empty preamble lines above section 1.
    doc_title = ""
    preamble_lines: list[str] = []
    for line in lines[:first_section_line]:
        stripped = line.strip()
        if not stripped:
            continue
        h1_match = _H1_PATTERN.match(stripped)
        if h1_match and not doc_title:
            doc_title = h1_match.group(1).strip()
        else:
            preamble_lines.append(stripped)

    if not doc_title:
        doc_title = doc_id.replace("_", " ").title()
    preamble = "\n".join(preamble_lines)

    chunks: list[PolicyChunk] = []
    sections_extracted = 0
    global_index = 0

    for sec_pos, (start_idx, section_num, section_title, heading_line) in enumerate(
        section_matches
    ):
        end_idx = (
            section_matches[sec_pos + 1][0]
            if sec_pos + 1 < len(section_matches)
            else len(lines)
        )
        body_lines = lines[start_idx + 1 : end_idx]
        body_text = "\n".join(body_lines).strip()

        if not body_text:
            skipped.append(
                IngestionFileIssue(
                    source_file=source_file,
                    reason=f"Section {section_num} ({section_title}) has no body text",
                )
            )
            continue

        sections_extracted += 1
        sub_texts = _split_long_section(heading_line, body_text, max_chars=max_section_chars)

        for sub_idx, chunk_raw_text in enumerate(sub_texts):
            chunk_id = make_chunk_id(doc_id=doc_id, section=section_num, chunk_index=sub_idx)
            content_hash = compute_content_hash(
                doc_id=doc_id,
                section=section_num,
                chunk_index=sub_idx,
                raw_text=chunk_raw_text,
            )
            embedding_text = _build_embedding_text(
                doc_id=doc_id,
                doc_title=doc_title,
                preamble=preamble,
                raw_text=chunk_raw_text,
            )
            chunks.append(
                PolicyChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source_file=source_file,
                    doc_title=doc_title,
                    preamble=preamble,
                    section=section_num,
                    section_title=section_title,
                    chunk_index=sub_idx,
                    global_index=global_index,
                    raw_text=chunk_raw_text,
                    embedding_text=embedding_text,
                    content_hash=content_hash,
                )
            )
            global_index += 1

    return chunks, sections_extracted, skipped, errors


def load_policy_corpus(
    policies_dir: Path,
    max_section_chars: int = 1500,
) -> tuple[list[PolicyChunk], IngestionReport]:
    """Discover, parse, and chunk all Markdown policy files in `policies_dir`."""
    if not policies_dir.exists() or not policies_dir.is_dir():
        raise FileNotFoundError(f"Policies directory does not exist: {policies_dir}")

    md_files = sorted(
        p for p in policies_dir.iterdir() if p.is_file() and p.suffix.lower() == ".md"
    )

    all_chunks: list[PolicyChunk] = []
    skipped_files: list[IngestionFileIssue] = []
    errors: list[IngestionFileIssue] = []
    files_processed = 0
    files_skipped = 0
    sections_extracted = 0

    for file_path in md_files:
        file_chunks, file_sections, file_skipped, file_errors = parse_policy_markdown(
            file_path=file_path,
            max_section_chars=max_section_chars,
        )
        skipped_files.extend(file_skipped)
        errors.extend(file_errors)
        sections_extracted += file_sections

        if file_chunks:
            files_processed += 1
            all_chunks.extend(file_chunks)
        else:
            files_skipped += 1

    # Guarantee deterministic chunk ID uniqueness across the entire corpus.
    seen_ids: set[str] = set()
    for chunk in all_chunks:
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id detected during ingestion: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)

    lengths = [len(c.raw_text) for c in all_chunks]
    report = IngestionReport(
        policies_dir=str(policies_dir),
        files_discovered=len(md_files),
        files_processed=files_processed,
        files_skipped=files_skipped,
        sections_extracted=sections_extracted,
        chunks_created=len(all_chunks),
        min_chunk_chars=min(lengths) if lengths else 0,
        max_chunk_chars=max(lengths) if lengths else 0,
        skipped_files=skipped_files,
        errors=errors,
    )
    return all_chunks, report
