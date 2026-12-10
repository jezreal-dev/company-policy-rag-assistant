"""Programmatic citation validation, verbatim quote resolution, and claim-grounding checks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.providers import LLMAnswerDraft
from app.schemas import Citation, RetrievedChunk

_MIN_NORMALIZED_QUOTE_CHARS = 5
_CURRENCY_RE = re.compile(r"\b(NGN|USD|EUR|GBP)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\b", re.IGNORECASE)
_PERCENT_RE = re.compile(r"\b([0-9]+(?:\.[0-9]+)?)\s*%")
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")

# Unicode typographic equivalents normalized during comparison (never arbitrary punctuation).
_UNICODE_DASHES = frozenset("\u2010\u2011\u2012\u2013\u2014\u2212-")
_UNICODE_APOSTROPHES = frozenset("\u2018\u2019")
_UNICODE_DOUBLE_QUOTES = frozenset("\u201c\u201d")
_UNICODE_SPACES = frozenset("\u00a0\u2007\u2009\u202f\u205f\u3000")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "your",
        "you",
        "are",
        "not",
        "may",
        "can",
        "will",
        "must",
        "have",
        "has",
        "was",
        "were",
        "per",
        "all",
        "any",
        "but",
        "only",
        "also",
        "into",
        "than",
        "when",
        "who",
        "what",
        "which",
        "how",
        "within",
        "after",
        "before",
        "under",
        "policy",
        "company",
        "employee",
        "employees",
    }
)


class CitationValidationError(ValueError):
    """Raised when the model's draft answer violates citation or grounding contracts."""

    def __init__(self, reason: str, category: str = "citation_validation") -> None:
        super().__init__(reason)
        self.reason = reason
        self.category = category


def _normalize_with_span_map(text: str) -> tuple[str, list[int]]:
    """Normalize text for quote matching while tracking each char's original index.

    Implements API_CONTRACT.md quote rules (ignoring Markdown `**`, `#`, `-`, and extra
    spaces) plus safe Unicode typography normalization (Unicode dashes, curly quotes/
    apostrophes, and non-breaking spaces) without accepting paraphrases or unrelated
    punctuation edits.
    """
    out_chars: list[str] = []
    orig_indices: list[int] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        # Skip Markdown bold delimiters (`**`) cleanly.
        if ch == "*" and i + 1 < n and text[i + 1] == "*":
            i += 2
            continue
        # Skip Markdown heading markers (`#`).
        if ch == "#":
            i += 1
            continue

        # Normalize dashes (ASCII `-` and Unicode dashes) and all whitespace/NBSP to single space.
        if ch in _UNICODE_DASHES or ch in _UNICODE_SPACES or ch.isspace():
            if out_chars and out_chars[-1] != " ":
                out_chars.append(" ")
                orig_indices.append(i)
            i += 1
            continue

        if ch in _UNICODE_APOSTROPHES:
            mapped = "'"
        elif ch in _UNICODE_DOUBLE_QUOTES:
            mapped = '"'
        else:
            mapped = ch

        out_chars.append(mapped)
        orig_indices.append(i)
        i += 1

    # Strip any trailing space produced by trailing dashes/whitespace.
    while out_chars and out_chars[-1] == " ":
        out_chars.pop()
        orig_indices.pop()

    return "".join(out_chars), orig_indices


def normalize_for_quote_match(text: str) -> str:
    """Normalize text according to API_CONTRACT.md plus Unicode typography equivalents."""
    normalized, _ = _normalize_with_span_map(text)
    return normalized


def resolve_verbatim_quote(quote: str, source_text: str) -> str | None:
    """Verify `quote` against `source_text` and return the exact original source substring.

    If the model emitted typographically modified characters (e.g. a non-breaking hyphen
    or curly apostrophe) that match the source under normalization, this resolves and
    returns the exact original substring from `source_text` rather than the model's copy.
    Returns None if the quote is too short, fabricated, or paraphrased.
    """
    stripped_quote = quote.strip()
    if not stripped_quote:
        return None

    norm_quote = normalize_for_quote_match(stripped_quote)
    if len(norm_quote.replace(" ", "")) < _MIN_NORMALIZED_QUOTE_CHARS:
        return None

    # Fast path: exact byte-for-byte substring already present in source_text.
    if stripped_quote in source_text:
        return stripped_quote

    # Normalized match mapped back to the exact original span in source_text.
    norm_source, orig_indices = _normalize_with_span_map(source_text)
    match_pos = norm_source.find(norm_quote)
    if match_pos == -1:
        return None

    start_orig = orig_indices[match_pos]
    end_orig = orig_indices[match_pos + len(norm_quote) - 1]
    # Keep enclosing Markdown bold `**...**` balanced when the match ends/starts at a bold edge.
    candidate = source_text[start_orig : end_orig + 1]
    if candidate.count("**") % 2 == 1:
        if source_text[end_orig + 1 : end_orig + 3] == "**":
            end_orig += 2
        elif start_orig >= 2 and source_text[start_orig - 2 : start_orig] == "**":
            start_orig -= 2
    resolved = source_text[start_orig : end_orig + 1].strip()
    return resolved if resolved and resolved in source_text else None


def is_verbatim_quote(quote: str, source_text: str) -> bool:
    """Return True iff `quote` matches a verbatim substring of `source_text`."""
    return resolve_verbatim_quote(quote=quote, source_text=source_text) is not None


def _extract_currency_amounts(text: str) -> set[tuple[str, float]]:
    amounts: set[tuple[str, float]] = set()
    for currency, raw_num in _CURRENCY_RE.findall(text):
        amounts.add((currency.upper(), float(raw_num.replace(",", ""))))
    return amounts


def _extract_percentages(text: str) -> set[float]:
    return {float(raw) for raw in _PERCENT_RE.findall(text)}


def _extract_emails(text: str) -> set[str]:
    return {m.lower() for m in _EMAIL_RE.findall(text)}


def _meaningful_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS}


def _verify_basic_claim_grounding(
    answer: str,
    question: str,
    cited_chunks: Sequence[RetrievedChunk],
) -> None:
    """Catch obvious ungrounded claims (invented currencies, emails, or off-topic citations).

    Note: Programmatic checks cannot prove full semantic entailment (e.g. subtle negation
    errors), which still requires human evaluation. This guard catches deterministic
    hallucinations without blocking valid derived arithmetic (such as Q12's 50% of NGN 300,000).
    """
    combined_cited_text = "\n".join(c.raw_text for c in cited_chunks)
    combined_evidence_and_question = f"{question}\n{combined_cited_text}"

    # 1. Every email mentioned in the answer must exist in the cited chunks or question.
    allowed_emails = _extract_emails(combined_evidence_and_question)
    for email in _extract_emails(answer):
        if email not in allowed_emails:
            raise CitationValidationError(
                f"Answer references ungrounded email address '{email}' not found in cited chunks.",
                category="unsupported_claim",
            )

    # 2. Every currency amount in the answer must come from cited chunks, the question,
    #    or a direct percentage calculation from a known currency amount and cited percentage.
    allowed_currencies = _extract_currency_amounts(combined_evidence_and_question)
    cited_percentages = _extract_percentages(combined_cited_text)
    derived_currencies: set[tuple[str, float]] = set()
    for currency, amount in allowed_currencies:
        for pct in cited_percentages:
            derived_currencies.add((currency, round(amount * pct / 100.0, 2)))
            derived_currencies.add((currency, round(amount * (100.0 - pct) / 100.0, 2)))

    all_permitted_currencies = allowed_currencies | derived_currencies
    for currency, amount in _extract_currency_amounts(answer):
        if not any(
            curr == currency and abs(val - amount) < 0.01
            for curr, val in all_permitted_currencies
        ):
            raise CitationValidationError(
                f"Answer contains ungrounded currency amount '{currency} {amount:g}' "
                "not supported by the cited evidence.",
                category="unsupported_claim",
            )

    # 3. Cited evidence must share meaningful topical overlap with the answer/question.
    answer_tokens = _meaningful_tokens(answer)
    if answer_tokens:
        cited_tokens = _meaningful_tokens(
            " ".join(f"{c.doc_title} {c.section_title} {c.raw_text}" for c in cited_chunks)
        )
        if not (answer_tokens & cited_tokens):
            raise CitationValidationError(
                "Answer has no topical overlap with the cited policy evidence.",
                category="unsupported_claim",
            )


def validate_and_resolve_citations(
    draft: LLMAnswerDraft,
    retrieved_chunks: Sequence[RetrievedChunk],
    question: str = "",
) -> list[Citation]:
    """Validate draft citations against retrieved chunks and resolve public API metadata.

    Enforces:
      - `answered=False` must have an empty citation list (`[]`).
      - `answered=True` must have non-empty answer text and >= 1 valid citation.
      - Every `chunk_id` must belong to `retrieved_chunks` for this request.
      - If the draft specifies `doc_id` or `section`, they must match the retrieved chunk.
      - Every `quote` must match verbatim inside that exact chunk's original `raw_text`,
        and is resolved to the exact original substring from the source policy.
      - Public `doc_id` and `section` are resolved authoritatively from chunk metadata.
      - Duplicate citations are deduplicated while preserving order.
      - Basic claim-grounding checks reject invented currencies/emails/off-topic citations.
    """
    if not draft.answered:
        if draft.citations:
            raise CitationValidationError(
                "Refusal response (answered=false) must not include citations.",
                category="refusal_with_citations",
            )
        return []

    if not draft.answer or not draft.answer.strip():
        raise CitationValidationError(
            "Answered response (answered=true) must contain non-empty answer text.",
            category="empty_answer",
        )

    if not draft.citations:
        raise CitationValidationError(
            "Answered response (answered=true) must contain at least one citation.",
            category="missing_citations",
        )

    retrieved_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    resolved: list[Citation] = []
    cited_chunks: list[RetrievedChunk] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for draft_citation in draft.citations:
        chunk_id = draft_citation.chunk_id.strip()
        chunk = retrieved_by_id.get(chunk_id)
        if chunk is None:
            raise CitationValidationError(
                f"Citation references unknown or non-retrieved chunk_id '{chunk_id}'.",
                category="invalid_chunk_id",
            )

        if draft_citation.doc_id is not None and draft_citation.doc_id.strip() != chunk.doc_id:
            raise CitationValidationError(
                f"Citation doc_id '{draft_citation.doc_id}' does not match retrieved chunk "
                f"doc_id '{chunk.doc_id}'.",
                category="mismatched_doc_id",
            )

        if draft_citation.section is not None and draft_citation.section.strip() != chunk.section:
            raise CitationValidationError(
                f"Citation section '{draft_citation.section}' does not match retrieved chunk "
                f"section '{chunk.section}'.",
                category="mismatched_section",
            )

        canonical_quote = resolve_verbatim_quote(
            quote=draft_citation.quote,
            source_text=chunk.raw_text,
        )
        if canonical_quote is None:
            raise CitationValidationError(
                f"Citation quote for '{chunk_id}' (len={len(draft_citation.quote.strip())}) "
                "is not a verbatim substring of the source chunk.",
                category="invalid_quote",
            )

        dedup_key = (chunk.doc_id, chunk.section, normalize_for_quote_match(canonical_quote))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        cited_chunks.append(chunk)
        resolved.append(
            Citation(
                doc_id=chunk.doc_id,
                section=chunk.section,
                quote=canonical_quote,
            )
        )

    _verify_basic_claim_grounding(
        answer=draft.answer,
        question=question,
        cited_chunks=cited_chunks,
    )

    return resolved
