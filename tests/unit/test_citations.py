"""Unit tests for strict programmatic citation, quote, and claim-grounding validation."""

from __future__ import annotations

import pytest

from app.citations import (
    CitationValidationError,
    is_verbatim_quote,
    normalize_for_quote_match,
    resolve_verbatim_quote,
    validate_and_resolve_citations,
)
from app.providers import LLMAnswerDraft, LLMCitationDraft
from app.schemas import RetrievedChunk


def _make_chunk(
    doc_id: str,
    section: str,
    section_title: str,
    raw_text: str,
    doc_title: str = "Test Policy",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}__s{section}__c0",
        doc_id=doc_id,
        source_file=f"{doc_id}.md",
        doc_title=doc_title,
        preamble="**Kestrel Nova Ltd · Effective 1 January 2026**",
        section=section,
        section_title=section_title,
        chunk_index=0,
        raw_text=raw_text,
        content_hash="b" * 64,
        distance=0.25,
        similarity=0.75,
    )


def _travel_and_expense_chunks() -> list[RetrievedChunk]:
    return [
        _make_chunk(
            doc_id="04_business_travel_policy",
            section="4",
            section_title="Accommodation",
            doc_title="Business Travel Policy",
            raw_text=(
                "## 4. Accommodation\n"
                "- Domestic hotels: maximum **NGN 80,000 per night**.\n"
                "- International hotels: maximum **USD 180 per night** unless the Travel Desk "
                "confirms no suitable option is available."
            ),
        ),
        _make_chunk(
            doc_id="05_expense_reimbursement_policy",
            section="3",
            section_title="Approvals",
            doc_title="Expense Reimbursement Policy",
            raw_text=(
                "## 3. Approvals\n"
                "- Items up to NGN 50,000: line manager approval.\n"
                "- Items **above NGN 50,000**: line manager **and** Finance approval."
            ),
        ),
    ]


def test_quote_normalization_ignores_markdown_symbols_and_extra_spaces() -> None:
    source = "## 4. Accommodation\n- Domestic hotels: maximum **NGN 80,000 per night**."
    assert is_verbatim_quote("Domestic hotels: maximum **NGN 80,000 per night**.", source)
    assert is_verbatim_quote("Domestic hotels: maximum NGN 80,000 per night.", source)
    assert is_verbatim_quote("  Domestic   hotels:   maximum NGN 80,000 per night. ", source)
    assert not is_verbatim_quote("Domestic hotels cannot exceed NGN 80,000 per night.", source)
    assert not is_verbatim_quote("NGN", source)  # Too short / trivial
    assert normalize_for_quote_match("- **NGN 80,000**") == "NGN 80,000"


def test_valid_multi_policy_citations_resolve_authoritative_metadata() -> None:
    chunks = _travel_and_expense_chunks()
    draft = LLMAnswerDraft(
        answered=True,
        answer=(
            "Yes. NGN 70,000 per night is within the NGN 80,000 domestic hotel limit, "
            "and because it is above NGN 50,000 it requires line manager and Finance approval."
        ),
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            ),
            LLMCitationDraft(
                chunk_id="05_expense_reimbursement_policy__s3__c0",
                quote="Items **above NGN 50,000**: line manager **and** Finance approval.",
            ),
        ],
    )

    citations = validate_and_resolve_citations(
        draft=draft,
        retrieved_chunks=chunks,
        question=(
            "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
            "Is that within the limit, and who needs to approve my claim?"
        ),
    )

    assert len(citations) == 2
    assert citations[0].model_dump() == {
        "doc_id": "04_business_travel_policy",
        "section": "4",
        "quote": "Domestic hotels: maximum **NGN 80,000 per night**.",
    }
    assert citations[1].model_dump() == {
        "doc_id": "05_expense_reimbursement_policy",
        "section": "3",
        "quote": "Items **above NGN 50,000**: line manager **and** Finance approval.",
    }


def test_derived_percentage_calculation_in_q12_is_accepted() -> None:
    chunks = [
        _make_chunk(
            doc_id="07_learning_and_development_policy",
            section="4",
            section_title="Repayment",
            doc_title="Learning and Development Policy",
            raw_text=(
                "## 4. Repayment\n"
                "If the company pays for a single course or certification costing "
                "**more than NGN 200,000**, and the employee resigns within **12 months** "
                "of completing it, the employee must repay **50%** of the cost."
            ),
        ),
        _make_chunk(
            doc_id="01_annual_leave_policy",
            section="6",
            section_title="Leaving the company",
            doc_title="Annual Leave Policy",
            raw_text=(
                "## 6. Leaving the company\n"
                "When employment ends, any accrued but unused annual leave for the current "
                "year is **paid out at the employee's basic daily rate** in the final salary."
            ),
        ),
    ]
    draft = LLMAnswerDraft(
        answered=True,
        answer=(
            "You must repay 50% of the certification cost (NGN 150,000), and any accrued "
            "unused annual leave is paid out at your basic daily rate in your final salary."
        ),
        citations=[
            LLMCitationDraft(
                chunk_id="07_learning_and_development_policy__s4__c0",
                quote="the employee must repay **50%** of the cost.",
            ),
            LLMCitationDraft(
                chunk_id="01_annual_leave_policy__s6__c0",
                quote="paid out at the employee's basic daily rate",
            ),
        ],
    )

    citations = validate_and_resolve_citations(
        draft=draft,
        retrieved_chunks=chunks,
        question=(
            "The company paid NGN 300,000 for my certification. If I resign 8 months "
            "after finishing it, what do I owe, and what happens to my unused annual leave?"
        ),
    )
    assert len(citations) == 2


def test_rejects_unknown_and_non_retrieved_chunk_ids() -> None:
    chunks = _travel_and_expense_chunks()[:1]  # Only travel chunk retrieved
    draft_unknown = LLMAnswerDraft(
        answered=True,
        answer="Domestic hotels have a limit of NGN 80,000.",
        citations=[
            LLMCitationDraft(
                chunk_id="99_fabricated_policy__s1__c0",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc1:
        validate_and_resolve_citations(draft_unknown, chunks)
    assert exc1.value.category == "invalid_chunk_id"

    # Real corpus chunk_id that was NOT in this request's retrieved set
    draft_not_retrieved = LLMAnswerDraft(
        answered=True,
        answer="Items above NGN 50,000 require Finance approval.",
        citations=[
            LLMCitationDraft(
                chunk_id="05_expense_reimbursement_policy__s3__c0",
                quote="Items **above NGN 50,000**: line manager **and** Finance approval.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc2:
        validate_and_resolve_citations(draft_not_retrieved, chunks)
    assert exc2.value.category == "invalid_chunk_id"


def test_rejects_mismatched_doc_id_and_section() -> None:
    chunks = _travel_and_expense_chunks()
    draft_bad_doc = LLMAnswerDraft(
        answered=True,
        answer="Domestic hotel limit is NGN 80,000.",
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                doc_id="05_expense_reimbursement_policy",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc1:
        validate_and_resolve_citations(draft_bad_doc, chunks)
    assert exc1.value.category == "mismatched_doc_id"

    draft_bad_section = LLMAnswerDraft(
        answered=True,
        answer="Domestic hotel limit is NGN 80,000.",
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                section="9",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc2:
        validate_and_resolve_citations(draft_bad_section, chunks)
    assert exc2.value.category == "mismatched_section"


def test_rejects_fabricated_or_paraphrased_quotes() -> None:
    chunks = _travel_and_expense_chunks()
    draft = LLMAnswerDraft(
        answered=True,
        answer="Domestic hotel maximum is NGN 80,000 per night.",
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                quote="Employees may spend up to NGN 80,000 nightly for domestic hotels.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc:
        validate_and_resolve_citations(draft, chunks)
    assert exc.value.category == "invalid_quote"


def test_rejects_missing_citations_and_citations_on_refusals() -> None:
    chunks = _travel_and_expense_chunks()

    missing_cites = LLMAnswerDraft(
        answered=True,
        answer="Domestic hotels are capped at NGN 80,000.",
        citations=[],
    )
    with pytest.raises(CitationValidationError) as exc1:
        validate_and_resolve_citations(missing_cites, chunks)
    assert exc1.value.category == "missing_citations"

    refusal_with_cites = LLMAnswerDraft(
        answered=False,
        answer="The policy documents do not contain information about this.",
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc2:
        validate_and_resolve_citations(refusal_with_cites, chunks)
    assert exc2.value.category == "refusal_with_citations"

    valid_refusal = LLMAnswerDraft(
        answered=False,
        answer="The policy documents do not contain information about this.",
        citations=[],
    )
    assert validate_and_resolve_citations(valid_refusal, chunks) == []


def test_deduplicates_duplicate_citations_preserving_order() -> None:
    chunks = _travel_and_expense_chunks()
    draft = LLMAnswerDraft(
        answered=True,
        answer="Domestic hotels are capped at NGN 80,000 per night.",
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            ),
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                quote="Domestic hotels: maximum NGN 80,000 per night.",
            ),
        ],
    )
    citations = validate_and_resolve_citations(draft, chunks)
    assert len(citations) == 1


def test_rejects_answers_with_claims_unsupported_by_cited_evidence() -> None:
    chunks = _travel_and_expense_chunks()

    # Invented currency figure not in question or cited text
    invented_currency = LLMAnswerDraft(
        answered=True,
        answer="Domestic hotels are capped at NGN 80,000 plus a NGN 950,000 VIP upgrade.",
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc1:
        validate_and_resolve_citations(invented_currency, chunks)
    assert exc1.value.category == "unsupported_claim"

    # Invented email address not in cited text
    invented_email = LLMAnswerDraft(
        answered=True,
        answer=(
            "Domestic hotel claims over NGN 50,000 must be sent to "
            "fake-cfo@kestrelnova.example."
        ),
        citations=[
            LLMCitationDraft(
                chunk_id="05_expense_reimbursement_policy__s3__c0",
                quote="Items **above NGN 50,000**: line manager **and** Finance approval.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc2:
        validate_and_resolve_citations(invented_email, chunks)
    assert exc2.value.category == "unsupported_claim"

    # Completely off-topic citation with zero topical overlap to the answer
    off_topic = LLMAnswerDraft(
        answered=True,
        answer="Stock options vest over four years with a one-year cliff.",
        citations=[
            LLMCitationDraft(
                chunk_id="04_business_travel_policy__s4__c0",
                quote="Domestic hotels: maximum **NGN 80,000 per night**.",
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc3:
        validate_and_resolve_citations(off_topic, chunks)
    assert exc3.value.category == "unsupported_claim"


def test_unicode_typography_matches_and_resolves_exact_original_source_substring() -> None:
    al_entitlement = _make_chunk(
        doc_id="01_annual_leave_policy",
        section="3",
        section_title="Entitlement",
        doc_title="Annual Leave Policy",
        raw_text=(
            "## 3. Entitlement\n"
            "- Full-time employees receive **20 working days** of paid annual leave "
            "per calendar year after completing probation."
        ),
    )
    al_carryover = _make_chunk(
        doc_id="01_annual_leave_policy",
        section="5",
        section_title="Carrying over leave",
        doc_title="Annual Leave Policy",
        raw_text=(
            "## 5. Carrying over leave\n"
            "- Up to **5 unused days** may be carried over into the next calendar year.\n"
            "- Carried-over days must be used by **31 March**; any carried-over days not "
            "used by then are lost."
        ),
    )
    al_leaving = _make_chunk(
        doc_id="01_annual_leave_policy",
        section="6",
        section_title="Leaving the company",
        doc_title="Annual Leave Policy",
        raw_text=(
            "## 6. Leaving the company\n"
            "When employment ends, any accrued but unused annual leave for the current year "
            "is **paid out at the employee's basic daily rate** in the final salary."
        ),
    )

    # 1. ASCII hyphen exact match
    exact = resolve_verbatim_quote(
        "Full-time employees receive **20 working days** of paid annual leave",
        al_entitlement.raw_text,
    )
    assert exact == "Full-time employees receive **20 working days** of paid annual leave"

    # 2. Non-breaking hyphen (\u2011) resolves back to exact ASCII original substring
    nbh_quote = "Full\u2011time employees receive **20 working days** of paid annual leave"
    resolved_nbh = resolve_verbatim_quote(nbh_quote, al_entitlement.raw_text)
    assert resolved_nbh == "Full-time employees receive **20 working days** of paid annual leave"
    assert "\u2011" not in resolved_nbh
    assert resolved_nbh in al_entitlement.raw_text

    # 3. Narrow no-break space (\u202f) + non-breaking hyphen resolves to exact original ASCII
    nnbs_quote = "Carried\u2011over days must be used by **31\u202fMarch**"
    resolved_nnbs = resolve_verbatim_quote(nnbs_quote, al_carryover.raw_text)
    assert resolved_nnbs == "Carried-over days must be used by **31 March**"
    assert "\u202f" not in resolved_nnbs
    assert resolved_nnbs in al_carryover.raw_text

    # 4. Curly apostrophe (\u2019) resolves back to exact ASCII apostrophe in source
    curly_quote = "paid out at the employee\u2019s basic daily rate in the final salary."
    resolved_curly = resolve_verbatim_quote(curly_quote, al_leaving.raw_text)
    assert resolved_curly == "**paid out at the employee's basic daily rate** in the final salary."
    assert "\u2019" not in resolved_curly
    assert resolved_curly in al_leaving.raw_text

    # 5. End-to-end validation returns canonical source substring, not the model's copy
    draft = LLMAnswerDraft(
        answered=True,
        answer="Full-time employees receive 20 working days of paid annual leave after probation.",
        citations=[
            LLMCitationDraft(
                chunk_id=al_entitlement.chunk_id,
                quote=nbh_quote,
            )
        ],
    )
    citations = validate_and_resolve_citations(draft, [al_entitlement])
    assert len(citations) == 1
    assert citations[0].quote == (
        "Full-time employees receive **20 working days** of paid annual leave"
    )
    assert "\u2011" not in citations[0].quote

    # 6. Fabricated, paraphrased, and arbitrary punctuation-altered quotes are still rejected
    assert resolve_verbatim_quote(
        "Full-time staff get 20 working days of paid annual leave",
        al_entitlement.raw_text,
    ) is None
    assert resolve_verbatim_quote(
        "Carried-over days must be used by 31 March, any carried-over days not used",
        al_carryover.raw_text,
    ) is None  # semicolon altered to comma
    assert resolve_verbatim_quote(
        "Employees receive 30 working days of paid annual leave",
        al_entitlement.raw_text,
    ) is None

