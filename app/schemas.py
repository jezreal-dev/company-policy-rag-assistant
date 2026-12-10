"""Pydantic schemas for internal ingestion/retrieval and the public API contract."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PolicyChunk(BaseModel):
    """A single indexed policy unit preserving full provenance and raw text."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source_file: str
    doc_title: str
    preamble: str
    section: str
    section_title: str
    chunk_index: int = Field(ge=0)
    global_index: int = Field(ge=0)
    raw_text: str
    embedding_text: str
    content_hash: str


class IngestionFileIssue(BaseModel):
    """Records a skipped file, empty section, or parse error during ingestion."""

    source_file: str
    reason: str


class IngestionReport(BaseModel):
    """Structured summary produced by policy discovery, parsing, and indexing."""

    policies_dir: str
    files_discovered: int
    files_processed: int
    files_skipped: int
    sections_extracted: int
    chunks_created: int
    min_chunk_chars: int
    max_chunk_chars: int
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    skipped_files: list[IngestionFileIssue] = Field(default_factory=list)
    errors: list[IngestionFileIssue] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """A retrieved policy chunk with distance/similarity scores and metadata."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source_file: str
    doc_title: str
    preamble: str
    section: str
    section_title: str
    chunk_index: int = Field(ge=0)
    raw_text: str
    content_hash: str
    distance: float
    similarity: float


# --- Authoritative public schemas from API_CONTRACT.md ---


class HealthResponse(BaseModel):
    """GET /health response."""

    status: str = "ok"


class AskRequest(BaseModel):
    """POST /ask request payload (question must be 1..1000 non-blank characters)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class Citation(BaseModel):
    """Public citation entry required by API_CONTRACT.md."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    """Exact POST /ask HTTP 200 response contract from API_CONTRACT.md."""

    model_config = ConfigDict(extra="forbid")

    question: str
    answered: bool
    answer: str
    citations: list[Citation]


class ErrorResponse(BaseModel):
    """Exact HTTP 422/400/500 error body required by API_CONTRACT.md."""

    model_config = ConfigDict(extra="forbid")

    error: str
