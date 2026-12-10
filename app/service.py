"""Core RAG query orchestration: retrieval, grounded generation, validation, and refusal."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.citations import CitationValidationError, validate_and_resolve_citations
from app.embeddings import EmbeddingError
from app.providers import LLMError, LLMOutputError, LLMProvider, LLMUsage
from app.retrieval import PolicyRetriever
from app.schemas import AskResponse, RetrievedChunk
from app.store import VectorStoreError

logger = logging.getLogger(__name__)

DEFAULT_REFUSAL_MESSAGE = "The policy documents do not contain information about this."


class ServiceDependencyError(RuntimeError):
    """Raised when retrieval, embedding, vector store, or LLM provider fails.

    Must map to HTTP 500 — never disguised as a 200 insufficient-evidence refusal.
    """


class InvalidAnswerError(RuntimeError):
    """Raised when the model returns malformed output or invalid/unsupported citations."""

    def __init__(
        self,
        message: str,
        category: str = "citation_validation",
        usage: LLMUsage | None = None,
        rate_limit_headers: dict[str, str] | None = None,
        finish_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.usage = usage or LLMUsage()
        self.rate_limit_headers = rate_limit_headers or {}
        self.finish_reason = finish_reason


class AskExecutionTrace(BaseModel):
    """Internal diagnostic record for evaluation and observability (not exposed via API)."""

    response: AskResponse
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    provider: str
    model: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    finish_reason: str | None = None
    rate_limit_headers: dict[str, str] = Field(default_factory=dict)
    latency_ms: float


class PolicyQAService:
    """Orchestrates read-only policy Q&A with strict citation and refusal enforcement."""

    def __init__(
        self,
        retriever: PolicyRetriever,
        llm: LLMProvider,
        top_k: int = 6,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def ask(self, question: str) -> AskResponse:
        """Answer an employee policy question and return the exact API_CONTRACT response."""
        return self.ask_with_trace(question).response

    def ask_with_trace(self, question: str) -> AskExecutionTrace:
        """Run the full RAG pipeline and return both the public response and internal trace."""
        started = time.perf_counter()

        # 1. Retrieve candidate policy chunks (never rebuild the index per request).
        try:
            chunks = self.retriever.retrieve(question=question, top_k=self.top_k)
        except (EmbeddingError, VectorStoreError) as exc:
            logger.error("Retrieval dependency failure: %s", type(exc).__name__)
            raise ServiceDependencyError(
                "Policy retrieval service is currently unavailable."
            ) from exc

        return self.answer_from_chunks(question=question, chunks=chunks, started=started)

    def answer_from_chunks(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        started: float | None = None,
    ) -> AskExecutionTrace:
        """Run generation, citation validation, and refusal handling on retrieved chunks."""
        t0 = started if started is not None else time.perf_counter()
        chunk_list = list(chunks)

        # 2. If no evidence exists at all, return a legitimate insufficient-evidence refusal.
        if not chunk_list:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            response = AskResponse(
                question=question,
                answered=False,
                answer=DEFAULT_REFUSAL_MESSAGE,
                citations=[],
            )
            return AskExecutionTrace(
                response=response,
                retrieved_chunks=[],
                provider=self.llm.provider_name,
                model=self.llm.model_name,
                latency_ms=latency_ms,
            )

        # 3. Generate grounded structured draft answer from the retrieved chunks only.
        try:
            generation = self.llm.generate_answer(question=question, chunks=chunk_list)
        except LLMOutputError as exc:
            logger.warning("LLM output schema/truncation failure: %s", exc)
            raise InvalidAnswerError(
                "Model returned an invalid response format.",
                category="generation_output",
            ) from exc
        except LLMError as exc:
            logger.error("LLM provider dependency failure: %s", type(exc).__name__)
            raise ServiceDependencyError(
                "Language model provider is currently unavailable."
            ) from exc

        # Capture provider usage and rate-limit telemetry immediately, before validation.
        captured_usage = generation.usage
        captured_headers = dict(generation.rate_limit_headers)
        captured_finish_reason = generation.finish_reason

        # 4. Programmatically validate citations, quotes, metadata, and basic claim grounding.
        try:
            resolved_citations = validate_and_resolve_citations(
                draft=generation.draft,
                retrieved_chunks=chunk_list,
                question=question,
            )
        except CitationValidationError as exc:
            logger.warning("Citation validation rejected draft (%s): %s", exc.category, exc.reason)
            raise InvalidAnswerError(
                "Generated response failed citation verification.",
                category=exc.category,
                usage=captured_usage,
                rate_limit_headers=captured_headers,
                finish_reason=captured_finish_reason,
            ) from exc

        # 5. Construct exact API_CONTRACT response preserving original question string verbatim.
        if not generation.draft.answered:
            refusal_text = generation.draft.answer.strip() or DEFAULT_REFUSAL_MESSAGE
            response = AskResponse(
                question=question,
                answered=False,
                answer=refusal_text,
                citations=[],
            )
        else:
            response = AskResponse(
                question=question,
                answered=True,
                answer=generation.draft.answer.strip(),
                citations=resolved_citations,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Processed /ask (answered=%s, citations=%d, retrieved=%d, latency_ms=%.1f)",
            response.answered,
            len(response.citations),
            len(chunk_list),
            latency_ms,
        )
        return AskExecutionTrace(
            response=response,
            retrieved_chunks=chunk_list,
            provider=generation.provider,
            model=generation.model,
            usage=generation.usage,
            finish_reason=generation.finish_reason,
            rate_limit_headers=generation.rate_limit_headers,
            latency_ms=latency_ms,
        )
