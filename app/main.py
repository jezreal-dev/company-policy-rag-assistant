"""FastAPI application implementing the exact Talent Nation API_CONTRACT.md."""

from __future__ import annotations

import atexit
import logging
import shutil
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, get_settings
from app.embeddings import (
    DeterministicFakeEmbeddingClient,
    build_embedding_client,
)
from app.ingestion import load_policy_corpus
from app.providers import FakeLLM, build_llm_client
from app.retrieval import PolicyRetriever
from app.schemas import AskRequest, AskResponse, ErrorResponse, HealthResponse
from app.service import InvalidAnswerError, PolicyQAService, ServiceDependencyError
from app.store import ChromaPolicyStore

logger = logging.getLogger(__name__)


def _format_validation_error(exc: RequestValidationError) -> str:
    """Return a concise, client-safe message for HTTP 422 validation errors."""
    errors = exc.errors()
    if not errors:
        return "Invalid request body."
    first = errors[0]
    loc = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    msg = str(first.get("msg", "Invalid input")).removeprefix("Value error, ")
    return f"{loc}: {msg}" if loc else msg


def _build_runtime_service(settings: Settings) -> tuple[PolicyQAService, list[object]]:
    """Load the pre-built persistent ChromaDB index and provider clients once at startup."""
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
    retriever = PolicyRetriever(
        embedder=embedder,
        store=store,
        default_top_k=settings.retrieval_top_k,
    )
    service = PolicyQAService(
        retriever=retriever,
        llm=llm,
        top_k=settings.retrieval_top_k,
    )
    return service, [embedder, llm]


def create_app(
    service: PolicyQAService | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the FastAPI application following the Talent Nation API contract."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        closables: list[object] = []
        if service is not None:
            application.state.service = service
        else:
            cfg = settings or get_settings()
            logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))
            runtime_service, closables = _build_runtime_service(cfg)
            application.state.service = runtime_service
        try:
            yield
        finally:
            for resource in closables:
                close_fn = getattr(resource, "close", None)
                if callable(close_fn):
                    close_fn()

    app = FastAPI(
        title="Company Policy Q&A Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        body = ErrorResponse(error=_format_validation_error(exc))
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        body = ErrorResponse(error=detail)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(ServiceDependencyError)
    async def handle_dependency_error(
        _request: Request,
        exc: ServiceDependencyError,
    ) -> JSONResponse:
        body = ErrorResponse(error=str(exc))
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.exception_handler(InvalidAnswerError)
    async def handle_invalid_answer_error(
        _request: Request,
        exc: InvalidAnswerError,
    ) -> JSONResponse:
        body = ErrorResponse(error=str(exc))
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled internal error in API request: %s", type(exc).__name__)
        body = ErrorResponse(error="Internal server error.")
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses={
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    def ask(request: Request, payload: AskRequest) -> AskResponse:
        qa_service: PolicyQAService | None = getattr(request.app.state, "service", None)
        if qa_service is None:
            raise ServiceDependencyError("QA service is not initialized.")
        return qa_service.ask(payload.question)

    return app


def create_offline_fake_app(policies_dir: Path | None = None) -> FastAPI:
    """Explicit offline FakeLLM app factory for local smoke testing only.

    Builds a temporary ChromaDB index using DeterministicFakeEmbeddingClient and
    serves requests via FakeLLM. Makes zero external API calls and never reads API keys.
    """
    source_dir = policies_dir or Path("data/policies")
    chunks, _ = load_policy_corpus(source_dir)
    embedder = DeterministicFakeEmbeddingClient(dimensions=64)
    vectors = embedder.embed_documents([c.embedding_text for c in chunks])
    temp_dir = Path(tempfile.mkdtemp(prefix="policy_rag_fake_demo_"))
    atexit.register(shutil.rmtree, temp_dir, ignore_errors=True)
    store = ChromaPolicyStore(persist_dir=temp_dir, collection_name="fake_demo_policies")
    store.rebuild_index(
        chunks=chunks,
        embeddings=vectors,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dimensions=embedder.dimensions,
    )
    retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=6)
    service = PolicyQAService(retriever=retriever, llm=FakeLLM(), top_k=6)
    return create_app(service=service)


app = create_app()
