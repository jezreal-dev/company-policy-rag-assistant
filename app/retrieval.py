"""Baseline cosine vector retrieval over the persistent policy index."""

from __future__ import annotations

from collections.abc import Sequence

from app.embeddings import EmbeddingClient
from app.schemas import RetrievedChunk
from app.store import ChromaPolicyStore


class PolicyRetriever:
    """Retrieves top-k unique policy chunks using cosine vector similarity."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        store: ChromaPolicyStore,
        default_top_k: int = 6,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.default_top_k = default_top_k

    @staticmethod
    def _deduplicate(candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        unique: list[RetrievedChunk] = []
        seen: set[str] = set()
        for chunk in candidates:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                unique.append(chunk)
        return unique

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Embed a single question and return deduplicated top-k chunks with metadata."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")

        k = top_k if top_k is not None else self.default_top_k
        query_vector = self.embedder.embed_query(cleaned)
        candidates = self.store.query(query_embedding=query_vector, top_k=k)
        return self._deduplicate(candidates)

    def retrieve_batch(
        self,
        questions: Sequence[str],
        top_k: int | None = None,
    ) -> list[list[RetrievedChunk]]:
        """Embed multiple questions in one batch call and preserve exact input order."""
        if not questions:
            return []

        cleaned_questions: list[str] = []
        for idx, question in enumerate(questions):
            cleaned = question.strip()
            if not cleaned:
                raise ValueError(f"Question at index {idx} must not be empty.")
            cleaned_questions.append(cleaned)

        k = top_k if top_k is not None else self.default_top_k
        query_vectors = self.embedder.embed_queries(cleaned_questions)
        if len(query_vectors) != len(cleaned_questions):
            raise RuntimeError(
                f"Batch query embedding count ({len(query_vectors)}) did not match "
                f"question count ({len(cleaned_questions)})."
            )

        return [
            self._deduplicate(self.store.query(query_embedding=vec, top_k=k))
            for vec in query_vectors
        ]
