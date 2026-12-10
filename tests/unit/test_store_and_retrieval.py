"""Offline tests for persistent ChromaDB storage and baseline cosine retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.embeddings import DeterministicFakeEmbeddingClient
from app.ingestion import load_policy_corpus
from app.retrieval import PolicyRetriever
from app.store import ChromaPolicyStore, VectorStoreError

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_POLICIES_DIR = REPO_ROOT / "data" / "policies"


def test_chromadb_persists_across_restarts_and_retrieves_metadata(tmp_path: Path) -> None:
    chunks, report = load_policy_corpus(OFFICIAL_POLICIES_DIR)
    assert report.chunks_created == 48

    embedder = DeterministicFakeEmbeddingClient(dimensions=64)
    vectors = embedder.embed_documents([c.embedding_text for c in chunks])

    chroma_dir = tmp_path / "chroma_test_db"
    writer_store = ChromaPolicyStore(persist_dir=chroma_dir, collection_name="test_policies")
    indexed = writer_store.rebuild_index(
        chunks=chunks,
        embeddings=vectors,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dimensions=embedder.dimensions,
    )
    assert indexed == 48

    # Open a brand-new ChromaPolicyStore pointing to the same directory (simulates API startup).
    reader_store = ChromaPolicyStore(persist_dir=chroma_dir, collection_name="test_policies")
    loaded_count = reader_store.load_existing(
        expected_model=embedder.model_name,
        expected_dimensions=embedder.dimensions,
    )
    assert loaded_count == 48

    retriever = PolicyRetriever(embedder=embedder, store=reader_store, default_top_k=6)
    results = retriever.retrieve("How much paternity leave do I get?")

    assert len(results) == 6
    assert len({r.chunk_id for r in results}) == 6  # Unique chunk IDs
    top_doc_ids = [r.doc_id for r in results[:3]]
    assert "08_parental_leave_policy" in top_doc_ids

    paternity_chunk = next(
        r for r in results if r.doc_id == "08_parental_leave_policy" and r.section == "2"
    )
    assert paternity_chunk.section_title == "Paternity leave"
    assert "10 working days" in paternity_chunk.raw_text
    assert "Policy HR-04" in paternity_chunk.preamble
    assert len(paternity_chunk.content_hash) == 64


def test_load_existing_detects_missing_collection_and_model_mismatch(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "empty_db"
    store = ChromaPolicyStore(persist_dir=chroma_dir, collection_name="missing_collection")

    with pytest.raises(VectorStoreError, match="not found"):
        store.load_existing()

    chunks, _ = load_policy_corpus(OFFICIAL_POLICIES_DIR)
    embedder = DeterministicFakeEmbeddingClient(dimensions=64, model_name="model-a")
    vectors = embedder.embed_documents([c.embedding_text for c in chunks[:3]])
    store.rebuild_index(
        chunks=chunks[:3],
        embeddings=vectors,
        embedding_provider="fake",
        embedding_model="model-a",
        embedding_dimensions=64,
    )

    reloaded = ChromaPolicyStore(persist_dir=chroma_dir, collection_name="missing_collection")
    with pytest.raises(VectorStoreError, match="Embedding model mismatch"):
        reloaded.load_existing(expected_model="model-b", expected_dimensions=64)

    with pytest.raises(VectorStoreError, match="Embedding dimension mismatch"):
        reloaded.load_existing(expected_model="model-a", expected_dimensions=768)


def test_retrieve_batch_uses_single_query_batch_call_and_preserves_order(tmp_path: Path) -> None:
    chunks, _ = load_policy_corpus(OFFICIAL_POLICIES_DIR)
    embedder = DeterministicFakeEmbeddingClient(dimensions=64)
    vectors = embedder.embed_documents([c.embedding_text for c in chunks])

    store = ChromaPolicyStore(persist_dir=tmp_path / "batch_db", collection_name="test_policies")
    store.rebuild_index(
        chunks=chunks,
        embeddings=vectors,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dimensions=embedder.dimensions,
    )

    retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=6)
    questions = [
        "How much paternity leave do I get?",
        "What is the deadline for submitting an expense claim?",
        "I lost my work laptop. What should I do?",
    ]
    batch_results = retriever.retrieve_batch(questions, top_k=6)

    assert embedder.query_batch_calls == 1
    assert embedder.query_calls == 0
    assert len(batch_results) == 3
    assert "08_parental_leave_policy" in [c.doc_id for c in batch_results[0][:3]]
    assert "05_expense_reimbursement_policy" in [c.doc_id for c in batch_results[1][:3]]
    assert "06_it_equipment_and_security_policy" in [c.doc_id for c in batch_results[2][:3]]

