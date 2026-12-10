"""Persistent local ChromaDB vector store wrapper with explicit embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from app.schemas import PolicyChunk, RetrievedChunk


class VectorStoreError(RuntimeError):
    """Raised when the persistent local vector store is unavailable or inconsistent."""


class ChromaPolicyStore:
    """Manages persistent storage and cosine similarity lookup for policy chunks.

    Always supplies pre-computed embeddings explicitly (`embedding_function=None`) so
    ChromaDB never downloads a local ONNX model or invokes an external provider.
    """

    def __init__(self, persist_dir: Path, collection_name: str = "company_policies") -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._client: chromadb.ClientAPI | None = None
        self._collection: Collection | None = None

    def _get_client(self) -> chromadb.ClientAPI:
        if self._client is None:
            try:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            except Exception as exc:
                # Translate heterogeneous ChromaDB/SQLite/OS driver errors at the store boundary.
                raise VectorStoreError(f"Failed to initialize ChromaDB client: {exc}") from exc
        return self._client

    def rebuild_index(
        self,
        chunks: Sequence[PolicyChunk],
        embeddings: Sequence[Sequence[float]],
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
    ) -> int:
        """Drop any previous collection and build a fresh persistent index."""
        if not chunks:
            raise VectorStoreError("Cannot build index from zero chunks.")
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        client = self._get_client()
        try:
            existing_names = [c.name for c in client.list_collections()]
            if self.collection_name in existing_names:
                client.delete_collection(name=self.collection_name)

            collection = client.create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_provider": embedding_provider,
                    "embedding_model": embedding_model,
                    "embedding_dimensions": int(embedding_dimensions),
                },
            )

            ids = [c.chunk_id for c in chunks]
            documents = [c.raw_text for c in chunks]
            vectors = [[float(v) for v in emb] for emb in embeddings]
            metadatas: list[dict[str, Any]] = [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "source_file": c.source_file,
                    "doc_title": c.doc_title,
                    "preamble": c.preamble,
                    "section": c.section,
                    "section_title": c.section_title,
                    "chunk_index": c.chunk_index,
                    "global_index": c.global_index,
                    "content_hash": c.content_hash,
                    "embedding_model": embedding_model,
                }
                for c in chunks
            ]

            collection.add(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )
            self._collection = collection
            return collection.count()
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to persist chunks in ChromaDB: {exc}") from exc

    def load_existing(
        self,
        expected_model: str | None = None,
        expected_dimensions: int | None = None,
    ) -> int:
        """Load an already-built persistent collection without rebuilding it."""
        client = self._get_client()
        try:
            collection = client.get_collection(
                name=self.collection_name,
                embedding_function=None,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Vector index collection '{self.collection_name}' not found in "
                f"'{self.persist_dir}'. Run scripts/ingest.py first."
            ) from exc

        count = collection.count()
        if count == 0:
            raise VectorStoreError(
                f"Vector index collection '{self.collection_name}' is empty. "
                "Run scripts/ingest.py first."
            )

        meta = collection.metadata or {}
        indexed_model = meta.get("embedding_model")
        indexed_dims = meta.get("embedding_dimensions")
        if expected_model and indexed_model and indexed_model != expected_model:
            raise VectorStoreError(
                f"Embedding model mismatch: index uses '{indexed_model}', "
                f"but runtime config specifies '{expected_model}'. Rebuild the index."
            )
        if expected_dimensions and indexed_dims and int(indexed_dims) != int(expected_dimensions):
            raise VectorStoreError(
                f"Embedding dimension mismatch: index uses {indexed_dims}, "
                f"but runtime config specifies {expected_dimensions}. Rebuild the index."
            )

        self._collection = collection
        return count

    def query(self, query_embedding: Sequence[float], top_k: int = 6) -> list[RetrievedChunk]:
        """Run cosine similarity search using an explicit pre-computed query vector."""
        if self._collection is None:
            raise VectorStoreError("Vector store is not loaded. Call load_existing() first.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        try:
            total = self._collection.count()
            if total == 0:
                return []
            n_results = min(top_k, total)
            raw = self._collection.query(
                query_embeddings=[[float(v) for v in query_embedding]],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        seen_chunk_ids: set[str] = set()

        for cid, doc_text, meta, dist in zip(ids, documents, metadatas, distances, strict=True):
            if cid in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cid)
            meta = meta or {}
            distance_val = float(dist)
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", cid)),
                    doc_id=str(meta["doc_id"]),
                    source_file=str(meta["source_file"]),
                    doc_title=str(meta["doc_title"]),
                    preamble=str(meta.get("preamble", "")),
                    section=str(meta["section"]),
                    section_title=str(meta["section_title"]),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    raw_text=str(doc_text),
                    content_hash=str(meta["content_hash"]),
                    distance=distance_val,
                    similarity=1.0 - distance_val,
                )
            )

        return results
