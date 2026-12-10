"""CLI to parse policy Markdown files, embed with Gemini, and persist to ChromaDB."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as `python scripts/ingest.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import ConfigurationError, get_settings  # noqa: E402
from app.embeddings import EmbeddingError, build_embedding_client  # noqa: E402
from app.ingestion import load_policy_corpus  # noqa: E402
from app.store import ChromaPolicyStore, VectorStoreError  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest Markdown policy documents into the persistent local ChromaDB index."
    )
    parser.add_argument(
        "--policies-dir",
        type=Path,
        default=None,
        help="Directory containing policy .md files (defaults to POLICIES_DIR).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=None,
        help="Persistent ChromaDB output directory (defaults to CHROMA_DIR).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and chunk policies only without calling the embedding API or writing ChromaDB.",
    )
    parser.add_argument(
        "--show-samples",
        type=int,
        default=3,
        help="Number of sample chunks to display in dry-run or verbose output (default: 3).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    policies_dir = args.policies_dir or settings.policies_dir
    chroma_dir = args.chroma_dir or settings.chroma_dir

    chunks, report = load_policy_corpus(
        policies_dir=policies_dir,
        max_section_chars=settings.max_section_chars,
    )

    if args.dry_run:
        print("=== INGESTION DRY-RUN REPORT (NO API CALLS MADE) ===")
        print(json.dumps(report.model_dump(), indent=2))
        if args.show_samples > 0 and chunks:
            print(f"\n=== SAMPLE CHUNKS (first {min(args.show_samples, len(chunks))}) ===")
            for chunk in chunks[: args.show_samples]:
                print(
                    f"\n[{chunk.chunk_id}] doc_id={chunk.doc_id} | section={chunk.section} "
                    f"({chunk.section_title}) | hash={chunk.content_hash[:12]}..."
                )
                print(f"  doc_title: {chunk.doc_title}")
                print(f"  preamble : {chunk.preamble.splitlines()[-1] if chunk.preamble else ''}")
                print(f"  raw_text : {chunk.raw_text}")
        return 0

    if not chunks:
        print("Error: No valid policy chunks were extracted; index not updated.", file=sys.stderr)
        print(json.dumps(report.model_dump(), indent=2), file=sys.stderr)
        return 1

    try:
        embedder = build_embedding_client(settings)
        embeddings = embedder.embed_documents([chunk.embedding_text for chunk in chunks])
        store = ChromaPolicyStore(
            persist_dir=chroma_dir,
            collection_name=settings.chroma_collection,
        )
        indexed_count = store.rebuild_index(
            chunks=chunks,
            embeddings=embeddings,
            embedding_provider=embedder.provider_name,
            embedding_model=embedder.model_name,
            embedding_dimensions=embedder.dimensions,
        )
    except (ConfigurationError, EmbeddingError, VectorStoreError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if "embedder" in locals() and hasattr(embedder, "close"):
            embedder.close()

    report.embedding_provider = embedder.provider_name
    report.embedding_model = embedder.model_name
    report.embedding_dimensions = embedder.dimensions

    print("=== INGESTION REPORT ===")
    print(json.dumps(report.model_dump(), indent=2))
    requests_made = getattr(embedder, "requests_made", None)
    if requests_made is not None:
        print(f"\nEmbedding API requests made: {requests_made}")
    print(
        f"Indexed {indexed_count} chunks into '{chroma_dir}' "
        f"(collection='{settings.chroma_collection}')."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
