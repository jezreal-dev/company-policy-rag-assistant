"""CLI to inspect top-k retrieved policy chunks and cosine distances before generation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import ConfigurationError, get_settings  # noqa: E402
from app.embeddings import EmbeddingError, build_embedding_client  # noqa: E402
from app.retrieval import PolicyRetriever  # noqa: E402
from app.store import ChromaPolicyStore, VectorStoreError  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect retrieved chunks, metadata, and cosine distances for a question."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question", type=str, help="Single employee question to inspect.")
    group.add_argument(
        "--all-official",
        action="store_true",
        help="Inspect retrieval across all official questions in --questions-csv.",
    )
    parser.add_argument(
        "--questions-csv",
        type=Path,
        default=Path("evaluation/test_questions.csv"),
        help="Path to the official test questions CSV.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of candidate chunks to retrieve (defaults to RETRIEVAL_TOP_K).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=None,
        help="Persistent ChromaDB directory (defaults to CHROMA_DIR).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print machine-readable JSON output.",
    )
    return parser.parse_args(argv)


def _load_questions(csv_path: Path) -> list[tuple[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Questions CSV not found: {csv_path}")
    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append((str(row["id"]).strip(), str(row["question"]).strip()))
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    chroma_dir = args.chroma_dir or settings.chroma_dir
    top_k = args.top_k or settings.retrieval_top_k

    try:
        embedder = build_embedding_client(settings)
        store = ChromaPolicyStore(
            persist_dir=chroma_dir,
            collection_name=settings.chroma_collection,
        )
        store.load_existing(
            expected_model=embedder.model_name,
            expected_dimensions=embedder.dimensions,
        )
        retriever = PolicyRetriever(embedder=embedder, store=store, default_top_k=top_k)

        if args.question:
            queries = [("ad-hoc", args.question)]
            chunk_batches = [retriever.retrieve(question=args.question, top_k=top_k)]
        else:
            queries = _load_questions(args.questions_csv)
            chunk_batches = retriever.retrieve_batch(
                questions=[q for _, q in queries],
                top_k=top_k,
            )

        output_records = []
        for (qid, question), chunks in zip(queries, chunk_batches, strict=True):
            output_records.append(
                {
                    "id": qid,
                    "question": question,
                    "results": [chunk.model_dump() for chunk in chunks],
                }
            )
        embedding_requests_made = getattr(embedder, "requests_made", None)
    except (
        ConfigurationError,
        EmbeddingError,
        VectorStoreError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(f"Retrieval inspection failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if "embedder" in locals() and hasattr(embedder, "close"):
            embedder.close()

    if args.as_json:
        print(json.dumps(output_records, indent=2))
        return 0

    if embedding_requests_made is not None:
        print(
            f"Embedding API requests made: {embedding_requests_made} "
            f"(questions={len(output_records)}, top_k={top_k})"
        )

    for record in output_records:
        print("=" * 80)
        print(f"Question [{record['id']}]: {record['question']}")
        print("-" * 80)
        for rank, item in enumerate(record["results"], start=1):
            print(
                f"#{rank} | {item['doc_id']}#section-{item['section']} "
                f"({item['section_title']}) | chunk_id={item['chunk_id']} | "
                f"distance={item['distance']:.4f} | similarity={item['similarity']:.4f}"
            )
            print(f"    {item['raw_text'].replace(chr(10), chr(10) + '    ')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
