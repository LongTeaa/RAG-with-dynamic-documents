from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.config import get_config
from src.database import QdrantManager
from src.embedding import BGEEmbedder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index chunks into Qdrant with incremental update support.")
    parser.add_argument("--chunks-dir", default="data/chunks", help="Directory that contains chunk JSON files.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    parser.add_argument("--batch-size", type=int, default=16, help="Embedding and upsert batch size.")
    parser.add_argument("--document-id", default=None, help="Only index one document_id.")
    parser.add_argument("--delete-document-id", action="append", default=[], help="Delete all chunks for a document_id.")
    parser.add_argument("--recreate-collection", action="store_true", help="Drop and recreate the Qdrant collection.")
    parser.add_argument("--dry-run", action="store_true", help="Read chunks and print actions without touching Qdrant.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    chunks = load_chunks(args.chunks_dir, document_id=args.document_id)

    if args.dry_run:
        print(f"Chunks to index: {len(chunks)}")
        if args.delete_document_id:
            print(f"Documents to delete: {', '.join(args.delete_document_id)}")
        print("Dry run completed. No Qdrant changes were made.")
        return 0

    config = get_config()
    embedder = BGEEmbedder(model_name=config.embedding_model, batch_size=args.batch_size)
    manager = QdrantManager(config=config, collection_name=args.collection)

    if args.delete_document_id:
        manager.delete_documents(args.delete_document_id)
        print(f"Deleted documents: {', '.join(args.delete_document_id)}")

    if not chunks:
        print("No chunks to index.")
        return 0

    first_vector = embedder.embed_query(chunks[0]["text"])
    manager.ensure_collection(vector_size=len(first_vector), recreate=args.recreate_collection)

    total = 0
    for batch in batched(chunks, args.batch_size):
        texts = [chunk["text"] for chunk in batch]
        vectors = [first_vector] + embedder.embed_texts(texts[1:]) if total == 0 else embedder.embed_texts(texts)
        manager.update_documents(batch, vectors)
        total += len(batch)
        print(f"Indexed chunks: {total}/{len(chunks)}")

    print(f"Indexed {total} chunks into collection: {manager.collection_name}")
    return 0


def load_chunks(chunks_dir: str | Path, document_id: str | None = None) -> list[dict[str, Any]]:
    root = Path(chunks_dir)
    chunks: list[dict[str, Any]] = []
    for path in sorted(root.rglob("v*.json")):
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if document_id and payload.get("document_id") != document_id:
            continue
        for chunk in payload.get("chunks", []):
            if is_valid_chunk(chunk):
                chunks.append(chunk)
    return chunks


def is_valid_chunk(chunk: Any) -> bool:
    if not isinstance(chunk, dict):
        return False
    metadata = chunk.get("metadata")
    return bool(chunk.get("text")) and isinstance(metadata, dict) and bool(metadata.get("chunk_id"))


def batched(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


if __name__ == "__main__":
    raise SystemExit(main())
