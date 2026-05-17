from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.chunking import DocumentChunk, SemanticChunker
from src.config import get_config
from src.embedding import BGEEmbedder
from src.ingestion import DocumentMetadata, LoadedDocument


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build semantic chunks from processed documents.")
    parser.add_argument("--input-dir", default="data/processed", help="Directory that contains processed JSON files.")
    parser.add_argument("--output-dir", default="data/chunks", help="Directory for chunk JSON files.")
    parser.add_argument("--min-tokens", type=int, default=180, help="Minimum chunk size in approximate tokens.")
    parser.add_argument("--max-tokens", type=int, default=480, help="Maximum chunk size in approximate tokens.")
    parser.add_argument("--overlap-ratio", type=float, default=0.25, help="Chunk overlap ratio.")
    parser.add_argument(
        "--semantic-breaks",
        action="store_true",
        help="Use BGE-M3 sentence embeddings to find semantic breakpoints.",
    )
    parser.add_argument("--embed", action="store_true", help="Write dense embeddings for each chunk.")
    parser.add_argument("--batch-size", type=int, default=16, help="Embedding batch size.")
    parser.add_argument("--dry-run", action="store_true", help="Build chunks without writing output files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = get_config()
    embedder = None
    if args.semantic_breaks or args.embed:
        # Dùng cùng một BGE embedder cho semantic breakpoint và embedding chunk.
        embedder = BGEEmbedder(model_name=config.embedding_model, batch_size=args.batch_size)

    chunker = SemanticChunker(
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        overlap_ratio=args.overlap_ratio,
        embedder=embedder if args.semantic_breaks else None,
    )

    documents = load_processed_documents(args.input_dir)
    total_chunks = 0
    for document in documents:
        chunks = chunker.chunk_document(document)
        if args.embed:
            # Khi bật --embed, mỗi chunk sẽ được ghi kèm dense vector để phục vụ Phase 4.
            chunks = attach_embeddings(chunks, embedder)
        total_chunks += len(chunks)
        print(f"- {document.metadata.document_id} v{document.metadata.version}: {len(chunks)} chunks")
        if not args.dry_run:
            save_chunks(document, chunks, args.output_dir)

    print(f"Processed documents: {len(documents)}")
    print(f"Generated chunks: {total_chunks}")
    if args.dry_run:
        print("Dry run completed. No files were written.")
    else:
        print(f"Chunk files written to: {args.output_dir}")

    return 0


def load_processed_documents(input_dir: str | Path) -> list[LoadedDocument]:
    root = Path(input_dir)
    documents: list[LoadedDocument] = []
    for path in sorted(root.rglob("v*.json")):
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        text = str(payload.get("text") or "")
        metadata_payload = payload.get("metadata") or {}
        if not text or not isinstance(metadata_payload, dict):
            continue
        documents.append(LoadedDocument(text=text, metadata=metadata_from_dict(metadata_payload)))
    return documents


def metadata_from_dict(payload: dict[str, Any]) -> DocumentMetadata:
    fields = {
        "document_id",
        "parent_doc_name",
        "content_hash",
        "file_type",
        "source_path",
        "title",
        "date",
        "version",
        "source",
        "category",
        "url",
        "is_latest",
        "update_timestamp",
    }
    extra = {key: value for key, value in payload.items() if key not in fields}
    return DocumentMetadata(
        document_id=str(payload["document_id"]),
        parent_doc_name=str(payload["parent_doc_name"]),
        content_hash=str(payload["content_hash"]),
        file_type=str(payload["file_type"]),
        source_path=str(payload["source_path"]),
        title=optional_str(payload.get("title")),
        date=optional_str(payload.get("date")),
        version=int(payload.get("version", 1)),
        source=str(payload.get("source") or "system"),
        category=optional_str(payload.get("category")),
        url=optional_str(payload.get("url")),
        is_latest=bool(payload.get("is_latest", True)),
        update_timestamp=optional_str(payload.get("update_timestamp")),
        extra=extra,
    )


def attach_embeddings(chunks: list[DocumentChunk], embedder: BGEEmbedder | None) -> list[dict[str, Any]]:
    if embedder is None:
        raise ValueError("embedder is required when --embed is enabled.")
    # Embedding được tạo trên text của từng chunk, không phải toàn bộ document.
    vectors = embedder.embed_texts([chunk.text for chunk in chunks])
    return [
        {
            **chunk.to_dict(),
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors)
    ]


def save_chunks(document: LoadedDocument, chunks: list[DocumentChunk] | list[dict[str, Any]], output_dir: str | Path) -> Path:
    target_dir = Path(output_dir) / document.metadata.document_id
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"v{document.metadata.version}.json"
    payload = {
        "document_id": document.metadata.document_id,
        "version": document.metadata.version,
        "chunks": [chunk.to_dict() if isinstance(chunk, DocumentChunk) else chunk for chunk in chunks],
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return output_path


def optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


if __name__ == "__main__":
    raise SystemExit(main())
