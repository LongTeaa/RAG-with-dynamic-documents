from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.chunking import DocumentChunk, SemanticChunker
from src.config import get_config
from src.database import QdrantManager
from src.embedding import BGEEmbedder
from src.ingestion import DocumentLoader, LoadedDocument


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incrementally sync raw documents into processed files, chunks, and Qdrant.")
    parser.add_argument("--input-dir", default="data/raw", help="Directory that contains raw documents.")
    parser.add_argument("--processed-dir", default="data/processed", help="Directory for processed JSON files.")
    parser.add_argument("--chunks-dir", default="data/chunks", help="Directory for chunk JSON files.")
    parser.add_argument("--manifest-path", default="data/processed/document_manifest.json", help="Version manifest path.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    parser.add_argument("--document-id", default=None, help="Only sync one document_id.")
    parser.add_argument("--delete-document-id", action="append", default=[], help="Delete all indexed chunks for a document_id.")
    parser.add_argument("--force", action="store_true", help="Rebuild and re-index the current version even if outputs exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without writing files or Qdrant.")
    parser.add_argument("--min-tokens", type=int, default=180, help="Minimum chunk size in approximate tokens.")
    parser.add_argument("--max-tokens", type=int, default=480, help="Maximum chunk size in approximate tokens.")
    parser.add_argument("--overlap-ratio", type=float, default=0.25, help="Chunk overlap ratio.")
    parser.add_argument("--semantic-breaks", action="store_true", default=True, help="Use BGE-M3 sentence embeddings.")
    parser.add_argument("--no-semantic-breaks", action="store_false", dest="semantic_breaks", help="Disable semantic breakpoints.")
    parser.add_argument("--ocr-pdf", action="store_true", help="Run OCR for scanned PDFs with little/no text layer.")
    parser.add_argument("--ocr-language", default="vie+eng", help="Tesseract OCR language codes.")
    parser.add_argument("--ocr-max-pages", type=int, default=None, help="Maximum PDF pages to OCR.")
    parser.add_argument("--tesseract-cmd", default=None, help="Path to tesseract.exe if it is not in PATH.")
    parser.add_argument("--batch-size", type=int, default=16, help="Embedding and Qdrant upsert batch size.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = get_config()
    loader = DocumentLoader(
        raw_dir=args.input_dir,
        manifest_path=args.manifest_path,
        enable_pdf_ocr=args.ocr_pdf,
        ocr_language=args.ocr_language,
        ocr_max_pages=args.ocr_max_pages,
        tesseract_cmd=args.tesseract_cmd,
    )
    documents = loader.load_directory(persist_versions=not args.dry_run)
    if args.document_id:
        documents = [document for document in documents if document.metadata.document_id == args.document_id]

    selected = [document for document in documents if should_sync(document, args.processed_dir, args.chunks_dir, args.force)]

    print(f"Loaded documents: {len(documents)}")
    if loader.skipped_documents:
        print(f"Skipped documents: {len(loader.skipped_documents)}")
        for document in loader.skipped_documents:
            warning = document.metadata.extra.get("extraction_warning") or "No extractable text."
            print(f"- {document.metadata.parent_doc_name}: {warning}")
    print(f"Documents to sync: {len(selected)}")
    for document in selected:
        metadata = document.metadata
        reason = sync_reason(document, args.processed_dir, args.chunks_dir, args.force)
        print(f"- {metadata.document_id} v{metadata.version}: {reason}")

    if args.delete_document_id:
        print(f"Documents to delete from Qdrant: {', '.join(args.delete_document_id)}")

    if args.dry_run:
        print("Dry run completed. No files or Qdrant points were changed.")
        return 0

    manager = QdrantManager(config=config, collection_name=args.collection)
    if args.delete_document_id:
        manager.delete_documents(args.delete_document_id)
        print(f"Deleted indexed documents: {', '.join(args.delete_document_id)}")

    if not selected:
        print("No changed documents detected.")
        return 0

    embedder = BGEEmbedder(model_name=config.embedding_model, batch_size=args.batch_size)
    chunker = SemanticChunker(
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        overlap_ratio=args.overlap_ratio,
        embedder=embedder if args.semantic_breaks else None,
    )

    total_chunks = 0
    indexed_chunks = 0
    collection_ready = False
    for document in selected:
        processed_path = loader.save_processed(document, output_dir=args.processed_dir)
        chunks = chunker.chunk_document(document)
        chunk_dicts = [chunk.to_dict() for chunk in chunks]
        chunks_path = save_chunks(document, chunks, args.chunks_dir)
        total_chunks += len(chunk_dicts)
        print(f"Processed {document.metadata.document_id} v{document.metadata.version}: {len(chunk_dicts)} chunks")
        print(f"  processed: {processed_path}")
        print(f"  chunks: {chunks_path}")

        for batch in batched(chunk_dicts, args.batch_size):
            vectors = embedder.embed_texts([chunk["text"] for chunk in batch])
            if vectors and not collection_ready:
                manager.ensure_collection(vector_size=len(vectors[0]), recreate=False)
                collection_ready = True
            manager.update_documents(batch, vectors)
            indexed_chunks += len(batch)
            print(f"  indexed chunks: {indexed_chunks}")

    print(f"Synced documents: {len(selected)}")
    print(f"Generated chunks: {total_chunks}")
    print(f"Indexed chunks: {indexed_chunks}")
    print(f"Qdrant collection: {manager.collection_name}")
    return 0


def should_sync(document: LoadedDocument, processed_dir: str | Path, chunks_dir: str | Path, force: bool) -> bool:
    if force:
        return True
    return not processed_path(document, processed_dir).exists() or not chunks_path(document, chunks_dir).exists()


def sync_reason(document: LoadedDocument, processed_dir: str | Path, chunks_dir: str | Path, force: bool) -> str:
    if force:
        return "forced rebuild"
    missing: list[str] = []
    if not processed_path(document, processed_dir).exists():
        missing.append("processed file missing")
    if not chunks_path(document, chunks_dir).exists():
        missing.append("chunk file missing")
    return ", ".join(missing) if missing else "unchanged"


def processed_path(document: LoadedDocument, processed_dir: str | Path) -> Path:
    return Path(processed_dir) / document.metadata.document_id / f"v{document.metadata.version}.json"


def chunks_path(document: LoadedDocument, chunks_dir: str | Path) -> Path:
    return Path(chunks_dir) / document.metadata.document_id / f"v{document.metadata.version}.json"


def save_chunks(document: LoadedDocument, chunks: list[DocumentChunk], output_dir: str | Path) -> Path:
    target = chunks_path(document, output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "document_id": document.metadata.document_id,
        "version": document.metadata.version,
        "chunks": [chunk.to_dict() for chunk in chunks],
    }
    with target.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return target


def batched(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


if __name__ == "__main__":
    raise SystemExit(main())
