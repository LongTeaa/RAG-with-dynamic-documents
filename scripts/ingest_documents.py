from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.ingestion import DocumentLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the document ingestion pipeline.")
    parser.add_argument("--input-dir", default="data/raw", help="Directory that contains raw documents.")
    parser.add_argument("--output-dir", default="data/processed", help="Directory for processed JSON files.")
    parser.add_argument(
        "--manifest-path",
        default="data/processed/document_manifest.json",
        help="Path to the document version manifest.",
    )
    parser.add_argument("--ocr-pdf", action="store_true", help="Run OCR for scanned PDFs with little/no text layer.")
    parser.add_argument("--ocr-language", default="vie+eng", help="Tesseract OCR language codes.")
    parser.add_argument("--ocr-max-pages", type=int, default=None, help="Maximum PDF pages to OCR.")
    parser.add_argument("--tesseract-cmd", default=None, help="Path to tesseract.exe if it is not in PATH.")
    parser.add_argument("--dry-run", action="store_true", help="Load documents without writing processed output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    loader = DocumentLoader(
        raw_dir=args.input_dir,
        manifest_path=args.manifest_path,
        enable_pdf_ocr=args.ocr_pdf,
        ocr_language=args.ocr_language,
        ocr_max_pages=args.ocr_max_pages,
        tesseract_cmd=args.tesseract_cmd,
    )
    documents = loader.load_directory(persist_versions=not args.dry_run)

    print(f"Loaded documents: {len(documents)}")
    if loader.skipped_documents:
        print(f"Skipped documents: {len(loader.skipped_documents)}")
        for document in loader.skipped_documents:
            warning = document.metadata.extra.get("extraction_warning") or "No extractable text."
            print(f"- {document.metadata.parent_doc_name}: {warning}")
    for document in documents:
        metadata = document.metadata
        print(
            f"- {metadata.document_id} "
            f"v{metadata.version} "
            f"{metadata.file_type} "
            f"{metadata.parent_doc_name}"
        )
        if not args.dry_run:
            loader.save_processed(document, output_dir=args.output_dir)

    if args.dry_run:
        print("Dry run completed. No files were written.")
    else:
        print(f"Processed files written to: {args.output_dir}")
        print(f"Version manifest written to: {args.manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
