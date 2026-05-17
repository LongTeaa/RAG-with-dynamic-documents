from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from src.ingestion.preprocessor import TextPreprocessor
from src.ingestion.schemas import DocumentMetadata, LoadedDocument
from src.ingestion.versioning import DocumentVersionStore


SUPPORTED_EXTENSIONS = {".docx", ".json", ".pdf", ".txt", ".md"}


class DocumentLoader:
    scanned_pdf_min_chars = 80

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        manifest_path: str | Path = "data/processed/document_manifest.json",
        preprocessor: TextPreprocessor | None = None,
        enable_pdf_ocr: bool = False,
        ocr_language: str = "vie+eng",
        ocr_dpi: int = 200,
        ocr_max_pages: int | None = None,
        tesseract_cmd: str | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.preprocessor = preprocessor or TextPreprocessor()
        self.version_store = DocumentVersionStore(manifest_path)
        self.skipped_documents: list[LoadedDocument] = []
        self.enable_pdf_ocr = enable_pdf_ocr
        self.ocr_language = ocr_language
        self.ocr_dpi = ocr_dpi
        self.ocr_max_pages = ocr_max_pages
        self.tesseract_cmd = tesseract_cmd or os.getenv("TESSERACT_CMD", "").strip() or None

    def load_directory(self, directory: str | Path | None = None, persist_versions: bool = True) -> list[LoadedDocument]:
        target_dir = Path(directory) if directory is not None else self.raw_dir
        documents: list[LoadedDocument] = []
        self.skipped_documents = []
        for path in self.iter_supported_files(target_dir):
            loaded = self.load_file(path, persist_versions=persist_versions)
            if loaded.text:
                documents.append(loaded)
            else:
                # Tài liệu không có text vẫn được giữ metadata để UI/log báo lý do, ví dụ PDF scan chưa OCR được.
                self.skipped_documents.append(loaded)
        return documents

    def load_file(self, path: str | Path, persist_versions: bool = True) -> LoadedDocument:
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document type: {suffix}")

        raw_text, source_metadata = self._extract(file_path)
        cleaned_text = self.preprocessor.clean(raw_text)
        # content_hash là chìa khóa của delta update: hash đổi thì document được xem là version mới.
        content_hash = self._hash_text(cleaned_text)
        # document_id phải ổn định giữa các lần update; nếu metadata không cung cấp thì fallback theo đường dẫn file.
        document_id = self._resolve_document_id(file_path, source_metadata)

        version = self.version_store.resolve_version(
            document_id=document_id,
            content_hash=content_hash,
            source_path=file_path,
            parent_doc_name=file_path.name,
            persist=persist_versions,
        )

        metadata = DocumentMetadata(
            document_id=document_id,
            parent_doc_name=file_path.name,
            content_hash=content_hash,
            file_type=suffix.lstrip("."),
            source_path=str(file_path),
            title=self._optional_str(source_metadata.get("title")),
            date=self._optional_str(source_metadata.get("publish_date") or source_metadata.get("date")),
            version=version.version,
            source=self._optional_str(source_metadata.get("source")) or "system",
            category=self._optional_str(source_metadata.get("category")),
            url=self._optional_str(source_metadata.get("url")),
            is_latest=True,
            update_timestamp=version.updated_at,
            extra=self._extra_metadata(source_metadata),
        )
        return LoadedDocument(text=cleaned_text, metadata=metadata)

    def iter_supported_files(self, directory: str | Path) -> Iterable[Path]:
        root = Path(directory)
        if not root.exists():
            return []
        return (
            path
            for path in sorted(root.rglob("*"))
            # Khi file gốc có sidecar JSON chứa content/text, ưu tiên JSON để tránh ingest trùng cùng một bài.
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not self._is_duplicate_payload(path)
        )

    def save_processed(self, document: LoadedDocument, output_dir: str | Path = "data/processed") -> Path:
        target_dir = Path(output_dir) / document.metadata.document_id
        target_dir.mkdir(parents=True, exist_ok=True)
        output_path = target_dir / f"v{document.metadata.version}.json"
        payload = {
            "text": document.text,
            "metadata": document.metadata.to_dict(),
        }
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
        return output_path

    def _extract(self, path: Path) -> tuple[str, dict[str, Any]]:
        suffix = path.suffix.lower()
        # Mỗi định dạng có extractor riêng để giữ metadata đặc thù như URL, bảng DOCX hoặc trạng thái OCR PDF.
        if suffix == ".json":
            return self._extract_json(path)
        if suffix == ".docx":
            return self._extract_docx(path)
        if suffix == ".pdf":
            return self._extract_pdf(path)
        return self._extract_text(path)

    def _extract_json(self, path: Path) -> tuple[str, dict[str, Any]]:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if isinstance(payload, dict):
            text = str(payload.get("content") or payload.get("text") or "")
            return text, payload
        if isinstance(payload, list):
            text_parts = [str(item.get("content") or item.get("text") or "") for item in payload if isinstance(item, dict)]
            return "\n\n".join(text_parts), {"items": len(payload)}
        raise ValueError(f"Unsupported JSON payload in {path}")

    def _extract_docx(self, path: Path) -> tuple[str, dict[str, Any]]:
        try:
            from docx import Document as DocxDocument
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as exc:
            raise ImportError("Install python-docx to load DOCX documents.") from exc

        document = DocxDocument(path)
        blocks: list[str] = []
        table_count = 0
        paragraph_count = 0
        for block in self._iter_docx_blocks(document):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if text:
                    blocks.append(text)
                    paragraph_count += 1
            elif isinstance(block, Table):
                # Bảng được chuyển sang Markdown để LLM/RAG giữ được quan hệ hàng-cột thay vì text rời rạc.
                markdown_table = self._docx_table_to_markdown(block)
                if markdown_table:
                    blocks.append(markdown_table)
                    table_count += 1

        core = document.core_properties
        metadata = {
            "title": core.title,
            "author": core.author,
            "created": core.created.isoformat() if core.created else None,
            "modified": core.modified.isoformat() if core.modified else None,
            "extraction_method": "python-docx",
            "paragraph_count": paragraph_count,
            "table_count": table_count,
            "has_tables": table_count > 0,
        }
        return "\n\n".join(blocks), metadata

    def _extract_pdf(self, path: Path) -> tuple[str, dict[str, Any]]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Install pypdf to load PDF documents.") from exc

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        metadata = dict(reader.metadata or {})
        text = "\n\n".join(page.strip() for page in pages if page.strip())
        # PDF scan thường không có text layer; nếu pypdf trích quá ít text thì chuyển sang nhánh OCR tùy chọn.
        needs_ocr = len(text.strip()) < self.scanned_pdf_min_chars
        metadata.update(
            {
                "extraction_method": "pypdf",
                "page_count": len(reader.pages),
                "extracted_text_chars": len(text),
                "needs_ocr": needs_ocr,
                "ocr_used": False,
                "extraction_status": "needs_ocr" if needs_ocr else "ok",
            }
        )
        if needs_ocr and self.enable_pdf_ocr:
            # OCR chỉ chạy khi được bật bằng CLI/config vì bước này chậm và phụ thuộc Tesseract trên máy local.
            ocr_text, ocr_metadata = self._extract_pdf_with_ocr(path)
            metadata.update(ocr_metadata)
            if ocr_text.strip():
                return ocr_text, metadata

        if needs_ocr:
            metadata["extraction_warning"] = (
                "PDF appears to have little or no text layer. OCR is required for scanned/image-based PDFs."
            )
        return text, metadata

    def _extract_pdf_with_ocr(self, path: Path) -> tuple[str, dict[str, Any]]:
        metadata: dict[str, Any] = {
            "ocr_enabled": True,
            "ocr_language": self.ocr_language,
            "ocr_dpi": self.ocr_dpi,
        }
        try:
            import pypdfium2 as pdfium
            import pytesseract
        except ImportError as exc:
            # Thiếu dependency OCR không làm sập ingestion; metadata sẽ ghi warning để user biết cần cài thêm.
            metadata.update(
                {
                    "ocr_used": False,
                    "extraction_status": "ocr_dependency_missing",
                    "extraction_warning": (
                        "OCR requested but pytesseract and pypdfium2 are not installed. "
                        "Install Python packages and the Tesseract OCR binary."
                    ),
                }
            )
            metadata["ocr_error"] = str(exc)
            return "", metadata

        if self.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

        try:
            document = pdfium.PdfDocument(str(path))
            page_count = len(document)
            limit = page_count if self.ocr_max_pages is None else min(page_count, self.ocr_max_pages)
            scale = self.ocr_dpi / 72
            page_texts: list[str] = []
            for page_index in range(limit):
                page = document[page_index]
                # Render từng trang PDF thành ảnh rồi đưa qua Tesseract; hỗ trợ PDF scan/chụp ảnh.
                image = page.render(scale=scale).to_pil()
                text = pytesseract.image_to_string(image, lang=self.ocr_language)
                if text.strip():
                    page_texts.append(f"[Page {page_index + 1}]\n{text.strip()}")

            ocr_text = "\n\n".join(page_texts)
            metadata.update(
                {
                    "extraction_method": "pypdfium2+pytesseract",
                    "ocr_used": bool(ocr_text.strip()),
                    "ocr_page_count": limit,
                    "extracted_text_chars": len(ocr_text),
                    "needs_ocr": not bool(ocr_text.strip()),
                    "extraction_status": "ok" if ocr_text.strip() else "ocr_no_text",
                }
            )
            if not ocr_text.strip():
                metadata["extraction_warning"] = "OCR completed but no text was extracted from the PDF."
            return ocr_text, metadata
        except Exception as exc:
            metadata.update(
                {
                    "ocr_used": False,
                    "extraction_status": "ocr_failed",
                    "extraction_warning": "OCR failed while processing scanned/image-based PDF.",
                    "ocr_error": str(exc),
                }
            )
            return "", metadata

    def _iter_docx_blocks(self, document: Any) -> Iterator[Any]:
        try:
            from docx.document import Document as DocumentObject
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as exc:
            raise ImportError("Install python-docx to load DOCX documents.") from exc

        parent = document.element.body if isinstance(document, DocumentObject) else document._element
        # Lặp theo thứ tự block trong DOCX để paragraph và table xuất hiện đúng ngữ cảnh gốc.
        for child in parent.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, document)
            elif isinstance(child, CT_Tbl):
                yield Table(child, document)

    def _docx_table_to_markdown(self, table: Any) -> str:
        # Markdown table là định dạng text gọn, dễ chunk và dễ đưa vào prompt LLM.
        rows = [
            [self._clean_table_cell(cell.text) for cell in row.cells]
            for row in table.rows
        ]
        rows = [row for row in rows if any(cell for cell in row)]
        if not rows:
            return ""

        width = max(len(row) for row in rows)
        normalized = [row + [""] * (width - len(row)) for row in rows]
        header = normalized[0]
        separator = ["---"] * width
        body = normalized[1:]
        markdown_rows = [self._markdown_row(header), self._markdown_row(separator)]
        markdown_rows.extend(self._markdown_row(row) for row in body)
        return "\n".join(markdown_rows)

    def _markdown_row(self, cells: list[str]) -> str:
        return "| " + " | ".join(self._escape_markdown_cell(cell) for cell in cells) + " |"

    def _clean_table_cell(self, text: str) -> str:
        return " ".join(text.split())

    def _escape_markdown_cell(self, text: str) -> str:
        return text.replace("|", "\\|")

    def _extract_text(self, path: Path) -> tuple[str, dict[str, Any]]:
        with path.open("r", encoding="utf-8") as file:
            return file.read(), {}

    def _is_duplicate_payload(self, path: Path) -> bool:
        if path.suffix.lower() == ".json":
            return False

        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.exists():
            return False

        try:
            with sidecar_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, json.JSONDecodeError):
            return False

        # Nếu đã có JSON sidecar chứa text/content cho cùng file, bỏ qua file gốc để tránh nhân đôi dữ liệu.
        return isinstance(payload, dict) and bool(payload.get("content") or payload.get("text"))

    def _resolve_document_id(self, path: Path, metadata: dict[str, Any]) -> str:
        metadata_id = self._optional_str(metadata.get("document_id"))
        if metadata_id:
            return metadata_id
        relative = path.resolve().as_posix()
        return hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]

    def _hash_text(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _optional_str(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _extra_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        reserved = {
            "document_id",
            "title",
            "content",
            "text",
            "publish_date",
            "date",
            "source",
            "category",
            "url",
            "content_hash",
        }
        extra = {key: value for key, value in metadata.items() if key not in reserved and value is not None}
        extra["ingested_at"] = datetime.now(timezone.utc).isoformat()
        return extra
