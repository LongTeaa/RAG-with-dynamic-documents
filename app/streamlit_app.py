from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.chunking import SemanticChunker
from src.config import get_config
from src.database import QdrantManager
from src.embedding import BGEEmbedder
from src.generation import GeminiRAGGenerator
from src.ingestion import DocumentLoader, DocumentMetadata, LoadedDocument
from src.ingestion.preprocessor import TextPreprocessor
from src.ingestion.versioning import DocumentVersionStore
from src.retrieval import HybridRetriever
from src.retrieval.schemas import RetrievalResult


DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
UPLOAD_DIR = DATA_DIR / "user_uploads"
PROCESSED_DIR = DATA_DIR / "processed"
CHUNKS_DIR = DATA_DIR / "chunks"
MANIFEST_PATH = PROCESSED_DIR / "document_manifest.json"


def main() -> None:
    st.set_page_config(
        page_title="Dynamic RAG Demo",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Dynamic RAG Demo")

    config = get_config()
    ensure_dirs()

    with st.sidebar:
        st.header("Index")
        health = qdrant_health(config.qdrant_url, config.qdrant_api_key, config.qdrant_timeout_seconds)
        if health["ok"]:
            st.success(f"Qdrant online: {config.qdrant_collection}")
            st.caption(f"{health.get('points', 0)} indexed chunks")
        else:
            st.error("Qdrant offline")
            st.caption(str(health.get("error", "")))

        st.divider()
        user_id = st.text_input("User ID", value="demo_user")
        category = st.text_input("Category", value="demo")
        retrieval_mode = st.radio(
            "Retrieval mode",
            options=["Fast", "Quality"],
            index=0,
            horizontal=True,
        )
        source_scope = st.radio(
            "Scope",
            options=["All", "System", "User"],
            index=0,
            horizontal=True,
        )
        top_k = st.slider("Context chunks", 3, 12, 3)
        candidate_k = st.slider("Candidates", 10, 60, 10, step=5)
        answer_style_label = st.radio(
            "Answer depth",
            options=["Balanced", "Detailed", "Concise"],
            index=0,
            horizontal=True,
        )
        max_output_tokens = st.slider("Max answer tokens", 512, 4096, 2048, step=256)
        st.divider()
        dry_run = st.toggle("Preview retrieval only", value=False)

    tab_chat, tab_add, tab_update, tab_delete = st.tabs(["Chat", "Add New Document", "Update", "Delete"])

    with tab_chat:
        render_chat(
            source_scope=source_scope,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            candidate_k=candidate_k,
            answer_style=answer_style_label.lower(),
            max_output_tokens=max_output_tokens,
            dry_run=dry_run,
        )

    with tab_add:
        render_upload(user_id=user_id, category=category)

    with tab_update:
        render_update_documents()

    with tab_delete:
        render_delete_documents()


def render_chat(
    source_scope: str,
    retrieval_mode: str,
    top_k: int,
    candidate_k: int,
    answer_style: str,
    max_output_tokens: int,
    dry_run: bool,
) -> None:
    st.subheader("Ask indexed documents")
    query = st.chat_input("Ask a question from indexed documents")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                with st.expander("Citations"):
                    st.markdown(message["citations"])

    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    filters = source_filters(source_scope)
    use_rerank = retrieval_mode == "Quality"

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context..."):
            retriever = get_retriever()
            results = retriever.retrieve(
                query=query,
                top_k=top_k,
                candidate_k=candidate_k,
                filters=filters,
                use_hybrid=True,
                use_rerank=use_rerank,
            )

        if dry_run:
            answer = retrieval_preview(results)
            citations = citation_markdown(results)
        else:
            with st.spinner("Generating grounded answer..."):
                generator = GeminiRAGGenerator(max_output_tokens=max_output_tokens)
                rag_answer = generator.generate(
                    query=query,
                    results=results,
                    answer_style=answer_style,
                )
            answer = rag_answer.answer
            citations = citation_markdown(results)

        st.markdown(answer)
        with st.expander("Citations"):
            st.markdown(citations or "No citations.")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "citations": citations,
        }
    )


def render_update_documents() -> None:
    st.subheader("Update documents")

    stats = load_document_rows()
    if not stats:
        st.info("No processed documents yet.")
        return

    left, right = st.columns([3, 1])
    with right:
        if st.button("Refresh", key="refresh_update", use_container_width=True):
            st.rerun()

    with left:
        st.dataframe(
            stats,
            use_container_width=True,
            hide_index=True,
            column_config={
                "document_id": st.column_config.TextColumn("Document ID", width="medium"),
                "title": st.column_config.TextColumn("Title", width="large"),
                "version": st.column_config.NumberColumn("Version", width="small"),
                "chunks": st.column_config.NumberColumn("Chunks", width="small"),
                "source": st.column_config.TextColumn("Source", width="small"),
                "is_latest": st.column_config.CheckboxColumn("Latest", width="small"),
            },
        )

    st.divider()
    document_ids = [row["document_id"] for row in stats]
    selected_id = st.selectbox("Chọn document_id cần update", options=document_ids)
    action_col, preview_col = st.columns([1, 2])
    with action_col:
        if st.button("Force re-sync", use_container_width=True):
            try:
                sync_existing_document(selected_id)
                clear_cached_resources()
                st.success(f"Re-synced {selected_id}")
            except Exception as exc:
                st.error(str(exc))
        replacement_file = st.file_uploader(
            "Choose a replacement file for the selected document",
            type=["pdf", "docx", "txt", "md", "json"],
            key=f"replacement_{selected_id}",
        )
        if replacement_file is not None:
            st.caption(f"Selected replacement file: {replacement_file.name}")
        replacement_ocr = st.toggle("OCR for new version", value=should_enable_ocr(load_latest_processed_metadata(selected_id)))
        st.caption(
            "Selecting a file here does not upload it yet. Tick confirm, then click the update button below."
        )
        st.info("Khu vực này cập nhật document_id đang chọn. Nếu muốn thêm tài liệu mới, dùng tab Thêm mới.")
        replacement_confirm = st.checkbox(
            f"Confirm replacing selected document: {selected_id}",
            key=f"confirm_update_{selected_id}",
        )
        if st.button(
            "Update selected document",
            disabled=replacement_file is None,
            use_container_width=True,
        ):
            try:
                if not replacement_confirm:
                    st.warning("Please tick the confirmation checkbox before updating this document.")
                    return
                new_version = update_document_from_file(selected_id, replacement_file, replacement_ocr)
                clear_cached_resources()
                st.success(f"Saved {selected_id} as version {new_version}")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    with preview_col:
        preview = load_document_preview(selected_id)
        edit_key = f"editing_{selected_id}"
        if edit_key not in st.session_state:
            st.session_state[edit_key] = False
        header_col, button_col = st.columns([3, 1])
        with header_col:
            st.markdown("Extracted text")
        with button_col:
            if st.button(
                "Cancel edit" if st.session_state[edit_key] else "Update text",
                key=f"toggle_edit_{selected_id}",
                use_container_width=True,
            ):
                st.session_state[edit_key] = not st.session_state[edit_key]
                st.rerun()

        edited_text = st.text_area(
            "Extracted text content",
            value=preview,
            height=420,
            key=f"editor_{selected_id}",
            disabled=not st.session_state[edit_key],
            label_visibility="collapsed",
        )
        if st.session_state[edit_key]:
            if st.button("Save edited text as new version", type="primary", use_container_width=True):
                try:
                    new_version = update_document_from_text(selected_id, edited_text)
                    clear_cached_resources()
                    st.session_state[edit_key] = False
                    st.success(f"Saved edited content as version {new_version}")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


def render_delete_documents() -> None:
    st.subheader("Delete document")

    stats = load_document_rows()
    if not stats:
        st.info("No processed documents yet.")
        return

    left, right = st.columns([3, 1])
    with right:
        if st.button("Refresh", key="refresh_delete", use_container_width=True):
            st.rerun()

    with left:
        st.dataframe(
            stats,
            use_container_width=True,
            hide_index=True,
            column_config={
                "document_id": st.column_config.TextColumn("Document ID", width="medium"),
                "title": st.column_config.TextColumn("Title", width="large"),
                "version": st.column_config.NumberColumn("Version", width="small"),
                "chunks": st.column_config.NumberColumn("Chunks", width="small"),
                "source": st.column_config.TextColumn("Source", width="small"),
                "is_latest": st.column_config.CheckboxColumn("Latest", width="small"),
            },
        )

    st.divider()
    document_ids = [row["document_id"] for row in stats]
    selected_id = st.selectbox("Chọn document_id cần xóa", options=document_ids, key="delete_document_id")

    preview = load_document_preview(selected_id)
    st.text_area(
        "Extracted text preview",
        value=preview[:4_000],
        height=220,
        disabled=True,
    )

    st.warning("Hard delete sẽ xóa source file, processed files, chunks, manifest entry và Qdrant points.")
    confirm_text = st.text_input(
        "Nhập đúng document_id để xác nhận xóa",
        key=f"confirm_delete_{selected_id}",
        placeholder=selected_id,
    )
    if st.button(
        "Delete document",
        type="secondary",
        disabled=confirm_text != selected_id,
        use_container_width=True,
    ):
        try:
            deleted = hard_delete_document(selected_id)
            clear_cached_resources()
            st.success(f"Deleted {selected_id}: {', '.join(deleted)}")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))


def render_upload(user_id: str, category: str) -> None:
    st.subheader("Thêm mới tài liệu")
    st.caption("Chọn file từ máy, sau đó bấm Upload để đưa file vào pipeline ingestion/chunking/embedding/indexing.")
    files = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx", "txt", "md", "json"],
        accept_multiple_files=True,
        key="new_document_uploads",
    )
    files = files or []

    if files:
        st.success(f"{len(files)} file(s) ready to upload.")
        st.dataframe(
            [
                {
                    "file_name": file.name,
                    "size_mb": round(len(file.getbuffer()) / (1024 * 1024), 2),
                }
                for file in files
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Choose one or more files, then click Upload selected files.")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        min_tokens = st.number_input("Min tokens", min_value=50, max_value=400, value=180, step=10)
    with col_b:
        max_tokens = st.number_input("Max tokens", min_value=120, max_value=900, value=480, step=20)
    with col_c:
        batch_size = st.number_input("Batch size", min_value=1, max_value=64, value=16, step=1)

    ocr_pdf = st.toggle("OCR scanned PDFs", value=False)

    if st.button("Upload", type="primary", disabled=len(files) == 0, use_container_width=True):
        try:
            with st.status("Uploading and indexing documents...", expanded=True) as status:
                uploaded_paths = save_uploads(files, user_id=user_id)
                st.write(f"Saved {len(uploaded_paths)} file(s).")
                documents = load_uploaded_documents(
                    uploaded_paths,
                    user_id=user_id,
                    category=category,
                    ocr_pdf=ocr_pdf,
                )
                st.write(f"Loaded {len(documents)} document(s).")
                result = sync_documents(
                    documents=documents,
                    min_tokens=int(min_tokens),
                    max_tokens=int(max_tokens),
                    batch_size=int(batch_size),
                )
                status.update(label="Upload completed", state="complete")

            clear_cached_resources()
            st.success(
                f"Uploaded {result['documents']} document(s), generated {result['chunks']} chunk(s), "
                f"indexed {result['indexed']} chunk(s)."
            )
            st.rerun()
        except Exception as exc:
            st.error(str(exc))


def ensure_dirs() -> None:
    for path in [UPLOAD_DIR, PROCESSED_DIR, CHUNKS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def source_filters(source_scope: str) -> dict[str, Any]:
    if source_scope == "System":
        return {"source": "system"}
    if source_scope == "User":
        return {"source": "user"}
    return {}


def save_uploads(files: list[Any], user_id: str) -> list[Path]:
    user_dir = UPLOAD_DIR / safe_name(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for uploaded in files:
        path = unique_upload_path(user_dir, safe_name(uploaded.name))
        path.write_bytes(uploaded.getbuffer())
        paths.append(path)
    return paths


def load_uploaded_documents(
    paths: list[Path],
    user_id: str,
    category: str,
    ocr_pdf: bool,
) -> list[LoadedDocument]:
    loader = DocumentLoader(
        raw_dir=UPLOAD_DIR,
        manifest_path=MANIFEST_PATH,
        enable_pdf_ocr=ocr_pdf,
    )
    documents: list[LoadedDocument] = []
    for path in paths:
        document = loader.load_file(path, persist_versions=False)
        if not document.text.strip():
            warning = document.metadata.extra.get("extraction_warning") or "No extractable text."
            error = document.metadata.extra.get("ocr_error")
            suffix = f" OCR error: {error}" if error else ""
            raise ValueError(f"Could not extract text from {path.name}. {warning}{suffix}")
        document_id = new_upload_document_id(path, document.metadata.content_hash)
        version_store = DocumentVersionStore(MANIFEST_PATH)
        record = version_store.resolve_version(
            document_id=document_id,
            content_hash=document.metadata.content_hash,
            source_path=path,
            parent_doc_name=path.name,
            persist=True,
        )
        metadata = DocumentMetadata(
            document_id=document_id,
            parent_doc_name=path.name,
            content_hash=document.metadata.content_hash,
            file_type=document.metadata.file_type,
            source_path=str(path),
            title=document.metadata.title,
            date=document.metadata.date,
            version=record.version,
            source="user",
            category=category or document.metadata.category,
            url=document.metadata.url,
            is_latest=True,
            update_timestamp=record.updated_at,
            extra={
                **document.metadata.extra,
                "user_id": user_id,
                "upload_mode": "new_document",
                "original_loader_document_id": document.metadata.document_id,
            },
        )
        documents.append(replace(document, metadata=metadata))
    return documents


def sync_existing_document(document_id: str) -> None:
    current_metadata = load_latest_processed_metadata(document_id)
    documents = load_source_document_for_resync(document_id, current_metadata)
    if current_metadata:
        documents = [
            replace(
                document,
                metadata=replace(
                    document.metadata,
                    source=current_metadata.get("source") or document.metadata.source,
                    category=current_metadata.get("category") or document.metadata.category,
                    extra={
                        **document.metadata.extra,
                        **{
                            key: value
                            for key, value in current_metadata.items()
                            if key not in document.metadata.to_dict()
                        },
                    },
                ),
            )
            for document in documents
        ]
    sync_documents(documents=documents, force=True)


def load_source_document_for_resync(document_id: str, metadata: dict[str, Any]) -> list[LoadedDocument]:
    source_path = resolve_source_path(metadata.get("source_path"))
    if source_path and source_path.exists():
        loader = DocumentLoader(
            raw_dir=source_path.parent,
            manifest_path=MANIFEST_PATH,
            enable_pdf_ocr=should_enable_ocr(metadata),
            ocr_language=str(metadata.get("ocr_language") or "vie+eng"),
            ocr_dpi=int(metadata.get("ocr_dpi") or 200),
        )
        document = loader.load_file(source_path, persist_versions=False)
        if document.text and document.metadata.document_id == document_id:
            return [document]
        if document.metadata.document_id != document_id:
            raise ValueError(
                f"Source file was found but resolved to document_id={document.metadata.document_id}, "
                f"not {document_id}."
            )
        processed_document = load_processed_document_for_resync(document_id)
        if processed_document:
            return [processed_document]
        ocr_error = document.metadata.extra.get("ocr_error")
        error_suffix = f" OCR error: {ocr_error}" if ocr_error else ""
        raise ValueError(
            f"Source file was found but no text could be extracted. "
            f"Enable OCR or check the file: {source_path}.{error_suffix}"
        )

    for root in [RAW_DIR, UPLOAD_DIR]:
        loader = DocumentLoader(
            raw_dir=root,
            manifest_path=MANIFEST_PATH,
            enable_pdf_ocr=should_enable_ocr(metadata),
            ocr_language=str(metadata.get("ocr_language") or "vie+eng"),
            ocr_dpi=int(metadata.get("ocr_dpi") or 200),
        )
        documents = [
            document
            for document in loader.load_directory(persist_versions=False)
            if document.metadata.document_id == document_id
        ]
        if documents:
            return documents

    source_hint = metadata.get("source_path") or "unknown source_path"
    raise ValueError(f"Original source file for {document_id} was not found: {source_hint}")


def update_document_from_file(document_id: str, uploaded_file: Any, enable_ocr: bool) -> int:
    current_metadata = load_latest_processed_metadata(document_id)
    if not current_metadata:
        raise ValueError(f"Document not found: {document_id}")

    user_id = str(current_metadata.get("user_id") or "demo_user")
    target_dir = UPLOAD_DIR / safe_name(user_id) / "versions" / safe_name(document_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = unique_upload_path(target_dir, safe_name(uploaded_file.name))
    target_path.write_bytes(uploaded_file.getbuffer())

    loader = DocumentLoader(
        raw_dir=target_path.parent,
        manifest_path=MANIFEST_PATH,
        enable_pdf_ocr=enable_ocr,
        ocr_language=str(current_metadata.get("ocr_language") or "vie+eng"),
        ocr_dpi=int(current_metadata.get("ocr_dpi") or 200),
    )
    loaded = loader.load_file(target_path, persist_versions=False)
    if not loaded.text.strip():
        warning = loaded.metadata.extra.get("extraction_warning") or "No extractable text."
        error = loaded.metadata.extra.get("ocr_error")
        suffix = f" OCR error: {error}" if error else ""
        raise ValueError(f"Could not extract text from uploaded version. {warning}{suffix}")

    document = build_versioned_document(
        document_id=document_id,
        text=loaded.text,
        current_metadata=current_metadata,
        source_path=target_path,
        parent_doc_name=target_path.name,
        metadata_updates={
            "file_type": loaded.metadata.file_type,
            "title": loaded.metadata.title,
            "date": loaded.metadata.date,
            "url": loaded.metadata.url,
            "extra": {
                **loaded.metadata.extra,
                "update_method": "file_upload",
                "previous_version": current_metadata.get("version"),
            },
        },
    )
    sync_documents([document], force=True)
    return document.metadata.version


def update_document_from_text(document_id: str, edited_text: str) -> int:
    current_metadata = load_latest_processed_metadata(document_id)
    if not current_metadata:
        raise ValueError(f"Document not found: {document_id}")

    document = build_versioned_document(
        document_id=document_id,
        text=edited_text,
        current_metadata=current_metadata,
        source_path=current_metadata.get("source_path") or f"processed:{document_id}",
        parent_doc_name=current_metadata.get("parent_doc_name") or document_id,
        metadata_updates={
            "extra": {
                "update_method": "processed_text_edit",
                "previous_version": current_metadata.get("version"),
                "edited_at": now_utc(),
            },
        },
    )
    sync_documents([document], force=True)
    return document.metadata.version


def build_versioned_document(
    document_id: str,
    text: str,
    current_metadata: dict[str, Any],
    source_path: str | Path,
    parent_doc_name: str,
    metadata_updates: dict[str, Any] | None = None,
) -> LoadedDocument:
    cleaned_text = TextPreprocessor().clean(text)
    if not cleaned_text:
        raise ValueError("Updated document text is empty.")

    content_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()
    latest_hash = str(current_metadata.get("content_hash") or "")
    if content_hash == latest_hash:
        raise ValueError("No content changes detected; version was not updated.")

    version_store = DocumentVersionStore(MANIFEST_PATH)
    record = version_store.resolve_version(
        document_id=document_id,
        content_hash=content_hash,
        source_path=source_path,
        parent_doc_name=parent_doc_name,
        persist=True,
    )
    updates = metadata_updates or {}
    extra_update = dict(updates.get("extra") or {})
    reserved = {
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
    base_extra = {key: value for key, value in current_metadata.items() if key not in reserved}
    metadata = DocumentMetadata(
        document_id=document_id,
        parent_doc_name=parent_doc_name,
        content_hash=content_hash,
        file_type=str(updates.get("file_type") or current_metadata.get("file_type") or "txt"),
        source_path=str(source_path),
        title=optional_text(updates.get("title", current_metadata.get("title"))),
        date=optional_text(updates.get("date", current_metadata.get("date"))),
        version=record.version,
        source=str(current_metadata.get("source") or "system"),
        category=optional_text(current_metadata.get("category")),
        url=optional_text(updates.get("url", current_metadata.get("url"))),
        is_latest=True,
        update_timestamp=record.updated_at,
        extra={**base_extra, **extra_update},
    )
    return LoadedDocument(text=cleaned_text, metadata=metadata)


def hard_delete_document(document_id: str) -> list[str]:
    manifest = load_manifest()
    records = manifest.get(document_id, [])
    if not records:
        raise ValueError(f"Document not found: {document_id}")

    deleted: list[str] = []
    QdrantManager(get_config()).delete_document(document_id)
    deleted.append("qdrant")

    for record in records:
        source_path = resolve_source_path(record.get("source_path"))
        if source_path and source_path.exists():
            if safe_remove_file(source_path):
                deleted.append(str(source_path.relative_to(PROJECT_ROOT)))

    if safe_remove_dir(PROCESSED_DIR / document_id):
        deleted.append(str((PROCESSED_DIR / document_id).relative_to(PROJECT_ROOT)))
    if safe_remove_dir(CHUNKS_DIR / document_id):
        deleted.append(str((CHUNKS_DIR / document_id).relative_to(PROJECT_ROOT)))

    manifest.pop(document_id, None)
    save_manifest(manifest)
    return deleted


def load_processed_document_for_resync(document_id: str) -> LoadedDocument | None:
    metadata = load_latest_processed_metadata(document_id)
    if not metadata:
        return None
    version = int(metadata.get("version") or 1)
    payload = load_processed(document_id, version)
    text = str(payload.get("text") or "")
    if not text.strip():
        return None

    reserved = {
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
    document_metadata = DocumentMetadata(
        document_id=str(metadata["document_id"]),
        parent_doc_name=str(metadata["parent_doc_name"]),
        content_hash=str(metadata["content_hash"]),
        file_type=str(metadata["file_type"]),
        source_path=str(metadata["source_path"]),
        title=optional_text(metadata.get("title")),
        date=optional_text(metadata.get("date")),
        version=version,
        source=str(metadata.get("source") or "system"),
        category=optional_text(metadata.get("category")),
        url=optional_text(metadata.get("url")),
        is_latest=bool(metadata.get("is_latest", True)),
        update_timestamp=optional_text(metadata.get("update_timestamp")),
        extra={key: value for key, value in metadata.items() if key not in reserved},
    )
    return LoadedDocument(text=text, metadata=document_metadata)


def resolve_source_path(value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def should_enable_ocr(metadata: dict[str, Any]) -> bool:
    if str(metadata.get("file_type") or "").lower() != "pdf":
        return False
    return bool(metadata.get("ocr_used") or metadata.get("needs_ocr") or metadata.get("ocr_enabled"))


def optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def unique_upload_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 2
    while True:
        next_candidate = directory / f"{stem}_{counter}{suffix}"
        if not next_candidate.exists():
            return next_candidate
        counter += 1


def new_upload_document_id(path: Path, content_hash: str) -> str:
    manifest = load_manifest()
    seed = f"{path.resolve().as_posix()}:{content_hash}"
    base = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    document_id = base
    counter = 2
    while document_id in manifest:
        document_id = hashlib.sha256(f"{seed}:{counter}".encode("utf-8")).hexdigest()[:16]
        counter += 1
    return document_id


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_remove_file(path: Path) -> bool:
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing to delete file outside project: {resolved}") from exc
    if not resolved.exists() or not resolved.is_file():
        return False
    resolved.unlink()
    return True


def safe_remove_dir(path: Path) -> bool:
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing to delete directory outside project: {resolved}") from exc
    if not resolved.exists() or not resolved.is_dir():
        return False
    shutil.rmtree(resolved)
    return True


def sync_documents(
    documents: list[LoadedDocument],
    min_tokens: int = 180,
    max_tokens: int = 480,
    batch_size: int = 16,
    force: bool = True,
) -> dict[str, int]:
    if not documents:
        return {"documents": 0, "chunks": 0, "indexed": 0}

    config = get_config()
    embedder = BGEEmbedder(model_name=config.embedding_model, batch_size=batch_size)
    chunker = SemanticChunker(
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        overlap_ratio=0.25,
        embedder=embedder,
    )
    manager = QdrantManager(config=config)

    total_chunks = 0
    indexed_chunks = 0
    collection_ready = False
    loader = DocumentLoader(manifest_path=MANIFEST_PATH)

    for document in documents:
        processed_path = PROCESSED_DIR / document.metadata.document_id / f"v{document.metadata.version}.json"
        chunks_path = CHUNKS_DIR / document.metadata.document_id / f"v{document.metadata.version}.json"
        if not force and processed_path.exists() and chunks_path.exists():
            continue

        loader.save_processed(document, output_dir=PROCESSED_DIR)
        chunks = chunker.chunk_document(document)
        chunk_dicts = [chunk.to_dict() for chunk in chunks]
        save_chunks(document, chunk_dicts)
        total_chunks += len(chunk_dicts)

        for batch in batched(chunk_dicts, batch_size):
            vectors = embedder.embed_texts([chunk["text"] for chunk in batch])
            if vectors and not collection_ready:
                manager.ensure_collection(vector_size=len(vectors[0]), recreate=False)
                collection_ready = True
            manager.update_documents(batch, vectors)
            indexed_chunks += len(batch)

    return {"documents": len(documents), "chunks": total_chunks, "indexed": indexed_chunks}


def save_chunks(document: LoadedDocument, chunks: list[dict[str, Any]]) -> Path:
    path = CHUNKS_DIR / document.metadata.document_id / f"v{document.metadata.version}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "document_id": document.metadata.document_id,
        "version": document.metadata.version,
        "chunks": chunks,
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return path


def load_document_rows() -> list[dict[str, Any]]:
    manifest = load_manifest()
    rows: list[dict[str, Any]] = []
    for document_id, versions in manifest.items():
        for item in versions:
            if not item.get("is_latest", True):
                continue
            processed = load_processed(document_id, int(item.get("version", 1)))
            metadata = processed.get("metadata", {}) if processed else {}
            rows.append(
                {
                    "document_id": document_id,
                    "title": metadata.get("title") or item.get("parent_doc_name") or "",
                    "version": int(item.get("version", 1)),
                    "chunks": chunk_count(document_id, int(item.get("version", 1))),
                    "source": metadata.get("source") or "system",
                    "category": metadata.get("category") or "",
                    "is_latest": bool(item.get("is_latest", True)),
                    "updated_at": item.get("updated_at") or "",
                }
            )
    rows.sort(key=lambda row: row["updated_at"], reverse=True)
    return rows


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {}
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")


def load_processed(document_id: str, version: int) -> dict[str, Any]:
    path = PROCESSED_DIR / document_id / f"v{version}.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_document_preview(document_id: str) -> str:
    manifest = load_manifest()
    versions = manifest.get(document_id) or []
    latest = next((item for item in versions if item.get("is_latest", True)), versions[-1] if versions else None)
    if not latest:
        return ""
    payload = load_processed(document_id, int(latest.get("version", 1)))
    return str(payload.get("text") or "")


def load_latest_processed_metadata(document_id: str) -> dict[str, Any]:
    manifest = load_manifest()
    versions = manifest.get(document_id) or []
    latest = next((item for item in versions if item.get("is_latest", True)), versions[-1] if versions else None)
    if not latest:
        return {}
    payload = load_processed(document_id, int(latest.get("version", 1)))
    return dict(payload.get("metadata") or {})


def chunk_count(document_id: str, version: int) -> int:
    path = CHUNKS_DIR / document_id / f"v{version}.json"
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return len(payload.get("chunks", []))


def retrieval_preview(results: list[RetrievalResult]) -> str:
    if not results:
        return "Khong tim thay context phu hop trong tai lieu da index."
    lines = ["Retrieved context:"]
    for index, result in enumerate(results, start=1):
        title = result.metadata.get("title") or result.metadata.get("parent_doc_name") or "Untitled"
        text = " ".join(result.text.split())[:420]
        lines.append(f"\n[{index}] {title} | score={result.score:.4f}\n{text}")
    return "\n".join(lines)


def citation_markdown(results: list[RetrievalResult]) -> str:
    lines: list[str] = []
    for index, result in enumerate(results, start=1):
        metadata = result.metadata
        title = metadata.get("title") or metadata.get("parent_doc_name") or "Untitled"
        chunk_id = metadata.get("chunk_id") or ""
        url = metadata.get("url") or ""
        source = metadata.get("source") or ""
        line = f"[{index}] **{title}** `{source}` `{chunk_id}`"
        if url:
            line += f"  \n{url}"
        lines.append(line)
    return "\n\n".join(lines)


def qdrant_health(url: str, api_key: str | None, timeout: int) -> dict[str, Any]:
    try:
        config = get_config()
        client = QdrantClient(url=url, api_key=api_key, timeout=timeout)
        collections = {item.name for item in client.get_collections().collections}
        points = 0
        if config.qdrant_collection in collections:
            points = client.count(config.qdrant_collection, exact=True).count
        return {"ok": True, "points": points}
    except Exception as exc:
        return {"ok": False, "error": exc}


def batched(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._") or "upload"


@st.cache_resource(show_spinner=False)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(config=get_config(), chunks_dir=CHUNKS_DIR)


def clear_cached_resources() -> None:
    get_retriever.clear()


def is_running_with_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:
        return False
    return get_script_run_ctx() is not None


def launch_with_streamlit() -> int:
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        "8501",
        "--server.fileWatcherType",
        "none",
    ]
    return subprocess.call(command)


if __name__ == "__main__":
    if is_running_with_streamlit():
        main()
    else:
        raise SystemExit(launch_with_streamlit())
