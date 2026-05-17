from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DocumentMetadata:
    # Metadata cấp document được kế thừa xuống chunk và lưu vào Qdrant payload để filtering/versioning.
    document_id: str
    parent_doc_name: str
    content_hash: str
    file_type: str
    source_path: str
    title: str | None = None
    date: str | None = None
    version: int = 1
    source: str = "system"
    category: str | None = None
    url: str | None = None
    is_latest: bool = True
    update_timestamp: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # extra cho phép thêm metadata mở rộng như OCR/table/user_id mà không phải đổi schema liên tục.
        extra = payload.pop("extra", {}) or {}
        payload.update(extra)
        return payload


@dataclass(frozen=True)
class LoadedDocument:
    text: str
    metadata: DocumentMetadata

    @property
    def path(self) -> Path:
        return Path(self.metadata.source_path)
