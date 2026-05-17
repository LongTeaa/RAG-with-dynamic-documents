from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ChunkMetadata:
    chunk_id: str
    document_id: str
    chunk_index: int
    parent_doc_name: str
    content_hash: str
    file_type: str
    source_path: str
    version: int
    source: str
    is_latest: bool
    token_count: int
    title: str | None = None
    date: str | None = None
    category: str | None = None
    url: str | None = None
    update_timestamp: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        extra = payload.pop("extra", {}) or {}
        payload.update(extra)
        return payload


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    metadata: ChunkMetadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata.to_dict(),
        }
