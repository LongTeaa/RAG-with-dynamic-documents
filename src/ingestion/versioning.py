from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VersionRecord:
    document_id: str
    content_hash: str
    version: int
    source_path: str
    parent_doc_name: str
    updated_at: str
    is_latest: bool = True


class DocumentVersionStore:
    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)

    def resolve_version(
        self,
        document_id: str,
        content_hash: str,
        source_path: str | Path,
        parent_doc_name: str,
        persist: bool = True,
    ) -> VersionRecord:
        manifest = self.load()
        records = manifest.get(document_id, [])
        latest = self._latest_record(records)

        if latest is None:
            # Tài liệu mới hoàn toàn bắt đầu từ version 1.
            record = VersionRecord(
                document_id=document_id,
                content_hash=content_hash,
                version=1,
                source_path=str(source_path),
                parent_doc_name=parent_doc_name,
                updated_at=self._now(),
            )
        elif latest["content_hash"] == content_hash:
            # Nội dung không đổi thì giữ nguyên version để tránh chunk/index lại không cần thiết.
            record = VersionRecord(
                document_id=document_id,
                content_hash=content_hash,
                version=int(latest["version"]),
                source_path=str(source_path),
                parent_doc_name=parent_doc_name,
                updated_at=str(latest["updated_at"]),
            )
        else:
            # Cùng document_id nhưng hash đổi nghĩa là user/system đã upload bản mới.
            record = VersionRecord(
                document_id=document_id,
                content_hash=content_hash,
                version=int(latest["version"]) + 1,
                source_path=str(source_path),
                parent_doc_name=parent_doc_name,
                updated_at=self._now(),
            )

        if persist:
            self.upsert(record)
        return record

    def upsert(self, record: VersionRecord) -> None:
        manifest = self.load()
        records = manifest.setdefault(record.document_id, [])

        updated = False
        for item in records:
            if item["version"] == record.version:
                item.update(asdict(record))
                updated = True
            else:
                # Manifest chỉ có một latest; các version cũ vẫn giữ để audit/history.
                item["is_latest"] = False

        if not updated:
            for item in records:
                item["is_latest"] = False
            records.append(asdict(record))

        self.save(manifest)

    def load(self) -> dict[str, list[dict[str, Any]]]:
        if not self.manifest_path.exists():
            return {}
        with self.manifest_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def save(self, manifest: dict[str, list[dict[str, Any]]]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
            file.write("\n")

    def _latest_record(self, records: list[dict[str, Any]]) -> dict[str, Any] | None:
        # Ưu tiên record đang được đánh dấu latest, fallback max version nếu manifest cũ thiếu flag.
        latest_records = [item for item in records if item.get("is_latest")]
        if latest_records:
            return max(latest_records, key=lambda item: int(item["version"]))
        if records:
            return max(records, key=lambda item: int(item["version"]))
        return None

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()
