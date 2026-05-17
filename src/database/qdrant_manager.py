from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client import models

from src.config import AppConfig


class QdrantManager:
    def __init__(self, config: AppConfig, collection_name: str | None = None) -> None:
        self.config = config
        self.collection_name = collection_name or config.qdrant_collection
        self.client = QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_api_key,
            timeout=config.qdrant_timeout_seconds,
        )

    def ensure_collection(self, vector_size: int, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        self.ensure_payload_indexes()

    def ensure_payload_indexes(self) -> None:
        # Index payload giúp Qdrant lọc nhanh theo document/version/latest khi retrieval hoặc update.
        indexed_fields = {
            "document_id": models.PayloadSchemaType.KEYWORD,
            "chunk_id": models.PayloadSchemaType.KEYWORD,
            "version": models.PayloadSchemaType.INTEGER,
            "source": models.PayloadSchemaType.KEYWORD,
            "category": models.PayloadSchemaType.KEYWORD,
            "is_latest": models.PayloadSchemaType.BOOL,
            "update_timestamp": models.PayloadSchemaType.DATETIME,
        }
        for field_name, field_schema in indexed_fields.items():
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            except Exception:
                # Qdrant trả lỗi nếu index đã tồn tại; bỏ qua để script chạy idempotent.
                continue

    def upsert_chunks(self, chunks: Sequence[dict[str, Any]], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")

        points = [
            models.PointStruct(
                id=self._point_id(chunk["metadata"]["chunk_id"]),
                vector=[float(value) for value in vector],
                payload=self._payload(chunk),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)

    def add_documents(self, chunks: Sequence[dict[str, Any]], vectors: Sequence[Sequence[float]]) -> None:
        self.upsert_chunks(chunks, vectors)

    def update_documents(self, chunks: Sequence[dict[str, Any]], vectors: Sequence[Sequence[float]]) -> None:
        document_versions = {
            (str(chunk["metadata"]["document_id"]), int(chunk["metadata"]["version"]))
            for chunk in chunks
        }
        for document_id, version in document_versions:
            self.mark_previous_versions_not_latest(document_id=document_id, current_version=version)
        self.upsert_chunks(chunks, vectors)

    def delete_documents(self, document_ids: Iterable[str]) -> None:
        for document_id in document_ids:
            self.delete_document(document_id)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=self._document_filter(document_id),
            ),
        )

    def mark_previous_versions_not_latest(self, document_id: str, current_version: int) -> None:
        # Khi tài liệu có version mới, các chunk version cũ vẫn có thể giữ lại nhưng không còn là latest.
        self.client.set_payload(
            collection_name=self.collection_name,
            payload={"is_latest": False},
            points=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        ),
                        models.FieldCondition(
                            key="is_latest",
                            match=models.MatchValue(value=True),
                        ),
                    ],
                    must_not=[
                        models.FieldCondition(
                            key="version",
                            match=models.MatchValue(value=current_version),
                        ),
                    ],
                )
            ),
        )

    def _payload(self, chunk: dict[str, Any]) -> dict[str, Any]:
        metadata = dict(chunk["metadata"])
        metadata["text"] = chunk["text"]
        return metadata

    def _document_filter(self, document_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    def _point_id(self, chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, chunk_id))
