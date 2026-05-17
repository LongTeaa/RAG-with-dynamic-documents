from __future__ import annotations

import hashlib
import re
from statistics import quantiles
from typing import Protocol, Sequence

from src.chunking.schemas import ChunkMetadata, DocumentChunk
from src.ingestion.schemas import LoadedDocument


class SentenceEmbedder(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class SemanticChunker:
    def __init__(
        self,
        min_tokens: int = 180,
        max_tokens: int = 480,
        overlap_ratio: float = 0.25,
        breakpoint_percentile: int = 25,
        embedder: SentenceEmbedder | None = None,
    ) -> None:
        if min_tokens <= 0:
            raise ValueError("min_tokens must be positive.")
        if max_tokens < min_tokens:
            raise ValueError("max_tokens must be greater than or equal to min_tokens.")
        if not 0 <= overlap_ratio < 0.5:
            raise ValueError("overlap_ratio must be in the range [0, 0.5).")

        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.overlap_ratio = overlap_ratio
        self.breakpoint_percentile = breakpoint_percentile
        self.embedder = embedder

    def chunk_document(self, document: LoadedDocument) -> list[DocumentChunk]:
        # Tách văn bản thành câu trước, tránh cắt chunk cứng theo số ký tự.
        sentences = self.split_sentences(document.text)
        if not sentences:
            return []

        # Gom câu thành các nhóm ngữ nghĩa, sau đó thêm overlap giữa các chunk liền kề.
        groups = self._semantic_groups(sentences)
        groups = self._apply_overlap(groups)

        chunks: list[DocumentChunk] = []
        for index, group in enumerate(groups):
            text = self._join_sentences(group)
            if not text:
                continue
            chunks.append(self._build_chunk(document, text, index))
        return chunks

    def split_sentences(self, text: str) -> list[str]:
        # Giữ ranh giới đoạn văn và chỉ tách câu theo dấu kết thúc câu phổ biến.
        paragraphs = [item.strip() for item in re.split(r"\n{2,}", text) if item.strip()]
        sentences: list[str] = []
        for paragraph in paragraphs:
            parts = re.split(r"(?<=[.!?。！？])\s+", paragraph)
            sentences.extend(part.strip() for part in parts if part.strip())
        return sentences

    def estimate_tokens(self, text: str) -> int:
        words = re.findall(r"\S+", text)
        return len(words)

    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        if len(sentences) == 1:
            return [sentences]

        breakpoints = self._semantic_breakpoints(sentences)
        groups: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0

        for index, sentence in enumerate(sentences):
            sentence_tokens = self.estimate_tokens(sentence)
            # Kiểm soát độ dài chunk để không vượt ngưỡng token đã cấu hình.
            if current and current_tokens + sentence_tokens > self.max_tokens:
                groups.append(current)
                current = []
                current_tokens = 0

            current.append(sentence)
            current_tokens += sentence_tokens

            # Chỉ tách tại breakpoint ngữ nghĩa khi chunk đã đủ dài tối thiểu, nếu chunk hiện tại còn quá ngắn thì chưa cắt, để tránh sinh chunk vụn.
            should_break = index in breakpoints and current_tokens >= self.min_tokens
            if should_break:
                groups.append(current)
                current = []
                current_tokens = 0

        if current:
            if groups and self.estimate_tokens(self._join_sentences(current)) < self.min_tokens:
                groups[-1].extend(current)
            else:
                groups.append(current)

        return self._split_oversized_groups(groups)

    def _semantic_breakpoints(self, sentences: list[str]) -> set[int]:
        if self.embedder is None or len(sentences) < 3:
            return set()

        # Tạo embedding cho từng câu rồi đo độ tương đồng cosine giữa hai câu liền kề.
        embeddings = self.embedder.embed_texts(sentences)
        similarities = [
            self._cosine_similarity(embeddings[index], embeddings[index + 1])
            for index in range(len(embeddings) - 1)
        ]
        if not similarities:
            return set()

        # Những điểm có similarity thấp hơn ngưỡng được xem là ranh giới chủ đề.
        threshold = self._percentile(similarities, self.breakpoint_percentile)
        return {index for index, similarity in enumerate(similarities) if similarity <= threshold}

    def _split_oversized_groups(self, groups: list[list[str]]) -> list[list[str]]:
        normalized: list[list[str]] = []
        for group in groups:
            current: list[str] = []
            current_tokens = 0
            for sentence in group:
                sentence_tokens = self.estimate_tokens(sentence)
                if current and current_tokens + sentence_tokens > self.max_tokens:
                    normalized.append(current)
                    current = []
                    current_tokens = 0
                current.append(sentence)
                current_tokens += sentence_tokens
            if current:
                normalized.append(current)
        return normalized

    def _apply_overlap(self, groups: list[list[str]]) -> list[list[str]]:
        if len(groups) <= 1 or self.overlap_ratio == 0:
            return groups

        overlapped: list[list[str]] = [groups[0]]
        for index, group in enumerate(groups[1:], start=1):
            previous = groups[index - 1]
            # Overlap khoảng 20-30% giúp chunk sau vẫn có ngữ cảnh từ chunk trước.
            overlap_budget = int(self.max_tokens * self.overlap_ratio)
            overlap: list[str] = []
            overlap_tokens = 0

            for sentence in reversed(previous):
                sentence_tokens = self.estimate_tokens(sentence)
                if overlap and overlap_tokens + sentence_tokens > overlap_budget:
                    break
                overlap.insert(0, sentence)
                overlap_tokens += sentence_tokens

            overlapped.append(overlap + group)
        return overlapped

    def _build_chunk(self, document: LoadedDocument, text: str, chunk_index: int) -> DocumentChunk:
        metadata = document.metadata
        chunk_id = self._chunk_id(metadata.document_id, metadata.version, chunk_index, text)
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
        # Kế thừa các metadata mở rộng từ document, ví dụ description/raw_date/crawled_at.
        extra = {key: value for key, value in metadata.to_dict().items() if key not in reserved}
        chunk_metadata = ChunkMetadata(
            chunk_id=chunk_id,
            document_id=metadata.document_id,
            # chunk_index phục vụ context expansion khi cần lấy chunk trước/sau.
            chunk_index=chunk_index,
            parent_doc_name=metadata.parent_doc_name,
            content_hash=metadata.content_hash,
            file_type=metadata.file_type,
            source_path=metadata.source_path,
            version=metadata.version,
            source=metadata.source,
            is_latest=metadata.is_latest,
            token_count=self.estimate_tokens(text),
            title=metadata.title,
            date=metadata.date,
            category=metadata.category,
            url=metadata.url,
            update_timestamp=metadata.update_timestamp,
            extra=extra,
        )
        return DocumentChunk(text=text, metadata=chunk_metadata)

    def _chunk_id(self, document_id: str, version: int, chunk_index: int, text: str) -> str:
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return f"{document_id}_v{version}_c{chunk_index:04d}_{text_hash}"

    def _join_sentences(self, sentences: Sequence[str]) -> str:
        return "\n\n".join(sentences)

    def _percentile(self, values: list[float], percentile: int) -> float:
        if len(values) == 1:
            return values[0]
        if percentile <= 0:
            return min(values)
        if percentile >= 100:
            return max(values)
        try:
            buckets = quantiles(values, n=100, method="inclusive")
            return buckets[percentile - 1]
        except Exception:
            ordered = sorted(values)
            index = round((len(ordered) - 1) * percentile / 100)
            return ordered[index]

    def _cosine_similarity(self, left: Sequence[float], right: Sequence[float]) -> float:
        numerator = sum(a * b for a, b in zip(left, right))
        left_norm = sum(a * a for a in left) ** 0.5
        right_norm = sum(b * b for b in right) ** 0.5
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)
