from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client import models

from src.config import AppConfig, get_config
from src.embedding import BGEEmbedder
from src.retrieval.reranker import BGEReranker
from src.retrieval.schemas import RetrievalResult


class HybridRetriever:
    def __init__(
        self,
        config: AppConfig | None = None,
        collection_name: str | None = None,
        chunks_dir: str | Path = "data/chunks",
        embedder: BGEEmbedder | None = None,
        reranker: BGEReranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.config = config or get_config()
        self.collection_name = collection_name or self.config.qdrant_collection
        self.chunks_dir = Path(chunks_dir)
        self.embedder = embedder or BGEEmbedder(model_name=self.config.embedding_model)
        self.reranker = reranker
        # RRF gộp kết quả theo thứ hạng, không phụ thuộc thang điểm khác nhau của Qdrant và BM25.
        self.rrf_k = rrf_k
        self.client = QdrantClient(
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
            timeout=self.config.qdrant_timeout_seconds,
        )
        self._bm25: Any | None = None
        self._bm25_chunks: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        candidate_k: int = 40,
        filters: dict[str, Any] | None = None,
        use_hybrid: bool = True,
        use_rerank: bool = False,
    ) -> list[RetrievalResult]:
        filters = filters or {}
        # Dense search là đường chính: embed query rồi tìm vector gần nhất trong Qdrant.
        dense_results = self.retrieve_dense(query=query, top_k=candidate_k, filters=filters)
        if use_hybrid:
            # BM25 bổ sung tín hiệu lexical cho các truy vấn có từ khóa, tên riêng hoặc số liệu cụ thể.
            sparse_results = self.retrieve_sparse(query=query, top_k=candidate_k, filters=filters)
            results = self._merge_results(dense_results, sparse_results)
        else:
            results = dense_results

        results = results[:candidate_k]
        if use_rerank:
            # Reranker vẫn là lớp đánh giá cuối cùng, chạy trên candidate đã được RRF fusion.
            reranker = self.reranker or BGEReranker(model_name=self.config.reranker_model)
            return reranker.rerank(query=query, results=results, top_k=top_k)
        return results[:top_k]

    def retrieve_dense(
        self,
        query: str,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        vector = self.embedder.embed_query(query)
        # Qdrant trả về payload đã lưu lúc indexing, trong đó có text và metadata của chunk.
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            query_filter=self._qdrant_filter(filters or {}),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        points = getattr(response, "points", response)
        return [
            self._result_from_payload(
                payload=dict(point.payload or {}),
                score=float(point.score or 0.0),
                source="dense",
                score_key="dense",
            )
            for point in points
            if point.payload
        ]

    def retrieve_sparse(
        self,
        query: str,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        self._ensure_bm25()
        if not self._bm25_chunks:
            return []

        tokens = self._tokenize(query)
        # BM25 cho điểm cao khi chunk chứa các token quan trọng của câu hỏi.
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda item: float(item[1]), reverse=True)

        results: list[RetrievalResult] = []
        for index, score in ranked:
            if len(results) >= top_k:
                break
            if float(score) <= 0:
                continue
            chunk = self._bm25_chunks[index]
            metadata = dict(chunk.get("metadata") or {})
            if not self._matches_filters(metadata, filters or {}):
                continue
            results.append(
                RetrievalResult(
                    text=str(chunk.get("text") or ""),
                    metadata=metadata,
                    score=float(score),
                    source="sparse",
                    scores={"sparse": float(score)},
                )
            )
        return results

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise ImportError("Install rank-bm25 to use sparse retrieval.") from exc

        # Corpus BM25 được build từ data/chunks để không cần lưu sparse vector vào Qdrant ở giai đoạn này.
        self._bm25_chunks = self._load_chunk_corpus()
        tokenized = [self._tokenize(str(chunk.get("text") or "")) for chunk in self._bm25_chunks]
        if not tokenized:
            self._bm25 = _EmptyBM25()
            return
        self._bm25 = BM25Okapi(tokenized)

    def _load_chunk_corpus(self) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for path in sorted(self.chunks_dir.rglob("v*.json")):
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            for chunk in payload.get("chunks", []):
                if isinstance(chunk, dict) and chunk.get("text") and isinstance(chunk.get("metadata"), dict):
                    chunks.append(chunk)
        return chunks

    def _merge_results(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        # RRF dùng thứ hạng thay vì raw score, nên không cần normalize cosine score và BM25 score.
        dense_scores = self._rrf_scores(dense_results)
        sparse_scores = self._rrf_scores(sparse_results)
        merged: dict[str, RetrievalResult] = {}

        for result in dense_results + sparse_results:
            key = result.chunk_id or result.text
            existing = merged.get(key)
            # Gộp trùng theo chunk_id để một chunk xuất hiện ở cả dense và sparse chỉ còn một bản.
            if existing is None:
                merged[key] = result
            elif len(result.text) > len(existing.text):
                merged[key] = result

        fused: list[RetrievalResult] = []
        for key, result in merged.items():
            dense = dense_scores.get(key, 0.0)
            sparse = sparse_scores.get(key, 0.0)
            score = dense + sparse
            source = "hybrid" if dense and sparse else result.source
            fused.append(
                RetrievalResult(
                    text=result.text,
                    metadata=result.metadata,
                    score=score,
                    source=source,
                    scores={**result.scores, "dense_rrf": dense, "sparse_rrf": sparse, "rrf": score},
                )
            )
        fused.sort(key=lambda item: item.score, reverse=True)
        return fused

    def _rrf_scores(self, results: list[RetrievalResult]) -> dict[str, float]:
        return {
            (result.chunk_id or result.text): 1.0 / (self.rrf_k + rank)
            for rank, result in enumerate(results, start=1)
        }

    def _qdrant_filter(self, filters: dict[str, Any]) -> models.Filter:
        # Dynamic RAG mặc định chỉ truy xuất phiên bản mới nhất; có thể override bằng include-old.
        effective_filters = {"is_latest": True, **filters}
        conditions = [
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in effective_filters.items()
            if value is not None
        ]
        return models.Filter(must=conditions)

    def _matches_filters(self, metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        # Áp dụng cùng logic filter cho BM25 local để kết quả hybrid nhất quán với Qdrant.
        effective_filters = {"is_latest": True, **filters}
        return all(metadata.get(key) == value for key, value in effective_filters.items() if value is not None)

    def _result_from_payload(
        self,
        payload: dict[str, Any],
        score: float,
        source: str,
        score_key: str,
    ) -> RetrievalResult:
        text = str(payload.pop("text", "") or "")
        return RetrievalResult(
            text=text,
            metadata=payload,
            score=score,
            source=source,
            scores={score_key: score},
        )

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


class _EmptyBM25:
    def get_scores(self, tokens: list[str]) -> list[float]:
        return []


def format_result(result: RetrievalResult, index: int, preview_chars: int = 500) -> str:
    # Hàm này chỉ phục vụ hiển thị CLI/debug; pipeline LLM nên dùng trực tiếp result.text đầy đủ.
    title = result.metadata.get("title") or result.metadata.get("parent_doc_name") or "Untitled"
    chunk_id = result.metadata.get("chunk_id") or ""
    url = result.metadata.get("url") or ""
    preview = " ".join(result.text.split())[:preview_chars]
    lines = [
        f"[{index}] score={result.score:.4f} source={result.source}",
        f"title: {title}",
        f"chunk_id: {chunk_id}",
    ]
    if url:
        lines.append(f"url: {url}")
    lines.append(f"text: {preview}")
    return "\n".join(lines)
