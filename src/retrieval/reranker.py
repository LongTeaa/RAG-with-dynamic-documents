from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.retrieval.schemas import RetrievalResult


class BGEReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        batch_size: int = 16,
        use_fp16: bool = False,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self.max_length = max_length
        self.device = device
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        if not results:
            return []

        model, tokenizer, torch = self._load_model()
        # Reranker chấm lại từng cặp (query, chunk) để ưu tiên các chunk thật sự khớp ngữ cảnh.
        pairs = [[query, result.text] for result in results]
        scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            queries = [item[0] for item in batch]
            passages = [item[1] for item in batch]
            encoded = tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = model(**encoded).logits.view(-1)
            scores.extend(float(score) for score in logits.detach().cpu().tolist())

        reranked = [
            RetrievalResult(
                text=result.text,
                metadata=result.metadata,
                score=score,
                source="rerank",
                scores={**result.scores, "rerank": score},
            )
            for result, score in zip(results, scores)
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k] if top_k is not None else reranked

    def _load_model(self) -> tuple[Any, Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            import torch

            return self._model, self._tokenizer, torch

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Install torch and transformers to use BGEReranker.") from exc

        # Model chỉ được load khi bật rerank, tránh tốn RAM/thời gian cho các truy vấn debug đơn giản.
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        if self.use_fp16 and device.startswith("cuda"):
            model.half()
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        return model, tokenizer, torch
