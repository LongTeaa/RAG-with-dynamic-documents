from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class BGEEmbedder:
    def __init__(
        self,
        # Model mặc định theo workflow: BAAI/bge-m3 chạy local qua sentence-transformers.
        model_name: str = "BAAI/bge-m3",
        batch_size: int = 16,
        normalize_embeddings: bool = True,
        device: str | None = None,
        use_fp16: bool = False,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.use_fp16 = use_fp16
        self._model: Any | None = None

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        # Tạo dense embedding theo batch để giảm rủi ro OOM khi số chunk lớn.
        embeddings = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return [self._to_float_list(item) for item in embeddings]

    def embed_query(self, query: str) -> list[float]:
        embeddings = self.embed_texts([query])
        return embeddings[0] if embeddings else []

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Install sentence-transformers to use BGEEmbedder.") from exc

        kwargs: dict[str, Any] = {}
        if self.device:
            kwargs["device"] = self.device
        # Lần đầu chạy sẽ tải model từ Hugging Face cache nếu máy chưa có sẵn.
        model = SentenceTransformer(self.model_name, **kwargs)
        if self.use_fp16 and hasattr(model, "half"):
            model.half()
        self._model = model
        return model

    def _to_float_list(self, value: Any) -> list[float]:
        if hasattr(value, "tolist"):
            value = value.tolist()
        return [float(item) for item in value]
