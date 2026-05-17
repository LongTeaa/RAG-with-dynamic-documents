from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievalResult:
    # Kết quả truy xuất chuẩn hóa để các bước sau (rerank/generation) dùng cùng một cấu trúc.
    text: str
    metadata: dict[str, Any]
    score: float
    source: str = "dense"
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return str(self.metadata.get("chunk_id") or "")
