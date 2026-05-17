from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationSample:
    question: str
    ground_truth: str | None = None
    relevant_chunk_ids: list[str] = field(default_factory=list)
    relevant_document_ids: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvaluationSample":
        question = payload.get("question") or payload.get("query")
        if not question:
            raise ValueError("Each evaluation sample must include question or query.")

        filters = payload.get("filters") or {}
        if not isinstance(filters, dict):
            raise ValueError("filters must be an object when provided.")

        return cls(
            question=str(question),
            ground_truth=_optional_str(payload.get("ground_truth") or payload.get("reference_answer") or payload.get("answer")),
            relevant_chunk_ids=_string_list(payload.get("relevant_chunk_ids") or payload.get("expected_chunk_ids")),
            relevant_document_ids=_string_list(payload.get("relevant_document_ids") or payload.get("expected_document_ids")),
            filters=filters,
            metadata=dict(payload.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "ground_truth": self.ground_truth,
            "relevant_chunk_ids": self.relevant_chunk_ids,
            "relevant_document_ids": self.relevant_document_ids,
            "filters": self.filters,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class EvaluationResult:
    sample: EvaluationSample
    answer: str
    contexts: list[str]
    retrieved_metadata: list[dict[str, Any]]
    retrieved_scores: list[float]
    metrics: dict[str, float | None]
    latencies: dict[str, float]
    citations: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample": self.sample.to_dict(),
            "answer": self.answer,
            "contexts": self.contexts,
            "retrieved_metadata": self.retrieved_metadata,
            "retrieved_scores": self.retrieved_scores,
            "metrics": self.metrics,
            "latencies": self.latencies,
            "citations": self.citations,
            "error": self.error,
        }


@dataclass(frozen=True)
class MetricsSummary:
    sample_count: int
    averages: dict[str, float]
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "averages": self.averages,
            "errors": self.errors,
        }


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if item is not None and str(item).strip()]
    raise ValueError("Expected a string or list of strings.")
