from __future__ import annotations

import re
from collections import Counter
from statistics import mean
from typing import Any

from src.evaluation.schemas import EvaluationResult, EvaluationSample, MetricsSummary
from src.retrieval.schemas import RetrievalResult


class LocalMetricScorer:
    def score(
        self,
        sample: EvaluationSample,
        retrieval_results: list[RetrievalResult],
        answer: str,
    ) -> dict[str, float | None]:
        metrics: dict[str, float | None] = {
            "retrieval_hit": self.retrieval_hit(sample, retrieval_results),
            "mrr": self.mrr(sample, retrieval_results),
            "context_precision": self.context_precision(sample, retrieval_results),
            "context_recall": self.context_recall(sample, retrieval_results),
            "answer_f1": self.answer_f1(sample.ground_truth, answer),
            "answer_contains_ground_truth": self.answer_contains_ground_truth(sample.ground_truth, answer),
            "context_answer_overlap": self.context_answer_overlap(answer, [result.text for result in retrieval_results]),
            "freshness_score": self.freshness_score(retrieval_results),
            "retrieved_expected_version_rate": self.retrieved_expected_version_rate(sample, retrieval_results),
            "freshness_accuracy": self.freshness_accuracy(sample, retrieval_results, answer),
            "new_answer_hit": self.new_answer_hit(sample, answer),
            "old_answer_leakage": self.old_answer_leakage(sample, answer),
        }
        return metrics

    def summarize(self, results: list[EvaluationResult]) -> MetricsSummary:
        metric_names = sorted({name for result in results for name in result.metrics})
        averages: dict[str, float] = {}
        for name in metric_names:
            values = [result.metrics.get(name) for result in results]
            numeric_values = [float(value) for value in values if value is not None]
            if numeric_values:
                averages[name] = mean(numeric_values)

        for latency_name in sorted({name for result in results for name in result.latencies}):
            values = [result.latencies.get(latency_name) for result in results]
            numeric_values = [float(value) for value in values if value is not None]
            if numeric_values:
                averages[f"latency_{latency_name}_seconds"] = mean(numeric_values)

        errors = [result.error for result in results if result.error]
        return MetricsSummary(sample_count=len(results), averages=averages, errors=errors)

    def retrieval_hit(self, sample: EvaluationSample, results: list[RetrievalResult]) -> float | None:
        if not sample.relevant_chunk_ids and not sample.relevant_document_ids:
            return None
        return 1.0 if any(self._is_relevant(sample, result) for result in results) else 0.0

    def mrr(self, sample: EvaluationSample, results: list[RetrievalResult]) -> float | None:
        if not sample.relevant_chunk_ids and not sample.relevant_document_ids:
            return None
        for rank, result in enumerate(results, start=1):
            if self._is_relevant(sample, result):
                return 1.0 / rank
        return 0.0

    def context_precision(self, sample: EvaluationSample, results: list[RetrievalResult]) -> float | None:
        if not results or (not sample.relevant_chunk_ids and not sample.relevant_document_ids):
            return None
        relevant_count = sum(1 for result in results if self._is_relevant(sample, result))
        return relevant_count / len(results)

    def context_recall(self, sample: EvaluationSample, results: list[RetrievalResult]) -> float | None:
        expected = set(sample.relevant_chunk_ids) | set(sample.relevant_document_ids)
        if not expected:
            return None
        matched: set[str] = set()
        for result in results:
            chunk_id = str(result.metadata.get("chunk_id") or "")
            document_id = str(result.metadata.get("document_id") or "")
            if chunk_id in expected:
                matched.add(chunk_id)
            if document_id in expected:
                matched.add(document_id)
        return len(matched) / len(expected)

    def answer_f1(self, ground_truth: str | None, answer: str) -> float | None:
        if not ground_truth:
            return None
        truth_tokens = self._tokens(ground_truth)
        answer_tokens = self._tokens(answer)
        if not truth_tokens or not answer_tokens:
            return 0.0
        overlap = Counter(truth_tokens) & Counter(answer_tokens)
        common = sum(overlap.values())
        if common == 0:
            return 0.0
        precision = common / len(answer_tokens)
        recall = common / len(truth_tokens)
        return 2 * precision * recall / (precision + recall)

    def answer_contains_ground_truth(self, ground_truth: str | None, answer: str) -> float | None:
        if not ground_truth:
            return None
        normalized_truth = self._normalize(ground_truth)
        if not normalized_truth:
            return None
        return 1.0 if normalized_truth in self._normalize(answer) else 0.0

    def context_answer_overlap(self, answer: str, contexts: list[str]) -> float | None:
        answer_tokens = set(self._tokens(answer))
        if not answer_tokens:
            return None
        context_tokens = set(self._tokens(" ".join(contexts)))
        if not context_tokens:
            return 0.0
        return len(answer_tokens & context_tokens) / len(answer_tokens)

    def freshness_score(self, results: list[RetrievalResult]) -> float | None:
        if not results:
            return None
        latest_flags = [result.metadata.get("is_latest") is True for result in results]
        return sum(1 for is_latest in latest_flags if is_latest) / len(latest_flags)

    def retrieved_expected_version_rate(
        self,
        sample: EvaluationSample,
        results: list[RetrievalResult],
    ) -> float | None:
        expected_version = self._expected_version(sample)
        relevant_results = self._relevant_results(sample, results)
        if expected_version is None or not relevant_results:
            return None
        matches = [
            self._metadata_version(result.metadata) == expected_version and result.metadata.get("is_latest") is True
            for result in relevant_results
        ]
        return sum(1 for match in matches if match) / len(matches)

    def freshness_accuracy(
        self,
        sample: EvaluationSample,
        results: list[RetrievalResult],
        answer: str,
    ) -> float | None:
        expected_version = self._expected_version(sample)
        if expected_version is None:
            return None

        relevant_results = self._relevant_results(sample, results)
        has_expected_version = any(
            self._metadata_version(result.metadata) == expected_version and result.metadata.get("is_latest") is True
            for result in relevant_results
        )
        if not answer:
            return 1.0 if has_expected_version else 0.0

        new_answer = self._metadata_text(sample, "new_answer")
        if not new_answer:
            return 1.0 if has_expected_version else 0.0
        return 1.0 if has_expected_version and self._contains_text(answer, new_answer) else 0.0

    def new_answer_hit(self, sample: EvaluationSample, answer: str) -> float | None:
        new_answer = self._metadata_text(sample, "new_answer")
        if not new_answer or not answer:
            return None
        return 1.0 if self._contains_text(answer, new_answer) else 0.0

    def old_answer_leakage(self, sample: EvaluationSample, answer: str) -> float | None:
        old_answer = self._metadata_text(sample, "old_answer")
        if not old_answer or not answer:
            return None
        return 1.0 if self._contains_text(answer, old_answer) else 0.0

    def _is_relevant(self, sample: EvaluationSample, result: RetrievalResult) -> bool:
        chunk_id = str(result.metadata.get("chunk_id") or "")
        document_id = str(result.metadata.get("document_id") or "")
        return chunk_id in sample.relevant_chunk_ids or document_id in sample.relevant_document_ids

    def _relevant_results(self, sample: EvaluationSample, results: list[RetrievalResult]) -> list[RetrievalResult]:
        if not sample.relevant_chunk_ids and not sample.relevant_document_ids:
            return results
        return [result for result in results if self._is_relevant(sample, result)]

    def _expected_version(self, sample: EvaluationSample) -> int | None:
        value = sample.metadata.get("expected_version")
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _metadata_version(self, metadata: dict[str, Any]) -> int | None:
        value = metadata.get("version")
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _metadata_text(self, sample: EvaluationSample, key: str) -> str | None:
        value = sample.metadata.get(key)
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _contains_text(self, text: str, expected: str) -> bool:
        return self._normalize(expected) in self._normalize(text)

    def _normalize(self, text: str) -> str:
        return " ".join(self._tokens(text))

    def _tokens(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def average_dicts(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    averages: dict[str, float] = {}
    for key in keys:
        values = [row.get(key) for row in rows]
        numeric_values = [float(value) for value in values if isinstance(value, int | float)]
        if numeric_values:
            averages[key] = mean(numeric_values)
    return averages
