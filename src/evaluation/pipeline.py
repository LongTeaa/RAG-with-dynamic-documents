from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import AppConfig, get_config
from src.evaluation.metrics import LocalMetricScorer
from src.evaluation.ragas_runner import run_ragas
from src.evaluation.schemas import EvaluationResult, EvaluationSample, MetricsSummary
from src.generation import GeminiRAGGenerator
from src.retrieval import HybridRetriever


class RAGEvaluator:
    def __init__(
        self,
        config: AppConfig | None = None,
        collection_name: str | None = None,
        chunks_dir: str | Path = "data/chunks",
        scorer: LocalMetricScorer | None = None,
    ) -> None:
        self.config = config or get_config()
        self.retriever = HybridRetriever(
            config=self.config,
            collection_name=collection_name,
            chunks_dir=chunks_dir,
        )
        self.scorer = scorer or LocalMetricScorer()

    def evaluate(
        self,
        samples: list[EvaluationSample],
        top_k: int = 6,
        candidate_k: int = 30,
        use_hybrid: bool = True,
        use_rerank: bool = False,
        retrieval_only: bool = False,
        max_context_chars: int = 12_000,
        model_name: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        use_ragas: bool = False,
    ) -> tuple[list[EvaluationResult], MetricsSummary, dict[str, Any] | None]:
        generator = None
        if not retrieval_only:
            generator = GeminiRAGGenerator(
                config=self.config,
                model_name=model_name,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )

        results = [
            self.evaluate_sample(
                sample=sample,
                top_k=top_k,
                candidate_k=candidate_k,
                use_hybrid=use_hybrid,
                use_rerank=use_rerank,
                retrieval_only=retrieval_only,
                generator=generator,
                max_context_chars=max_context_chars,
            )
            for sample in samples
        ]
        summary = self.scorer.summarize(results)
        ragas_scores = run_ragas(results) if use_ragas else None
        return results, summary, ragas_scores

    def evaluate_sample(
        self,
        sample: EvaluationSample,
        top_k: int,
        candidate_k: int,
        use_hybrid: bool,
        use_rerank: bool,
        retrieval_only: bool,
        generator: GeminiRAGGenerator | None,
        max_context_chars: int,
    ) -> EvaluationResult:
        started_at = time.perf_counter()
        answer = ""
        citations = ""
        error = None
        generation_seconds = 0.0

        try:
            retrieval_started_at = time.perf_counter()
            retrieved = self.retriever.retrieve(
                query=sample.question,
                top_k=top_k,
                candidate_k=candidate_k,
                filters=sample.filters,
                use_hybrid=use_hybrid,
                use_rerank=use_rerank,
            )
            retrieval_seconds = time.perf_counter() - retrieval_started_at

            if not retrieval_only and generator is not None:
                generation_started_at = time.perf_counter()
                rag_answer = generator.generate(
                    query=sample.question,
                    results=retrieved,
                    max_context_chars=max_context_chars,
                )
                generation_seconds = time.perf_counter() - generation_started_at
                answer = rag_answer.answer
                citations = rag_answer.citations

            metrics = self.scorer.score(sample=sample, retrieval_results=retrieved, answer=answer)
        except Exception as exc:
            retrieved = []
            retrieval_seconds = 0.0
            metrics = {}
            error = f"{type(exc).__name__}: {exc}"

        total_seconds = time.perf_counter() - started_at
        return EvaluationResult(
            sample=sample,
            answer=answer,
            contexts=[result.text for result in retrieved],
            retrieved_metadata=[dict(result.metadata) for result in retrieved],
            retrieved_scores=[result.score for result in retrieved],
            metrics=metrics,
            latencies={
                "retrieval": retrieval_seconds,
                "generation": generation_seconds,
                "total": total_seconds,
            },
            citations=citations,
            error=error,
        )


def load_evaluation_dataset(path: str | Path) -> list[EvaluationSample]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    if dataset_path.suffix.lower() == ".jsonl":
        rows = []
        with dataset_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rows.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
    else:
        with dataset_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        rows = payload.get("samples", payload) if isinstance(payload, dict) else payload

    if not isinstance(rows, list):
        raise ValueError("Evaluation dataset must be a JSON list or an object with a samples list.")
    return [EvaluationSample.from_dict(row) for row in rows]


def save_evaluation_artifacts(
    output_dir: str | Path,
    results: list[EvaluationResult],
    summary: MetricsSummary,
    ragas_scores: dict[str, Any] | None = None,
) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    results_path = target / "results.json"
    summary_path = target / "summary.json"
    csv_path = target / "results.csv"
    ragas_path = target / "ragas.json"

    with results_path.open("w", encoding="utf-8") as file:
        json.dump([result.to_dict() for result in results], file, ensure_ascii=False, indent=2)
        file.write("\n")

    summary_payload: dict[str, Any] = summary.to_dict()
    if ragas_scores is not None:
        summary_payload["ragas"] = ragas_scores
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary_payload, file, ensure_ascii=False, indent=2)
        file.write("\n")

    write_results_csv(csv_path, results)
    paths = {"results": results_path, "summary": summary_path, "csv": csv_path}

    if ragas_scores is not None:
        with ragas_path.open("w", encoding="utf-8") as file:
            json.dump(ragas_scores, file, ensure_ascii=False, indent=2)
            file.write("\n")
        paths["ragas"] = ragas_path
    return paths


def write_results_csv(path: str | Path, results: list[EvaluationResult]) -> None:
    import csv

    metric_names = sorted({name for result in results for name in result.metrics})
    fieldnames = [
        "question",
        "ground_truth",
        "answer",
        "error",
        "retrieved_chunk_ids",
        "retrieved_document_ids",
        "retrieval_seconds",
        "generation_seconds",
        "total_seconds",
        *metric_names,
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "question": result.sample.question,
                    "ground_truth": result.sample.ground_truth or "",
                    "answer": result.answer,
                    "error": result.error or "",
                    "retrieved_chunk_ids": "|".join(str(item.get("chunk_id") or "") for item in result.retrieved_metadata),
                    "retrieved_document_ids": "|".join(str(item.get("document_id") or "") for item in result.retrieved_metadata),
                    "retrieval_seconds": result.latencies.get("retrieval", 0.0),
                    "generation_seconds": result.latencies.get("generation", 0.0),
                    "total_seconds": result.latencies.get("total", 0.0),
                    **{name: result.metrics.get(name) for name in metric_names},
                }
            )
