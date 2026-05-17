from __future__ import annotations

import os
from typing import Any

from src.config import load_env
from src.evaluation.schemas import EvaluationResult


def run_ragas(results: list[EvaluationResult]) -> dict[str, Any]:
    load_env()
    rows = []
    for result in results:
        if not result.sample.ground_truth or not result.answer or result.error:
            continue
        rows.append(
            {
                "question": result.sample.question,
                "answer": result.answer,
                "contexts": result.contexts,
                "ground_truth": result.sample.ground_truth,
            }
        )
    if not rows:
        return {"skipped": "No completed rows with ground_truth were available for RAGAS."}

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_correctness, answer_relevancy, context_precision, context_recall, faithfulness
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except ImportError as exc:
        return {"skipped": f"RAGAS dependencies are not installed: {exc}"}

    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_api_key:
        return {"skipped": "OPENAI_API_KEY is required to run RAGAS with the OpenAI judge."}

    judge_model = os.getenv("OPENAI_JUDGE_MODEL", "gpt-4o-mini").strip()
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
    batch_size = int(os.getenv("RAGAS_BATCH_SIZE", "4"))

    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=judge_model,
            temperature=0,
            api_key=openai_api_key,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=embedding_model,
            api_key=openai_api_key,
        )
    )

    dataset = Dataset.from_list(rows)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness]
    try:
        scores = evaluate(
            dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            batch_size=batch_size,
        )
    except Exception as exc:  # RAGAS needs a configured judge LLM/embedding model.
        return {"skipped": f"RAGAS evaluation failed: {exc}"}

    if hasattr(scores, "to_pandas"):
        frame = scores.to_pandas()
        return {
            "judge_model": judge_model,
            "embedding_model": embedding_model,
            "evaluated_rows": len(rows),
            "rows": frame.to_dict(orient="records"),
            "averages": {
                column: float(frame[column].mean())
                for column in frame.columns
                if str(frame[column].dtype).startswith(("float", "int"))
            },
        }
    if isinstance(scores, dict):
        return scores
    return {"raw": str(scores)}
