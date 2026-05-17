from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.config import get_config
from src.evaluation import RAGEvaluator, load_evaluation_dataset
from src.evaluation.pipeline import save_evaluation_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Dynamic RAG system on a JSON/JSONL dataset.")
    parser.add_argument("--dataset", default="data/evaluation/eval_dataset.jsonl", help="Evaluation dataset path.")
    parser.add_argument("--output-dir", default=None, help="Directory for evaluation outputs.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    parser.add_argument("--chunks-dir", default="data/chunks", help="Directory that contains chunk JSON files for BM25.")
    parser.add_argument("--top-k", type=int, default=6, help="Number of final chunks used as context.")
    parser.add_argument("--candidate-k", type=int, default=30, help="Number of retrieval candidates before final selection.")
    parser.add_argument("--dense-only", action="store_true", help="Disable BM25/RRF and use dense search only.")
    parser.add_argument("--rerank", action="store_true", help="Rerank candidates with BGE reranker.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip Gemini generation and evaluate retrieval metrics only.")
    parser.add_argument("--model", default=None, help="Override Gemini generation model.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Gemini generation temperature.")
    parser.add_argument("--max-output-tokens", type=int, default=1024, help="Maximum generated answer tokens.")
    parser.add_argument("--max-context-chars", type=int, default=12000, help="Maximum context characters in prompt.")
    parser.add_argument("--ragas", action="store_true", help="Run RAGAS metrics after local evaluation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = load_evaluation_dataset(args.dataset)
    if not samples:
        print("No evaluation samples found.")
        return 1

    output_dir = args.output_dir or default_output_dir()
    evaluator = RAGEvaluator(
        config=get_config(),
        collection_name=args.collection,
        chunks_dir=args.chunks_dir,
    )
    results, summary, ragas_scores = evaluator.evaluate(
        samples=samples,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        use_hybrid=not args.dense_only,
        use_rerank=args.rerank,
        retrieval_only=args.retrieval_only,
        max_context_chars=args.max_context_chars,
        model_name=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        use_ragas=args.ragas,
    )
    paths = save_evaluation_artifacts(output_dir, results, summary, ragas_scores)

    print(f"Evaluated samples: {summary.sample_count}")
    for name, value in sorted(summary.averages.items()):
        print(f"{name}: {value:.4f}")
    if summary.errors:
        print(f"Errors: {len(summary.errors)}")
        for error in summary.errors[:5]:
            print(f"- {error}")
    if ragas_scores and ragas_scores.get("skipped"):
        print(f"RAGAS skipped: {ragas_scores['skipped']}")
    print("Artifacts:")
    for name, path in paths.items():
        print(f"- {name}: {path}")
    return 0 if not summary.errors else 2


def default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/evaluation/runs") / stamp


if __name__ == "__main__":
    raise SystemExit(main())
