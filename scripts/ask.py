from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.config import get_config
from src.generation import GeminiRAGGenerator
from src.generation.prompt_templates import build_rag_prompt, format_citations
from src.retrieval import HybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run end-to-end RAG: retrieve chunks and answer with Gemini.")
    parser.add_argument("query", help="Question to answer from indexed documents.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    parser.add_argument("--chunks-dir", default="data/chunks", help="Directory that contains chunk JSON files for BM25.")
    parser.add_argument("--top-k", type=int, default=6, help="Number of chunks used as final context.")
    parser.add_argument("--candidate-k", type=int, default=30, help="Number of retrieval candidates before final selection.")
    parser.add_argument("--dense-only", action="store_true", help="Disable BM25/RRF and use dense search only.")
    parser.add_argument("--rerank", action="store_true", help="Rerank candidates with BGE reranker before generation.")
    parser.add_argument("--model", default=None, help="Override Gemini model name.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Gemini generation temperature.")
    parser.add_argument("--max-output-tokens", type=int, default=1024, help="Maximum answer tokens from Gemini.")
    parser.add_argument("--max-context-chars", type=int, default=12000, help="Maximum context characters in prompt.")
    parser.add_argument("--source", default=None, help="Filter by source metadata.")
    parser.add_argument("--category", default=None, help="Filter by category metadata.")
    parser.add_argument("--document-id", default=None, help="Filter by document_id metadata.")
    parser.add_argument("--include-old", action="store_true", help="Include non-latest document versions.")
    parser.add_argument("--dry-run", action="store_true", help="Print retrieved context/prompt without calling Gemini.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = get_config()
    filters = {
        "source": args.source,
        "category": args.category,
        "document_id": args.document_id,
    }
    if args.include_old:
        filters["is_latest"] = None

    retriever = HybridRetriever(
        config=config,
        collection_name=args.collection,
        chunks_dir=args.chunks_dir,
    )
    results = retriever.retrieve(
        query=args.query,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        filters=filters,
        use_hybrid=not args.dense_only,
        use_rerank=args.rerank,
    )

    print(f"Retrieved chunks: {len(results)}")
    print()

    if args.dry_run:
        print(build_rag_prompt(query=args.query, results=results, max_context_chars=args.max_context_chars))
        print()
        print("CITATIONS:")
        print(format_citations(results))
        return 0

    generator = GeminiRAGGenerator(
        config=config,
        model_name=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
    )
    rag_answer = generator.generate(
        query=args.query,
        results=results,
        max_context_chars=args.max_context_chars,
    )

    print(rag_answer.answer)
    print()
    print("CITATIONS:")
    print(rag_answer.citations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
