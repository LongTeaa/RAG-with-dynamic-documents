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
from src.retrieval.hybrid_retriever import HybridRetriever, format_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query indexed chunks from Qdrant.")
    parser.add_argument("query", help="User query to retrieve relevant chunks for.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    parser.add_argument("--chunks-dir", default="data/chunks", help="Directory that contains chunk JSON files for BM25.")
    parser.add_argument("--top-k", type=int, default=8, help="Number of final chunks to print.")
    parser.add_argument("--candidate-k", type=int, default=40, help="Number of candidates before final selection.")
    parser.add_argument("--dense-only", action="store_true", help="Disable BM25 fusion and use dense vector search only.")
    parser.add_argument("--rerank", action="store_true", help="Rerank candidates with BGE reranker.")
    parser.add_argument("--source", default=None, help="Filter by source metadata.")
    parser.add_argument("--category", default=None, help="Filter by category metadata.")
    parser.add_argument("--document-id", default=None, help="Filter by document_id metadata.")
    parser.add_argument("--include-old", action="store_true", help="Include non-latest document versions.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = get_config()
    # Các filter này mô phỏng metadata filtering trong hệ thống RAG thật.
    filters = {
        "source": args.source,
        "category": args.category,
        "document_id": args.document_id,
    }
    if args.include_old:
        # Khi debug versioning có thể bỏ mặc định is_latest=true để xem cả bản cũ.
        filters["is_latest"] = None

    # Script này là công cụ kiểm thử Phase 5: lấy chunk liên quan trước khi nối với Gemini ở Phase 6.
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

    print(f"Results: {len(results)}")
    for index, result in enumerate(results, start=1):
        print()
        print(format_result(result, index=index))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
