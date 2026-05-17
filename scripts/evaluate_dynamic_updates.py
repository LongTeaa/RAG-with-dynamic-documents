from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Dynamic RAG evaluation for user-upload document updates.")
    parser.add_argument("--v1-dir", default="data/user_uploads/evaluation_user/dynamic_policy/v1")
    parser.add_argument("--v2-dir", default="data/user_uploads/evaluation_user/dynamic_policy/v2")
    parser.add_argument("--dataset", default="data/evaluation/dynamic_user_upload_eval.jsonl")
    parser.add_argument("--output-dir", default="data/evaluation/runs/dynamic_user_upload")
    parser.add_argument("--document-id", default="user_dynamic_customer_policy")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--generate", action="store_true", help="Call Gemini generation. Without this flag, run retrieval-only.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip v1/v2 indexing and only run evaluation.")
    parser.add_argument("--no-semantic-breaks", action="store_true", help="Disable semantic chunk breakpoints during sync.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    state_dir = output_dir / "index_state"
    processed_dir = state_dir / "processed"
    chunks_dir = state_dir / "chunks"
    manifest_path = state_dir / "document_manifest.json"
    evaluation_dir = output_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    if not args.skip_sync:
        v1_command = sync_command(
            input_dir=args.v1_dir,
            processed_dir=processed_dir,
            chunks_dir=chunks_dir,
            manifest_path=manifest_path,
            collection=args.collection,
            document_id=args.document_id,
            delete_first=True,
            batch_size=args.batch_size,
            semantic_breaks=not args.no_semantic_breaks,
        )
        timings["sync_v1_seconds"] = run_timed(v1_command, args.dry_run)

        v2_command = sync_command(
            input_dir=args.v2_dir,
            processed_dir=processed_dir,
            chunks_dir=chunks_dir,
            manifest_path=manifest_path,
            collection=args.collection,
            document_id=args.document_id,
            delete_first=False,
            batch_size=args.batch_size,
            semantic_breaks=not args.no_semantic_breaks,
        )
        timings["update_latency_seconds"] = run_timed(v2_command, args.dry_run)

    evaluation_command = [
        sys.executable,
        "scripts/evaluate_system.py",
        "--dataset",
        args.dataset,
        "--chunks-dir",
        str(chunks_dir),
        "--output-dir",
        str(evaluation_dir),
        "--top-k",
        str(args.top_k),
        "--candidate-k",
        str(args.candidate_k),
    ]
    if args.collection:
        evaluation_command.extend(["--collection", args.collection])
    if args.rerank:
        evaluation_command.append("--rerank")
    if not args.generate:
        evaluation_command.append("--retrieval-only")

    timings["evaluation_seconds"] = run_timed(evaluation_command, args.dry_run)
    if args.dry_run:
        return 0

    summary_path = evaluation_dir / "summary.json"
    summary = load_json(summary_path)
    summary.setdefault("averages", {})
    summary["averages"]["dynamic_sync_v1_seconds"] = timings.get("sync_v1_seconds", 0.0)
    summary["averages"]["dynamic_update_latency_seconds"] = timings.get("update_latency_seconds", 0.0)
    summary["averages"]["dynamic_evaluation_seconds"] = timings.get("evaluation_seconds", 0.0)
    summary["dynamic_evaluation"] = {
        "document_id": args.document_id,
        "v1_dir": args.v1_dir,
        "v2_dir": args.v2_dir,
        "dataset": args.dataset,
        "chunks_dir": str(chunks_dir),
        "processed_dir": str(processed_dir),
        "manifest_path": str(manifest_path),
        "mode": "generation" if args.generate else "retrieval_only",
    }
    save_json(summary_path, summary)

    timings_path = output_dir / "timings.json"
    save_json(timings_path, timings)
    print("Dynamic evaluation completed.")
    print(f"Summary: {summary_path}")
    print(f"Timings: {timings_path}")
    return 0


def sync_command(
    input_dir: str | Path,
    processed_dir: str | Path,
    chunks_dir: str | Path,
    manifest_path: str | Path,
    collection: str | None,
    document_id: str,
    delete_first: bool,
    batch_size: int,
    semantic_breaks: bool,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/sync_documents.py",
        "--input-dir",
        str(input_dir),
        "--processed-dir",
        str(processed_dir),
        "--chunks-dir",
        str(chunks_dir),
        "--manifest-path",
        str(manifest_path),
        "--document-id",
        document_id,
        "--batch-size",
        str(batch_size),
        "--force",
    ]
    if collection:
        command.extend(["--collection", collection])
    if delete_first:
        command.extend(["--delete-document-id", document_id])
    if not semantic_breaks:
        command.append("--no-semantic-breaks")
    return command


def run_timed(command: list[str], dry_run: bool) -> float:
    print(" ".join(command))
    if dry_run:
        return 0.0
    started_at = time.perf_counter()
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return time.perf_counter() - started_at


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
