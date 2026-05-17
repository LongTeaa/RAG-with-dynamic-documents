# Evaluation Dataset

Use `eval_dataset.jsonl` as the default evaluation set for `scripts/evaluate_system.py`.
The current default dataset is a real Static RAG evaluation set built from the indexed VnExpress documents in `data/raw/vnexpress` and `data/chunks`.

Each line is one JSON object:

```json
{
  "question": "Robot KAI của Kinetix AI có bao nhiêu điểm cảm biến xúc giác?",
  "ground_truth": "Robot KAI có 18.000 điểm cảm biến xúc giác.",
  "relevant_chunk_ids": ["vn_khc_20260503_68936_v1_c0000_e254ef70333f"],
  "relevant_document_ids": ["vn_khc_20260503_68936"],
  "filters": {"source": "vnexpress"},
  "metadata": {"type": "static_raw_corpus", "dataset": "vnexpress_static"}
}
```

Only `question` is required. Add `ground_truth` to score answer quality, and add `relevant_chunk_ids` or `relevant_document_ids` to score retrieval Hit Rate, MRR, Context Precision, and Context Recall.

Files:

- `eval_dataset.jsonl`: default evaluation dataset, currently the VnExpress Static RAG set.
- `vnexpress_static_eval.jsonl`: named copy of the same Static RAG set.
- `eval_dataset.example.jsonl`: small synthetic example for checking the file format only.

Common commands:

```powershell
python scripts/evaluate_system.py --retrieval-only
python scripts/evaluate_system.py --dataset data/evaluation/vnexpress_static_eval.jsonl --retrieval-only
python scripts/evaluate_system.py --rerank --ragas
python scripts/evaluate_system.py --dataset data/evaluation/eval_dataset.jsonl --output-dir data/evaluation/runs/manual
```

To run RAGAS with an OpenAI LLM judge, add these values to `.env`:

```dotenv
OPENAI_API_KEY=your_openai_key
OPENAI_JUDGE_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
RAGAS_BATCH_SIZE=4
```

Then run:

```powershell
python scripts/evaluate_system.py --dataset data/evaluation/vnexpress_static_eval.jsonl --rerank --ragas --output-dir data/evaluation/runs/vnexpress_static_ragas
```

Dynamic user-upload evaluation:

```powershell
python scripts/evaluate_dynamic_updates.py --output-dir data/evaluation/runs/dynamic_user_upload
python scripts/evaluate_dynamic_updates.py --generate --output-dir data/evaluation/runs/dynamic_user_upload_e2e
```

Important dynamic metrics:

- `freshness_accuracy`: whether the retrieved context uses the expected latest version, and when generation is enabled, whether the answer contains `new_answer`.
- `old_answer_leakage`: whether the answer still contains stale values from the previous version. Lower is better.
- `dynamic_update_latency_seconds`: time to process and index v2 after v1.
