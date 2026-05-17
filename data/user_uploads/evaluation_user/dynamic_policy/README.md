# Dynamic User Upload Demo

This folder contains one logical user-uploaded document with two controlled versions for Dynamic RAG evaluation.

- `v1/customer_policy.json`: initial version.
- `v2/customer_policy.json`: updated version with the same `document_id`.

Both files use:

```text
document_id = user_dynamic_customer_policy
source = user
user_id = evaluation_user
category = dynamic-evaluation
```

Changed facts:

| Field | Version 1 | Version 2 |
|---|---:|---:|
| Refund policy | 7 ngay | 14 ngay |
| Pro price | 199.000 dong | 249.000 dong |
| Support owner | An | Binh |
| Enterprise SLA | 98,5% uptime | 99,9% uptime |

Suggested evaluation flow:

```powershell
python scripts/evaluate_dynamic_updates.py --output-dir data/evaluation/runs/dynamic_user_upload
```

The script indexes v1, indexes v2 with the same `document_id`, measures `dynamic_update_latency_seconds`, then evaluates `data/evaluation/dynamic_user_upload_eval.jsonl`.

For answer-level leakage metrics, call Gemini generation:

```powershell
python scripts/evaluate_dynamic_updates.py --generate --output-dir data/evaluation/runs/dynamic_user_upload_e2e
```

After indexing version 2, fill `relevant_chunk_ids` in `data/evaluation/dynamic_user_upload_eval.jsonl` with the actual v2 chunk id if you want chunk-level precision in addition to document-level evaluation.
