# Dynamic RAG with Document Updates

> Hệ thống Retrieval-Augmented Generation (RAG) có khả năng cập nhật tài liệu động, hỗ trợ ingestion, semantic chunking, embedding, incremental indexing, hybrid retrieval, reranking, generation có citation và đánh giá chất lượng end-to-end.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-DC244C?style=flat-square)
![Gemini](https://img.shields.io/badge/LLM-Gemini_2.5_Flash-4285F4?style=flat-square)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS-6A5ACD?style=flat-square)

## Tổng Quan

Dynamic RAG with Document Updates là một dự án xây dựng pipeline RAG hoàn chỉnh, tập trung vào bài toán tài liệu thay đổi liên tục. Thay vì rebuild toàn bộ index mỗi khi có tài liệu mới hoặc tài liệu cũ bị sửa, hệ thống sử dụng cơ chế versioning, content hash và incremental indexing để chỉ xử lý phần dữ liệu thay đổi.

Dự án phù hợp cho các use case như trợ lý hỏi đáp trên kho tài liệu nội bộ, tài liệu chính sách, quy trình vận hành, knowledge base doanh nghiệp, hoặc bất kỳ hệ thống nào cần câu trả lời có căn cứ, có citation và luôn bám theo phiên bản tài liệu mới nhất.

## Tính Năng Chính

- Ingest tài liệu từ nhiều định dạng: `PDF`, `DOCX`, `TXT`, `MD`, `JSON`.
- Hỗ trợ OCR cho PDF scan thông qua Tesseract.
- Tiền xử lý văn bản và metadata trước khi index.
- Semantic chunking với BGE-M3, có kiểm soát `min_tokens`, `max_tokens` và overlap.
- Embedding local bằng `BAAI/bge-m3`.
- Vector database Qdrant chạy bằng Docker.
- Incremental update theo `document_id`, `version`, `content_hash` và `is_latest`.
- Hybrid retrieval kết hợp dense vector search và BM25/RRF.
- Reranking tùy chọn bằng `BAAI/bge-reranker-v2-m3`.
- Generation bằng Gemini, trả lời có citation.
- Giao diện Streamlit cho chat, upload, update và delete tài liệu.
- Evaluation pipeline với local metrics và tùy chọn RAGAS.

## Kiến Trúc

```mermaid
flowchart TD
    %% Offline pipeline: prepare, version, chunk, embed and index documents.
    subgraph Offline[Offline / Dynamic Update Pipeline]
        direction TB
        Source[Data Sources<br/>PDF, DOCX, TXT, Web, DB] --> ChangeDetect{Change Detection<br/>Event / Polling}
        ChangeDetect --> Delta[Content Hash<br/>Delta Detection]
        Delta --> Ingest[1. Document Ingestion<br/>& Preprocessing]
        Ingest --> VersionStore[(Metadata / Version Store<br/>document_id, version, content_hash, is_latest)]
        Ingest --> Chunking[2. Semantic Chunking]
        VersionStore -. metadata .-> Chunking
        Chunking --> Embedding[3. BGE-M3 Embedding]
        Embedding --> Indexing[4. Incremental Indexing]
        Indexing --> VectorDB[(Qdrant Vector Index)]
        Chunking --> TextIndex[(Chunk Text Store<br/>BM25 Index)]
    end

    %% Online pipeline: retrieve grounded context and generate cited answer.
    subgraph Online[Online / Query Pipeline]
        direction TB
        User([User Question]) --> Retrieval[5. Hybrid Retrieval<br/>Dense Search + BM25 + Metadata Filter]
        VectorDB <-->|dense semantic search| Retrieval
        TextIndex <-->|keyword search| Retrieval
        VersionStore -. latest/version filters .-> Retrieval
        Retrieval --> Rerank[6. Re-ranking<br/>optional BGE reranker]
        Rerank --> Context[7. Context Augmentation<br/>Prompt + Source Metadata]
        Context --> LLM[8. LLM Generation<br/>Gemini + Citation]
        LLM --> Answer[Grounded Answer<br/>with Citations]
    end

    style Offline fill:#f8f9fa,stroke:#404040,stroke-width:1px
    style Online fill:#e8f4ff,stroke:#1b6ca8,stroke-width:1px
    style ChangeDetect fill:#fff,stroke:#d93025,stroke-dasharray:5 5,color:#d93025
    style Delta fill:#fff4e5,stroke:#f29900
    style VersionStore fill:#eef7ee,stroke:#2e7d32
    style VectorDB fill:#fff9c4,stroke:#fbc02d
    style TextIndex fill:#f3e8ff,stroke:#7e57c2
    style Answer fill:#e8f5e9,stroke:#2e7d32
```

Hệ thống gồm hai luồng chính:

- Offline pipeline: tài liệu được ingest, làm sạch, chia chunk, embedding và index vào Qdrant.
- Online pipeline: câu hỏi người dùng được retrieve theo dense/sparse search, rerank nếu bật, sau đó Gemini sinh câu trả lời dựa trên context đã truy xuất.

## Tech Stack

| Thành phần | Công nghệ |
| --- | --- |
| Language | Python |
| App UI | Streamlit |
| LLM | Gemini 2.5 Flash |
| Embedding | BAAI/bge-m3 |
| Reranker | BAAI/bge-reranker-v2-m3 |
| Vector Database | Qdrant |
| Retrieval | Dense Search, BM25, RRF, metadata filtering |
| Evaluation | RAGAS, custom retrieval/generation metrics |
| Deployment local | Docker Compose |

## Cấu Trúc Thư Mục

```text
.
├── app/
│   └── streamlit_app.py              # Giao diện demo: chat, upload, update, delete
├── data/
│   ├── evaluation/                   # Dataset và output đánh giá
│   ├── raw/                          # Tài liệu gốc của system corpus
│   ├── processed/                    # Tài liệu đã xử lý và manifest versioning
│   ├── chunks/                       # Chunk JSON trước khi index
│   └── user_uploads/                 # Tài liệu người dùng upload qua UI
├── notebooks/
│   └── crawl_data.ipynb
├── scripts/
│   ├── check_qdrant.py               # Kiểm tra kết nối Qdrant
│   ├── ingest_documents.py           # Ingest tài liệu thô
│   ├── build_chunks.py               # Build semantic chunks
│   ├── index_chunks.py               # Index chunks vào Qdrant
│   ├── sync_documents.py             # Đồng bộ incremental end-to-end
│   ├── query_chunks.py               # Test retrieval
│   ├── ask.py                        # Chạy RAG end-to-end từ CLI
│   ├── evaluate_system.py            # Đánh giá hệ thống
│   └── evaluate_dynamic_updates.py   # Đánh giá kịch bản update tài liệu động
├── src/
│   ├── chunking/                     # Semantic chunker và schema
│   ├── database/                     # Qdrant manager
│   ├── embedding/                    # BGE embedder
│   ├── evaluation/                   # Metrics, pipeline, RAGAS runner
│   ├── generation/                   # Prompt template và Gemini generator
│   ├── ingestion/                    # Loader, preprocessor, versioning
│   ├── retrieval/                    # Hybrid retriever, reranker, schema
│   └── config.py                     # Cấu hình ứng dụng
├── docker-compose.yml
├── main.py                           # Entry point chạy Streamlit
├── requirements.txt
├── .env.example
└── README.md
```

## Yêu Cầu Hệ Thống

- Python 3.10 trở lên.
- Docker và Docker Compose.
- Gemini API key.
- RAM khuyến nghị từ 8 GB trở lên, tốt hơn nếu chạy embedding/reranker local trên GPU.
- Tesseract OCR nếu cần xử lý PDF scan.

## Cài Đặt

### 1. Clone repository

```bash
git clone <repository-url>
cd rag_with_dynamic_documents
```

### 2. Tạo môi trường Python

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Cài dependencies

```bash
pip install -r requirements.txt
```

### 4. Cấu hình biến môi trường

```bash
cp .env.example .env
```

Cập nhật các giá trị quan trọng trong `.env`:

```env
GEMINI_API_KEY=YOUR_KEY_HERE
GEMINI_MODEL=gemini-2.5-flash
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=dynamic_rag_chunks
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

Nếu dùng RAGAS với OpenAI judge, cấu hình thêm:

```env
OPENAI_API_KEY=YOUR_OPENAI_KEY_HERE
OPENAI_JUDGE_MODEL=gpt-4o-mini
```

### 5. Khởi động Qdrant

```bash
docker compose up -d
```

Kiểm tra kết nối:

```bash
python scripts/check_qdrant.py
```

Qdrant dashboard/API mặc định chạy tại:

```text
http://localhost:6333
```

## Quick Start

### Cách 1: Chạy toàn bộ pipeline đồng bộ tài liệu

Đặt tài liệu nguồn vào `data/raw/`, sau đó chạy:

```bash
python scripts/sync_documents.py --input-dir data/raw --force
```

Lệnh này sẽ:

- đọc tài liệu từ `data/raw`;
- tạo/cập nhật manifest versioning;
- lưu processed JSON vào `data/processed`;
- build chunks vào `data/chunks`;
- embedding bằng BGE-M3;
- upsert chunks vào Qdrant;
- đánh dấu version cũ là `is_latest=false` khi có phiên bản mới.

### Cách 2: Chạy từng bước

```bash
python scripts/ingest_documents.py --input-dir data/raw --output-dir data/processed
python scripts/build_chunks.py --input-dir data/processed --output-dir data/chunks
python scripts/index_chunks.py --chunks-dir data/chunks
```

### Cách 3: Chạy giao diện Streamlit

```bash
python main.py
```

Hoặc:

```bash
streamlit run app/streamlit_app.py
```

Ứng dụng mặc định chạy tại:

```text
http://127.0.0.1:8501
```

## Sử Dụng CLI

### Truy vấn retrieval không gọi LLM

```bash
python scripts/query_chunks.py "Nội dung chính của tài liệu là gì?" --top-k 5 --candidate-k 30
```

Bật reranker:

```bash
python scripts/query_chunks.py "Quy định mới nhất là gì?" --rerank
```

Lọc theo metadata:

```bash
python scripts/query_chunks.py "Chính sách hoàn tiền thế nào?" --source user --category demo
```

### Hỏi đáp end-to-end với Gemini

```bash
python scripts/ask.py "Tóm tắt các điểm quan trọng trong tài liệu" --top-k 6 --rerank
```

Chỉ xem prompt/context, không gọi Gemini:

```bash
python scripts/ask.py "Tài liệu nói gì về điều kiện áp dụng?" --dry-run
```

### Xóa tài liệu khỏi Qdrant

```bash
python scripts/index_chunks.py --delete-document-id <document_id>
```

Hoặc dùng luồng sync:

```bash
python scripts/sync_documents.py --delete-document-id <document_id>
```

## Dynamic Document Updates

Cơ chế cập nhật tài liệu động là trọng tâm của dự án.

Mỗi tài liệu được quản lý bằng các trường metadata chính:

| Trường | Ý nghĩa |
| --- | --- |
| `document_id` | Định danh ổn định của tài liệu |
| `version` | Phiên bản tài liệu |
| `content_hash` | Hash nội dung để phát hiện thay đổi |
| `source` | Nguồn tài liệu, ví dụ `system` hoặc `user` |
| `category` | Nhóm/chủ đề tài liệu |
| `is_latest` | Cờ xác định version mới nhất |
| `update_timestamp` | Thời điểm cập nhật |

Khi tài liệu thay đổi:

1. Hệ thống tính lại `content_hash`.
2. Nếu hash không đổi, bỏ qua để tránh re-index không cần thiết.
3. Nếu hash thay đổi, tạo version mới.
4. Chunk và embedding version mới được upsert vào Qdrant.
5. Các chunk version cũ được giữ lại nhưng đánh dấu `is_latest=false`.
6. Retrieval mặc định chỉ lấy các chunk mới nhất.

## Streamlit Demo

Giao diện demo hỗ trợ:

- Chat với tài liệu đã index.
- Chọn phạm vi truy vấn: `All`, `System`, `User`.
- Chọn chế độ retrieval: `Fast` hoặc `Quality`.
- Upload tài liệu mới.
- Update tài liệu bằng file mới hoặc chỉnh trực tiếp extracted text.
- Hard delete tài liệu khỏi local storage và Qdrant.
- Xem citation của từng câu trả lời.

## OCR Cho PDF Scan

Nếu tài liệu PDF không có text layer, có thể bật OCR:

```bash
python scripts/ingest_documents.py --input-dir data/raw --ocr-pdf --ocr-language vie+eng
```

Nếu Tesseract không nằm trong `PATH`, truyền đường dẫn trực tiếp:

```bash
python scripts/ingest_documents.py --ocr-pdf --tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

Hoặc cấu hình trong `.env`:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

## Evaluation

### Đánh giá hệ thống

Dataset mặc định:

```text
data/evaluation/eval_dataset.jsonl
```

Chạy retrieval-only:

```bash
python scripts/evaluate_system.py --retrieval-only
```

Chạy end-to-end generation:

```bash
python scripts/evaluate_system.py --top-k 6 --candidate-k 30 --rerank
```

Chạy thêm RAGAS:

```bash
python scripts/evaluate_system.py --ragas
```

### Đánh giá dynamic update

```bash
python scripts/evaluate_dynamic_updates.py --rerank
```

Chạy có gọi Gemini generation:

```bash
python scripts/evaluate_dynamic_updates.py --rerank --generate
```

## Gợi Ý Quy Trình Làm Việc

1. Đưa tài liệu gốc vào `data/raw`.
2. Chạy `docker compose up -d` để bật Qdrant.
3. Chạy `python scripts/sync_documents.py --force`.
4. Kiểm tra retrieval bằng `scripts/query_chunks.py`.
5. Kiểm tra hỏi đáp bằng `scripts/ask.py`.
6. Chạy app bằng `python main.py`.
7. Đánh giá chất lượng bằng `scripts/evaluate_system.py`.

## Cấu Hình Quan Trọng

| Biến môi trường | Mặc định | Mô tả |
| --- | --- | --- |
| `GEMINI_API_KEY` | rỗng | API key dùng cho Gemini |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model sinh câu trả lời |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant REST endpoint |
| `QDRANT_API_KEY` | rỗng | API key nếu dùng Qdrant Cloud |
| `QDRANT_COLLECTION` | `dynamic_rag_chunks` | Collection lưu chunks |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Model embedding |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Model reranker |
| `QDRANT_TIMEOUT_SECONDS` | `10` | Timeout gọi Qdrant |
| `RAGAS_BATCH_SIZE` | `4` | Batch size cho RAGAS |
| `TESSERACT_CMD` | rỗng | Đường dẫn Tesseract nếu cần OCR |

## Troubleshooting

### Qdrant offline

Kiểm tra container:

```bash
docker compose ps
docker compose up -d
```

Sau đó chạy:

```bash
python scripts/check_qdrant.py
```

### Thiếu Gemini API key

Đảm bảo `.env` có:

```env
GEMINI_API_KEY=...
```

Nếu chỉ muốn kiểm tra retrieval mà chưa gọi Gemini, dùng `--dry-run` hoặc `scripts/query_chunks.py`.

### Lần chạy đầu tải model lâu

`BAAI/bge-m3` và `BAAI/bge-reranker-v2-m3` sẽ được tải từ Hugging Face trong lần đầu sử dụng. Nếu model private/rate limit, cấu hình:

```env
HF_TOKEN=...
```

### PDF scan không có nội dung

Bật OCR bằng `--ocr-pdf` và cài Tesseract. Với tài liệu tiếng Việt, dùng `--ocr-language vie+eng`.
