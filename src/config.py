from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)


@dataclass(frozen=True)
class AppConfig:
    gemini_api_key: str
    gemini_model: str
    qdrant_url: str
    qdrant_api_key: str | None
    qdrant_grpc_port: int
    qdrant_collection: str
    embedding_model: str
    reranker_model: str
    log_level: str
    qdrant_timeout_seconds: int


def get_config() -> AppConfig:
    load_env()
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    return AppConfig(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").strip(),
        qdrant_api_key=qdrant_api_key,
        qdrant_grpc_port=int(os.getenv("QDRANT_GRPC_PORT", "6334")),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "dynamic_rag_chunks").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip(),
        qdrant_timeout_seconds=int(os.getenv("QDRANT_TIMEOUT_SECONDS", "10")),
    )
