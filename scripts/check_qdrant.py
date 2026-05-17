from __future__ import annotations

import sys
from pathlib import Path

from qdrant_client import QdrantClient

# Them duong dan goc vao sys.path de import module src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.config import get_config


def main() -> int:
    config = get_config()
    client = QdrantClient(
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        timeout=config.qdrant_timeout_seconds,
    )

    try:
        collections = client.get_collections().collections
    except Exception as exc:
        print("Qdrant connection failed")
        print(f"Error: {exc}")
        return 1

    print("Qdrant connection OK")
    print(f"Endpoint: {config.qdrant_url}")
    if collections:
        print("Collections:")
        for item in collections:
            print(f"- {item.name}")
    else:
        print("Collections: none")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
