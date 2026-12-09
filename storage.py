"""Persist extracted chunks and metadata locally for the Flask interface."""
from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_PATH = DATA_DIR / "active_chunks.json"
METADATA_PATH = DATA_DIR / "document_metadata.json"


def save_index(chunks: list[dict], metadata: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index() -> tuple[list[dict], dict]:
    if not CHUNKS_PATH.exists():
        return [], {}
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    return chunks, metadata
