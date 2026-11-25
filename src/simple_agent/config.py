"""Настройки проекта: пути, модели и отдельные коллекции."""

import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

QWEN_TOKENIZER = "Qwen/Qwen3-Embedding-8B"
CHUNK_NAMESPACE = uuid.UUID("92a5a87c-5f36-4bec-a116-7ecc63cc83b4")
CHUNK_SIZE = 512
SEPARATORS = ["\n\n", "\n", ". ", "; ", " ", ""]
QWEN_VECTOR_SIZE = 4096


@dataclass(frozen=True)
class Settings:
    project_dir: Path
    qdrant_url: str
    qdrant_api_key: str | None
    qwen_collection: str
    qwen_url: str | None
    qwen_api_key: str | None
    qwen_model: str | None
    deepseek_url: str | None = None
    deepseek_api_key: str | None = None
    deepseek_model: str | None = None

    @property
    def data_dir(self) -> Path:
        return self.project_dir / "data"


def load_settings(project_dir: Path | None = None) -> Settings:
    root = (project_dir or Path.cwd()).resolve()
    load_dotenv(root / ".env")
    return Settings(
        project_dir=root,
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
        qwen_collection=os.getenv("QWEN_COLLECTION_NAME", "simple_project_qwen_8B"),
        qwen_url=os.getenv("QWEN_API_URL") or None,
        qwen_api_key=os.getenv("QWEN_API_KEY") or None,
        qwen_model=os.getenv("QWEN_MODEL") or None,
        deepseek_url=os.getenv("DEEPSEEK_API_URL") or None,
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY") or None,
        deepseek_model=os.getenv("DEEPSEEK_MODEL") or None,
    )
