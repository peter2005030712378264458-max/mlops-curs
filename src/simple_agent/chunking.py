"""Разбиение статей, метаданные источников и воспроизводимые UUID5."""

import json
import uuid
from pathlib import Path

from simple_agent.config import CHUNK_NAMESPACE, CHUNK_SIZE, QWEN_TOKENIZER, SEPARATORS


def create_splitter(
    *, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = 0, tokenizer_revision: str | None = None
):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from transformers import AutoTokenizer

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Перекрытие должно быть неотрицательным и меньше размера чанка")

    tokenizer_kwargs = {"revision": tokenizer_revision} if tokenizer_revision else {}
    tokenizer = AutoTokenizer.from_pretrained(QWEN_TOKENIZER, **tokenizer_kwargs)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",
        strip_whitespace=False,
    )


def resolve_source(document, by_slug, by_code):
    if document.get("source_slug"):
        return by_slug[document["source_slug"]]
    if document["code"] == "gk":
        number = int(document["_id"].split("-", 1)[1].split(".", 1)[0])
        part = 1 if number <= 453 else 2 if number <= 1109 else 3 if number <= 1224 else 4
        return by_slug[f"GK-RF-chast-{part}"]
    return by_code[document["code"]]


def build_chunks(corpus_path: Path, sources_path: Path, splitter) -> list[dict]:
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    by_slug = {source["slug"]: source for source in sources}
    by_code = {source["code"]: source for source in sources if source["code"] != "gk"}
    chunks = []

    with corpus_path.open(encoding="utf-8") as corpus:
        for line in corpus:
            if not line.strip():
                continue
            doc = json.loads(line)
            source = resolve_source(doc, by_slug, by_code)
            texts = splitter.split_text(doc["text"])

            for index, text in enumerate(texts):
                id_data = json.dumps(
                    [source["slug"], source["edition"], doc["_id"], index, text],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                chunks.append(
                    {
                        "id": str(uuid.uuid5(CHUNK_NAMESPACE, id_data)),
                        "text": text,
                        "embedding_text": f"{source['name']}\n{doc['title']}\n\n{text}",
                        "metadata": {
                            **source,
                            "document_id": doc["_id"],
                            "title": doc["title"],
                            "chunk_index": index,
                            "chunk_count": len(texts),
                        },
                    }
                )
    return chunks


def load_chunks(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_chunks(chunks: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")


def source_slugs(chunks: list[dict]) -> list[str]:
    return sorted({chunk["metadata"]["slug"] for chunk in chunks})
