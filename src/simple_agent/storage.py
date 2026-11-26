"""Подключение к Qdrant и загрузка только отсутствующих чанков."""

from collections.abc import Callable

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models
from tqdm.auto import tqdm

from simple_agent.config import Settings


def create_client(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def upload_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: list[dict],
    embedding_factory: Callable[[], Embeddings],
    batch_size: int,
    model_name: str | None = None,
) -> int:
    collection_exists = client.collection_exists(collection_name)
    embeddings = None
    uploaded = 0

    for start in tqdm(range(0, len(chunks), batch_size), desc="Проверка и загрузка чанков"):
        batch = chunks[start : start + batch_size]
        if collection_exists:
            existing = client.retrieve(
                collection_name=collection_name,
                ids=[chunk["id"] for chunk in batch],
                with_payload=False,
                with_vectors=False,
            )
            existing_ids = {str(point.id) for point in existing}
            batch = [chunk for chunk in batch if chunk["id"] not in existing_ids]
        if not batch:
            continue

        # Клиент эмбеддингов создаётся только если есть новые чанки.
        if embeddings is None:
            embeddings = embedding_factory()
        vectors = embeddings.embed_documents([chunk["embedding_text"] for chunk in batch])

        if not collection_exists:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=len(vectors[0]),
                    distance=models.Distance.COSINE,
                ),
            )
            collection_exists = True

        points = []
        for chunk, vector in zip(batch, vectors):
            payload = {
                **chunk["metadata"],
                "text": chunk["text"],
                "embedding_text": chunk["embedding_text"],
            }
            if model_name:
                payload["embedding_model"] = model_name
            points.append(models.PointStruct(id=chunk["id"], vector=vector, payload=payload))

        client.upsert(collection_name=collection_name, points=points, wait=True)
        uploaded += len(points)
    return uploaded
