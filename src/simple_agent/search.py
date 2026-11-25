"""Поиск по косинусному сходству и вывод найденных текстов."""

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models


def search_chunks(
    client: QdrantClient,
    collection_name: str,
    embeddings: Embeddings,
    query: str,
    top_k: int = 3,
    *,
    expected_vector_size: int | None = None,
    score_threshold: float | None = None,
    query_filter: models.Filter | None = None,
):
    vector = embeddings.embed_query(query)
    if expected_vector_size is not None and len(vector) != expected_vector_size:
        raise ValueError(
            f"Embedding API вернул {len(vector)} измерений; ожидалось {expected_vector_size}"
        )
    options = {"score_threshold": score_threshold} if score_threshold is not None else {}
    if query_filter is not None:
        options["query_filter"] = query_filter
    return client.query_points(
        collection_name=collection_name,
        query=vector,
        limit=top_k,
        with_payload=True,
        **options,
    ).points


def print_results(points) -> None:
    for index, point in enumerate(points, start=1):
        payload = point.payload or {}
        print(f"\n{'=' * 80}")
        print(f"{index}. Косинусное сходство: {point.score:.4f}")
        print(f"Статья: {payload.get('title', '')}")
        print(f"Редакция: {payload.get('edition', '')}")
        print(f"Чанк: {payload.get('chunk_index', '')}")
        print(f"\n{payload.get('text', '')}")
