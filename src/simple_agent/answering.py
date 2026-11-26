"""RAG: только Qwen 4096 / cosine → документы → ответ DeepSeek."""

import json
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from qdrant_client import QdrantClient, models

from simple_agent.config import QWEN_VECTOR_SIZE, Settings
from simple_agent.embeddings import create_embeddings
from simple_agent.generation import create_chat_model
from simple_agent.prompts import ANSWER_PROMPT
from simple_agent.search import search_chunks

INSUFFICIENT_DOCUMENTS = (
    "В коллекции не найдено подходящих фрагментов с текстом. Данных для ответа недостаточно."
)


@dataclass
class Answer:
    text: str
    sources: list[dict]


def validate_qwen_collection(client: QdrantClient, settings: Settings) -> None:
    vectors = client.get_collection(settings.qwen_collection).config.params.vectors
    if not isinstance(vectors, models.VectorParams):
        raise ValueError("Для ответа нужна коллекция Qwen с одним безымянным dense-вектором")
    if vectors.size != QWEN_VECTOR_SIZE or vectors.distance != models.Distance.COSINE:
        raise ValueError(
            f"Коллекция {settings.qwen_collection}: размер {vectors.size}, метрика {vectors.distance}. "
            f"Для ответа требуется Qwen {QWEN_VECTOR_SIZE} / Cosine."
        )


def answer_question(
    settings: Settings,
    client: QdrantClient,
    question: str,
    top_k: int = 5,
    min_score: float | None = None,
) -> Answer:
    validate_qwen_collection(client, settings)
    embeddings = create_embeddings(settings, batch_size=1)
    points = search_chunks(
        client,
        settings.qwen_collection,
        embeddings,
        question,
        top_k,
        expected_vector_size=QWEN_VECTOR_SIZE,
        score_threshold=min_score,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="embedding_model",
                    match=models.MatchValue(value=settings.qwen_model),
                ),
            ]
        ),
    )

    sources = []
    for point in points:
        payload = point.payload or {}
        if not payload.get("text", "").strip():
            continue
        sources.append(
            {
                "reference": len(sources) + 1,
                "chunk_id": str(point.id),
                "title": payload.get("title", ""),
                "slug": payload.get("slug", ""),
                "edition": payload.get("edition", ""),
                "document_id": payload.get("document_id", ""),
                "chunk_index": payload.get("chunk_index"),
                "cosine": point.score,
                "text": payload["text"],
            }
        )
    if not sources:
        return Answer(INSUFFICIENT_DOCUMENTS, [])

    chain = ANSWER_PROMPT | create_chat_model(settings) | StrOutputParser()
    text = chain.invoke(
        {
            "question": question,
            "context": json.dumps(sources, ensure_ascii=False),
        }
    )
    return Answer(text, sources)


def print_answer(answer: Answer) -> None:
    print(answer.text)
    if answer.sources:
        print("\nНайденные источники:")
        for source in answer.sources:
            print(
                f"[{source['reference']}] {source['title']} — {source['edition']}; "
                f"чанк {source['chunk_index']}; cosine {source['cosine']:.4f}"
            )
