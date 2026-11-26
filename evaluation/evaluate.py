"""Оценка текущей коллекции Qwen, сравнение с BGE и сравнение чанкинга."""

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[1]


def metrics(ranked_ids: list[str], relevant_ids: list[str], k: int) -> dict[str, float]:
    """Ранги — исходные позиции чанков. Повтор статьи не приносит новых баллов."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Для запроса нужны непустые relevant_document_ids")
    found = set()
    gains = []
    first = 0
    for rank, document_id in enumerate(ranked_ids[:k], 1):
        hit = document_id in relevant and document_id not in found
        gains.append(int(hit))
        if hit:
            found.add(document_id)
            first = first or rank
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return {
        "hit_rate": float(bool(found)),
        "recall": len(found) / len(relevant),
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal,
    }


def dense_cosine_size(client, collection):
    config = client.get_collection(collection).config.params.vectors
    if not isinstance(config, models.VectorParams) or config.distance != models.Distance.COSINE:
        raise ValueError(f"{collection}: требуется один безымянный dense-вектор с метрикой Cosine")
    return config.size


def read_inventory(client, collection, *, embedding_model=None):
    size = dense_cosine_size(client, collection)
    inventory = {}
    offset = None
    payload_fields = ["document_id", "embedding_text"]
    if embedding_model is not None:
        payload_fields.append("embedding_model")
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_vectors=False,
            with_payload=payload_fields,
        )
        for point in points:
            payload = point.payload or {}
            if not payload.get("document_id"):
                raise ValueError(
                    f"{collection}: в payload точки {point.id} отсутствует document_id"
                )
            if embedding_model is not None and payload.get("embedding_model") != embedding_model:
                raise ValueError(f"{collection}: модель точки {point.id} не совпадает с QWEN_MODEL")
            text = payload.get("embedding_text")
            if text is None:
                raise ValueError(
                    f"{collection}: в payload отсутствует embedding_text; нельзя проверить одинаковый корпус"
                )
            digest = hashlib.sha256(text.encode()).hexdigest()
            inventory[str(point.id)] = (str(payload["document_id"]), digest)
        if offset is None:
            break
    if not inventory:
        raise ValueError(f"Коллекция {collection} пуста")
    return size, inventory


def check_chunk_inventory(variant, collection, inventory):
    path = ROOT / f"data/preprocessed/chunks-{variant}.json"
    if not path.is_file():
        raise ValueError(f"Нет {path.relative_to(ROOT)}. Восстанови файлы командой dvc pull.")
    contents = path.read_bytes()
    expected = {
        chunk["id"]: (
            chunk["metadata"]["document_id"],
            hashlib.sha256(chunk["embedding_text"].encode()).hexdigest(),
        )
        for chunk in json.loads(contents)
    }
    if inventory != expected:
        raise ValueError(
            f"{collection}: индекс отличается от {path.name}. "
            "Загрузи этот вариант чанков в отдельную новую коллекцию."
        )
    return hashlib.sha256(contents).hexdigest()


def api_vectors(url, key, model, questions):
    with OpenAI(base_url=url, api_key=key or "not-needed", timeout=120) as client:
        response = client.embeddings.create(model=model, input=questions, encoding_format="float")
    ordered = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in ordered] != list(range(len(questions))):
        raise ValueError("API вернул неполный набор эмбеддингов запросов")
    return [item.embedding for item in ordered]


def query_vectors(provider, questions, cache_path, refresh=False):
    if provider == "qwen":
        url, key, model = (
            os.getenv(name) for name in ("QWEN_API_URL", "QWEN_API_KEY", "QWEN_MODEL")
        )
        if not all((url, key, model)):
            raise ValueError("Для Qwen заполни QWEN_API_URL, QWEN_API_KEY, QWEN_MODEL в .env")
    else:
        url = os.getenv("EVAL_BGE_API_URL")
        key = os.getenv("EVAL_BGE_API_KEY")
        model = os.getenv("EVAL_BGE_MODEL", "BAAI/bge-m3")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    keys = [
        hashlib.sha256(
            json.dumps([provider, url, model, q], ensure_ascii=False).encode()
        ).hexdigest()
        for q in questions
    ]
    missing = [i for i, cache_key in enumerate(keys) if refresh or cache_key not in cache]
    print(
        f"{provider}: запросов в кеше {len(questions) - len(missing)}, нужно закодировать {len(missing)}",
        flush=True,
    )
    if missing:
        texts = [questions[i] for i in missing]
        if provider == "qwen" or url:
            vectors = api_vectors(url, key, model, texts)
        else:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "Для тестовых вопросов BGE нужен sentence-transformers в окружении оценки "
                    "либо EVAL_BGE_API_URL. См. evaluation/README.md. Векторы документов не пересчитываются."
                ) from error
            encoder = SentenceTransformer(model)
            vectors = encoder.encode(
                texts,
                batch_size=16,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).tolist()
        cache.update({keys[i]: vector for i, vector in zip(missing, vectors)})
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cache))
        temporary.replace(cache_path)
    return [cache[cache_key] for cache_key in keys]


def evaluate(client, collection, queries, vectors, size, *, query_filter=None):
    rows = []
    for query, vector in zip(queries, vectors):
        if len(vector) != size:
            raise ValueError(
                f"{collection}: размер вектора запроса {len(vector)}, коллекция ожидает {size}"
            )
        points = client.query_points(
            collection_name=collection,
            query=vector,
            limit=10,
            query_filter=query_filter,
            search_params=models.SearchParams(exact=True),
            with_payload=["document_id"],
            with_vectors=False,
        ).points
        ranked = [str((point.payload or {}).get("document_id", "")) for point in points]
        scores = {str(k): metrics(ranked, query["relevant_document_ids"], k) for k in (1, 5, 10)}
        rows.append(
            {
                "query_id": query["id"],
                "question": query["question"],
                "category": query["category"],
                "relevant_document_ids": query["relevant_document_ids"],
                "ranked_document_ids": ranked,
                "metrics": scores,
            }
        )
    return rows


def mean_metric(rows, k, name):
    return statistics.mean(row["metrics"][str(k)][name] for row in rows)


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ROOT / "evaluation/queries.json")
    parser.add_argument(
        "--qwen-collection", default=os.getenv("QWEN_COLLECTION_NAME", "simple_project_qwen_8B")
    )
    parser.add_argument(
        "--bge-collection", default=os.getenv("BGE_COLLECTION_NAME", "simple_agent")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--qwen-only", action="store_true", help="Оценить существующую Qwen-коллекцию"
    )
    mode.add_argument("--qwen-chunking", choices=("both", "baseline", "overlap"))
    parser.add_argument("--baseline-collection", default="coursework_qwen_baseline")
    parser.add_argument("--overlap-collection", default="coursework_qwen_overlap")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "evaluation/results/query_vectors.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/results/report.json")
    parser.add_argument("--allow-different-corpora", action="store_true")
    parser.add_argument("--refresh-query-cache", action="store_true")
    args = parser.parse_args()
    query_file = args.queries.read_bytes()
    dataset = json.loads(query_file)
    queries = dataset["queries"]
    if not queries or len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Нужен непустой набор вопросов с уникальными ID")
    embedding_model = os.getenv("QWEN_MODEL")
    if (args.qwen_only or args.qwen_chunking) and not embedding_model:
        raise ValueError("Для оценки Qwen укажи QWEN_MODEL в .env")
    if args.qwen_only:
        collections = {"qwen": args.qwen_collection}
    elif args.qwen_chunking:
        if args.baseline_collection == args.overlap_collection:
            raise ValueError("Для вариантов чанкинга нужны отдельные коллекции")
        collections = {"baseline": args.baseline_collection, "overlap": args.overlap_collection}
        if args.qwen_chunking != "both":
            collections = {args.qwen_chunking: collections[args.qwen_chunking]}
    else:
        collections = {"bge": args.bge_collection, "qwen": args.qwen_collection}
        if args.qwen_collection == args.bge_collection:
            raise ValueError("Для сравнения нужны две разные коллекции")
    print(
        f"Вопросов: {len(queries)}. Оценка статей по top-10 чанков; документы в БД только читаются.",
        flush=True,
    )
    client = QdrantClient(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        api_key=os.getenv("QDRANT_API_KEY") or None,
    )
    try:
        inventories = {}
        sizes = {}
        query_filter = None
        if args.qwen_only:
            collection = args.qwen_collection
            if not client.collection_exists(collection):
                raise ValueError(
                    f"Коллекция {collection} отсутствует в Qdrant. Проверь QWEN_COLLECTION_NAME и QDRANT_URL."
                )
            sizes["qwen"] = dense_cosine_size(client, collection)
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="embedding_model",
                        match=models.MatchValue(value=embedding_model),
                    )
                ]
            )
            if not client.count(
                collection_name=collection, count_filter=query_filter, exact=True
            ).count:
                raise ValueError(
                    f"В коллекции {collection} нет точек с embedding_model={embedding_model}"
                )
            report = {"comparison": "qwen_only", "embedding_model": embedding_model}
        elif args.qwen_chunking:
            chunk_hashes = {}
            for name, collection in collections.items():
                if not client.collection_exists(collection):
                    raise ValueError(
                        f"Нет коллекции {collection}. Укажи коллекцию с загруженным вариантом {name}."
                    )
                inventories[name] = read_inventory(
                    client, collection, embedding_model=embedding_model
                )
                chunk_hashes[name] = check_chunk_inventory(name, collection, inventories[name][1])
            report = {
                "comparison": "qwen_chunking",
                "embedding_model": embedding_model,
                "chunk_sha256": chunk_hashes,
            }
        else:
            inventories = {
                name: read_inventory(client, collection) for name, collection in collections.items()
            }
            same_corpus = inventories["qwen"][1] == inventories["bge"][1]
            if not same_corpus:
                message = "Коллекции содержат разные ID чанков или embedding_text. Это сравнение двух индексов, а не только моделей."
                if not args.allow_different_corpora:
                    raise ValueError(message + " Для явного продолжения: --allow-different-corpora")
                print("ПРЕДУПРЕЖДЕНИЕ: " + message, flush=True)
            report = {"same_corpus": same_corpus}
        if args.qwen_only or args.qwen_chunking:
            report.update(
                dataset_file=args.queries.name,
                dataset_sha256=hashlib.sha256(query_file).hexdigest(),
            )
            corpus_key = "dataset_corpus_sha256" if args.qwen_only else "corpus_sha256"
            report[corpus_key] = dataset.get("corpus_sha256")
        expected = {doc for q in queries for doc in q["relevant_document_ids"]}
        for name, (size, inventory) in inventories.items():
            sizes[name] = size
            present = {document_id for document_id, _ in inventory.values()}
            absent = expected - present
            if absent:
                raise ValueError(
                    f"{name}: отсутствуют эталонные статьи: {', '.join(sorted(absent))}"
                )
        results = {}
        questions = [q["question"] for q in queries]
        embeddings = {}
        # Сначала BGE: отсутствие локальной библиотеки не вызывает платных запросов Qwen.
        for name, collection in collections.items():
            provider = "qwen" if args.qwen_chunking else name
            if provider not in embeddings:
                embeddings[provider] = query_vectors(
                    provider, questions, args.cache, args.refresh_query_cache
                )
            results[name] = evaluate(
                client,
                collection,
                queries,
                embeddings[provider],
                sizes[name],
                query_filter=query_filter,
            )
    finally:
        client.close()

    print("\nВариант / коллекция                  Hit@1   Hit@5   Recall@5  MRR@10  nDCG@10")
    summary = {}
    for name, rows in results.items():
        values = [
            mean_metric(rows, k, metric)
            for k, metric in (
                (1, "hit_rate"),
                (5, "hit_rate"),
                (5, "recall"),
                (10, "mrr"),
                (10, "ndcg"),
            )
        ]
        summary[name] = dict(zip(("hit@1", "hit@5", "recall@5", "mrr@10", "ndcg@10"), values))
        print(
            f"{name + ' / ' + collections[name]:<36}"
            + " ".join(f"{value:>8.3f}" for value in values)
        )
    print("\nRecall@5 по категориям:")
    print(f"{'Категория':<22} {'Вопросов':>8}" + "".join(f" {name:>8}" for name in results))
    for category in sorted({q["category"] for q in queries}):
        subsets = {
            name: [row for row in rows if row["category"] == category]
            for name, rows in results.items()
        }
        count = sum(q["category"] == category for q in queries)
        print(
            f"{category:<22} {count:>8}"
            + "".join(f" {mean_metric(rows, 5, 'recall'):>8.3f}" for rows in subsets.values())
        )
    report.update(collections=collections, summary=summary, queries=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"\nПодробный отчёт: {args.output}")
    print(
        "Чем выше метрики, тем лучше. Статьи размечены вручную; полнота конкретного фрагмента и качество ответа LLM не оцениваются."
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise SystemExit(str(error)) from None
