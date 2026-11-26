"""Команды запуска этапов RAG без зависимости от состояния ноутбука."""

import argparse
from pathlib import Path

from simple_agent.config import CHUNK_SIZE, load_settings


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Значение должно быть больше нуля")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка чанков и поиск в Qdrant")
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    chunk = commands.add_parser("chunk", help="Разбить корпус и сохранить чанки")
    chunk.add_argument("--chunk-size", type=positive_int, default=CHUNK_SIZE)
    chunk.add_argument("--chunk-overlap", type=int, default=0)
    chunk.add_argument("--tokenizer-revision", help="Ревизия токенизатора Qwen")
    chunk.add_argument("--output", type=Path, help="Файл чанков относительно корня проекта")
    commands.add_parser("slugs", help="Вывести источники из chunks.json")
    commands.add_parser("collections", help="Вывести имена коллекций Qdrant")

    upload = commands.add_parser("upload", help="Загрузить отсутствующие чанки")
    upload.add_argument("--provider", choices=("qwen",), default="qwen")
    upload.add_argument("--batch-size", type=positive_int)
    upload.add_argument("--chunks", type=Path, help="Файл чанков относительно корня проекта")

    search = commands.add_parser("search", help="Найти ближайшие чанки")
    search.add_argument("query")
    search.add_argument("--provider", choices=("qwen",), default="qwen")
    search.add_argument("--top-k", type=positive_int, default=3)

    answer = commands.add_parser("answer", help="Ответ DeepSeek по документам Qwen 4096 / cosine")
    answer.add_argument("query")
    answer.add_argument("--top-k", type=positive_int, default=5)
    answer.add_argument(
        "--min-score", type=float, help="Минимальное cosine-сходство (необязательно)"
    )

    args = parser.parse_args()
    settings = load_settings(args.project_dir)
    chunks_path = settings.data_dir / "chunks.json"

    if args.command in ("chunk", "slugs", "upload"):
        from simple_agent.chunking import (
            build_chunks,
            create_splitter,
            load_chunks,
            save_chunks,
            source_slugs,
        )

    if args.command == "chunk":
        if not 0 <= args.chunk_overlap < args.chunk_size:
            chunk.error("--chunk-overlap должен быть неотрицательным и меньше --chunk-size")
        if args.output is not None:
            chunks_path = settings.project_dir / args.output
        chunks = build_chunks(
            settings.data_dir / "corpus.jsonl",
            settings.data_dir / "sources.json",
            create_splitter(
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                tokenizer_revision=args.tokenizer_revision,
            ),
        )
        save_chunks(chunks, chunks_path)
        print(f"Создано чанков: {len(chunks)}\nСохранено: {chunks_path}")
        return
    if args.command == "slugs":
        print(source_slugs(load_chunks(chunks_path)))
        return

    from simple_agent.storage import create_client

    client = create_client(settings)
    try:
        if args.command == "collections":
            print([collection.name for collection in client.get_collections().collections])
            return

        if args.command == "answer":
            from simple_agent.answering import answer_question, print_answer

            print_answer(answer_question(settings, client, args.query, args.top_k, args.min_score))
            return

        from simple_agent.embeddings import create_embeddings

        collection = settings.qwen_collection
        batch_size = 64
        if args.command == "upload" and args.batch_size:
            batch_size = args.batch_size
        if args.command == "upload":
            from simple_agent.storage import upload_chunks

            if args.chunks is not None:
                chunks_path = settings.project_dir / args.chunks
            uploaded = upload_chunks(
                client=client,
                collection_name=collection,
                chunks=load_chunks(chunks_path),
                embedding_factory=lambda: create_embeddings(settings, batch_size),
                batch_size=batch_size,
                model_name=settings.qwen_model,
            )
            print(f"Загружено новых чанков: {uploaded}")
            if client.collection_exists(collection):
                print(
                    "Точек в коллекции:", client.count(collection_name=collection, exact=True).count
                )
            return

        from simple_agent.search import print_results, search_chunks

        embeddings = create_embeddings(settings, batch_size)
        print_results(search_chunks(client, collection, embeddings, args.query, args.top_k))
    finally:
        client.close()
