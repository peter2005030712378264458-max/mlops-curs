"""Оценка проверяется без API-вызовов, скачивания моделей и рабочей БД."""

import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient, models

spec = importlib.util.spec_from_file_location(
    "embedding_evaluation", Path(__file__).with_name("evaluate.py")
)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class EvaluationTests(unittest.TestCase):
    def test_duplicates_do_not_inflate_recall_or_ndcg(self):
        scores = evaluation.metrics(["a", "a", "b"], ["a", "b"], 3)
        self.assertEqual(scores["recall"], 1)
        self.assertEqual(scores["mrr"], 1)
        self.assertAlmostEqual(scores["ndcg"], 1.5 / (1 + 1 / evaluation.math.log2(3)))
        self.assertEqual(evaluation.metrics(["a", "a", "b"], ["a", "b"], 2)["recall"], 0.5)

    def test_missed_and_later_hits(self):
        self.assertEqual(
            evaluation.metrics(["x"], ["a"], 5), dict(hit_rate=0, recall=0, mrr=0, ndcg=0)
        )
        self.assertEqual(evaluation.metrics(["x", "a"], ["a"], 5)["mrr"], 0.5)

    def test_query_cache_avoids_embedding_calls_on_repeat(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                evaluation.os.environ,
                {
                    "QWEN_API_URL": "https://example.test/v1",
                    "QWEN_API_KEY": "test",
                    "QWEN_MODEL": "qwen",
                },
            ),
            patch.object(evaluation, "api_vectors", return_value=[[1.0, 0.0]]) as api,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(directory) / "vectors.json"
            first = evaluation.query_vectors("qwen", ["Вопрос?"], path)
            second = evaluation.query_vectors("qwen", ["Вопрос?"], path)
            self.assertEqual(first, second)
            api.assert_called_once()

    def test_annotations_reference_existing_corpus_articles(self):
        corpus_path = evaluation.ROOT / "data/corpus.jsonl"
        with corpus_path.open(encoding="utf-8") as file:
            corpus = {d["_id"]: d for d in map(json.loads, file)}
        corpus_hash = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
        split_queries = []
        for name, count in (("queries.json", 50), ("queries.validation.json", 30)):
            dataset_path = evaluation.ROOT / "evaluation" / name
            dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
            self.assertEqual(dataset["corpus_sha256"], corpus_hash)
            queries = dataset["queries"]
            split_queries.append(queries)
            self.assertEqual(len(queries), count)
            self.assertEqual(len({q["id"] for q in queries}), count)
            self.assertEqual(len({q["question"] for q in queries}), count)
            for query in queries:
                with self.subTest(dataset=name, query=query["id"]):
                    document_ids = query["relevant_document_ids"]
                    self.assertGreaterEqual(len(document_ids), 2)
                    self.assertEqual(len(document_ids), len(set(document_ids)))
                    self.assertEqual(set(query["source_titles"]), set(document_ids))
                    for document_id in document_ids:
                        self.assertEqual(
                            query["source_titles"][document_id], corpus[document_id]["title"]
                        )
                        self.assertIn(f"{document_id}:", query["annotation_note"])

        test_queries, validation_queries = split_queries
        for field in ("id", "question"):
            self.assertTrue(
                {q[field] for q in test_queries}.isdisjoint(q[field] for q in validation_queries)
            )
        self.assertEqual(
            {q["category"] for q in test_queries}, {q["category"] for q in validation_queries}
        )
        test_article_ids = {doc for q in test_queries for doc in q["relevant_document_ids"]}
        validation_article_ids = {
            doc for q in validation_queries for doc in q["relevant_document_ids"]
        }
        self.assertTrue(test_article_ids.isdisjoint(validation_article_ids))

    def test_full_evaluation_reads_existing_points_and_prints_both_models(self):
        client = QdrantClient(":memory:")
        for name in ("qwen", "bge"):
            client.create_collection(
                name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
            )
            client.upsert(
                name,
                [
                    models.PointStruct(
                        id=1,
                        vector=[1.0, 0.0],
                        payload={
                            "document_id": "tk-70",
                            "embedding_text": "Испытание",
                            "text": "Испытание",
                        },
                    )
                ],
            )
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                queries_path = root / "queries.json"
                queries_path.write_text(
                    json.dumps(
                        {
                            "queries": [
                                {
                                    "id": "q1",
                                    "question": "Есть ли испытание?",
                                    "category": "labor",
                                    "relevant_document_ids": ["tk-70"],
                                }
                            ]
                        }
                    )
                )
                output = root / "report.json"
                stdout = io.StringIO()
                with (
                    patch(
                        "sys.argv",
                        [
                            "evaluate",
                            "--queries",
                            str(queries_path),
                            "--output",
                            str(output),
                            "--qwen-collection",
                            "qwen",
                            "--bge-collection",
                            "bge",
                        ],
                    ),
                    patch.object(evaluation, "load_dotenv"),
                    patch.object(evaluation, "QdrantClient", return_value=client),
                    patch.object(client, "close"),
                    patch.object(client, "upsert") as upsert,
                    patch.object(client, "create_collection") as create,
                    patch.object(evaluation, "query_vectors", return_value=[[1.0, 0.0]]),
                    contextlib.redirect_stdout(stdout),
                ):
                    evaluation.main()
                upsert.assert_not_called()
                create.assert_not_called()
                report = json.loads(output.read_text())
                self.assertTrue(report["same_corpus"])
                for model in ("qwen", "bge"):
                    self.assertEqual(report["summary"][model]["recall@5"], 1)
                    self.assertIn(model, stdout.getvalue())
        finally:
            client.close()

    def test_inventory_detects_different_chunk_texts(self):
        client = QdrantClient(":memory:")
        try:
            for name, text in (("first", "Первая версия"), ("second", "Другая версия")):
                client.create_collection(
                    name,
                    vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
                )
                client.upsert(
                    name,
                    [
                        models.PointStruct(
                            id=1,
                            vector=[1.0, 0.0],
                            payload={"document_id": "tk-70", "embedding_text": text},
                        )
                    ],
                )
            self.assertNotEqual(
                evaluation.read_inventory(client, "first")[1],
                evaluation.read_inventory(client, "second")[1],
            )
        finally:
            client.close()
