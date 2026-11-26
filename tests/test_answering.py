"""Проверка RAG с Qdrant в памяти и имитацией HTTP API Qwen/ROUTER.AI."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from qdrant_client import QdrantClient, models

from simple_agent.answering import answer_question
from simple_agent.config import Settings


class AnsweringTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            project_dir=Path.cwd(),
            qdrant_url="http://unused.test",
            qdrant_api_key=None,
            qwen_collection="qwen",
            qwen_url="https://qwen.test/v1",
            qwen_api_key="test-key",
            qwen_model="qwen-embedding-8b",
            deepseek_url="https://router.test/v1",
            deepseek_api_key="test-router-key",
            deepseek_model="deepseek-test",
        )
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "qwen",
            vectors_config=models.VectorParams(size=4096, distance=models.Distance.COSINE),
        )
        self.vector = [1.0] + [0.0] * 4095
        self.client.upsert(
            "qwen",
            [
                models.PointStruct(
                    id=1,
                    vector=self.vector,
                    payload={
                        "text": "Сторонами трудового договора являются работник и работодатель.",
                        "title": "Трудовой кодекс РФ, Статья 56",
                        "edition": "ред. от 25.05.2026",
                        "slug": "TK-RF",
                        "document_id": "tk-56",
                        "chunk_index": 0,
                        "embedding_model": "qwen-embedding-8b",
                    },
                ),
                models.PointStruct(
                    id=2,
                    vector=self.vector,
                    payload={
                        "text": "Этот документ другой модели нельзя передавать в ответ.",
                        "embedding_model": "other-model",
                    },
                ),
            ],
        )
        self.requests = []
        self.http_clients = []

    def tearDown(self):
        for client in self.http_clients:
            client.close()
        self.client.close()

    def handle_http(self, request):
        body = json.loads(request.content)
        self.requests.append((request.url.host, request.url.path, body))
        if request.url.host == "qwen.test":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "qwen-embedding-8b",
                    "data": [{"object": "embedding", "index": 0, "embedding": self.vector}],
                    "usage": {"prompt_tokens": 10, "total_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "test-chat",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "С работодателем [1]."},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    def http_client(self):
        client = httpx.Client(transport=httpx.MockTransport(self.handle_http))
        self.http_clients.append(client)
        return client

    def run_answer(self, **kwargs):
        with (
            patch(
                "langchain_openai.OpenAIEmbeddings",
                side_effect=lambda **options: OpenAIEmbeddings(
                    **options,
                    http_client=self.http_client(),
                ),
            ),
            patch(
                "simple_agent.generation.ChatOpenAI",
                side_effect=lambda **options: ChatOpenAI(
                    **options,
                    http_client=self.http_client(),
                ),
            ),
        ):
            return answer_question(
                self.settings, self.client, "С кем заключают трудовой договор?", **kwargs
            )

    def test_full_pipeline_uses_qwen_api_and_grounded_router_messages(self):
        answer = self.run_answer()
        self.assertEqual(answer.text, "С работодателем [1].")
        self.assertEqual(len(answer.sources), 1)
        self.assertEqual(answer.sources[0]["document_id"], "tk-56")
        self.assertAlmostEqual(answer.sources[0]["cosine"], 1.0)
        self.assertEqual(len(self.requests), 2)

        host, path, body = self.requests[0]
        self.assertEqual((host, path), ("qwen.test", "/v1/embeddings"))
        self.assertEqual(body["model"], "qwen-embedding-8b")
        self.assertEqual(body["input"], ["С кем заключают трудовой договор?"])

        host, path, body = self.requests[1]
        self.assertEqual((host, path), ("router.test", "/v1/chat/completions"))
        self.assertEqual(body["model"], "deepseek-test")
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("только фрагменты документов", body["messages"][0]["content"])
        self.assertIn("Статья 56", body["messages"][1]["content"])
        self.assertNotIn("Этот документ другой модели", body["messages"][1]["content"])

    def test_no_matches_does_not_call_deepseek(self):
        self.client.delete("qwen", points_selector=models.PointIdsList(points=[1]))
        answer = self.run_answer()
        self.assertEqual(answer.sources, [])
        self.assertIn("недостаточно", answer.text)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0][0], "qwen.test")

    def test_wrong_collection_size_or_metric_is_rejected_before_api(self):
        for size, distance in [(1024, models.Distance.COSINE), (4096, models.Distance.DOT)]:
            name = f"wrong-{size}-{distance.value}"
            self.client.create_collection(
                name, vectors_config=models.VectorParams(size=size, distance=distance)
            )
            with (
                self.subTest(size=size, distance=distance),
                patch("simple_agent.answering.create_embeddings") as factory,
            ):
                with self.assertRaisesRegex(ValueError, "4096 / Cosine"):
                    answer_question(
                        replace(self.settings, qwen_collection=name), self.client, "вопрос"
                    )
                factory.assert_not_called()

    def test_wrong_query_dimension_is_rejected(self):
        embeddings = Mock()
        embeddings.embed_query.return_value = [0.0] * 1024
        with (
            patch("simple_agent.answering.create_embeddings", return_value=embeddings),
            patch("simple_agent.answering.create_chat_model") as chat,
        ):
            with self.assertRaisesRegex(ValueError, "1024.*4096"):
                answer_question(self.settings, self.client, "вопрос")
            chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
