"""HTTP-контракт FastAPI без запросов к рабочей БД и моделям."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from openai import APIError, APITimeoutError

from simple_agent.answering import Answer
from simple_agent.api.app import create_app
from simple_agent.config import Settings


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            project_dir=Path.cwd(),
            qdrant_url="http://qdrant.test",
            qdrant_api_key="test-key",
            qwen_collection="qwen",
            qwen_url="https://qwen.test/v1",
            qwen_api_key="test-key",
            qwen_model="qwen-8b",
            deepseek_url="https://router.test/v1",
            deepseek_api_key="test-key",
            deepseek_model="deepseek-test",
        )
        self.backend = Mock()
        self.client_patch = patch("simple_agent.api.app.create_client", return_value=self.backend)
        self.client_factory = self.client_patch.start()
        self.context = TestClient(create_app(self.settings))
        self.http = self.context.__enter__()

    def tearDown(self):
        if self.context is not None:
            self.context.__exit__(None, None, None)
        self.client_patch.stop()

    def test_answer_returns_text_sources_and_passes_parameters(self):
        source = {
            "reference": 1,
            "chunk_id": "id-1",
            "title": "ТК, статья 56",
            "slug": "TK-RF",
            "edition": "ред. от 25.05.2026",
            "document_id": "tk-56",
            "chunk_index": 0,
            "cosine": 0.8,
            "text": "Стороны — работник и работодатель.",
        }
        with patch(
            "simple_agent.api.app.answer_question",
            return_value=Answer(
                "С работодателем [1].",
                [source],
            ),
        ) as answer:
            response = self.http.post(
                "/answer",
                json={
                    "question": "  С кем заключать договор?  ",
                    "top_k": 3,
                    "min_score": 0.5,
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "С работодателем [1].", "sources": [source]})
        answer.assert_called_once_with(
            settings=self.settings,
            client=self.backend,
            question="С кем заключать договор?",
            top_k=3,
            min_score=0.5,
        )

    def test_invalid_requests_do_not_call_models(self):
        with patch("simple_agent.api.app.answer_question") as answer:
            for body in (
                {"question": "   "},
                {"question": "вопрос", "top_k": 0},
                {"question": "вопрос", "top_k": 21},
                {"question": "вопрос", "min_score": 2},
                {"question": "вопрос", "provider": "unsupported"},
                {"question": "я" * 4001},
            ):
                with self.subTest(body_keys=list(body)):
                    self.assertEqual(self.http.post("/answer", json=body).status_code, 422)
            answer.assert_not_called()

    def test_empty_sources_are_a_valid_answer(self):
        with patch(
            "simple_agent.api.app.answer_question", return_value=Answer("Данных недостаточно.", [])
        ):
            response = self.http.post("/answer", json={"question": "вопрос"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"], [])

    def test_errors_do_not_expose_provider_message(self):
        request = httpx.Request("POST", "https://router.test/v1/chat/completions")
        cases = [
            (ValueError("secret-provider-detail"), 503),
            (APIError("secret-provider-detail", request=request, body=None), 502),
            (APITimeoutError(request=request), 504),
        ]
        for error, status in cases:
            with (
                self.subTest(error=type(error).__name__),
                patch(
                    "simple_agent.api.app.answer_question",
                    side_effect=error,
                ),
            ):
                response = self.http.post("/answer", json={"question": "вопрос"})
                self.assertEqual(response.status_code, status)
                self.assertNotIn("secret-provider-detail", response.text)

    def test_health_and_readiness(self):
        with patch("simple_agent.api.app.validate_qwen_collection") as validate:
            self.assertEqual(self.http.get("/health").json(), {"status": "ok"})
            validate.assert_not_called()
            self.assertEqual(self.http.get("/ready").json(), {"status": "ready"})
            validate.assert_called_once_with(self.backend, self.settings)
        with patch("simple_agent.api.app.validate_qwen_collection", side_effect=ValueError("1024")):
            self.assertEqual(self.http.get("/ready").status_code, 503)

    def test_qdrant_client_is_created_once_and_closed(self):
        self.http.get("/health")
        self.http.get("/health")
        self.client_factory.assert_called_once_with(self.settings)
        self.backend.close.assert_not_called()
        self.context.__exit__(None, None, None)
        self.context = None
        self.backend.close.assert_called_once()

    def test_openapi_describes_answer_endpoint(self):
        response = self.http.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("post", response.json()["paths"]["/answer"])

    def test_homepage_is_available_without_calling_models(self):
        with patch("simple_agent.api.app.answer_question") as answer:
            response = self.http.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Получить ответ", response.text)
        self.assertIn("/answer/html", response.text)
        answer.assert_not_called()

    def test_html_answer_renders_markdown_newlines_and_escapes_untrusted_content(self):
        source = {
            "reference": 1,
            "chunk_id": "id-1",
            "title": "<script>alert(1)</script>",
            "slug": "TK-RF",
            "edition": "редакция",
            "document_id": "tk-56",
            "chunk_index": 0,
            "cosine": 0.8,
            "text": '<img src=x onerror="alert(1)">',
        }
        text = "**Обязанности**\nПервая строка\nВторая строка\n\n1. Первый пункт\n2. Второй пункт\n\n<script>alert(1)</script>\n\n[ссылка](javascript:alert(1))"
        with patch("simple_agent.api.app.answer_question", return_value=Answer(text, [source])):
            response = self.http.post("/answer/html", json={"question": "Обязанности?"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("<strong>Обязанности</strong>", response.text)
        self.assertIn("Первая строка<br", response.text)
        self.assertIn("<ol>", response.text)
        self.assertIn("Найденные источники", response.text)
        self.assertIn("&lt;script&gt;", response.text)
        self.assertNotIn("<script>", response.text)
        self.assertNotIn("<img", response.text)
        self.assertNotIn('href="javascript:', response.text)

    def test_html_answer_passes_through_api_errors(self):
        with patch("simple_agent.api.app.answer_question", side_effect=ValueError("private")):
            response = self.http.post("/answer/html", json={"question": "вопрос"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)


if __name__ == "__main__":
    unittest.main()
