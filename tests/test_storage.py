"""Проверка загрузки без моделей, сети и изменения рабочей БД."""

import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qdrant_client import QdrantClient

from simple_agent.search import search_chunks
from simple_agent.storage import upload_chunks


def chunk(text):
    return {
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, text)),
        "text": text,
        "embedding_text": f"Заголовок\n{text}",
        "metadata": {"document_id": text, "slug": "TK-RF"},
    }


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.embeddings = Mock()
        self.embeddings.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        self.factory = Mock(return_value=self.embeddings)
        self.progress = patch(
            "simple_agent.storage.tqdm", side_effect=lambda items, **kwargs: items
        )
        self.progress.start()

    def tearDown(self):
        self.progress.stop()
        self.client.close()

    def upload(self, chunks):
        return upload_chunks(self.client, "test", chunks, self.factory, batch_size=2)

    def test_repeated_upload_does_not_load_model_or_overwrite_payload(self):
        original = chunk("первый")
        self.assertEqual(self.upload([original]), 1)
        self.factory.reset_mock()
        self.embeddings.reset_mock()

        modified = {**original, "text": "новое значение при прежнем ID"}
        self.assertEqual(self.upload([modified]), 0)
        self.factory.assert_not_called()
        self.embeddings.embed_documents.assert_not_called()
        stored = self.client.retrieve("test", [original["id"]], with_vectors=True)[0]
        self.assertEqual(stored.payload["text"], original["text"])
        self.assertEqual(stored.vector, [1.0, 0.0])

    def test_only_new_chunk_is_encoded_and_metadata_is_preserved(self):
        old, new = chunk("первый"), chunk("второй")
        self.upload([old])
        self.embeddings.reset_mock()

        self.assertEqual(self.upload([old, new]), 1)
        self.embeddings.embed_documents.assert_called_once_with([new["embedding_text"]])
        self.assertEqual(self.client.count("test", exact=True).count, 2)
        stored = self.client.retrieve("test", [new["id"]])[0]
        self.assertEqual(stored.payload["slug"], "TK-RF")
        self.assertEqual(stored.payload["embedding_text"], new["embedding_text"])

    def test_search_uses_query_embedding_and_returns_payload(self):
        client = Mock()
        embeddings = Mock()
        embeddings.embed_query.return_value = [0.5, 0.5]
        expected = [SimpleNamespace(payload={"text": "ответ"}, score=0.8)]
        client.query_points.return_value.points = expected

        self.assertEqual(search_chunks(client, "qwen", embeddings, "вопрос", 5), expected)
        embeddings.embed_query.assert_called_once_with("вопрос")
        client.query_points.assert_called_once_with(
            collection_name="qwen",
            query=[0.5, 0.5],
            limit=5,
            with_payload=True,
        )

    def test_each_collection_checks_its_own_ids(self):
        chunks = [chunk("общий текст")]
        for collection in ("qwen", "qwen-secondary"):
            with self.subTest(collection=collection):
                self.assertEqual(
                    upload_chunks(
                        self.client,
                        collection,
                        chunks,
                        self.factory,
                        batch_size=2,
                    ),
                    1,
                )
                self.factory.reset_mock()
                self.embeddings.reset_mock()
                self.assertEqual(
                    upload_chunks(
                        self.client,
                        collection,
                        chunks,
                        self.factory,
                        batch_size=2,
                    ),
                    0,
                )
                self.factory.assert_not_called()
                self.embeddings.embed_documents.assert_not_called()


if __name__ == "__main__":
    unittest.main()
