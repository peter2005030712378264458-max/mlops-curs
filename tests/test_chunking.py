"""Проверка выбора токенизатора и разбиения без скачивания файлов."""

import unittest
from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from simple_agent.chunking import create_splitter


class ChunkingTests(unittest.TestCase):
    def test_qwen_tokenizer_is_used_and_long_text_is_preserved(self):
        backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer) as load:
            splitter = create_splitter()
        load.assert_called_once_with("Qwen/Qwen3-Embedding-8B")
        text = "Работник заключает договор с работодателем. " * 200
        chunks = splitter.split_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(tokenizer.encode(chunk)) <= 512 for chunk in chunks))
