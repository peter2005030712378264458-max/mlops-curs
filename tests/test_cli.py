"""CLI закрывает Qdrant-клиент без требования поддержки with."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simple_agent.cli import main


class CliTests(unittest.TestCase):
    def test_collections_closes_client_on_success_and_error(self):
        for fails in (False, True):
            with self.subTest(fails=fails):
                client = Mock(spec=["get_collections", "close"])
                client.get_collections.return_value = SimpleNamespace(collections=[])
                if fails:
                    client.get_collections.side_effect = RuntimeError("Unavailable")
                settings = SimpleNamespace(data_dir=Path("data"))
                with (
                    patch("sys.argv", ["simple-agent", "collections"]),
                    patch("simple_agent.cli.load_settings", return_value=settings),
                    patch("simple_agent.storage.create_client", return_value=client),
                    redirect_stdout(StringIO()),
                ):
                    if fails:
                        with self.assertRaisesRegex(RuntimeError, "Unavailable"):
                            main()
                    else:
                        main()
                client.get_collections.assert_called_once_with()
                client.close.assert_called_once_with()
