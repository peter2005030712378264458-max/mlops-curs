"""Проверка безопасного переключения старого Qdrant без настоящего Docker."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class DockerStartupTests(unittest.TestCase):
    def run_script(self, legacy_volume=None, configured_volume="qdrant_storage"):
        script = Path(__file__).resolve().parents[1] / "scripts" / "start-docker.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docker = root / "docker"
            docker.write_text(
                """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
root = Path(os.environ["DOCKER_STARTUP_TEST_DIR"])
args = sys.argv[1:]
with (root / "calls").open("a") as file:
    file.write(json.dumps(args) + "\\n")
if args[:2] == ["container", "inspect"]:
    sys.exit(0 if "TEST_LEGACY_VOLUME" in os.environ else 1)
if args[:2] == ["inspect", "--format"]:
    print(os.environ.get("TEST_LEGACY_VOLUME", ""))
if args[:3] == ["compose", "config", "--format"]:
    print(json.dumps({"volumes": {"qdrant_data": {"name": os.environ["TEST_CONFIGURED_VOLUME"]}}}))
if args[:2] == ["run", "--rm"]:
    print(json.load(sys.stdin)["volumes"]["qdrant_data"]["name"])
if args[:2] == ["network", "inspect"]:
    sys.exit(1)
""",
                encoding="utf-8",
            )
            docker.chmod(0o755)
            env = {
                **os.environ,
                "PATH": str(root) + os.pathsep + os.environ["PATH"],
                "DOCKER_STARTUP_TEST_DIR": str(root),
                "TEST_CONFIGURED_VOLUME": configured_volume,
                "LEGACY_QDRANT_CONTAINER": "old-qdrant",
            }
            env.pop("TEST_LEGACY_VOLUME", None)
            if legacy_volume is not None:
                env["TEST_LEGACY_VOLUME"] = legacy_volume
            result = subprocess.run(
                ["bash", str(script)], cwd=root, env=env, capture_output=True, text=True
            )
            calls = [json.loads(line) for line in (root / "calls").read_text().splitlines()]
            return result, calls

    def test_new_machine_prepares_resources_and_starts_both_services(self):
        result, calls = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(["volume", "create", "qdrant_storage"], calls)
        self.assertIn(["network", "create", "simple-agent-network"], calls)
        self.assertIn(["compose", "pull", "qdrant"], calls)
        self.assertEqual(
            calls[-1], ["compose", "up", "-d", "--no-build", "--wait", "--wait-timeout", "120"]
        )
        self.assertFalse(any(call[0] == "stop" for call in calls))

    def test_old_server_stops_only_after_build_and_with_same_volume(self):
        result, calls = self.run_script(
            legacy_volume="existing-data", configured_volume="existing-data"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(["volume", "create", "existing-data"], calls)
        self.assertLess(
            calls.index(["compose", "pull", "qdrant"]), calls.index(["stop", "old-qdrant"])
        )
        self.assertFalse(any(call[0] == "rm" for call in calls))

    def test_different_volume_does_not_stop_old_server(self):
        result, calls = self.run_script(legacy_volume="existing-data")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("QDRANT_STORAGE_VOLUME=existing-data", result.stderr)
        self.assertFalse(any(call[0] == "stop" for call in calls))
        self.assertFalse(any(call[:2] == ["compose", "up"] for call in calls))

    def test_bind_mount_is_not_silently_replaced_with_empty_volume(self):
        result, calls = self.run_script(legacy_volume="")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(call[0] in ("stop", "build") for call in calls))


if __name__ == "__main__":
    unittest.main()
