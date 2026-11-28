from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

from adaptive_experiments.output import create_run_directory


class OutputDirectoryTests(unittest.TestCase):
    def test_creates_unique_runs_and_retries_a_collision(self):
        first_id = UUID(int=1)
        second_id = UUID(int=2)
        with TemporaryDirectory() as temp:
            root = Path(temp) / "runs"
            with patch("adaptive_experiments.output.uuid4", side_effect=[first_id, first_id, second_id]):
                first = create_run_directory(root, "test")
                marker = first / "existing.txt"
                marker.write_text("keep", encoding="utf-8")
                second = create_run_directory(root, "test")

            self.assertEqual(first, root.resolve() / f"test-{first_id.hex}")
            self.assertEqual(second, root.resolve() / f"test-{second_id.hex}")
            self.assertTrue(second.is_dir())
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
