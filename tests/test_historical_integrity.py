"""Historical evidence must stay byte-identical (modulo line endings)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.history import read_checksums, verify_checksums  # noqa: E402
from llmlab.paths import HISTORICAL_CHECKSUMS  # noqa: E402


class TestHistoricalIntegrity(unittest.TestCase):
    def test_checksum_file_covers_results(self):
        entries = read_checksums(HISTORICAL_CHECKSUMS)
        self.assertGreaterEqual(len(entries), 70)
        self.assertIn("datasets/evaluation_dataset.jsonl", entries)

    def test_historical_files_unchanged(self):
        self.assertEqual(verify_checksums(), [])


if __name__ == "__main__":
    unittest.main()
