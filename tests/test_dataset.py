
import json
import unittest

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

DATASET = (
    ROOT / "datasets" / "evaluation_dataset.jsonl"
)


class TestEvaluationDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        with DATASET.open(encoding="utf-8") as file:
            cls.records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    def test_dataset_size(self):
        self.assertEqual(len(self.records), 50)

    def test_unique_ids(self):
        ids = [item["id"] for item in self.records]
        self.assertEqual(len(set(ids)), 50)

    def test_category_balance(self):
        counts = Counter(
            item["category"]
            for item in self.records
        )

        self.assertEqual(
            counts,
            {
                "knowledge": 10,
                "ai_ml": 10,
                "python": 10,
                "reasoning": 10,
                "instruction": 10,
            },
        )

    def test_required_fields(self):

        required = {
            "id",
            "category",
            "question",
            "expected_answer",
            "scoring",
        }

        for item in self.records:
            self.assertTrue(
                required.issubset(item.keys())
            )

    def test_valid_scoring_methods(self):

        valid = {
            "exact",
            "numeric",
            "choice",
            "case_sensitive",
        }

        for item in self.records:
            self.assertIn(item["scoring"], valid)

    def test_nonempty_questions(self):

        for item in self.records:
            self.assertTrue(item["question"].strip())

    def test_nonempty_answers(self):

        for item in self.records:
            self.assertTrue(
                item["expected_answer"].strip()
            )


if __name__ == "__main__":
    unittest.main()
