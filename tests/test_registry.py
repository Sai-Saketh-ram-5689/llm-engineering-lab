import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.registry import RegistryError, load_registry  # noqa: E402


class TestRegistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_registry()

    def test_historical_models_present_and_pinned(self):
        for key in ("qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct"):
            spec = self.registry[key]
            self.assertEqual(len(spec.revision), 40)
            self.assertTrue(spec.architecture_known)

    def test_gated_models_have_no_invented_architecture(self):
        for spec in self.registry.values():
            if spec.gated:
                self.assertEqual(spec.status, "gated")
                self.assertIsNone(spec.num_hidden_layers, spec.key)

    def test_licenses_recorded(self):
        for spec in self.registry.values():
            self.assertTrue(spec.license, spec.key)

    def test_unique_repo_ids(self):
        repos = [s.repo_id for s in self.registry.values()]
        self.assertEqual(len(repos), len(set(repos)))

    def test_rejects_unpinned_revision(self):
        bad = (
            "models:\n  x:\n    repo_id: a/b\n    revision: main\n    family: f\n"
            "    license: mit\n    gated: false\n    status: candidate\n"
            "    parameters: 1\n    architecture: A\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.yaml"
            path.write_text(bad, encoding="utf-8")
            with self.assertRaises(RegistryError):
                load_registry(path)


if __name__ == "__main__":
    unittest.main()
