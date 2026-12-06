"""Notebook and packaging metadata smoke tests."""
from __future__ import annotations

import json
import unittest

from bootstrap import ROOT  # noqa: E402


class TestNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = sorted((ROOT / "notebooks").glob("*.ipynb"))

    def test_valid_nbformat4(self):
        self.assertGreaterEqual(len(self.files), 1, "no notebooks found")
        for p in self.files:
            with self.subTest(file=p.name):
                nb = json.loads(p.read_text(encoding="utf-8"))
                self.assertEqual(nb["nbformat"], 4)
                self.assertGreaterEqual(nb["nbformat_minor"], 4)
                self.assertGreaterEqual(len(nb["cells"]), 3)
                for c in nb["cells"]:
                    self.assertIn(c["cell_type"], ("markdown", "code"))
                    if c["cell_type"] == "code":
                        self.assertIn("outputs", c)
                        self.assertIn("execution_count", c)

    def test_no_old_import(self):
        text = "".join(p.read_text(encoding="utf-8") for p in self.files)
        self.assertNotIn("from src.config", text)
        self.assertNotIn("src/config.py", text)


class TestPackaging(unittest.TestCase):
    def test_pyproject(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        for needle in ('name = "recurloop-lab"', 'where = ["src"]',
                       'include = ["llm_lab*"]', "llm-eval"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)

    def test_requirements(self):
        text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        for dep in ("torch", "transformers", "peft", "trl", "pyyaml"):
            with self.subTest(dep=dep):
                self.assertIn(dep, text)


if __name__ == "__main__":
    unittest.main()
