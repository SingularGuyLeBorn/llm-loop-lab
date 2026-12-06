"""Locally stored papers must be complete and readable."""
from __future__ import annotations

import unittest

import yaml

from bootstrap import ROOT  # noqa: E402


class TestPapers(unittest.TestCase):
    def test_index(self):
        idx = (ROOT / "papers" / "README.md").read_text(encoding="utf-8")
        self.assertIn("Looped Actor", idx)
        self.assertIn("Fixed-Point Reasoners", idx)

    def test_each_paper(self):
        reg = yaml.safe_load((ROOT / "configs" / "registry.yaml").read_text(encoding="utf-8"))
        for key, rel in reg["papers"].items():
            if key == "root":
                continue
            with self.subTest(paper=key):
                d = ROOT / rel
                self.assertTrue((d / "paper.pdf").is_file())
                self.assertTrue((d / "notes.md").is_file())
                self.assertTrue((d / "metadata.yaml").is_file())
                self.assertTrue((d / "references.bib").is_file())
                head = (d / "paper.pdf").read_bytes()[:4]
                self.assertEqual(head, b"%PDF")
                self.assertGreater((d / "paper.pdf").stat().st_size, 100_000)
                meta = yaml.safe_load((d / "metadata.yaml").read_text(encoding="utf-8"))
                self.assertTrue(meta["arxiv"])
                self.assertTrue(meta["title"])

    def test_official_code_present(self):
        d = ROOT / "repos" / "LoopedActor"
        self.assertTrue((d / "README.md").is_file())
        self.assertTrue((d / "models" / "fprm.py").is_file())
        self.assertTrue((d / "models" / "fprm_thinker.py").is_file())


if __name__ == "__main__":
    unittest.main()
