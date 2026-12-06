"""Integrity tests: registry paths, experiment modules, path hygiene.

These guard the failures that shape-only layout tests could not catch:
stale package names in YAML, missing paths, and drive-letter literals.
"""
from __future__ import annotations

import importlib.util
import re
import unittest
from pathlib import Path

import yaml

from bootstrap import ROOT  # noqa: E402


class TestRegistryIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = yaml.safe_load((ROOT / "configs" / "registry.yaml").read_text(encoding="utf-8-sig"))

    def test_registry_paths_exist(self):
        for section in ("paths", "src"):
            for name, rel in self.reg[section].items():
                with self.subTest(section=section, name=name, rel=rel):
                    self.assertTrue((ROOT / rel).exists(), f"{section}.{name} -> {rel}")

    def test_no_old_package_name(self):
        bad = []
        for p in (ROOT / "configs").rglob("*.yaml"):
            if "recurloop_lab" in p.read_text(encoding="utf-8-sig"):
                bad.append(str(p.relative_to(ROOT)))
        self.assertEqual(bad, [], f"stale package name in: {bad}")

    def test_experiment_modules_are_importable(self):
        files = sorted((ROOT / "configs" / "experiments").glob("*.yaml"))
        self.assertEqual(len(files), 14, "base + 13 experiment configs expected")
        for f in files:
            obj = yaml.safe_load(f.read_text(encoding="utf-8-sig"))
            module = obj.get("module")
            if module is None:  # base.yaml
                continue
            with self.subTest(file=f.name, module=module):
                self.assertTrue(module.startswith("llm_lab."), module)
                self.assertIsNotNone(importlib.util.find_spec(module), module)


class TestPathHygiene(unittest.TestCase):
    def test_no_drive_letter_literals_in_source(self):
        pattern = re.compile(r"E:\\llm-research|D:\\DevCache")
        bad = []
        for d in ("src", "scripts", "tests"):
            for p in (ROOT / d).rglob("*.py"):
                if "__pycache__" in p.parts:
                    continue
                text = p.read_text(encoding="utf-8-sig", errors="replace")
                for i, line in enumerate(text.splitlines(), 1):
                    if pattern.search(line):
                        bad.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()}")
        self.assertEqual(bad, [], "\n".join(bad))

    def test_canonical_notebook_exists(self):
        nb = ROOT / "notebooks" / "colab_quickstart.ipynb"
        self.assertTrue(nb.is_file())
        obj = __import__("json").loads(nb.read_text(encoding="utf-8"))
        self.assertEqual(obj["nbformat"], 4)
        self.assertGreaterEqual(len(obj["cells"]), 12)


if __name__ == "__main__":
    unittest.main()
