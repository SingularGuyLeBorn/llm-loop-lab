"""Layout hygiene tests: thin launchers, clean data/, no legacy paths."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from bootstrap import ROOT  # noqa: E402


class TestLayout(unittest.TestCase):
    def test_scripts_are_thin(self):
        # The three canonical launchers must stay thin. Other agents may add
        # experiment-specific scripts under scripts/; do not assert exclusivity.
        for name in ("train.py", "eval.py", "download.py"):
            p = ROOT / "scripts" / name
            with self.subTest(file=name):
                self.assertTrue(p.is_file())
                n = len(p.read_text(encoding="utf-8").splitlines())
                self.assertLessEqual(n, 20, f"{name} has {n} lines")

    def test_package_layout(self):
        pkg = ROOT / "src" / "llm_lab"
        self.assertTrue((pkg / "__init__.py").exists())
        self.assertTrue((pkg / "config.py").exists())
        for sub in ("data", "pretrain", "midtrain", "posttrain", "inference", "eval", "orchestration"):
            with self.subTest(sub=sub):
                self.assertTrue((pkg / sub / "__init__.py").is_file())

    def test_data_is_pure(self):
        data = ROOT / "data"
        self.assertEqual(list(data.rglob("*.py")), [])
        self.assertEqual(list(data.rglob("adapter_*")), [])
        self.assertEqual(list(data.rglob("__pycache__")), [])
        self.assertFalse((data / "synth").exists())
        self.assertEqual(sorted(p.name for p in data.iterdir() if p.is_dir()),
                         ["benches", "raw_datasets", "synthesis"])

    def test_no_legacy_paths_in_source(self):
        bad = []
        flat = re.compile(r"models[\\/]{1,2}([A-Za-z0-9_.\-]+)")
        pattern = re.compile(r"(?:experiments[/\\]|data[/\\]synthesis[/\\][A-Za-z0-9_]+\.py|from src\.config)")
        for d in ("src", "scripts"):
            for p in (ROOT / d).rglob("*"):
                if p.is_file() and p.suffix in (".py", ".md", ".ps1"):
                    t = p.read_text(encoding="utf-8-sig", errors="replace")
                    if pattern.search(t):
                        bad.append(str(p.relative_to(ROOT)))
                    for m in flat.finditer(t):
                        if m.group(1) in ("base", "derived"):
                            continue
                        if not m.group(1).endswith("looped.py"):
                            bad.append(f"{p.relative_to(ROOT)}: {m.group(0)}")
        self.assertEqual(bad, [], "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
