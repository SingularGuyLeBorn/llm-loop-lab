"""Config and model-inventory tests."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

from bootstrap import ROOT, SRC  # noqa: E402
import llm_lab.config as cfg  # noqa: E402

import yaml  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_root_env_override(self):
        self.assertEqual(cfg.ROOT, Path(os.environ.get("LLM_RESEARCH_ROOT", str(ROOT))))

    def test_expected_paths(self):
        self.assertEqual(cfg.MODELS_BASE.name, "base")
        self.assertEqual(cfg.MODELS_DERIVED.name, "derived")
        self.assertEqual(cfg.PACKAGE_DIR, ROOT / "src" / "llm_lab")
        self.assertTrue(cfg.ENV_PYTHON.name == "python.exe")

    def test_resolve_model(self):
        for name in (
            "Recurloop-766M",
            "MiniCPM5-1B",
            "Recurloop-766M-soup2-0.25-0.25",
            "LFM3-1.7B-Base",
            "openbmb--MiniCPM5-1B",
        ):
            with self.subTest(name=name):
                p = cfg.resolve_model(name)
                self.assertTrue(p.is_dir(), p)

    def test_model_counts(self):
        b, d = cfg.list_base_models(), cfg.list_derived_models()
        self.assertEqual(len(b), 40, f"base models: {len(b)}")
        self.assertEqual(len(d), 16, f"derived models: {len(d)}")
        self.assertEqual(len(b) + len(d), 56)

    def test_models_top_level(self):
        self.assertEqual(
            sorted(p.name for p in (ROOT / "models").iterdir() if p.is_dir()),
            ["base", "derived"],
        )


class TestRegistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = yaml.safe_load((ROOT / "configs" / "registry.yaml").read_text(encoding="utf-8"))

    def test_registry_matches_filesystem(self):
        base = {n for names in self.reg["models"]["base"].values() for n in names}
        derived = {n for names in self.reg["models_derived"].values() for n in names}
        self.assertEqual(base, set(cfg.list_base_models()))
        self.assertEqual(derived, set(cfg.list_derived_models()))

    def test_experiment_configs_parse(self):
        files = sorted((ROOT / "configs" / "experiments").glob("*.yaml"))
        self.assertGreaterEqual(len(files), 10)
        for f in files:
            with self.subTest(file=f.name):
                obj = yaml.safe_load(f.read_text(encoding="utf-8"))
                self.assertIsInstance(obj, dict)
                self.assertTrue(obj)


if __name__ == "__main__":
    unittest.main()
